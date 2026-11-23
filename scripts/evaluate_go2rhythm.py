"""Fixed-tempo synchronization evaluation for Go2Rhythm policies and IK/PD.

The beat phase is driven from a fixed schedule, as deployment would drive it,
with deterministic actions on MuJoCo CPU, flat ground, no pushes, no tempo
switches, DR off unless --dr is given, and robots that are never reset. Each
robot stands for 2 s at the 0.27 m center, ramps its amplitude over 2 s, then
squats at one frequency. The IK/PD controller converts the target height into
joint position targets without a checkpoint. With --advance_s, the controller
sees the reference that many seconds early. Metrics compare base height with the
un-advanced target h*(t) = c - A cos(phi(t)), whose bottoms (phi = 0 mod 2 pi)
are the beats: fundamental gain and lag, per-beat squat-bottom asynchrony,
phase-locking R, NRMSE, and safety margins. Writes one JSON report.
"""

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np
import torch

from gym import GYM_ROOT_DIR
from gym.envs.base.domain_randomization import apply_domain_randomization_override
from gym.envs.go2.go2rhythm import GRAVITY
from gym.utils.helpers import get_load_path, set_seed
from gym.utils.task_registry import task_registry
from gym.utils.torch_quat import quat_rotate_inverse

PROTOCOL = "go2rhythm-fixed-tempo-v1"
CENTER, STAND_S, RAMP_S, SKIP_CYCLES = 0.27, 2.0, 2.0, 2
CONTACT_N = 5.0
JOINTS = ("hip", "thigh", "calf")
# Synchronization and simulation safety criteria from the project proposal.
CRITERIA = {
    "gain": (0.8, 1.2),
    "abs_mean_async_ms": 50.0,
    "async_sd_ms": 30.0,
    "phase_lock_R": 0.9,
    "max_tilt_deg": 12.0,
    "min_joint_margin_rad": 0.05,
    "peak_speed_over_limit": 0.8,
    "peak_torque_over_limit": 0.8,
    "min_foot_force_over_weight": 0.3,
}


def schedule(t, freq, amp, start):
    """Beat phase [rad] and ramped amplitude [m] at time t (arrays allowed)."""
    tau = np.maximum(t - start, 0.0)
    return 2 * np.pi * freq * tau, amp * np.clip(tau / RAMP_S, 0.0, 1.0)


class StandingIkPd:
    """Level-stance IK with the task's joint PD gains and nominal gravity support."""

    LEVELING_GAIN = 2.0
    MAX_LEVEL_CORRECTION_M = 0.10

    def __init__(self, env):
        self.env = env
        self.default = env.default_dof_pos.index_select(1, env.actuated_dof_indices)
        layout = env.robot_layout
        legs = [
            name.removesuffix("_thigh_joint") for name in layout.dof_groups["thighs"]
        ]
        self.hips = [env.actuated_dof_names.index(f"{leg}_hip_joint") for leg in legs]
        hip_bodies = [layout.body_names.index(f"{leg}_hip") for leg in legs]
        foot_bodies = [layout.body_names.index(f"{leg}_foot") for leg in legs]
        # The evaluator starts in the level nominal joint pose. Use its fixed
        # foot locations and nominal masses to balance weight and pitch/roll
        # moments. Link origins approximate the nominal center of mass.
        base = env.root_states[0]
        relative_pos = env._rigid_body_pos[0] - base[:3]
        body_pos = quat_rotate_inverse(
            base[3:7].expand(len(relative_pos), -1), relative_pos
        )
        foot_pos = body_pos[foot_bodies]
        mass = env._backend._nominal_link_mass.flatten()
        center_xy = (mass[:, None] * body_pos[:, :2]).sum(dim=0) / mass.sum()
        lever_xy = foot_pos[:, :2] - center_xy
        balance = torch.cat((torch.ones_like(lever_xy[:, :1]), lever_xy), dim=1).T
        wrench = body_pos.new_zeros(3)
        wrench[0] = mass.sum() * GRAVITY
        self.foot_load = torch.linalg.lstsq(balance, wrench).solution
        self.leveling_lever = lever_xy - lever_xy.mean(dim=0)
        self.hip_lever = foot_pos[:, 1] - body_pos[hip_bodies, 1]

    def set_targets(self):
        env = self.env
        low, high = env.command_ranges["base_height"]
        # Extend the low side of the body using the IMU gravity projection.
        # Centering the lever arms keeps the correction about the stance center.
        correction = self.LEVELING_GAIN * (
            env.projected_gravity[:, :2] @ self.leveling_lever.T
        )
        height = env.base_height_command + correction.clamp(
            -self.MAX_LEVEL_CORRECTION_M, self.MAX_LEVEL_CORRECTION_M
        )
        posture = env._leg_posture(height.clamp(low, high))
        # LeggedRobot's PD target is a joint position offset, in radians.
        env.dof_pos_target.copy_(posture - self.default)
        env.dof_vel_target.zero_()
        # Counter the nominal vertical ground reactions with -J_z.T @ F_z,
        # evaluated at the desired posture using the same two-link geometry.
        thigh, calf = env._thigh_actuators, env._calf_actuators
        env.tau_ff.zero_()
        env.tau_ff[:, self.hips] = -self.foot_load * self.hip_lever
        env.tau_ff[:, thigh] = self.foot_load * env._nominal_foot_x
        env.tau_ff[:, calf] = (
            -self.foot_load
            * env.cfg.reward_settings.calf_length
            * (posture[:, thigh] + posture[:, calf]).sin()
        )


@torch.no_grad()
def simulate(env, runner, freqs, amps, seconds, advance_s):
    """Run the shared evaluation, using IK/PD when runner is None."""
    dt = env.dt
    steps = round((STAND_S + RAMP_S + seconds) / dt)
    act = env.actuated_dof_indices
    limits = env.dof_pos_limits.index_select(0, act)
    vel_lim = env.dof_vel_limits.index_select(0, act)
    tau_lim = env.actuated_torque_limits
    weight = GRAVITY * env._backend.link_mass.sum(dim=1)
    ik_pd = StandingIkPd(env) if runner is None else None
    rec = {
        k: []
        for k in (
            "h",
            "tilt",
            "term",
            "margin",
            "speed",
            "torque",
            "fz",
            "feet",
            "slip",
        )
    }
    for k in range(steps):
        phase, amp = schedule(k * dt + advance_s, freqs, amps, STAND_S)
        env.commands[:] = 0.0
        env.squat_phase[:, 0] = torch.as_tensor(phase % (2 * np.pi), dtype=torch.float)
        env.squat_freq[:, 0] = torch.as_tensor(freqs, dtype=torch.float)
        env.squat_amp[:, 0] = torch.as_tensor(amp, dtype=torch.float)
        env.squat_center[:] = CENTER
        env._update_rhythm_reference()
        if ik_pd is not None:
            ik_pd.set_targets()
        else:
            actions = runner.get_inference_actions()
            runner.set_actions(runner.actor_cfg["actions"], actions)
        env.step()
        q = env.dof_pos.index_select(1, act)
        loads = env.contact_forces[:, env.feet_indices, 2]
        foot_speed = env._rigid_body_lin_vel[:, env.feet_indices, :2].norm(dim=2)
        rec["h"].append(env.base_height[:, 0].clone())
        rec["tilt"].append(
            torch.rad2deg(
                torch.acos(torch.clamp(-env.projected_gravity[:, 2], -1.0, 1.0))
            )
        )
        rec["term"].append(env.terminated.clone())
        rec["margin"].append(
            torch.minimum(q - limits[:, 0], limits[:, 1] - q).view(-1, 4, 3).amin(dim=1)
        )
        rec["speed"].append(
            (env.dof_vel.index_select(1, act).abs() / vel_lim)
            .view(-1, 4, 3)
            .amax(dim=1)
        )
        rec["torque"].append((env.torques.abs() / tau_lim).view(-1, 4, 3).amax(dim=1))
        rec["fz"].append(loads.sum(dim=1) / weight)
        rec["feet"].append((loads > CONTACT_N).sum(dim=1))
        rec["slip"].append((foot_speed * (loads > CONTACT_N)).amax(dim=1))
    trace = {k: torch.stack(v).cpu().numpy() for k, v in rec.items()}
    return trace, dt


def bottom_async(t, y, freq, beats):
    """Zero-phase band-pass [0.5f, 1.25f]; squat-bottom time minus beat time."""
    spec = np.fft.rfft(y - y.mean())
    band = np.fft.rfftfreq(len(y), t[1] - t[0])
    spec[(band < 0.5 * freq) | (band > 1.25 * freq)] = 0.0
    smooth = np.fft.irfft(spec, n=len(y))
    out = []
    for beat in beats:
        sel = (t >= beat - 0.5 / freq) & (t <= beat + 0.5 / freq)
        out.append(float(t[sel][np.argmin(smooth[sel])] - beat))
    return np.array(out)


def summarize(trace, dt, i, freq, amp):
    t = (np.arange(len(trace["h"])) + 1) * dt  # state after step k
    start = STAND_S + RAMP_S + SKIP_CYCLES / freq
    first = math.ceil((start - STAND_S) * freq + 0.5)
    beats = STAND_S + np.arange(first, 10_000) / freq
    beats = beats[beats + 0.5 / freq <= t[-1]]
    win = t >= beats[0] - 0.5 / freq
    w = 2 * np.pi * freq
    x = np.column_stack(
        [
            np.ones(win.sum()),
            np.cos(w * (t[win] - STAND_S)),
            np.sin(w * (t[win] - STAND_S)),
        ]
    )
    (c, a, b), *_ = np.linalg.lstsq(x, trace["h"][win, i], rcond=None)
    gain, lag = math.hypot(a, b) / amp, math.atan2(-b, -a)
    asyn = bottom_async(t[win], trace["h"][win, i], freq, beats)
    r_lock = float(abs(np.mean(np.exp(1j * 2 * np.pi * asyn * freq))))
    margin = trace["margin"][win, i].min(axis=0)
    speed = trace["speed"][win, i].max(axis=0)
    torque = trace["torque"][win, i].max(axis=0)
    m = {
        "freq_hz": freq,
        "amp_m": amp,
        "norm_accel": amp * w**2 / 9.81,
        "n_beats": len(asyn),
        "gain": gain,
        "lag_ms": 1000 * lag / w,
        "mean_async_ms": 1000 * float(asyn.mean()),
        "async_sd_ms": 1000 * float(asyn.std()),
        "phase_lock_R": r_lock,
        "nrmse": math.sqrt(max(0.0, 1 + gain**2 - 2 * gain * math.cos(lag))),
        "survived": bool(not trace["term"][:, i].any()),
        "max_tilt_deg": float(trace["tilt"][win, i].max()),
        "min_joint_margin_rad": dict(zip(JOINTS, margin.round(3).tolist())),
        "peak_speed_over_limit": dict(zip(JOINTS, speed.round(2).tolist())),
        "peak_torque_over_limit": dict(zip(JOINTS, torque.round(2).tolist())),
        "min_foot_force_over_weight": float(trace["fz"][win, i].min()),
        "frac_steps_all_feet_down": float((trace["feet"][win, i] == 4).mean()),
        "peak_loaded_foot_speed_m_s": float(trace["slip"][win, i].max()),
    }
    # Bottom timing and R are only meaningful when the robot actually squats.
    m["phase_metrics_valid"] = bool(gain >= 0.5)
    m["sync_pass"] = bool(
        CRITERIA["gain"][0] <= gain <= CRITERIA["gain"][1]
        and abs(m["mean_async_ms"]) <= CRITERIA["abs_mean_async_ms"]
        and m["async_sd_ms"] <= CRITERIA["async_sd_ms"]
        and r_lock >= CRITERIA["phase_lock_R"]
    )
    m["safety_pass"] = bool(
        m["survived"]
        and m["max_tilt_deg"] <= CRITERIA["max_tilt_deg"]
        and margin.min() >= CRITERIA["min_joint_margin_rad"]
        and speed.max() <= CRITERIA["peak_speed_over_limit"]
        and torque.max() <= CRITERIA["peak_torque_over_limit"]
        and m["min_foot_force_over_weight"] >= CRITERIA["min_foot_force_over_weight"]
    )
    return m


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", default="go2rhythm")
    parser.add_argument("--controller", choices=("ppo", "ik-pd"), default="ppo")
    parser.add_argument(
        "--load_run",
        help="required for PPO; optional source of matched configs for IK/PD",
    )
    parser.add_argument("--checkpoint", type=int, default=-1)
    parser.add_argument("--freqs", default="0.5,0.625,0.75,0.875,1.0,1.25,1.5,1.75,2.0")
    parser.add_argument("--amps", default="0.02,0.04")
    parser.add_argument("--seconds", type=float, default=16.0)
    parser.add_argument("--advance_s", type=float, default=0.0)
    parser.add_argument("--dr", action="store_true", help="keep the config's DR")
    parser.add_argument("--replicas", type=int, default=1)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.controller == "ppo" and args.load_run is None:
        parser.error("--load_run is required for PPO")
    if args.controller == "ik-pd" and args.checkpoint != -1:
        parser.error("--checkpoint is only used by PPO")
    import gym.envs  # noqa: F401

    freqs = [float(f) for f in args.freqs.split(",")]
    amps = [float(a) for a in args.amps.split(",")]
    cells = [(f, a) for f in freqs for a in amps for _ in range(args.replicas)]
    env_cfg, train_cfg = copy.deepcopy(
        task_registry.get_cfgs(
            args.task, original_cfg=args.load_run is not None, load_run=args.load_run
        )
    )
    experiment = train_cfg.runner.experiment_name
    env_cfg.env.num_envs = len(cells)
    env_cfg.env.episode_length_s = STAND_S + RAMP_S + args.seconds + 5
    env_cfg.commands.resampling_time = env_cfg.env.episode_length_s
    env_cfg.commands.tempo_switch_prob = 0.0
    env_cfg.push_robots.toggle = False
    env_cfg.init_state.reset_mode = "reset_to_basic"
    if not args.dr:
        apply_domain_randomization_override(env_cfg, "off")
    env_cfg.seed = args.seed
    train_cfg.runner.device = "cpu"
    train_cfg.runner.resume = False
    train_cfg.logging.enable_local_saving = False
    train_cfg.log_dir = None
    task_registry.convert_frequencies_to_params(env_cfg, train_cfg)
    set_seed(args.seed)
    path = None
    if args.controller == "ppo":
        path = Path(
            get_load_path(
                name=experiment,
                load_run=train_cfg.runner.load_run,
                checkpoint=args.checkpoint,
            )
        )
    env = task_registry.make_env(args.task, env_cfg, "cpu", True, "mujoco")
    try:
        runner = None
        if path is not None:
            runner = task_registry.make_alg_runner(env, train_cfg)
            runner.load(path, load_optimizer=False)
            runner.switch_to_eval()
        cell_f = np.array([c[0] for c in cells])
        cell_a = np.array([c[1] for c in cells])
        trace, dt = simulate(env, runner, cell_f, cell_a, args.seconds, args.advance_s)
    finally:
        env._backend.close()

    results = [summarize(trace, dt, i, f, a) for i, (f, a) in enumerate(cells)]
    trained = set(env_cfg.commands.squat_freqs)
    for m in results:
        m["trained_freq"] = m["freq_hz"] in trained
    report_dir = Path(GYM_ROOT_DIR, "logs", f"{experiment}_eval")
    if path is None:
        report_dir /= "ik-pd"
        if args.load_run is not None:
            report_dir /= train_cfg.runner.load_run
        filename = f"{PROTOCOL}.json"
    else:
        report_dir /= path.parent.name
        filename = f"{PROTOCOL}_{path.stem}.json"
    output = args.output or report_dir / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "protocol": PROTOCOL,
        "task": args.task,
        "controller": args.controller,
        "config_source": (
            train_cfg._original_cfg_source_dir if args.load_run is not None else None
        ),
        "checkpoint": str(path.resolve()) if path is not None else None,
        "checkpoint_sha256": (
            hashlib.sha256(path.read_bytes()).hexdigest() if path is not None else None
        ),
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "worktree": subprocess.check_output(["git", "status", "--short"], text=True),
        "arguments": vars(args) | {"output": str(output)},
        "criteria": CRITERIA,
        "results": results,
    }
    output.write_text(json.dumps(report, indent=1) + "\n")
    for m in results:
        print(
            f"f={m['freq_hz']:5.3f} A={m['amp_m']:.2f} "
            f"trained={m['trained_freq']!s:5} gain={m['gain']:.2f} "
            f"async={m['mean_async_ms']:+6.0f}±{m['async_sd_ms']:3.0f} ms "
            f"R={m['phase_lock_R']:.2f} sync={m['sync_pass']!s:5} "
            f"safe={m['safety_pass']!s:5} tilt={m['max_tilt_deg']:4.1f} "
            f"4feet={m['frac_steps_all_feet_down']:.2f} "
            f"minFz/W={m['min_foot_force_over_weight']:.2f}"
        )
    print(json.dumps({"output": str(output)}))


if __name__ == "__main__":
    main()

from gym.envs.go2.go2height_config import Go2HeightCfg, Go2HeightRunnerCfg

# Proprioception shared by every rhythm policy; available on the robot.
PROPRIOCEPTION = [
    "base_ang_vel",
    "projected_gravity",
    "dof_pos_obs",
    "dof_vel",
    "dof_pos_target",
]
# Beat phase (sin, cos), squat frequency, amplitude, and center height.
RHYTHM_OBS = ["squat_phase_obs", "squat_freq", "squat_amp", "squat_center"]


class Go2RhythmCfg(Go2HeightCfg):
    """Stationary four-foot-stance squats that follow a periodic height reference."""

    class env(Go2HeightCfg.env):
        episode_length_s = 12

    class commands(Go2HeightCfg.commands):
        # Tempo-switch opportunities [s]. Amplitude and center stay fixed within
        # an episode, so a switch changes only the phase rate (phase-continuous).
        resampling_time = 4.0
        # Training squat frequencies [Hz]; other frequencies are held out.
        squat_freqs = [0.5, 0.75, 1.0, 1.5, 2.0]
        squat_amp_range = [0.02, 0.06]  # [m]
        squat_center_range = [0.25, 0.29]  # [m]
        # center ± amp stays inside this band, away from the calf extension limit.
        squat_height_band = [0.21, 0.33]  # [m]
        # Cap on A (2 pi f)^2 / g: above 1 the feet must leave the ground.
        max_norm_accel = 0.8
        zero_amp_prob = 0.1
        tempo_switch_prob = 0.3

        class ranges(Go2HeightCfg.commands.ranges):
            pass

    class control(Go2HeightCfg.control):
        # No stepping: the gait reference is zero, so reference_traj tracks the
        # commanded-height IK posture with all four feet planted.
        gait_joint_amplitudes = 4 * [0.0, 0.0, 0.0]

    class push_robots(Go2HeightCfg.push_robots):
        # Prototype without pushes; random-phase pushes come with gate G3.
        toggle = False

    class reward_settings(Go2HeightCfg.reward_settings):
        foot_contact_threshold = 5.0  # [N] vertical load for a foot in contact

    class scaling(Go2HeightCfg.scaling):
        squat_freq = 2.0
        squat_amp = 0.05
        squat_center = 0.3


class Go2RhythmRunnerCfg(Go2HeightRunnerCfg):
    """Policy C: observes the beat phase, squat frequency, amplitude, and center."""

    class actor(Go2HeightRunnerCfg.actor):
        obs = PROPRIOCEPTION + RHYTHM_OBS

    class critic(Go2HeightRunnerCfg.critic):
        # The same privileged critic for C and B', so only actor inputs differ.
        obs = (
            ["base_height", "base_lin_vel"]
            + PROPRIOCEPTION
            + ["base_height_command"]
            + RHYTHM_OBS
        )

        class reward(Go2HeightRunnerCfg.critic.reward):
            class weights(Go2HeightRunnerCfg.critic.reward.weights):
                trot_support = 0.0
                swing_contact = 0.0
                stance_contact = 2.0
                foot_slip = 1.0

    class runner(Go2HeightRunnerCfg.runner):
        experiment_name = "go2rhythm"


class Go2RhythmReactiveRunnerCfg(Go2RhythmRunnerCfg):
    """Policy B': observes only the current height target (no phase or tempo)."""

    class actor(Go2RhythmRunnerCfg.actor):
        obs = PROPRIOCEPTION + ["base_height_command"]

    class runner(Go2RhythmRunnerCfg.runner):
        experiment_name = "go2rhythm_reactive"

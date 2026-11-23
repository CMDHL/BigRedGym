"""Render a Go2Rhythm policy squatting to music (Unitree Go2, MuJoCo).

Reads a beat map from beat_map.py (offline beat tracking of an audio file)
and drives the policy's beat phase from it. Squats fall on every k-th beat,
where k is the smallest of 1, 2, 4 that keeps the squat rate at or below
--max_squat_hz. With k > 1 they fall on the beats with the stronger kick-range
onsets. Between squat beats the phase advances linearly, so it stays
continuous through tempo changes, and the observed squat frequency is the
current inter-squat interval. The robot stands for --lead_in seconds before
the music, then its amplitude ramps up over two squats.

With --causal the phase instead comes from a phase-locked loop that only sees
beats already reported (each one --latency_ms late), emulating a live tracker.

Pass 1 simulates and measures each steady squat. It records the bottom time
(minimum of the zero-phase low-passed base height, refined below the 20 ms
step by a parabola fit) relative to its beat, plus per-cycle gain and lag.
Pass 2 renders the recorded states offscreen and muxes the audio clip.
Simulation only, nominal dynamics (no randomization, no pushes).

Usage, from the repository root:
  uv run --frozen scripts/go2rhythm/render_music_demo.py --beats SONG_beats.json \
      --load_run <run> [--task go2rhythm_reactive --advance_s 0.013] \
      [--truth TRUTH.json] [--causal --latency_ms 100] [--metrics_only] [--out OUT.mp4]
Needs ffmpeg on PATH (or --ffmpeg). Outputs default to logs/go2rhythm_media/.
"""

import argparse
import json
import math
import subprocess
import tempfile
import wave
from pathlib import Path

import media_common as mc  # first: picks the OpenGL backend
import numpy as np
import torch
from PIL import Image, ImageDraw

CENTER = 0.27
MAX_NORM_ACCEL = 0.8 * 0.9  # training cap with a 10 % margin
RAMP_SQUATS, SKIP_SQUATS = 2, 2
SEED = 123
AUDIO_RATE = 48000
W, H_TITLE, H_RENDER, H_PLOT, H_FOOT = 960, 44, 540, 170, 50
F_TITLE, F_LABEL, F_SMALL = mc.font(18, True), mc.font(16, True), mc.font(13)


class BeatSchedule:
    """Beat phase, squat frequency, and amplitude from a beat map."""

    def __init__(
        self, beat_map, amp, lead_in, max_hz, every="auto", parity="auto", end_s=None
    ):
        beats = np.asarray(beat_map["beats_s"], dtype=float) + lead_in
        strength = np.asarray(beat_map["beat_low_strength"], dtype=float)
        if end_s is not None:
            keep = beats <= end_s
            beats, strength = beats[keep], strength[keep]
        if len(beats) < 4:
            raise SystemExit("need at least 4 beats")
        ibi = float(np.median(np.diff(beats)))
        if every == "auto":
            k = 1
            while 1.0 / (k * ibi) > max_hz and k < 4:
                k *= 2
        else:
            k = int(every)
        if parity == "auto":
            parity = int(np.argmax([strength[p::k].mean() for p in range(k)]))
        self.beats, self.k, self.parity = beats, k, int(parity)
        self.squats = beats[self.parity :: k]
        if len(self.squats) < 2 * RAMP_SQUATS + SKIP_SQUATS + 2:
            raise SystemExit("too few squat beats: use a longer clip")
        self.amp, self.ibi = amp, ibi
        self.bpm = 60.0 / ibi
        p0 = self.squats[1] - self.squats[0]
        p1 = self.squats[-1] - self.squats[-2]
        # Ramp up over the first squats, down after the last ones.
        self.ramp = (self.squats[0] - 0.5 * p0, self.squats[RAMP_SQUATS])
        self.fade = (self.squats[-1 - RAMP_SQUATS], self.squats[-1] + 0.5 * p1)

    def envelope(self, t, freq):
        up = np.clip((t - self.ramp[0]) / (self.ramp[1] - self.ramp[0]), 0.0, 1.0)
        down = np.clip((self.fade[1] - t) / (self.fade[1] - self.fade[0]), 0.0, 1.0)
        cap = MAX_NORM_ACCEL * 9.81 / (2 * math.pi * freq) ** 2
        return min(self.amp, cap) * float(min(up, down))

    def at(self, t):
        """Phase [rad], squat frequency [Hz], and amplitude [m] at time t."""
        s = self.squats
        j = int(np.clip(np.searchsorted(s, t, side="right") - 1, 0, len(s) - 2))
        period = s[j + 1] - s[j]
        phase = 2 * math.pi * (j + (t - s[j]) / period)
        return phase, 1.0 / period, self.envelope(t, 1.0 / period)

    def target(self, t):
        phase, _, amp = self.at(t)
        return CENTER - amp * math.cos(phase)

    def local_bpm(self, t):
        """Median tempo of the (up to) four beat intervals around time t."""
        i = int(np.clip(np.searchsorted(self.beats, t) - 1, 0, len(self.beats) - 2))
        lo, hi = max(0, i - 2), min(len(self.beats) - 1, i + 2)
        return 60.0 / float(np.median(np.diff(self.beats[lo : hi + 1])))

    def steady(self):
        """Squat beats at full amplitude, after SKIP_SQUATS settling squats."""
        idx = np.arange(len(self.squats))
        ok = (self.squats >= self.ramp[1]) & (self.squats <= self.fade[0])
        ok &= idx >= RAMP_SQUATS + SKIP_SQUATS
        return idx[ok]


class CausalBeatSchedule(BeatSchedule):
    """Beat phase from a phase-locked loop that only sees beats already reported.

    Emulates a live beat tracker: beat n is reported latency_s after it occurs,
    and that latency is known and compensated. After WARMUP reports the loop
    starts from their median interval. On each later report it moves the beat
    count toward n at the reported beat (phase gain alpha) and the period
    toward the latest inter-beat interval (gain gamma). Between reports the
    phase extrapolates at the current period, so the robot anticipates beats
    it has not heard yet. Metrics still use the beat map's beat times.
    """

    WARMUP = 4

    def __init__(
        self, beat_map, amp, lead_in, max_hz, every, parity, end_s, dt, latency_s,
        alpha, gamma,
    ):  # fmt: skip
        super().__init__(beat_map, amp, lead_in, max_hz, every, parity, end_s)
        self.dt = dt
        reports = self.beats + latency_s
        grid = np.arange(0.0, float(end_s) + 2.0, dt)
        count = np.full(len(grid), np.nan)
        period = np.full(len(grid), np.nan)
        theta = T = None
        n = 0
        for i, t in enumerate(grid):
            if theta is not None:
                theta += dt / T
            while n < len(reports) and reports[n] <= t:
                beat = self.beats[n]
                if n + 1 == self.WARMUP:
                    T = float(np.median(np.diff(self.beats[: n + 1])))
                    theta = n + (t - beat) / T
                elif n + 1 > self.WARMUP:
                    at_beat = theta - (t - beat) / T
                    theta += alpha * (n - at_beat)
                    T += gamma * ((beat - self.beats[n - 1]) - T)
                n += 1
            if theta is not None:
                count[i], period[i] = theta, T
        self.count, self.period = count, period
        ready = int(np.argmax(~np.isnan(count)))
        t0 = float(grid[ready])
        self.ramp = (t0, t0 + RAMP_SQUATS * self.k * float(period[ready]))

    def at(self, t):
        i = int(np.clip(round(t / self.dt), 0, len(self.count) - 1))
        if np.isnan(self.count[i]):
            return 0.0, 1.0 / (self.k * self.ibi), 0.0
        phase = 2 * math.pi * (self.count[i] - self.parity) / self.k
        freq = 1.0 / (self.k * self.period[i])
        return phase, freq, self.envelope(t, freq)


@torch.no_grad()
def simulate(env, runner, sched, seconds, advance_s=0.0):
    dt = env.dt
    data = env._backend._datas[0]
    rec = {"qpos": [data.qpos.copy()], "h": [float(env.base_height[0, 0])]}
    rec.update(feet=[4], tilt=[0.0], term=[False])
    for k in range(round(seconds / dt)):
        # A reactive policy can be fed the target advance_s early; metrics stay
        # relative to the un-advanced beats.
        phase, freq, amp = sched.at(k * dt + advance_s)
        env.commands[:] = 0.0
        env.squat_phase[:] = phase % (2 * math.pi)
        env.squat_freq[:] = freq
        env.squat_amp[:] = amp
        env.squat_center[:] = CENTER
        env._update_rhythm_reference()
        runner.set_actions(runner.actor_cfg["actions"], runner.get_inference_actions())
        env.step()
        loads = env.contact_forces[0, env.feet_indices, 2]
        g = env.projected_gravity[0]
        rec["qpos"].append(data.qpos.copy())
        rec["h"].append(float(env.base_height[0, 0]))
        rec["feet"].append(int((loads > 5.0).sum()))
        rec["tilt"].append(float(torch.rad2deg(torch.acos(torch.clamp(-g[2], -1, 1)))))
        rec["term"].append(bool(env.terminated[0]))
    return {k: np.array(v) for k, v in rec.items()}, dt


def lowpass(y, dt, cutoff):
    spec = np.fft.rfft(y - y.mean())
    spec[np.fft.rfftfreq(len(y), dt) > cutoff] = 0.0
    return np.fft.irfft(spec, n=len(y)) + y.mean()


def analyse(rec, dt, sched, truth=None):
    t = np.arange(len(rec["h"])) * dt
    s = sched.squats
    smooth = lowpass(rec["h"], dt, 1.5 * float((1.0 / np.diff(s)).max()))
    rows = []
    for j in sched.steady():
        period = s[j + 1] - s[j] if j + 1 < len(s) else s[j] - s[j - 1]
        lo, hi = s[j] - 0.5 * (s[j] - s[j - 1]), s[j] + 0.5 * period
        sel = (t >= lo) & (t <= hi)
        bottom = mc.refined_min_time(t[sel], smooth[sel])
        phase = np.array([sched.at(tt)[0] for tt in t[sel]])
        x = np.column_stack([np.ones(sel.sum()), np.cos(phase), np.sin(phase)])
        (_, a, b), *_ = np.linalg.lstsq(x, rec["h"][sel], rcond=None)
        amp = sched.at(s[j])[2]
        rows.append(
            {
                "beat_s": float(s[j]),
                "squat_hz": 1.0 / period,
                "bottom_minus_beat_ms": 1000 * (bottom - s[j]),
                "gain": math.hypot(a, b) / amp if amp > 0 else float("nan"),
                "fit_lag_ms": 1000 * math.atan2(-b, -a) * period / (2 * math.pi),
            }
        )
    if not rows:
        raise SystemExit("no steady squats to measure: use a longer clip")
    asyn = np.array([r["bottom_minus_beat_ms"] for r in rows])
    gains = np.array([r["gain"] for r in rows])
    freqs = np.array([r["squat_hz"] for r in rows])
    r_lock = abs(np.mean(np.exp(1j * 2 * np.pi * asyn / 1000 * freqs)))
    after = t >= sched.ramp[0]
    out = {
        "bpm_median": round(sched.bpm, 1),
        "squat_every_k_beats": sched.k,
        "squat_parity": sched.parity,
        "n_squats_steady": len(rows),
        "squat_hz_range": [round(float(freqs.min()), 3), round(float(freqs.max()), 3)],
        "bottom_minus_beat_ms_mean": round(float(asyn.mean()), 1),
        "bottom_minus_beat_ms_sd": round(float(asyn.std()), 1),
        "phase_lock_R": round(float(r_lock), 3),
        "gain_mean": round(float(gains.mean()), 3),
        "gain_min": round(float(gains.min()), 3),
        "fit_lag_ms_mean": round(float(np.mean([r["fit_lag_ms"] for r in rows])), 1),
        "survived": bool(not rec["term"].any()),
        "max_tilt_deg": round(float(rec["tilt"][after].max()), 1),
        "frac_steps_all_feet_loaded": round(float((rec["feet"][after] == 4).mean()), 3),
        "per_squat": [{k: round(v, 3) for k, v in r.items()} for r in rows],
    }
    if truth is not None:
        tb = np.asarray(truth)
        bottoms = np.array(
            [r["beat_s"] + r["bottom_minus_beat_ms"] / 1000 for r in rows]
        )
        err = bottoms - tb[np.abs(tb[None, :] - bottoms[:, None]).argmin(axis=1)]
        out["bottom_minus_true_beat_ms_mean"] = round(1000 * float(err.mean()), 1)
        out["bottom_minus_true_beat_ms_sd"] = round(1000 * float(err.std()), 1)
        sq = np.array([r["beat_s"] for r in rows])
        sq_err = sq - tb[np.abs(tb[None, :] - sq[:, None]).argmin(axis=1)]
        out["squat_beat_minus_true_beat_ms_mean"] = round(
            1000 * float(sq_err.mean()), 1
        )
    return out


def compose(view, j, t, rec, metrics, dt, sched, labels, loud):
    label, track_label, note = labels
    height = H_TITLE + H_RENDER + H_PLOT + H_FOOT
    img = Image.new("RGB", (W, height), (24, 24, 28))
    draw = ImageDraw.Draw(img, "RGBA")
    draw.text((12, 12), "Go2 squats to music · simulation", font=F_TITLE, fill="white")
    every = {1: "every beat", 2: "every 2nd beat", 4: "every 4th beat"}[sched.k]
    right = f"{track_label} · ~{sched.local_bpm(t):.0f} BPM · squat {every}"
    draw.text(
        (W - draw.textlength(right, font=F_TITLE) - 12, 12),
        right,
        font=F_TITLE,
        fill=(255, 200, 80),
    )
    img.paste(Image.fromarray(view), (0, H_TITLE))
    draw.rectangle((0, H_TITLE, W, H_TITLE + 30), fill=(0, 0, 0, 150))
    draw.text((10, H_TITLE + 6), label, font=F_LABEL, fill=(44, 160, 44))
    # Squat-beat lamp (large, orange) and every-beat lamp (small, white).
    past_sq, past_b = sched.squats[sched.squats <= t], sched.beats[sched.beats <= t]
    since_sq = t - past_sq.max() if len(past_sq) else 9.0
    since_b = t - past_b.max() if len(past_b) else 9.0
    cx, cy = W - 34, H_TITLE + 62
    lit = 0 <= since_sq < 0.12 and sched.at(t)[2] > 0
    draw.ellipse(
        (cx - 16, cy - 16, cx + 16, cy + 16),
        fill=(255, 170, 40) if lit else (60, 60, 60),
        outline="white",
        width=2,
    )
    bx = cx - 40
    draw.ellipse(
        (bx - 7, cy - 7, bx + 7, cy + 7),
        fill=(235, 235, 235) if 0 <= since_b < 0.1 else (60, 60, 60),
        outline="white",
        width=1,
    )
    draw.text((cx - 72, cy + 20), "beat · squat", font=F_SMALL, fill="white")
    feet = int(rec["feet"][j])
    draw.text(
        (12, H_TITLE + 40),
        f"feet loaded: {feet}/4",
        font=F_LABEL,
        fill=(255, 255, 255) if feet == 4 else (255, 120, 120),
    )
    if t >= sched.ramp[1]:
        m = metrics
        msg = (
            f"measured over {m['n_squats_steady']} squats: bottom "
            f"{m['bottom_minus_beat_ms_mean']:+.0f} ms vs beat "
            f"(SD {m['bottom_minus_beat_ms_sd']:.0f} ms) · amplitude gain "
            f"{m['gain_mean']:.2f}"
        )
        draw.rectangle(
            (0, H_TITLE + H_RENDER - 30, W, H_TITLE + H_RENDER), fill=(0, 0, 0, 150)
        )
        draw.text((10, H_TITLE + H_RENDER - 24), msg, font=F_SMALL, fill="white")
    plot_strip(draw, H_TITLE + H_RENDER, j, t, rec, dt, sched, loud)
    foot_y = height - H_FOOT
    grey = (190, 190, 190)
    draw.text(
        (12, foot_y + 7),
        "Simulation only (MuJoCo, nominal dynamics) · prototype policy; control "
        "settings not yet matched to deployment",
        font=F_SMALL,
        fill=grey,
    )
    draw.text((12, foot_y + 27), note, font=F_SMALL, fill=grey)
    return np.asarray(img)


def plot_strip(draw, y0, j, t, rec, dt, sched, loud):
    x_a, x_b, y_a, y_b = 52, W - 12, y0 + 10, y0 + H_PLOT - 24
    draw.rectangle((0, y0, W, y0 + H_PLOT), fill=(250, 250, 250))
    t_lo, t_hi = t - 3.5, t + 0.5
    h_lo, h_hi = CENTER - 0.075, CENTER + 0.075

    def px(tt, hh):
        hh = min(max(hh, h_lo), h_hi)
        return (
            x_a + (tt - t_lo) / (t_hi - t_lo) * (x_b - x_a),
            y_b - (hh - h_lo) / (h_hi - h_lo) * (y_b - y_a),
        )

    if loud is not None:  # loudness envelope as pale bars along the bottom
        lt, lv = loud
        sel = (lt >= t_lo) & (lt <= t_hi)
        for tt, v in zip(lt[sel], lv[sel]):
            x = px(tt, h_lo)[0]
            draw.line([(x, y_b), (x, y_b - 34 * v)], fill=(170, 200, 235), width=3)
    for b in sched.beats[(sched.beats >= t_lo) & (sched.beats <= t_hi)]:
        draw.line([px(b, h_lo), px(b, h_hi)], fill=(200, 200, 200), width=1)
    for b in sched.squats[(sched.squats >= t_lo) & (sched.squats <= t_hi)]:
        draw.line([px(b, h_lo), px(b, h_hi)], fill=(255, 170, 40), width=2)
    pts = [px(tt, sched.target(tt)) for tt in np.linspace(t_lo, t_hi, 320)]
    for k in range(0, len(pts) - 1, 2):
        draw.line([pts[k], pts[k + 1]], fill=(90, 90, 90), width=2)
    k0 = max(0, int(math.floor(t_lo / dt)))
    hist = [px(kk * dt, rec["h"][kk]) for kk in range(k0, j + 1)]
    if len(hist) > 1:
        draw.line(hist, fill=(44, 160, 44), width=3)
    draw.line([px(t, h_lo), px(t, h_hi)], fill=(0, 0, 0), width=1)
    for hh in (CENTER - 0.05, CENTER, CENTER + 0.05):
        draw.text(
            (6, px(t_lo, hh)[1] - 7), f"{hh:.2f}", font=F_SMALL, fill=(80, 80, 80)
        )
    draw.text(
        (x_a, y_b + 5),
        "base height [m] · dashed: target · solid: robot · orange: squat beats · "
        "grey: beats · blue: loudness",
        font=F_SMALL,
        fill=(80, 80, 80),
    )


def audio_track(path, ffmpeg, audio, start, duration, lead_in):
    """WAV of the audio clip, delayed by lead_in seconds of silence."""
    raw = subprocess.run(
        [ffmpeg, "-v", "error", "-ss", str(start), "-t", str(duration),
         "-i", str(audio), "-ac", "2", "-ar", str(AUDIO_RATE), "-f", "s16le", "-"],
        check=True,
        capture_output=True,
    ).stdout  # fmt: skip
    pad = b"\x00\x00\x00\x00" * int(round(lead_in * AUDIO_RATE))
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(AUDIO_RATE)
        wav.writeframes(pad + raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--beats", type=Path, required=True, help="beat_map.py output")
    parser.add_argument("--load_run", required=True)
    parser.add_argument("--task", default="go2rhythm")
    parser.add_argument("--advance_s", type=float, default=0.0)
    parser.add_argument("--amp", type=float, default=0.04, help="squat amplitude [m]")
    parser.add_argument("--max_squat_hz", type=float, default=1.6)
    parser.add_argument("--every", default="auto", help="auto, 1, 2 or 4 beats")
    parser.add_argument("--parity", default="auto")
    parser.add_argument("--lead_in", type=float, default=2.0)
    parser.add_argument("--track_label", default="test track")
    parser.add_argument(
        "--label",
        default="Policy C: observes beat phase, tempo and amplitude (PPO, "
        "four-foot stance)",
    )
    parser.add_argument("--truth", type=Path, default=None)
    parser.add_argument(
        "--causal",
        action="store_true",
        help="phase from a PLL that only sees beats already reported",
    )
    parser.add_argument(
        "--latency_ms",
        type=float,
        default=50.0,
        help="--causal: beat report latency (known, compensated)",
    )
    parser.add_argument("--pll_alpha", type=float, default=0.5)
    parser.add_argument("--pll_gamma", type=float, default=0.5)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--ffmpeg", default=None)
    parser.add_argument("--preview", type=Path, default=None)
    parser.add_argument(
        "--metrics_only",
        action="store_true",
        help="simulate and write only the metrics JSON",
    )
    args = parser.parse_args()
    stem = args.beats.stem.removesuffix("_beats")
    out = args.out or mc.MEDIA_DIR / f"{args.task}_{args.load_run}_{stem}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)

    beat_map = json.loads(args.beats.read_text())
    clip_s = beat_map["clip_duration_s"]
    seconds = args.lead_in + clip_s
    truth = None
    if args.truth:
        start = beat_map.get("clip_start_s", 0.0)
        truth = [
            b - start + args.lead_in
            for b in json.loads(args.truth.read_text())["beats_s"]
            if b >= start
        ]
    loud = None
    if "loudness" in beat_map:
        lv = np.asarray(beat_map["loudness"]["rms"])
        loud = (
            np.asarray(beat_map["loudness"]["t_s"]) + args.lead_in,
            np.clip(lv / max(1e-9, float(np.percentile(lv, 98))), 0.0, 1.0),
        )
    env, runner, ckpt = mc.build_env(args.load_run, args.task, seconds, SEED)
    try:
        if args.causal:
            sched = CausalBeatSchedule(
                beat_map, args.amp, args.lead_in, args.max_squat_hz, args.every,
                args.parity, seconds - 0.5, env.dt, args.latency_ms / 1000.0,
                args.pll_alpha, args.pll_gamma,
            )  # fmt: skip
        else:
            sched = BeatSchedule(
                beat_map, args.amp, args.lead_in, args.max_squat_hz, args.every,
                args.parity, end_s=seconds - 0.5,
            )  # fmt: skip
        rec, dt = simulate(env, runner, sched, seconds, args.advance_s)
        metrics = analyse(rec, dt, sched, truth)
        metrics["provenance"] = mc.provenance(ckpt) | {
            "beat_map": str(args.beats.resolve()),
            "audio": beat_map.get("audio"),
            "audio_sha256": beat_map.get("audio_sha256"),
            "beat_method": beat_map.get("method"),
            "settings": {
                "task": args.task,
                "advance_s": args.advance_s,
                "center_m": CENTER,
                "amp_m": args.amp,
                "max_squat_hz": args.max_squat_hz,
                "lead_in_s": args.lead_in,
                "phase_source": "causal PLL" if args.causal else "offline beats",
                "latency_ms": args.latency_ms if args.causal else None,
                "pll_alpha": args.pll_alpha if args.causal else None,
                "pll_gamma": args.pll_gamma if args.causal else None,
                "control_dt_s": dt,
                "seed": SEED,
            },
        }
        skip = ("per_squat", "provenance")
        print(json.dumps({k: v for k, v in metrics.items() if k not in skip}, indent=1))
        metrics_path = out.with_name(out.stem + "_metrics.json")
        if args.metrics_only:
            metrics_path.write_text(json.dumps(metrics, indent=1) + "\n")
            print(f"wrote {metrics_path}")
            return
        if args.causal:
            note = (
                f"Live-tracker emulation: each beat reported {args.latency_ms:.0f} ms "
                "late, phase from a PLL (no look-ahead) · numbers measured in this run"
            )
        else:
            note = (
                "Beats from offline analysis of the audio file (librosa) · squat "
                "bottom on the beat · numbers measured in this run"
            )
        labels = (args.label, args.track_label, note)
        view = mc.OffscreenView(env._backend._mjm, W, H_RENDER)

        def frame(j):
            return compose(
                view(rec["qpos"][j]), j, j * dt, rec, metrics, dt, sched, labels, loud
            )

        frames = len(rec["h"])
        if args.preview:
            args.preview.mkdir(parents=True, exist_ok=True)
            first = float(sched.squats[sched.steady()[0]])
            for tt in (1.0, first, first + 0.5 / sched.at(first)[1]):
                j = min(frames - 1, round(tt / dt))
                Image.fromarray(frame(j)).save(args.preview / f"frame_{tt:05.2f}s.png")
            return
        ffmpeg = mc.find_ffmpeg(args.ffmpeg)
        if not ffmpeg:
            raise SystemExit("ffmpeg not found: install it or pass --ffmpeg")
        fps = round(1.0 / dt)
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "audio.wav"
            audio_track(
                wav, ffmpeg, beat_map["audio"], beat_map.get("clip_start_s", 0.0),
                clip_s, args.lead_in,
            )  # fmt: skip
            size = (W, H_TITLE + H_RENDER + H_PLOT + H_FOOT)
            mc.encode((frame(j) for j in range(frames)), size, fps, wav, out, ffmpeg)
        metrics_path.write_text(json.dumps(metrics, indent=1) + "\n")
        print(f"wrote {out} and {metrics_path}")
    finally:
        env._backend.close()


if __name__ == "__main__":
    main()

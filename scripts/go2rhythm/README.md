# Go2Rhythm: stance squats on the beat

The Unitree Go2 squats in place with all four feet planted, tracking a periodic base-height
reference whose bottoms land on the beats: h_ref(t) = c − A·cos φ(t), with φ = 0 at each beat.
Two PPO policies share the task, reward and critic, and differ only in what the actor sees:

| Policy | Task | Actor observes |
|---|---|---|
| C | `go2rhythm` | proprioception + beat phase (sin φ, cos φ), squat frequency, amplitude, center offset |
| B′ | `go2rhythm_reactive` | proprioception + the current height-target offset only |

B′ runs with a constant time advance, calibrated once (B′+adv). Code:
`gym/envs/go2/go2rhythm.py` and `go2rhythm_config.py`. Evaluation: `scripts/evaluate_go2rhythm.py`,
protocol `go2rhythm-fixed-tempo-v1`.

## Current version: v6 (commit c7667aa, tag `go2rhythm-stance_v6`)

Checkpoints and evaluation reports are in the GitHub release `go2rhythm-stance_v6` of this
fork. Unzip the asset at the repository root and the `logs/` paths line up:

| Policy | Run | Checkpoint |
|---|---|---|
| C v6 | `logs/go2rhythm/Nov23_15-32-46_stance_v6` | `model_1000.pt` |
| B′ v6 | `logs/go2rhythm_reactive/Nov23_15-52-59_stance_v6` | `model_1000.pt`, run with `--advance_s 0.013` |

Both runs: 1000 iterations, 4096 envs, seed 42, MuJoCo Warp on one GPU.

### What changed since stance_v3 (54d7cda); matters for any baseline

1. **Nominal posture: feet under the thigh joints, at the 0.27 m squat center.** All four legs
   use thigh 0.9494 rad and calf −1.8988 rad (`Go2RhythmCfg.init_state.default_joint_angles`).
   The robot spawns standing, at 0.275 m.
   - The old Go2Trot posture kept every foot 9 cm behind its thigh joint. That put the COM
     8.5 cm ahead of the support center, with the front legs carrying 72 % of the weight.
   - The rear feet then unloaded near squat tops, and every earlier policy slid its front feet
     about 0.2 m forward to compensate. That capped its height and pitched the base.
   - Policy actions are offsets from this posture. `reference_traj` and `foot_placement` use
     its foot offset.
2. **Rewards.**
   - `base_height_tracking_scale`: 0.1 → 0.03 m.
   - `foot_placement` gains a linear tail.
   - `orientation` is overridden: each tilt component is normalized by
     `orientation_scale = 0.12` and scored `exp(−e²) − 0.2|e|`.
3. **The evaluation protocol is unchanged.**
   - `evaluate_go2rhythm.py` loads each run's saved config (`logs/<exp>/<run>/files`), so older
     runs keep their own posture.
   - It does use the *current* env class: evaluating stance_v1 at HEAD fails, so check out
     that run's commit first.

For an IK/PD baseline to be comparable with C and B′:
- use this nominal posture and the same reference h_ref(t);
- keep the evaluation timeline (stand 2 s at 0.27 m, 2 s amplitude ramp, then squat);
- keep the protocol's metrics and pass criteria.

### Results (simulation, nominal dynamics, deterministic actions, one trial per cell)

| | C v6 | B′ v6 + 13 ms |
|---|---|---|
| Sync + safety pass, 2 cm | 0.625–2.25 Hz | 0.625–2.0 Hz |
| Sync + safety pass, 4 cm | 0.75–2.0 Hz | 0.625–2.0 Hz |
| Sync + safety pass, 6 cm | 0.625–1.75 Hz | 0.625–1.75 Hz |
| Amplitude gain, 4 cm, 0.75–2 Hz | 1.02–1.07 (flat across tempo) | 0.94–1.09 (rises with tempo) |
| Mean squat-bottom asynchrony, 4 cm, 0.75–2 Hz | 0 to +8 ms | −3 to +2 ms |
| Max tilt while squatting, ≤ 2 Hz | ≤ 1.0° | ≤ 2° |
| With DR, 4 cm, 0.75–2 Hz, 3 replicas (18 trials) | 18/18 sync and safe | 18/18 sync and safe |

- **Why the pass ranges stop where they do.** Safety fails exactly where A(2πf)²/g exceeds the
  training cap of 0.8. Below that, both policies are synchronized, so H1 (C reaches a higher
  f*(4 cm) than B′+adv) is not supported in this setting.
- **What C adds.** C keeps its amplitude flat across tempos and needs no advance calibration.
- **How to compare.** `compare_evals.py` prints the full cell-by-cell comparison.
- **Single seed.** These are single-seed results; multi-seed and deployment-matched retraining
  (gate G0) are still to do.

Known limitations of protocol v1, which remains the default:
- **Timing resolution.** Squat-bottom times are `argmin` on 20 ms samples, so cells whose beats
  fall on the grid show "+0 ± 0 ms". The demo tools in this folder refine bottoms with a
  parabola fit.
- **Slow tempos.** The FFT band-pass wraps a partial cycle at the end of the window and can
  produce tens of milliseconds of timing variation even on a perfect sinusoid. Exact outcomes
  depend on where the sampled minima fall and how much of the partial cycle is retained.

Use `--protocol v2` to score individual minima after local zero-phase smoothing and sub-sample
interpolation. Use `--protocol both` for paired reports from a single simulation. Compare one
protocol at a time. The [IK/PD evaluation handoff](../../docs/ikpd-baseline-handoff.md) records
the matched comparisons and the v2 timing rules.

### Reproduce

```bash
uv sync --frozen
# train (C; use --task go2rhythm_reactive for B′)
uv run --frozen scripts/train.py --task go2rhythm --backend mujoco --device cuda:0 \
    --num_envs 4096 --max_iterations 1000 --headless --seed 42 --run_name stance_v6 --disable_wandb
# evaluate (writes logs/<exp>_eval/<run>/go2rhythm-fixed-tempo-v1_model_<it>.json)
uv run --frozen scripts/evaluate_go2rhythm.py --task go2rhythm --load_run <run> \
    --freqs 0.5,0.625,0.75,0.875,1.0,1.25,1.5,1.75,2.0,2.25,2.5 --amps 0.02,0.04,0.06
# B′: calibrate the advance on the training tempos at 4 cm, then evaluate with it
uv run --frozen scripts/go2rhythm/calibrate_advance.py logs/go2rhythm_reactive_eval/<run>/<report>.json
uv run --frozen scripts/evaluate_go2rhythm.py --task go2rhythm_reactive --load_run <run> \
    --advance_s 0.013 --output logs/go2rhythm_reactive_eval/<run>/<name>_adv13ms.json [same grid]
# randomized replicas: add --dr --replicas 3
uv run --frozen scripts/go2rhythm/compare_evals.py C=<report> Bp_adv=<report> [NAME=<report> ...]
```

## Tools in this folder

All tools run from the repository root. Outputs go to `logs/go2rhythm_media/`, which is
gitignored. Videos need `ffmpeg` on PATH (or `--ffmpeg PATH` / `FFMPEG=...`).

| File | Purpose |
|---|---|
| `render_metronome_demo.py` | Video of PPO or `--controller ik-pd` following a metronome (60 → 90 BPM, ±5 cm) with overlays, measured timing and a click track. `--preview DIR` writes a few frames instead. |
| `render_music_demo.py` | Video of a policy squatting to music, driven by a beat map; `--causal` emulates a live beat tracker; `--metrics_only` skips the video. |
| `beat_map.py` | Offline beat tracking of any audio file with librosa (run through `uv run --no-project --with librosa`; not a project dependency). |
| `make_test_track.py` | Synthetic drum-and-bass test track with known beats (100 → 124 BPM jump). |
| `squat_to_song.sh` | One command: `scripts/go2rhythm/squat_to_song.sh SONG.mp3 [START_S] [DURATION_S] [LABEL]`. |
| `music_robustness.sh` | Phase source {offline, causal PLL at 50/100/200 ms} × beat jitter {0, 10, 20 ms} grid on the test track. |
| `compare_evals.py`, `calibrate_advance.py` | Side-by-side evaluation reports; B′ advance calibration. |
| `media_common.py` | Shared env/render/ffmpeg helpers. |

Rendering on WSL forces Mesa's software OpenGL, because WSLg's GPU path returned black frames.
Elsewhere set `MUJOCO_GL` yourself: `egl` on a headless GPU machine, `osmesa` on CPU only.

### Music following (simulation prototype)

C's inputs are exactly what a beat tracker produces, beat phase and tempo, so music needs no
retraining.

- **Beats.** `beat_map.py` finds the beats. librosa's onset envelope peaks about 25 ms after a
  drum attack, measured on the test track for both WAV and MP3, and the script subtracts it.
  On the test track it finds 39 of 40 beats, with matched offsets of +0.1 ± 3.5 ms.
- **Which beats are squats.** The renderer squats on every k-th beat. k ∈ {1, 2, 4} is the
  smallest value that keeps the squat rate ≤ 1.6 Hz. For k > 1 it picks the beats with the
  stronger kick-range onsets.
- **Phase.** Between squat beats the phase advances linearly, so it stays continuous through
  tempo changes.

Test-track results (4 cm, 13 steady squats each); squat bottom minus true beat:

| Phase source | Jitter | C v6 | B′ v6 + 13 ms |
|---|---|---|---|
| offline beats | 0 | +3.3 ± 6.8 ms | −3.3 ± 6.4 ms |
| offline beats | 20 ms | +11.9 ± 16.4 ms | +5.4 ± 16.5 ms |
| causal PLL, 200 ms report latency | 0 | +20.8 ± 30.7 ms | +6.4 ± 29.8 ms |

- **Gain.** 1.01 for C and 0.95 for B′.
- **PLL spread.** It comes mostly from the abrupt tempo jump: the first squat after it is about
  75–90 ms late, and the loop re-locks within two to three squats.
- **Live audio.** Beats are found offline here, which suits a song played from a file. Live
  audio needs an online tracker (e.g. BeatNet, madmom online) feeding the same PLL. Hardware
  needs the deployment-matched policy and a calibration of the speaker/network latency.

## Working across branches

- `feature/rhythm-squat` holds the task, configs, evaluation protocol and these tools. Other
  work branches off it and merges it in (`git merge`, not rebase), so the pushed history stays
  intact.
- Changes to `scripts/evaluate_go2rhythm.py` that alter results need a new `PROTOCOL` string
  and a note to the other side. Adding a non-RL controller entry point (e.g. IK/PD) is fine.
- Each policy version gets a tag `go2rhythm-stance_vN` and a release with the zipped run and
  evaluation directories. The pre-commit hook rejects files over 100 KB, so checkpoints never
  go into git.

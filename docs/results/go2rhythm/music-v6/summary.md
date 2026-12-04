# Music following with the stance-v6 policies

The squat schedule comes from a song's beats instead of a metronome. The policies
are the released stance-v6 actors, without retraining: C (`go2rhythm`,
`Nov23_15-32-46_stance_v6`, `model_1000`) and B′ (`go2rhythm_reactive`,
`Nov23_15-52-59_stance_v6`, `model_1000`) with its 13 ms advance.

All rows below are MuJoCo CPU simulations: nominal dynamics, deterministic actions,
seed 123, 50 Hz control and PD gains 20/0.5. Squat-bottom times are refined below the
20 ms step with a parabola fit. None of this has run on hardware.

## Pipeline

1. `scripts/go2rhythm/beat_map.py` analyzes the audio file offline.
   - A studio recording usually has a constant tempo, so it first fits a
     constant-tempo grid. Otherwise it falls back to librosa's dynamic-programming
     tracker.
   - librosa's onset analysis lags each beat by 20.8 ms for grid beats and 25.6 ms
     for tracker beats. These delays were measured on a synthetic track with known
     beats, and the script subtracts them.
2. `scripts/go2rhythm/beat_schedule.py` turns the beats into the policy inputs.
   - Squats fall on every k-th beat. k is the smallest value that keeps the squat
     rate ≤ 1.6 Hz.
   - Each squat bottom lands on a beat that carries the drums.
   - Between squat beats the phase advances linearly.
3. The command reaches the policy directly in the demos. On hardware it is streamed
   from the laptop that plays the song: `scripts/go2rhythm/stream_song.py` sends it
   to `go2_deploy/utility/phase_stream.py` on the robot. The last table below runs
   that path in simulation.

## Beat tracking against known beats

These checks use the synthetic drum track from `make_test_track.py`, whose tempo jumps
from 100 to 124 BPM.

| Tracker | Audio | Beats matched (±70 ms) | Offset after compensation |
| --- | --- | ---: | ---: |
| Dynamic programming | whole track, with the tempo jump | 39/40 | +0.1 ± 3.5 ms |
| Constant-tempo grid | 100 BPM section, WAV | 16/16 | +0.3 ± 1.3 ms |
| Constant-tempo grid | 124 BPM section, WAV | 24/24 | −0.3 ± 0.3 ms |
| Constant-tempo grid | 124 BPM section, MP3 | 24/24 | −0.2 ± 0.5 ms |

## A studio recording: Jay Chou, 发如雪

The audio came from a user-supplied MP3 (4:59).

- **Beat grid.** It fits 116.00 BPM over the whole song. Every 20 s section stays within
  8 ms of that grid, and 98.6 % of 16-beat windows agree with it within 30 ms. The
  local-tempo tracker, by contrast, jumped between 58, 116 and 232 BPM on this song.
- **Squat beats.** Kick and snare alternate on every second grid beat, so the robot
  squats at 0.967 Hz. All 17 sections of 32 beats choose the same alternate beats.

| Clip | Policy | Amplitude | Steady squats | Squat bottom − beat | Gain | Max tilt | All feet loaded |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First chorus, 58–104 s | C v6 | 4 cm | 38 | +4.0 ± 0.9 ms | 1.02 | 0.8° | 100 % |
| Whole song | C v6 | 4 cm | 266 | +4.0 ± 0.3 ms | 1.02 | 0.8° | 100 % |

- **Audio and video sync.** Beats re-detected in the rendered video's own audio track
  match the squat beats to +0.2 ± 1.2 ms.
- **Per-squat timing.** Listed in `faruxue_chorus1_C_v6_per_squat.csv` and
  `faruxue_full_C_v6_per_squat.csv`.

## Beat-timing robustness on the test track

Each row is 13 steady squats at 4 cm; values are squat bottom minus true beat, in ms.
In the causal-PLL rows, each beat is reported a fixed latency after it occurs. A
phase-locked loop extrapolates from the reported beats, without look-ahead.

| Phase source | Beat jitter | C v6 | B′ v6 + 13 ms |
| --- | ---: | ---: | ---: |
| Offline beats | 0 | +3.3 ± 6.8 | −3.3 ± 6.4 |
| Offline beats | 20 ms | +11.9 ± 16.4 | +5.4 ± 16.5 |
| Causal PLL, 200 ms latency | 0 | +20.8 ± 30.7 | +6.4 ± 29.8 |

- **Gain.** 1.01 for C and 0.95 for B′.
- **The PLL spread.** It comes mostly from the abrupt tempo jump. The first squat after
  the jump is 75–90 ms late, and the loop re-locks within two to three squats.
- **Full grid.** All three jitter levels and the 50, 100 and 200 ms latencies are in
  `test_track_robustness.csv`.

## The hardware command path in simulation

This is the first chorus of 发如雪 again. The conductor evaluates the schedule at 50 Hz.
Each datagram crosses a simulated network to the robot's `PhaseReceiver`, whose output
drives the policy. The receiver applies its 3 cm cap, a 2 cm/s slew limit and a 0.5 s
timeout.

| Policy | Amplitude | Command path | Network | Squat bottom − beat | Gain | Max tilt |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| C v6 | 3 cm | direct | none | +4.3 ± 0.8 ms | 1.00 | 0.8° |
| C v6 | 2 cm | stream | 1 ± 0.3 ms | +6.5 ± 0.7 ms | 0.98 | 0.8° |
| C v6 | 3 cm | stream | 1 ± 0.3 ms | +5.3 ± 0.8 ms | 1.00 | 0.8° |
| C v6 | 3 cm | stream | 5 ± 3 ms, 2 % loss | +9.2 ± 1.0 ms | 1.00 | 0.8° |
| C v6 | 3 cm | stream | 1 ± 0.3 ms, all lost for 1.5 s | +5.4 ± 4.3 ms | 0.98 | 0.8° |
| B′ v6 + 13 ms | 3 cm | stream | 1 ± 0.3 ms | −1.8 ± 0.9 ms | 0.97 | 1.5° |
| B′ v6 + 13 ms | 3 cm | stream | 5 ± 3 ms, 2 % loss | +2.1 ± 1.1 ms | 0.97 | 1.5° |

- **Network delay.** The network adds its mean delay to the squat timing. On hardware,
  the conductor's `--offset_ms` removes it along with the speaker and robot delays.
- **Dropout.** During the 1.5 s loss, the commanded amplitude fell from 3 cm to 1 cm,
  then recovered once datagrams returned.
- **Contact.** All four feet stayed loaded in every row.
- **Full table.** `faruxue_command_path.csv`.

## Reproduce

```bash
uv run --no-project --python 3.11 --with librosa python scripts/go2rhythm/beat_map.py \
    SONG.mp3 --out logs/go2rhythm_media/song_beats.json --start 58 --duration 46
uv run --frozen scripts/go2rhythm/render_music_demo.py --beats logs/go2rhythm_media/song_beats.json \
    --load_run Nov23_15-32-46_stance_v6 --amp 0.03 --stream --metrics_only
scripts/go2rhythm/music_robustness.sh Nov23_15-32-46_stance_v6
```

## Local copies and exclusions

| Location | Reason |
| --- | --- |
| The 发如雪 MP3 and its videos (`logs/go2rhythm_media/faruxue/*.mp4`) | Commercial recording; not redistributed. |
| `logs/go2rhythm_media/faruxue/*_beats.json`, `*_metrics.json` | They record absolute local paths. The compact CSVs here carry the results. |
| `logs/go2rhythm_media/test_track/`, `logs/go2rhythm_media/robustness_*` | Regenerated by `music_robustness.sh`. |

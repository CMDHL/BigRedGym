# Go2 rhythm squat deployment

**Team** Zoey Mo (zm73) and Huaijin Hu (hh833)

Use the [dev branch](https://github.com/HuaijinPeter/BigRedGym/tree/dev), the
[team implementation](../go2_deploy/custom_implementation/zm73_hh833.py), and the
[wired and wireless course runbook](../README_DEPLOY.md). The team file follows
the current course `CustomConfig` interface. The loader selects the class by
task name, so the single file provides both PPO policies.

## Checkpoints and offline export

Extract `go2rhythm_stance_v6.zip` from the
[stance-v6 release](https://github.com/HuaijinPeter/BigRedGym/releases/tag/go2rhythm-stance_v6)
at the repository root. Keep each run's saved source snapshot with its
checkpoint. Each released run has one model, `model_1000.pt`. The exporter
chooses the latest model in the named run.

| Policy | Task | Path relative to `logs/` |
| --- | --- | --- |
| C | `go2rhythm` | `go2rhythm/Nov23_15-32-46_stance_v6/model_1000.pt` |
| B′ / B′+adv | `go2rhythm_reactive` | `go2rhythm_reactive/Nov23_15-52-59_stance_v6/model_1000.pt` |

```bash
uv sync --frozen
uv run --frozen python -m scripts.export_go2_policy --task go2rhythm \
  --run_name Nov23_15-32-46_stance_v6 --name stance_v6_C
uv run --frozen python -m scripts.export_go2_policy --task go2rhythm_reactive \
  --run_name Nov23_15-52-59_stance_v6 --name stance_v6_Bprime
```

The bundles go to `logs/policies/stance_v6_C/` and
`logs/policies/stance_v6_Bprime/`. The course deployment tool uses these
directories with `--bundle`. The TorchScript export includes the actor's
learned observation normalization. The bundle records scales, posture and
gains. The team script on `dev` supplies the control rate, action filtering
and command schedule, so use the same checkout for export and deployment.
The checkpoints, saved configs and generated bundles stay outside Git.

## Observation and action contract

Pieces appear in the actor's training order. Deployment divides physical
observations by the listed scale before the actor's learned normalization.

| Piece | Length | Scale |
| --- | ---: | --- |
| Body angular velocity | 3 | 0.3 rad/s |
| Body-frame projected gravity | 3 | 1 |
| Joint angles relative to nominal | 12 | `[1.0472, 2.53075, 0.94247] × 4` rad |
| Joint velocity | 12 | `[2, 2, 4] × 4` rad/s |
| Previous joint-target residual | 12 | `[0.2, 0.3, 0.3] × 4` rad |
| C only, sin and cos of beat phase | 2 | 1 |
| C only, squat frequency | 1 | 2 Hz |
| C only, ramped squat amplitude | 1 | 0.05 m |
| C only, center height minus 0.27 m | 1 | 0.04 m |
| B′ only, reference height minus 0.27 m | 1 | 0.08 m |

C has 47 inputs and B′ has 43. Each emits 12 residuals in FL, FR, RL, RR leg
order, with hip, thigh, calf within each leg. The wireless stack multiplies by
`[0.2, 0.3, 0.3] × 4` rad, adds `[0, 0.9494, -1.8988] × 4` rad, and
maps the target to Unitree motor order. The nominal gains are
`kp = 20 Nm/rad` and `kd = 0.5 Nms/rad`. Use 50 Hz policy control with
action EMA disabled. LowCmd uses zero desired velocity and feed-forward
torque. The simulation clamps torques to its URDF limits. The staff dry run
must check the hardware's motor limits, requested joint targets and stop
behavior. The sim-only IK/PD arm includes velocity and support-torque
feed-forward and needs a separate hardware implementation.

## Command and first test

The script ignores joystick velocity commands. Its monotonic clock starts at
the first custom-control tick and restarts after leaving custom control or a
tick gap over 250 ms. It defaults to 0.75 Hz and 1 cm amplitude about 0.27 m.
The ten-second profile holds center for 2 s, ramps in for 2 s, squats for
4 s at full amplitude, and ramps out for 2 s before holding center. Phase
zero marks the first reference bottom at the start of the ramp. Later nominal
beats occur at `start + 2 s + n / frequency_hz` in the control log's clock.
There is no live audio or tempo-switch input in this profile.

B′+adv uses the same height waveform, evaluated 13 ms ahead of the nominal
beat clock. Set `advance_s = 0.0` on the reactive class for uncompensated B′.
The 13 ms value was calibrated in simulation on the 4 cm training-tempo panel.
The staff should check the timing on hardware. Set the same frequency,
amplitude and duration for paired tests. Proposal stages H0–H4 and their
measurements are in [proposal v13](rhythm_squatting_proposal_v13.md). Use the
default for the supervised suspended H0 check. For later stages, staff
should approve profile changes, sensor logging and the phase reference.

Book at least **72 hours** ahead. Include both names and NetIDs, the dev
branch URL, and this document with the checkpoint paths and control settings.
Course staff need access to the branch and the release before the dry run.
Use the course stop procedure and the proposal's tilt, joint-margin,
temperature, slip/noise and communication-loss abort criteria. H0 and all
grounded testing require staff review.

## Music demo (stage H4): stream mode

The robot squats to a song that the laptop plays. The beats are computed from the
audio file in advance, so no microphone is involved.

- **Laptop (conductor).** It plays the clip and sends the current squat command 50
  times a second: beat phase, frequency, amplitude and center offset. Each command is
  one UDP datagram to port 9870 on the Jetson, over the ethernet cable.
- **Robot.** The deployment follows the newest command
  ([phase_stream.py](../go2_deploy/utility/phase_stream.py)). Everything else, the
  actor and its observations, is unchanged.

Run H0–H3 first, as the proposal requires. H4 uses clips of at most 60 s, at about
1 Hz and 2–3 cm. This corresponds to the readiness cells (0.75–1.25 Hz, 2–3 cm),
which passed 60/60 in randomized simulation.

1. **Make the beat map** for a clip of the song. Prefer a section with a steady drum
   beat, such as a chorus:

   ```bash
   uv run --no-project --python 3.11 --with librosa python scripts/go2rhythm/beat_map.py \
       SONG.mp3 --out logs/go2rhythm_media/song_beats.json --start 58 --duration 46
   ```

2. **Switch the team implementation to stream mode** before syncing:
   `schedule_source = "stream"` in
   [zm73_hh833.py](../go2_deploy/custom_implementation/zm73_hh833.py). Then export and
   deploy the bundle as above. In custom control, with no stream, the robot holds the
   0.27 m center at zero amplitude.
3. **Start the conductor** on the laptop. On Linux it needs `sudo apt install
   libportaudio2`. Use a wired speaker: Bluetooth adds its own delay. The squats ramp
   in over the first two squat beats.

   ```bash
   uv run --frozen --with sounddevice python scripts/go2rhythm/stream_song.py \
       --beats logs/go2rhythm_media/song_beats.json --robot 192.168.123.18 --amp 0.02
   ```

4. **Align by eye and ear.** `]` makes the squats 10 ms earlier and `[` 10 ms later.
   Note the final offset, which is printed and logged, and pass it later as
   `--offset_ms`. Every datagram is logged to a CSV next to the beat map.
5. **Stop.** `q` on the laptop ramps the robot down to standing. The remote's `X`
   remains the e-stop.

The robot enforces its own limits, whatever the laptop sends:

- amplitude at most `stream_amp_max` (3 cm), and within the training acceleration cap;
- frequency between 0.5 and 1.5 Hz;
- amplitude changes of at most 2 cm/s;
- a ramp down to standing when no datagram arrives for 0.5 s, for example if the
  laptop stops or the cable is pulled;
- after leaving custom control, a fresh ramp-in.

Measure timing from a video with sound, plus the deployment and conductor logs.

**Evidence so far.** In simulation the stream path matched the direct schedule's
timing, plus the network delay. A 1.5 s loss of datagrams ramped the amplitude down
safely; see [music results](results/go2rhythm/music-v6/summary.md).

**Not yet checked on the robot:**

- the sound card's reported output timing;
- Wi-Fi instead of the cable;
- the actual squat delay, which the offset absorbs.

## Offline validation

Both released actors exported and reloaded as TorchScript. For each actor,
550 samples at 50 Hz used MuJoCo state converted to synthetic Unitree
messages. The test compared the full scaled observation, frozen actor
output and final absolute joint target. Across both actors the largest
absolute difference was 1.9e-6 in the observation and 1.8e-6 in the raw
actor output. Unitree SDK/DDS, the Jetson control loop and physical motion
remain for the staff dry run.

Checkpoint SHA-256 values:

- C: `12c0f14fad158f11fde216293016df1bb90a122fe8f2c4ced12ffc49034eb9dc`
- B′: `ff1dc80705ccab38a7c2efb0ecd0726717af266cf77a61f094f0752123f16138`

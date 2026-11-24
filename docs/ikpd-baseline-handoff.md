# Go2Rhythm v6 IK/PD evaluation handoff

The baseline branch includes `feature/rhythm-squat` through `2b176a9`. The
benchmarks and video below were generated from the clean `75c6848` checkout.
The [stance v6 release](https://github.com/HuaijinPeter/BigRedGym/releases/tag/go2rhythm-stance_v6)
builds on `c7667aa` and supplies both `model_1000.pt` files and their saved
environment and runner configs. Extract the release archive from the repo root
so its files land under `logs/`. The older reset, scorer, and DR diagnostics
remain in the [pre-v6 handoff](https://github.com/HuaijinPeter/BigRedGym/blob/17f6d28/docs/ikpd-baseline-handoff.md).

## v6 IK/PD and shared video

Stance v6 spawns at 0.275 m with hip, thigh, and calf angles of
`0, 0.9494, -1.8988` rad. The baseline uses the saved C environment config,
including its IK foot offsets and PD gains. It keeps the existing IMU leveling
correction and uses the following additions.

- The PD velocity target is the backward difference of the stance IK target
  driven by reference height, with the current leveling correction held fixed.
  The target is bounded by the configured joint speed limits.
- The nominal support loads are mapped into joint torques with the stance
  Jacobian. Each load is multiplied by `max(0, 1 + h_ddot/g)`, using the
  sinusoid's acceleration `A (2πf)² cos(phase)`. During the ramp it uses
  the instantaneous amplitude and omits the amplitude derivative.

The shared metronome recorder uses the release schedule and presentation.
It stands for 2 s, ramps for 2 s, switches from 60 to 90 BPM at 11 s, and
commands ±5 cm about 0.27 m. The old IK/PD controller at this setup reached
103.8° tilt after the switch. The updated recording reached 0.6° peak tilt
and had all four feet loaded (>5 N each) on every frame from the first beat.
The demo reports its own steady-segment measurements.

| Tempo | Bottom minus beat, mean ± SD | Height gain |
| --- | ---: | ---: |
| 60 BPM | +3.8 ± 2.4 ms | 0.962 |
| 90 BPM | +7.5 ± 1.2 ms | 0.971 |

```bash
uv run --frozen --with imageio-ffmpeg python scripts/go2rhythm/render_metronome_demo.py \
  --controller ik-pd --load_run Nov23_15-32-46_stance_v6 \
  --out logs/go2rhythm_media/go2rhythm_stance_v6_IKPD_metronome_sim.mp4
```

The local MP4 and adjacent `_metrics.json` are under `logs/go2rhythm_media/`.
The MP4 was decoded and checked at six points across both tempos, and its AAC
track contains all 22 scheduled clicks.

## Fixed-tempo timing protocols

**v1** (`go2rhythm-fixed-tempo-v1`) remains the CLI default. Its FFT treats the
scored trace as periodic. The trace can contain a partial cycle at the end,
even though only beats with complete half-cycle search windows qualify. The
seam leaks energy across bins, the hard band mask distorts the timing, and
the sampled argmin quantizes it in 20 ms steps. Legacy scoring and criteria
are preserved. All metric fields matched the pre-change scorer exactly on
27 noisy synthetic traces across three sample grids.

**v2** (`go2rhythm-fixed-tempo-v2`) keeps the reference schedule, eligible
beats, fundamental gain and lag, safety window, and thresholds. It applies
a centered Hann smoother spanning half a period to real post-ramp samples,
using only positions with full support. Within each beat's half-open ±½-cycle
window it finds a local minimum and fits a parabola through that sample and
its two neighbors. Local smoothing preserves between-beat variation and can
still shift the minima of asymmetric waveforms. Timing requires gain ≥ 0.5,
at least two expected beats, and a valid minimum for every expected beat.
Otherwise the mean, SD, and phase lock are JSON null and sync fails.
With zero eligible beats, safety uses the post-ramp samples, or the whole
record when those are unavailable.

At 0.4, 0.5, and 0.625 Hz, v1 reports 73.6, 60.1, and 31.6 ms SD on ideal
50 Hz sampled sinusoids. v2 recovers ideal offsets of 0 and ±35 ms to within
0.2 ms across the tested sample grids, durations, and frequencies. The
regression suite also exercises beat-to-beat jitter, flat traces, and short
runs. [Timing tests](../tests/unit_tests/test_go2rhythm_timing.py)

## Matched simulation

All controllers used MuJoCo CPU with 20 ms control and physics steps, the
basic v6 stance reset, a 0.27 m center, no pushes, seed 123, 2 s standing,
2 s amplitude ramp, and 16 s at full amplitude. The nominal grid comprised
12 frequencies from 0.4 to 2.5 Hz at 2, 4, and 6 cm. The DR grid comprised
0.75, 0.875, 1, 1.25, 1.5, and 2 Hz at 4 cm, with three replicas per cell.
The realized initial states, friction, link-mass scales, and joint PD gains
and scales matched across controllers within each grid. The v2 JSON stores
these draws under `trial_conditions` in result row order. Match results on
amplitude, frequency, seed, and replica.

IK/PD and C used the saved C environment config. B′ and B′ +13 ms used the
same released reactive checkpoint and config. The 13 ms advance is the
release's existing training-tempo calibration at 4 cm. It applies to controller
inputs and stayed fixed across protocols. All timing references use the
original beat times. One simulation per controller and grid was scored with
both protocols. The report pairs have identical gain and safety fields.

### v1 results

Each count requires both synchronization and safety. Each nominal amplitude
has 12 trials.

| Controller | Nominal 2 cm | Nominal 4 cm | Nominal 6 cm | Nominal total | 4 cm DR |
| --- | ---: | ---: | ---: | ---: | ---: |
| IK/PD | 7 | 8 | 6 | 21/36 | 8/18 |
| B′ | 7 | 7 | 7 | 21/36 | 18/18 |
| B′ +13 ms | 8 | 8 | 7 | 23/36 | 18/18 |
| C | 9 | 7 | 7 | 23/36 | 18/18 |

All controllers failed sync at 0.4 and 0.5 Hz. At 4 cm and 0.625 Hz,
only B′ +13 ms passed. The other three had a measured timing SD of 31.6 ms,
just above the 30 ms gate.

### v2 results

| Controller | Nominal 2 cm | Nominal 4 cm | Nominal 6 cm | Nominal total | 4 cm DR |
| --- | ---: | ---: | ---: | ---: | ---: |
| IK/PD | 10 | 11 | 9 | 30/36 | 9/18 |
| B′ | 10 | 10 | 9 | 29/36 | 18/18 |
| B′ +13 ms | 10 | 10 | 9 | 29/36 | 18/18 |
| C | 11 | 10 | 9 | 30/36 | 18/18 |

The nominal pass changes are confined to 0.4–0.625 Hz. All four controllers
passed all nine of those cells. Example results on the same 0.5 Hz, 4 cm
rollouts show the timing change. Values are mean ± SD in ms.

| Controller | v1 timing and joint pass | v2 timing and joint pass |
| --- | --- | --- |
| IK/PD | +8.0 ± 60.1, fail | +5.2 ± 0.4, pass |
| B′ | +12.0 ± 54.6, fail | +12.1 ± 0.0, pass |
| B′ +13 ms | +8.0 ± 60.1, fail | −0.9 ± 0.0, pass |
| C | +8.0 ± 60.1, fail | +1.7 ± 0.0, pass |

For v2 at nominal 4 cm, IK/PD passed every tested frequency from 0.4 through
2.25 Hz. At 2.25 Hz its gain was 0.802. The three PPO variants passed through
2.0 Hz and went below the 0.30 body-weight load floor at 2.25 Hz. On 4 cm DR,
IK/PD passed 0/3, 3/3, 2/3, 1/3, 0/3, and 3/3 in frequency order. It cleared the
safety gate in 10/18 under both protocols. Six trials exceeded 88° of tilt
and lost all normal load at some point. The only v2 DR pass change was
one IK/PD replica at 0.875 Hz. C, B′, and B′ +13 ms each passed all 18 DR trials.

Proposal v13's formal `f*(A)` requires multiple training seeds, 60 randomized
trials per seed and cell, and success-rate uncertainty. These checks use one
released checkpoint per policy and three DR draws per cell. The 4 cm results
show the same sampled upper pass frequency for C and B′ +13 ms on the
nominal grid and a tie across the DR grid.

## Reproduce and compare

```bash
dir=logs/go2rhythm_eval/stance_v6_matched
c_run=Nov23_15-32-46_stance_v6
b_run=Nov23_15-52-59_stance_v6
for setup in nominal dr; do
  if [ "$setup" = nominal ]; then
    grid=(--freqs 0.4,0.5,0.625,0.75,0.875,1.0,1.25,1.5,1.75,2.0,2.25,2.5
          --amps 0.02,0.04,0.06)
  else
    grid=(--freqs 0.75,0.875,1.0,1.25,1.5,2.0 --amps 0.04 --dr --replicas 3)
  fi
  for name in IKPD C Bprime Bprime_adv13ms; do
    case "$name" in
      IKPD) ctl=(--controller ik-pd --load_run "$c_run");;
      C) ctl=(--load_run "$c_run" --checkpoint 1000);;
      Bprime*) ctl=(--task go2rhythm_reactive --load_run "$b_run" --checkpoint 1000);;
    esac
    if [ "$name" = Bprime_adv13ms ]; then ctl+=(--advance_s 0.013); fi
    OMP_NUM_THREADS=1 uv run --frozen python -m scripts.evaluate_go2rhythm \
      "${ctl[@]}" "${grid[@]}" --protocol both --seconds 16 --seed 123 \
      --output "$dir/${name}_${setup}.json"
  done
done
```

Each invocation writes a `.v1.json` and a `.v2.json` report. Use
`scripts/go2rhythm/compare_evals.py` on same-protocol reports. It displays all
replicas and counts passes per cell. For example, with the v2 DR reports:

```bash
uv run --frozen python scripts/go2rhythm/compare_evals.py \
  IKPD="$dir/IKPD_dr.v2.json" Bprime="$dir/Bprime_dr.v2.json" \
  Bprime_adv="$dir/Bprime_adv13ms_dr.v2.json" C="$dir/C_dr.v2.json"
```

# Go2Rhythm evaluation handoff

## Proposal v13 campaign

The [experiment plan](rhythm_squatting_proposal_v13.md) defines
the grids, hypotheses, and readiness gates. The
[feasibility assessment](rhythm_synchronized_motion_feasibility.md) documents the
preliminary gait-enabled Go2Height probe and the corresponding setup choices.

### Controller and checkpoint inventory

| Arm | Local task and checkpoint | Command advance |
| --- | --- | ---: |
| A | Standing IK/PD with C’s saved v6 environment config | 0 ms |
| B0 | Go2Height · Oct16_18-01-11_height_v1 · model_500.pt | 0 ms |
| B0+adv | Same frozen Go2Height checkpoint and gait clock | 131 ms |
| B′ | Go2Rhythm reactive · Nov23_15-52-59_stance_v6 · model_1000.pt | 0 ms |
| B′+adv | Same reactive v6 checkpoint | 13 ms |
| C | Go2Rhythm phase · Nov23_15-32-46_stance_v6 · model_1000.pt | 0 ms |

The private fork’s latest teammate commit inspected was [2b176a9](https://github.com/HuaijinPeter/BigRedGym/commit/2b176a9c967b90b4be99894e98d109d642ad744e).
The v6 release and local logs contain one matched 1,000-iteration checkpoint
per PPO task, both trained with seed 42. The older C iteration-600 report in
the release comes from the same run. The locally available Go2Height release
provides the separate B0 checkpoint.

B0 and B0+adv preserve the original action offsets, reset posture, and 2 Hz
gait clock. Nominal trials use gait phases 0 and π, and randomized trials
draw the initial phase. The stance arms use one deterministic trial per
nominal cell. All request a 0.27 m center and use the same unadvanced scoring
reference. Within each matched batch, comparison checks verify the recorded
reset, friction, link masses, PD gains, rates, seed and replica. B0 versus the
stance arms compares the complete controller systems at a common reference,
with their respective saved starting postures and gait inputs.

B0’s advance is the rounded average v2 bottom lag at 4 cm on the five v13
training tempos, over those two gait phases. The mean was 131.0 ms. B′+adv
retains the release’s 13 ms calibration. A’s mean at the same five tempos
was 6.1 ms and all five nominal cells passed. Its earlier safe randomized
miss failed the gain floor. A therefore used its existing zero-advance
controller in the campaign.

### Reproduce or extend

Set up the checkout with [the MuJoCo guide](../genAI_skills/README_MUJOCO.md)
and extract the two relevant private release archives from the repository
root. For the shipped runs, the campaign defaults to the paths in the table.
Its output stays under [logs/go2rhythm_eval/proposal_v13](../logs/go2rhythm_eval/proposal_v13).

The five-tempo B0 calibration can run separately. Its trial conditions
are reused for the matched B0+adv calibration comparison.

```bash
dir=logs/go2rhythm_eval/proposal_v13
uv run --frozen python -m scripts.evaluate_go2rhythm --task go2height \
  --load_run Oct16_18-01-11_height_v1 --checkpoint 500 --freqs 0.5,0.75,1,1.5,2 \
  --amps 0.04 --replicas 2 --protocol both \
  --trace "$dir/calibration_B0.npz" --output "$dir/calibration_B0.json"
uv run --frozen python -m scripts.go2rhythm.calibrate_advance \
  "$dir/calibration_B0.v2.json" --proposal-tempos
uv run --frozen python -m scripts.go2rhythm.run_proposal nominal
uv run --frozen python -m scripts.go2rhythm.run_proposal dr-core --only C Bprime_adv
uv run --frozen python -m scripts.go2rhythm.run_proposal dr-core --rounds 1 --replicas 5
uv run --frozen python -m scripts.go2rhythm.run_proposal dr-fine --rounds 1 --replicas 5
uv run --frozen python -m scripts.go2rhythm.run_proposal dr-gate --rounds 1 --replicas 10
uv run --frozen python -m scripts.go2rhythm.analyze_proposal
```

The default randomized core profile uses six evaluation seeds, each
with ten replicas per cell. The analyzer includes the earlier three-draw
4 cm panel where its cells overlap. It uses the larger batch for an arm when
different batch sizes used the same seed. Paired comparisons use the
largest batch available to both arms for that seed and condition. The
five-replica core profile gives the six arms a common randomized panel.
The 2 cm readiness rows reuse the steady core trials, and the 3 cm rows use
the additional readiness profile.

Each rollout writes one NPZ and both score reports. The evaluator can
regenerate either score file from the NPZ using `--rescore PATH.npz`. The
archived v6 results include matched v1/v2 JSON pairs. Use those scores
directly. An archive with `--record-pose` also stores native poses for
rendering. A new checkpoint can use `run_proposal --arms ARMS.json --out DIR`
with the labels defined in [the campaign script](../scripts/go2rhythm/run_proposal.py)
and a separate folder. Analyze it with `analyze_proposal --data DIR --no-prior`.
The checkpoint hash and inputs accompany each report. Use `--redo` to
regenerate a completed batch after intentionally replacing its inputs.

For the perturbation panel, run `python -m scripts.go2rhythm.evaluate_events`
with `up`, `down`, `push`, or `stop`. Default amplitude is 3 cm. Tempo changes
occur at 10 s from 1.0 Hz to 1.2 or 0.8 Hz. With `--announced`, height-command
advance may use the new tempo before the switch. C and uncompensated arms
have zero lookahead, so their inputs are identical in both conditions.
Pushes add 0.25 m/s world-horizontal base velocity at a random phase and
direction. Two successive measured bottoms within ±50 ms establish re-lock,
dated to the first of the two beats. The stop profile ramps amplitude to
zero over 2 s and checks a 2 cm height tolerance in the final second. Event
reports screen post-event limits and whole-run survival.

The local analysis writes cell and trial CSVs, a matched-comparison table,
readiness counts, training versus held-out summaries, the H1/H2 tables, and
plots. Use the v2 pass curves for interpretation and the v1 columns for
protocol sensitivity. Report Wilson 95% cell intervals and bootstrap
intervals on matched differences and H2 cutoffs conditional on the available
checkpoints. Nominal results have one deterministic reset per stance cell.

Generate fixed-tempo video traces with `run_proposal video`. Render a common
cell in top-to-bottom controller order with

```bash
uv run --frozen --with imageio-ffmpeg python -m scripts.go2rhythm.render_comparison \
  --out logs/go2rhythm_media/proposal_v13/comparison.mp4 \
  --traces A=path/to/A.npz B0=path/to/B0.npz B0_adv=path/to/B0_adv.npz \
  Bprime=path/to/Bprime.npz Bprime_adv=path/to/Bprime_adv.npz C=path/to/C.npz
```

The renderer also accepts event traces saved with `--record-pose` and
`--clips` for synchronized metronome videos with their embedded overlays. Each
comparison has a JSON source manifest. Videos and generated data stay local.

## Previous v6 evaluation handoff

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

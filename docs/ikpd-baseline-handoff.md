# IK/PD rhythm squat evaluation handoff

The baseline and recorder are in `bb83cf6` on `feature/ikpd-baseline`, based on
`54d7cda`. The results below use MuJoCo CPU at 50 Hz and
`go2rhythm-fixed-tempo-v1`. The timing issue affects IK/PD, B′, and C.

## Timing scorer

`summarize()` starts the trace half a cycle before the first scored beat and
feeds every remaining sample to `bottom_async()`, including the tail beyond the
last beat's half-cycle boundary. The FFT filter treats this trace as periodic
over `N × dt`. A partial cycle at the seam causes spectral leakage. The hard
band mask distorts the reconstructed minima, and the sample-wise `argmin`
quantizes their reported time in 20 ms steps.
[Scorer](../scripts/evaluate_go2rhythm.py#L185-L217)

At the default 16 s steady segment, the ideal 2 cm waveform
`0.27 - 0.02*cos(2*pi*f*(t-2))` produces the following results. The diagnostic
crop keeps `round(n_beats / (f * dt))` samples from the same window start and
leaves the filter and beat search unchanged.

| Frequency | Cycles in v1 FFT | Ideal v1 mean / SD (ms) | Ideal cropped mean / SD (ms) | Measured IK/PD v1 → cropped SD (ms) |
| --- | --- | --- | --- | --- |
| 0.400 Hz | 3.704 | +33.3 / 73.6 | 0 / 0 | 81.6 → 0 |
| 0.500 Hz | 5.510 | +8.0 / 60.1 | 0 / 0 | 60.1 → 0 |
| 0.625 Hz | 7.763 | +14.3 / 31.6 | 0 / 0 | 31.6 → 0 |

All nine nominal IK/PD trials at these frequencies and amplitudes of 2, 4,
and 6 cm passed both gates in the diagnostic replay after cropping, with
+20 ms measured mean asynchrony. A synthetic ±35 ms shift recovered ±40 ms
on these sampled grids after cropping. The v1 SD limit is 30 ms.

Align the filter window to complete beat cycles and handle non-integral
samples per cycle by resampling or by using a padded zero-phase filter with
edge exclusion. Interpolate each isolated minimum for sub-step timing. Add
tests for ideal and shifted sinusoids across durations, frequencies, and
sampling grids, plus flat signals and traces with too few beats. V1 raises
`IndexError` at `beats[0]` when no beat qualifies. Version the revised scorer
and regenerate the three controllers' results together.

## Nominal and randomized comparison

The original 9/36 nominal and 19/36 randomized totals cover different grids.
On the common grid of 0.75, 1.0, and 1.25 Hz at 2, 4, and 6 cm, the nominal
rerun passed **24/36** and configured domain randomization (DR) passed **19/36**.
Both used four ordered replicas per cell, seed 123, 16 s steady segments, and
the original basic reset. Each nominal cell's four replicas are repeats of the
same conditions. At 1.25 Hz, both modes passed 0/12 across the three amplitudes.
Gain exceeded the 1.2 limit in every nominal and safety-passing DR trial at
that frequency.

| Seed 123 setup | Both gates | Safety gate |
| --- | ---: | ---: |
| Nominal | 24/36 | 36/36 |
| Full DR | 19/36 | 31/36 |
| Friction only | 24/36 | 36/36 |
| Mass only | 19/36 | 36/36 |
| PD gains only | 13/36 | 26/36 |
| Full DR with fixed PD gains | 22/36 | 36/36 |

PD gain perturbations alone produced safety failures, and fixing PD gains
in full DR removed all five safety failures at this seed. Three of the five
full-DR safety failures were already above 12° at the first
beat (2 s), and all five crossed 12° by 3.62 s, before the amplitude ramp ended.
One triggered base-contact termination. Full DR seeds 124 and 125 passed
15/36 and 18/36. The MuJoCo path for per-environment mass models with all mass
scales fixed to 1.0 matched nominal pass counts, with a maximum gain difference
of 0.020.
[Evaluation setup](../scripts/evaluate_go2rhythm.py#L282-L316) ·
[DR ranges](../gym/envs/go2/go2trot_config.py#L73-L81) ·
[DR overrides](../gym/envs/base/domain_randomization.py#L68-L104) ·
[Mass randomization path](../gym/envs/base/mujoco_cpu_backend.py#L150-L197)

Run the grid with and without `--dr`, using a distinct `--output` for each
report. For the single-axis rows, apply the existing randomization override
before `make_env()` and keep the same seed, batch order, and scoring code.

```bash
uv run --frozen python -m scripts.evaluate_go2rhythm --controller ik-pd \
  --freqs 0.75,1.0,1.25 --amps 0.02,0.04,0.06 --seconds 16 \
  --replicas 4 --seed 123 --output logs/ikpd_nominal_matched.json
```

Pair future comparisons on frequency, amplitude, seed, and replica, and
record the sampled friction, link-mass scales, and joint PD scales. Keep all
replicas when aggregating. The fetched `compare_evals.py` helper is documented
for single-trial results and keys rows by amplitude and frequency, so a
multi-replica report currently keeps only the last row per cell. It retained
9 of the 36 rows and 5 of the 19 passes when given the full-DR report.
[Comparison loader](https://github.com/HuaijinPeter/BigRedGym/blob/2b176a9/scripts/go2rhythm/compare_evals.py#L20-L27)

## Upstream handoff

Huaijin's `feature/rhythm-squat` at `2b176a9` contains the 60 → 90 BPM
metronome recorder and a centered standing reset at 0.275 m. The prior IK/PD
video used the legacy reset and a 4 cm command. The upstream demo uses 5 cm.
[Standing reset](https://github.com/HuaijinPeter/BigRedGym/blob/2b176a9/gym/envs/go2/go2rhythm_config.py#L42-L58) ·
[Metronome recorder](https://github.com/HuaijinPeter/BigRedGym/blob/2b176a9/scripts/go2rhythm/render_metronome_demo.py)

On the same seed-123 grid, lowering the original spawn from 0.40 to 0.345 m
with its original joint posture yielded 36/36 safety passes and 22/36 joint
passes under full DR. Applying the upstream reset position and joint angles
in memory yielded 36/36 safety and 16/36 joint passes nominally, and 23/36
safety and 15/36 joint passes under full DR. The joint angles also change the
IK foot offsets and nominal weight distribution. Track settling and steady
failures separately, and match the reset and DR draws across controllers
before comparing results.
[IK foot offsets](../gym/envs/go2/go2height.py#L24-L36) ·
[IK/PD support loads](../scripts/evaluate_go2rhythm.py#L63-L90)

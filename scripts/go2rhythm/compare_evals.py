"""Compare go2rhythm-fixed-tempo-v1 reports side by side.

Prints one row per (amplitude, frequency) cell with each report's amplitude
gain, mean ± SD squat-bottom asynchrony, and pass flags (S = sync pass,
F = safety pass, x = safety fail). Then, per report and amplitude, it lists
the frequencies that pass both. These are single-trial results; the formal f*
needs randomized replicas.

Usage, from the repository root:
  uv run --frozen scripts/go2rhythm/compare_evals.py \
      C=logs/go2rhythm_eval/<run>/go2rhythm-fixed-tempo-v1_model_1000.json \
      Bp_adv=logs/go2rhythm_reactive_eval/<run>/..._adv13ms.json  [NAME=report ...]
"""

import json
import sys


def load(arg):
    name, path = arg.split("=", 1)
    with open(path) as f:
        report = json.load(f)
    cells = {
        (round(r["amp_m"], 3), round(r["freq_hz"], 3)): r for r in report["results"]
    }
    return name, cells


def cell_text(r):
    if r is None:
        return ""
    flags = ("S" if r["sync_pass"] else "-") + ("F" if r["safety_pass"] else "x")
    return (
        f"{r['gain']:4.2f} {r['mean_async_ms']:+5.0f}±{r['async_sd_ms']:3.0f}ms {flags}"
    )


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    reports = [load(arg) for arg in sys.argv[1:]]
    keys = sorted(set().union(*[set(cells) for _, cells in reports]))
    width = 22
    print("A[cm] f[Hz]  " + " | ".join(f"{n:^{width}}" for n, _ in reports))
    print(
        "             "
        + " | ".join(f"{'gain async±sd  S/F':^{width}}" for _ in reports)
    )
    for amp, freq in keys:
        trained = any(c.get((amp, freq), {}).get("trained_freq") for _, c in reports)
        row = " | ".join(
            f"{cell_text(cells.get((amp, freq))):<{width}}" for _, cells in reports
        )
        print(f"{100 * amp:4.0f}  {freq:5.3f}{'*' if trained else ' '} {row}")
    print("\n* = training tempo. Frequencies passing sync and safety:")
    for name, cells in reports:
        for amp in sorted({a for a, _ in cells}):
            ok = [f for (a, f), r in sorted(cells.items()) if a == amp]
            ok = [f for f in ok if cells[(amp, f)]["sync_pass"]]
            ok = [f for f in ok if cells[(amp, f)]["safety_pass"]]
            print(f"  {name} {100 * amp:.0f} cm: {ok}")


if __name__ == "__main__":
    main()

"""Constant time advance for the reactive policy B' from its un-advanced report.

Averages the squat-bottom asynchrony over the training tempos at one amplitude
(default 4 cm), so held-out tempos stay unseen by the calibration. Feed the
result to evaluate_go2rhythm.py --advance_s.

Usage, from the repository root:
  uv run --frozen scripts/go2rhythm/calibrate_advance.py \
      logs/go2rhythm_reactive_eval/<run>/go2rhythm-fixed-tempo-v1_model_1000.json \
      [AMP_M]
"""

import json
import sys


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    with open(sys.argv[1]) as f:
        report = json.load(f)
    amp = float(sys.argv[2]) if len(sys.argv) > 2 else 0.04
    rows = [
        r
        for r in report["results"]
        if r["trained_freq"] and abs(r["amp_m"] - amp) < 1e-6
    ]
    if not rows:
        raise SystemExit(f"no training-tempo cells at amplitude {amp} m")
    for r in rows:
        print(
            f"f={r['freq_hz']:.3f} Hz  async {r['mean_async_ms']:+.1f} ms  "
            f"fit lag {r['lag_ms']:+.1f} ms"
        )
    advance = sum(r["mean_async_ms"] for r in rows) / len(rows)
    print(f"advance = {advance:.1f} ms -> --advance_s {round(advance) / 1000:.3f}")


if __name__ == "__main__":
    main()

"""Fixed-tempo timing regressions independent of physics."""

import numpy as np
import pytest

from scripts import evaluate_go2rhythm as rhythm


def trace_for(freq, dt, seconds, shift=0.0, amp=0.02):
    t = np.arange(1, round((4 + seconds) / dt) + 1) * dt
    h = rhythm.CENTER - amp * np.cos(2 * np.pi * freq * (t - rhythm.STAND_S - shift))
    return {
        "h": h[:, None],
        "margin": np.full((len(t), 1, 3), 0.1),
        "speed": np.zeros((len(t), 1, 3)),
        "torque": np.zeros((len(t), 1, 3)),
        "term": np.zeros((len(t), 1), dtype=bool),
        "tilt": np.zeros((len(t), 1)),
        "fz": np.ones((len(t), 1)),
        "feet": np.full((len(t), 1), 4),
        "slip": np.zeros((len(t), 1)),
    }


@pytest.mark.parametrize("freq", [0.4, 0.5, 0.625, 0.875, 1.5, 2.25, 3.25])
@pytest.mark.parametrize("dt,seconds", [(0.02, 16), (0.02, 19.3), (0.013, 22.17)])
@pytest.mark.parametrize("shift", [-0.035, 0, 0.035])
def test_v2_recovers_substep_timing_on_partial_cycle_traces(freq, dt, seconds, shift):
    trace = trace_for(freq, dt, seconds, shift)
    row = rhythm.summarize(trace, dt, 0, freq, 0.02, rhythm.PROTOCOL_V2)
    assert row["n_beats"] == row["n_expected_beats"] >= 2
    assert row["mean_async_ms"] == pytest.approx(1000 * shift, abs=0.2)
    assert row["async_sd_ms"] < 0.2
    assert row["sync_pass"] and row["safety_pass"]


@pytest.mark.parametrize(
    "freq,mean,sd", [(0.4, 33.3, 73.6), (0.5, 8.0, 60.1), (0.625, 14.3, 31.6)]
)
def test_v1_retains_historical_timing(freq, mean, sd):
    trace = trace_for(freq, 0.02, 16)
    row = rhythm.summarize(trace, 0.02, 0, freq, 0.02)
    assert row["mean_async_ms"] == pytest.approx(mean, abs=0.1)
    assert row["async_sd_ms"] == pytest.approx(sd, abs=0.1)
    assert not row["sync_pass"]


@pytest.mark.parametrize("seconds,amp", [(16, 0), (2, 0.02), (4.4, 0.02)])
def test_v2_invalidates_flat_or_short_traces(seconds, amp):
    freq, dt = 1.0, 0.02
    trace = trace_for(freq, dt, seconds, amp=amp)
    row = rhythm.summarize(trace, dt, 0, freq, 0.02, rhythm.PROTOCOL_V2)
    assert not row["phase_metrics_valid"] and not row["sync_pass"]
    assert row["mean_async_ms"] is row["async_sd_ms"] is row["phase_lock_R"] is None
    assert row["safety_pass"]
    if amp != 0:
        assert row["n_expected_beats"] == (1 if seconds == 4.4 else 0)


def test_v2_keeps_beat_to_beat_variation():
    freq, dt = 0.625, 0.02
    trace = trace_for(freq, dt, 16)
    t = np.arange(1, len(trace["h"]) + 1) * dt
    phase = 2 * np.pi * freq * (t - rhythm.STAND_S)
    shift = 0.06 * np.cos(phase / 2)
    trace["h"][:, 0] = rhythm.CENTER - 0.02 * np.cos(phase - 2 * np.pi * freq * shift)
    row = rhythm.summarize(trace, dt, 0, freq, 0.02, rhythm.PROTOCOL_V2)
    assert row["phase_metrics_valid"]
    assert row["async_sd_ms"] > 30
    assert not row["sync_pass"]

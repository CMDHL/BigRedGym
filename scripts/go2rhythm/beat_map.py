"""Offline beat tracking: audio file -> beat map JSON for the Go2 squat demo.

Decodes any audio ffmpeg can read (mp3, wav, m4a, ...) to mono 22.05 kHz and
computes an onset-strength envelope. It then tracks beats with librosa's
dynamic-programming tracker (Ellis 2007), either with one global tempo or with
a per-frame tempo curve, so tempo changes are followed. Per beat it also stores
the low-frequency (kick-range) onset strength, which picks the strong beats
when the robot squats on every second beat, and it stores a loudness envelope.
With --truth (a JSON with "beats_s") it scores the tracker: F-measure at
+-70 ms and the offset of matched beats.

This is offline analysis of a known file: every beat is found before playback.
A live microphone needs a causal tracker (not implemented here).

Usage, from the repository root (librosa runs in a throwaway uv environment,
not in BigRedGym's venv; ffmpeg must be on PATH or given with --ffmpeg):
  uv run --no-project --python 3.11 --with librosa \
      python scripts/go2rhythm/beat_map.py SONG.mp3 --out SONG_beats.json \
      [--start S --duration S] [--truth TRUTH.json] [--tempo global]
"""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import librosa
import numpy as np

SR, HOP = 22050, 256
TOLERANCE_S = 0.07  # standard beat-tracking F-measure window
# librosa's onset envelope (n_fft 2048, hop 256, centered frames) peaks ~25 ms
# after a percussive attack: measured +25.6 ms (SD 3.5) on the synthetic test
# track for both its WAV and MP3. Beats are shifted back by this much.
ANALYSIS_LATENCY_S = 0.0256


def decode(path, ffmpeg, start=0.0, duration=None):
    cmd = [ffmpeg, "-v", "error", "-ss", str(start)]
    if duration:
        cmd += ["-t", str(duration)]
    cmd += ["-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype="<f4").astype(np.float64)


def track(y, tempo_mode, start_bpm):
    onset = librosa.onset.onset_strength(
        y=y, sr=SR, hop_length=HOP, aggregate=np.median
    )
    if tempo_mode == "local":
        bpm = librosa.feature.tempo(
            onset_envelope=onset,
            sr=SR,
            hop_length=HOP,
            aggregate=None,
            start_bpm=start_bpm,
            ac_size=4.0,
        )
    else:
        bpm = librosa.feature.tempo(
            onset_envelope=onset, sr=SR, hop_length=HOP, start_bpm=start_bpm
        )
    _, beats = librosa.beat.beat_track(
        onset_envelope=onset, sr=SR, hop_length=HOP, bpm=bpm, units="time", trim=True
    )
    return onset, np.atleast_1d(bpm), beats


def score(beats, truth):
    truth = np.asarray(truth)
    used, offsets = set(), []
    for b in beats:
        k = int(np.argmin(np.abs(truth - b)))
        if abs(truth[k] - b) <= TOLERANCE_S and k not in used:
            used.add(k)
            offsets.append(b - truth[k])
    hits = len(offsets)
    precision = hits / max(1, len(beats))
    recall = hits / max(1, len(truth))
    f = 2 * precision * recall / max(1e-9, precision + recall)
    return {
        "f_measure": round(f, 3),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "matched": hits,
        "n_true": len(truth),
        "n_detected": len(beats),
        "offset_ms_mean": round(1000 * float(np.mean(offsets)), 1) if offsets else None,
        "offset_ms_sd": round(1000 * float(np.std(offsets)), 1) if offsets else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("audio", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"))
    parser.add_argument("--start", type=float, default=0.0, help="clip start [s]")
    parser.add_argument("--duration", type=float, default=None, help="clip length [s]")
    parser.add_argument("--tempo", choices=("global", "local"), default="local")
    parser.add_argument("--start_bpm", type=float, default=120.0)
    parser.add_argument("--truth", type=Path, default=None)
    parser.add_argument("--latency_ms", type=float, default=1000 * ANALYSIS_LATENCY_S)
    args = parser.parse_args()
    if not args.ffmpeg:
        raise SystemExit("ffmpeg not found; pass --ffmpeg")

    y = decode(args.audio, args.ffmpeg, args.start, args.duration)
    onset, bpm, beats = track(y, args.tempo, args.start_bpm)
    frames = librosa.time_to_frames(beats, sr=SR, hop_length=HOP)
    beats = beats - args.latency_ms / 1000.0
    # Kick-range onsets: on most pop/rock/dance tracks beats 1 and 3 carry the kick.
    low = librosa.onset.onset_strength(
        y=y, sr=SR, hop_length=HOP, fmax=160.0, n_mels=24, aggregate=np.median
    )
    win = 2  # +-2 frames (+-23 ms) around each beat

    def peak(env, f):
        return float(env[max(0, f - win) : f + win + 1].max())

    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0]
    rms_t = librosa.times_like(rms, sr=SR, hop_length=HOP)
    step = max(1, int(round(0.05 * SR / HOP)))  # loudness every ~50 ms
    beat_map = {
        "audio": str(args.audio.resolve()),
        "audio_sha256": hashlib.sha256(args.audio.read_bytes()).hexdigest(),
        "clip_start_s": args.start,
        "clip_duration_s": round(len(y) / SR, 4),
        "method": {
            "library": f"librosa {librosa.__version__}",
            "tracker": "beat_track (dynamic programming, Ellis 2007)",
            "tempo": args.tempo,
            "start_bpm": args.start_bpm,
            "sr": SR,
            "hop": HOP,
            "offline": True,
            "latency_compensation_ms": args.latency_ms,
        },
        "tempo_bpm_median": round(float(np.median(bpm)), 2),
        "beats_s": [round(float(b), 4) for b in beats],
        "beat_onset_strength": [round(peak(onset, f), 4) for f in frames],
        "beat_low_strength": [round(peak(low, f), 4) for f in frames],
        "loudness": {
            "t_s": [round(float(t), 3) for t in rms_t[::step]],
            "rms": [round(float(v), 5) for v in rms[::step]],
        },
    }
    ibi = np.diff(beats)
    if len(ibi):
        beat_map["ibi_s_median"] = round(float(np.median(ibi)), 4)
        beat_map["ibi_s_min_max"] = [
            round(float(ibi.min()), 4),
            round(float(ibi.max()), 4),
        ]
    if args.truth:
        truth = json.loads(args.truth.read_text())["beats_s"]
        truth = [b - args.start for b in truth if b >= args.start]
        beat_map["vs_truth"] = score(beats, truth)
    args.out.write_text(json.dumps(beat_map, indent=1) + "\n")
    summary = {
        k: beat_map[k] for k in ("tempo_bpm_median", "ibi_s_median") if k in beat_map
    }
    summary["n_beats"] = len(beats)
    if "vs_truth" in beat_map:
        summary["vs_truth"] = beat_map["vs_truth"]
    print(json.dumps(summary))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

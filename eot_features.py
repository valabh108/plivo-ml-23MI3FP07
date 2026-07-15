"""Strictly causal feature extraction for pause-level end-of-turn prediction.

The central invariant is enforced in ``read_prefix``: no sample at or after
``pause_start`` is read from disk.  Feature functions therefore cannot inspect
the current pause, future speech, total recording length, or future pauses.
"""

from __future__ import annotations

import csv
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import soundfile as sf


EPS = 1e-8
FRAME_MS = 25
HOP_MS = 10
WINDOWS_S = (0.20, 0.50, 1.00, 1.50)


def read_prefix(path: str | os.PathLike[str], pause_start: float) -> tuple[np.ndarray, int]:
    """Read only samples strictly preceding ``pause_start``.

    Opening the SoundFile does not decode audio.  ``frames=end_frame`` prevents
    future samples from being read into memory, which makes the causality rule
    visible and mechanically reviewable.
    """

    with sf.SoundFile(path) as wav:
        sr = int(wav.samplerate)
        end_frame = max(0, int(math.floor(float(pause_start) * sr)))
        audio = wav.read(frames=end_frame, dtype="float32", always_2d=True)
    assert len(audio) <= end_frame, "Decoded audio crossed the causal pause boundary"
    return audio.mean(axis=1), sr


def _frames(x: np.ndarray, frame_len: int, hop_len: int) -> np.ndarray:
    if len(x) < frame_len:
        padded = np.zeros(frame_len, dtype=np.float32)
        if len(x):
            padded[-len(x) :] = x
        return padded[None, :]
    return np.lib.stride_tricks.sliding_window_view(x, frame_len)[::hop_len]


def _slope(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    if finite.sum() < 2:
        return 0.0
    y = values[finite]
    t = np.linspace(-1.0, 1.0, len(values))[finite]
    t -= t.mean()
    return float(np.dot(t, y - y.mean()) / (np.dot(t, t) + EPS))


def _summary(values: np.ndarray) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return [0.0] * 8
    tail_n = max(1, min(5, len(values)))
    return [
        float(np.mean(values)),
        float(np.std(values)),
        float(np.percentile(values, 10)),
        float(np.percentile(values, 50)),
        float(np.percentile(values, 90)),
        float(np.mean(values[-tail_n:])),
        _slope(values),
        float(values[-1] - values[0]),
    ]


def _spectral_tracks(frames: np.ndarray, sr: int) -> dict[str, np.ndarray]:
    window = np.hanning(frames.shape[1]).astype(np.float32)
    windowed = frames * window
    spectrum = np.abs(np.fft.rfft(windowed, axis=1)) + EPS
    power = spectrum**2
    freqs = np.fft.rfftfreq(frames.shape[1], d=1.0 / sr)
    mass = power.sum(axis=1) + EPS
    centroid = (power * freqs).sum(axis=1) / mass
    bandwidth = np.sqrt((power * (freqs[None, :] - centroid[:, None]) ** 2).sum(axis=1) / mass)
    low = power[:, (freqs >= 80) & (freqs < 1000)].sum(axis=1)
    high = power[:, (freqs >= 1000) & (freqs < 4000)].sum(axis=1)
    high_low_db = 10.0 * np.log10((high + EPS) / (low + EPS))
    flatness = np.exp(np.mean(np.log(power), axis=1)) / (np.mean(power, axis=1) + EPS)
    signs = np.signbit(frames)
    zcr = np.mean(signs[:, 1:] != signs[:, :-1], axis=1)
    return {
        "centroid": centroid,
        "bandwidth": bandwidth,
        "high_low_db": high_low_db,
        "flatness": flatness,
        "zcr": zcr,
    }


def _f0_track(frames: np.ndarray, sr: int, energy_db: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fast autocorrelation pitch and periodicity, implemented without weights."""

    n = frames.shape[1]
    centered = frames - frames.mean(axis=1, keepdims=True)
    nfft = 1 << int(math.ceil(math.log2(max(2, 2 * n - 1))))
    spec = np.fft.rfft(centered, n=nfft, axis=1)
    ac = np.fft.irfft(spec * np.conj(spec), n=nfft, axis=1)[:, :n]
    ac /= np.maximum(ac[:, :1], EPS)
    lo = max(1, int(sr / 400.0))
    hi = min(n - 1, int(sr / 60.0))
    search = ac[:, lo : hi + 1]
    best = np.argmax(search, axis=1) + lo
    periodicity = ac[np.arange(len(ac)), best]
    f0 = sr / np.maximum(best, 1)
    relative_floor = np.percentile(energy_db, 25) if len(energy_db) else -80.0
    voiced = (periodicity >= 0.30) & (energy_db >= max(-55.0, relative_floor))
    f0 = np.where(voiced, f0, np.nan)
    return f0.astype(np.float32), periodicity.astype(np.float32)


def _trailing_below(values: np.ndarray, threshold: float, hop_s: float) -> float:
    count = 0
    for value in values[::-1]:
        if value <= threshold:
            count += 1
        else:
            break
    return float(count * hop_s)


def audio_features(prefix: np.ndarray, sr: int) -> tuple[list[float], list[str]]:
    """Multi-resolution acoustic-prosodic features from an observed prefix."""

    max_samples = int(max(WINDOWS_S) * sr)
    segment = prefix[-max_samples:]
    frame_len = max(16, int(sr * FRAME_MS / 1000))
    hop_len = max(1, int(sr * HOP_MS / 1000))
    frames = _frames(segment, frame_len, hop_len).astype(np.float32, copy=False)
    rms = np.sqrt(np.mean(frames**2, axis=1) + EPS)
    energy_db = 20.0 * np.log10(rms + EPS)
    spectral = _spectral_tracks(frames, sr)
    f0, periodicity = _f0_track(frames, sr, energy_db)
    hop_s = hop_len / sr

    names: list[str] = []
    values: list[float] = []
    tracks = {"energy_db": energy_db, **spectral, "periodicity": periodicity}
    for window_s in WINDOWS_S:
        count = max(1, min(len(frames), int(round(window_s / hop_s))))
        suffix = f"_{int(window_s * 1000)}ms"
        for track_name, track in tracks.items():
            stats = _summary(track[-count:])
            stat_names = ("mean", "std", "p10", "p50", "p90", "final", "slope", "delta")
            names.extend(f"{track_name}_{name}{suffix}" for name in stat_names)
            values.extend(stats)

        window_f0 = f0[-count:]
        finite_f0 = window_f0[np.isfinite(window_f0)]
        log_f0 = np.log(np.maximum(finite_f0, EPS))
        f0_stats = _summary(log_f0)
        names.extend(f"log_f0_{name}{suffix}" for name in ("mean", "std", "p10", "p50", "p90", "final", "slope", "delta"))
        values.extend(f0_stats)
        names.append(f"voiced_fraction{suffix}")
        values.append(float(len(finite_f0) / count))

    prefix_frame_len = frame_len
    prefix_frames = _frames(prefix, prefix_frame_len, hop_len)
    prefix_rms = np.sqrt(np.mean(prefix_frames**2, axis=1) + EPS)
    prefix_energy = 20.0 * np.log10(prefix_rms + EPS)
    reference = float(np.percentile(prefix_energy, 75))
    quiet_threshold = max(-55.0, reference - 22.0)
    active = energy_db > quiet_threshold
    transitions = np.count_nonzero(active[1:] != active[:-1]) if len(active) > 1 else 0
    names.extend([
        "trailing_quiet_s",
        "active_fraction_1500ms",
        "activity_transitions_1500ms",
        "recent_energy_minus_prefix_p75",
        "prefix_energy_iqr",
        "prefix_duration_s",
    ])
    values.extend([
        _trailing_below(energy_db, quiet_threshold, hop_s),
        float(np.mean(active)),
        float(transitions),
        float(np.mean(energy_db[-min(5, len(energy_db)) :]) - reference),
        float(np.percentile(prefix_energy, 75) - np.percentile(prefix_energy, 25)),
        float(len(prefix) / sr),
    ])
    return values, names


def context_features(row: dict[str, str], previous: Iterable[dict[str, str]]) -> tuple[list[float], list[str]]:
    """Past-only conversational context available when this pause begins."""

    pause_start = float(row["pause_start"])
    pause_index = int(row["pause_index"])
    previous = list(previous)
    if any(float(p["pause_end"]) > pause_start for p in previous):
        raise ValueError("Pause rows are not chronological; refusing to use future context")
    prior_durations = [float(p["pause_end"]) - float(p["pause_start"]) for p in previous]
    last_end = float(previous[-1]["pause_end"]) if previous else 0.0
    speech_run = max(0.0, pause_start - last_end)
    values = [
        float(pause_index),
        math.log1p(pause_index),
        pause_start,
        math.log1p(pause_start),
        speech_run,
        math.log1p(speech_run),
        float(np.mean(prior_durations)) if prior_durations else 0.0,
        float(np.max(prior_durations)) if prior_durations else 0.0,
        float(np.sum(prior_durations)) if prior_durations else 0.0,
    ]
    names = [
        "pause_index",
        "log_pause_index",
        "elapsed_s",
        "log_elapsed_s",
        "preceding_speech_run_s",
        "log_preceding_speech_run_s",
        "prior_pause_mean_s",
        "prior_pause_max_s",
        "prior_pause_total_s",
    ]
    return values, names


def extract_rows(data_dir: str | os.PathLike[str], require_labels: bool = False):
    """Return ``(rows, X, y, feature_names)`` for one language folder."""

    data_dir = Path(data_dir)
    with (data_dir / "labels.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    history: dict[str, list[dict[str, str]]] = defaultdict(list)
    matrix: list[list[float]] = []
    labels: list[int] = []
    feature_names: list[str] | None = None

    for row in rows:
        prefix, sr = read_prefix(data_dir / row["audio_file"], float(row["pause_start"]))
        audio_values, audio_names = audio_features(prefix, sr)
        context_values, context_names = context_features(row, history[row["turn_id"]])
        names = context_names + audio_names
        if feature_names is None:
            feature_names = names
        elif feature_names != names:
            raise RuntimeError("Feature schema changed between rows")
        matrix.append(context_values + audio_values)
        if require_labels:
            if "label" not in row or not row["label"]:
                raise ValueError("labels.csv does not contain training labels")
            labels.append(1 if row["label"] == "eot" else 0)
        history[row["turn_id"]].append(row)

    y = np.asarray(labels, dtype=np.int8) if labels else None
    return rows, np.asarray(matrix, dtype=np.float32), y, feature_names or []

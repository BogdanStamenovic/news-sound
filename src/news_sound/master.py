"""Loudness targets per kind, and measurement."""
from __future__ import annotations

import numpy as np
import pyloudnorm as pyln
from scipy import signal

from .dsp import SR, db, limiter, normalize_peak, stereo

TARGETS = {  # kind -> (mode, value)
    "theme": ("lufs", -16.0),
    "bed": ("lufs", -24.0),
    "sfx": ("peak", -3.0),
}


def true_peak_db(x: np.ndarray) -> float:
    up = signal.resample_poly(stereo(x), 4, 1, axis=0)
    return round(float(20 * np.log10(np.abs(up).max() + 1e-12)), 2)


def lufs(x: np.ndarray) -> float | None:
    xs = stereo(x)
    if len(xs) < int(0.41 * SR):
        return None  # gated integrated loudness needs >= 400 ms
    v = pyln.Meter(SR).integrated_loudness(xs.astype(np.float64))
    return None if not np.isfinite(v) else round(float(v), 2)


def master(x: np.ndarray, kind: str) -> np.ndarray:
    mode, val = TARGETS[kind]
    xs = stereo(x).astype(np.float32)
    if mode == "peak":
        return normalize_peak(xs, val)
    ceiling = -1.0 if kind == "theme" else -3.0
    for _ in range(4):  # gain, limit, re-measure: limiting lowers loudness, so iterate
        cur = lufs(xs)
        if cur is None:
            return normalize_peak(xs, ceiling)
        xs = xs * db(val - cur)
        xs = limiter(xs, ceiling - 0.3)
        if abs((lufs(xs) or val) - val) < 0.3:
            break
    return xs


def measure(x: np.ndarray) -> dict:
    return {"lufs_i": lufs(x), "true_peak_dbfs": true_peak_db(x), "duration_s": round(len(x) / SR, 3)}

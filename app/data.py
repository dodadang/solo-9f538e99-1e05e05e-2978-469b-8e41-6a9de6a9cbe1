"""Deterministic, built-in vibration samples and feature extraction.

Signals are synthesised (no external data files) for three bearing-quality
states: normal, imbalance and looseness.  Feature extraction is plain NumPy
FFT / statistics so that the whole experiment is reproducible from a seed.
"""
from __future__ import annotations

import numpy as np

FS = 1000  # Hz
WINDOW = 500  # samples, 0.5 s
FEATURE_DIM = 20
CLASS_NAMES = ("normal", "imbalance", "looseness")


def _signal(rng: np.random.Generator, cls: int) -> np.ndarray:
    t = np.arange(WINDOW, dtype=np.float64) / FS
    # Common shaft fundamental + a small third harmonic.
    base = np.sin(2 * np.pi * 50.0 * t) + 0.25 * np.sin(2 * np.pi * 150.0 * t)

    if cls == 0:  # normal: low vibration, mostly noise
        sig = 0.35 * base + 0.035 * rng.standard_normal(WINDOW)
    elif cls == 1:  # imbalance: strong 2x shaft harmonic
        sig = (
            0.45 * base
            + 0.65 * np.sin(2 * np.pi * 100.0 * t + 0.4)
            + 0.15 * np.sin(2 * np.pi * 250.0 * t)
            + 0.06 * rng.standard_normal(WINDOW)
        )
    else:  # looseness: periodic impacts plus broadband ringing
        sig = 0.30 * base + 0.05 * rng.standard_normal(WINDOW)
        period = 0.055  # ~18 impacts / s
        for onset in np.arange(0.02, 0.5, period):
            i = int(onset * FS)
            n = min(WINDOW - i, 90)
            if n <= 0:
                break
            decay = np.exp(-np.arange(n) / 16.0)
            sig[i : i + n] += 1.4 * decay * np.sin(2 * np.pi * 420.0 * np.arange(n) / FS)
    return sig


def _features(sig: np.ndarray) -> np.ndarray:
    rms = np.sqrt(np.mean(sig**2))
    peak = np.max(np.abs(sig))
    crest = peak / (rms + 1e-12)
    centred = sig - np.mean(sig)
    kurt = np.mean(centred**4) / (np.mean(centred**2) ** 2 + 1e-12)

    spec = np.abs(np.fft.rfft(sig * np.hanning(WINDOW))) ** 2
    bands = np.array_split(np.arange(spec.size), 16)
    band_energy = np.array([np.sum(spec[b]) for b in bands], dtype=np.float64)

    feats = np.concatenate(
        ([rms, peak, crest, kurt], np.log1p(band_energy))
    )
    return feats.astype(np.float64)


def make_dataset(seed: int = 20261206, per_class: int = 20, batch_per_class: int = 12):
    """Return (X_all, y_all, X_batch, y_batch) with deterministic contents."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for cls in range(len(CLASS_NAMES)):
        for _ in range(per_class):
            xs.append(_features(_signal(rng, cls)))
            ys.append(cls)
    X = np.stack(xs).astype(np.float64)
    y = np.asarray(ys, dtype=np.int64)

    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std < 1e-12] = 1.0
    X = (X - mean) / std

    # Fixed stratified evaluation/training batch used by the gradient check.
    idx = [cls * per_class + j for cls in range(len(CLASS_NAMES)) for j in range(batch_per_class)]
    Xb = X[idx]
    yb = y[idx]
    return X, y, Xb, yb


X_ALL, Y_ALL, X_BATCH, Y_BATCH = make_dataset()
N_BATCH, N_FEATURES = X_BATCH.shape
N_CLASSES = len(CLASS_NAMES)

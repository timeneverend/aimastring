from __future__ import annotations

import numpy as np
from scipy.signal import butter, lfilter, resample_poly, sosfilt, sosfiltfilt

from mastercli.metering.analyzer import measure_lufs_and_true_peak
from mastercli.schemas.recipe import (
    BusCompParams,
    EqBand,
    EqParams,
    ImagerParams,
    LimiterParams,
    PreStageParams,
    SaturationParams,
)


def _db_to_lin(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def _biquad_coeffs(band: EqBand, sr: int) -> tuple[np.ndarray, np.ndarray]:
    f0 = np.clip(band.freq_hz, 20.0, 0.45 * sr)
    w0 = 2.0 * np.pi * f0 / sr
    cos_w = np.cos(w0)
    sin_w = np.sin(w0)
    q = max(0.2, band.q)
    alpha = sin_w / (2.0 * q)
    A = 10.0 ** (band.gain_db / 40.0)

    if band.type == "bell":
        b0, b1, b2 = 1 + alpha * A, -2 * cos_w, 1 - alpha * A
        a0, a1, a2 = 1 + alpha / A, -2 * cos_w, 1 - alpha / A
    elif band.type == "low_shelf":
        sq = 2 * np.sqrt(A) * alpha
        b0 = A * ((A + 1) - (A - 1) * cos_w + sq)
        b1 = 2 * A * ((A - 1) - (A + 1) * cos_w)
        b2 = A * ((A + 1) - (A - 1) * cos_w - sq)
        a0 = (A + 1) + (A - 1) * cos_w + sq
        a1 = -2 * ((A - 1) + (A + 1) * cos_w)
        a2 = (A + 1) + (A - 1) * cos_w - sq
    elif band.type == "high_shelf":
        sq = 2 * np.sqrt(A) * alpha
        b0 = A * ((A + 1) + (A - 1) * cos_w + sq)
        b1 = -2 * A * ((A - 1) + (A + 1) * cos_w)
        b2 = A * ((A + 1) + (A - 1) * cos_w - sq)
        a0 = (A + 1) - (A - 1) * cos_w + sq
        a1 = 2 * ((A - 1) - (A + 1) * cos_w)
        a2 = (A + 1) - (A - 1) * cos_w - sq
    elif band.type == "low_cut":
        b0, b1, b2 = (1 + cos_w) / 2, -(1 + cos_w), (1 + cos_w) / 2
        a0, a1, a2 = 1 + alpha, -2 * cos_w, 1 - alpha
    else:  # high_cut
        b0, b1, b2 = (1 - cos_w) / 2, 1 - cos_w, (1 - cos_w) / 2
        a0, a1, a2 = 1 + alpha, -2 * cos_w, 1 - alpha

    return np.array([b0, b1, b2]) / a0, np.array([1.0, a1 / a0, a2 / a0])


# Preserve legacy imports and filter coefficient helper.
from .core_upgrade import (PreStageProcessor, EqProcessor, BusCompProcessor, SaturationProcessor, ImagerProcessor, LimiterProcessor)

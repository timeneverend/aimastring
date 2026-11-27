from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np

from mastercli.io.loader import load_audio
from mastercli.schemas.analysis import SpectrumBands
from mastercli.schemas.compat import dump_model

BAND_DEFS: dict[str, tuple[float, float]] = {
    "sub_20_60": (20.0, 60.0),
    "bass_60_150": (60.0, 150.0),
    "low_mid_150_400": (150.0, 400.0),
    "mid_400_1k": (400.0, 1000.0),
    "upper_mid_1k_3k": (1000.0, 3000.0),
    "presence_3k_6k": (3000.0, 6000.0),
    "brilliance_6k_12k": (6000.0, 12000.0),
    "air_12k_20k": (12000.0, 20000.0),
}


def compute_band_spectrum_rel_mean(audio: np.ndarray, sr: int) -> dict[str, float]:
    """Compute the 8-band mean-relative FFT power spectrum (dB) matching analysis.v1."""
    mono = 0.5 * (audio[:, 0] + audio[:, 1])
    n_fft = 16384
    step = n_fft // 2
    window = np.hanning(n_fft)
    psd = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    count = 0
    for start in range(0, max(1, len(mono) - n_fft + 1), step):
        seg = mono[start : start + n_fft]
        if len(seg) < n_fft:
            seg = np.pad(seg, (0, n_fft - len(seg)))
        mag = np.abs(np.fft.rfft(seg * window)) ** 2
        psd += mag
        count += 1
    psd /= max(1, count)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    db_spec = 10.0 * np.log10(psd + 1e-18)

    raw_bands: dict[str, float] = {}
    for band_name, (lo, hi) in BAND_DEFS.items():
        mask = (freqs >= lo) & (freqs < min(hi, sr * 0.49))
        raw_bands[band_name] = float(np.mean(db_spec[mask])) if np.any(mask) else -90.0

    mean_db = float(np.mean(list(raw_bands.values())))
    return {k: round(v - mean_db, 2) for k, v in raw_bands.items()}


def compute_reference_delta_from_arrays(
    mix_audio: np.ndarray,
    mix_sr: int,
    ref_audio: np.ndarray,
    ref_sr: int,
) -> dict[str, float]:
    """Compute 8-band spectral delta (reference minus mix, in dB).

    Positive values indicate the reference has more relative energy in that band
    (suggesting a boost on the mix); negative values indicate the mix has more
    relative energy than the reference (suggesting a cut).
    """
    mix_bands = compute_band_spectrum_rel_mean(mix_audio, mix_sr)
    ref_bands = compute_band_spectrum_rel_mean(ref_audio, ref_sr)
    return {band: round(ref_bands[band] - mix_bands[band], 2) for band in BAND_DEFS}


def compute_reference_delta_from_spectrum(
    mix_spectrum: SpectrumBands | Mapping[str, float],
    ref_path: str | Path,
) -> dict[str, float]:
    """Compute 8-band spectral delta (reference minus mix) using a precomputed mix spectrum."""
    mix_dict = dump_model(mix_spectrum) if isinstance(mix_spectrum, SpectrumBands) else dict(mix_spectrum)
    ref_loaded = load_audio(ref_path)
    ref_bands = compute_band_spectrum_rel_mean(ref_loaded.data, ref_loaded.sample_rate)
    return {band: round(ref_bands[band] - float(mix_dict[band]), 2) for band in BAND_DEFS}


def compute_reference_delta(mix_path: str | Path, ref_path: str | Path) -> dict[str, float]:
    """Load mix and reference audio files and return their 8-band spectral delta (ref - mix, dB)."""
    mix_loaded = load_audio(mix_path)
    ref_loaded = load_audio(ref_path)
    return compute_reference_delta_from_arrays(
        mix_loaded.data,
        mix_loaded.sample_rate,
        ref_loaded.data,
        ref_loaded.sample_rate,
    )

from __future__ import annotations

from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from mastercli.schemas.recipe import ExportSettings
from mastercli.metering.precision import true_peak_linear

try:
    import soundfile as sf
except ImportError:
    sf = None

try:
    import soxr
except ImportError:
    soxr = None


def _apply_fades(audio: np.ndarray, sr: int, fade_in_ms: float, fade_out_ms: float) -> np.ndarray:
    out = audio.copy()
    n = out.shape[0]
    fi = min(int(sr * fade_in_ms / 1000.0), n // 4)
    fo = min(int(sr * fade_out_ms / 1000.0), n // 4)
    if fi > 1:
        out[:fi] *= np.linspace(0.0, 1.0, fi)[:, None]
    if fo > 1:
        out[-fo:] *= np.linspace(1.0, 0.0, fo)[:, None]
    return out


def _resample(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr:
        return audio
    if soxr is not None:
        return soxr.resample(audio, src_sr, dst_sr, quality="VHQ")
    g = gcd(src_sr, dst_sr)
    return resample_poly(audio, dst_sr // g, src_sr // g, axis=0)


def _apply_tpdf_dither_16bit(audio: np.ndarray) -> np.ndarray:
    lsb = 1.0 / 32768.0
    rng = np.random.default_rng(42)
    noise = (rng.random(audio.shape) - rng.random(audio.shape)) * lsb
    return np.clip(audio + noise, -1.0, 1.0)


def export_audio(audio: np.ndarray, src_sr: int, out_path: str | Path, settings: ExportSettings, *, ceiling_dbtp: float | None = None) -> Path:
    """Apply fades, optional SRC, optional 16-bit TPDF dither, and write lossless audio."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    processed = _resample(audio, src_sr, settings.sample_rate_hz)
    processed = _apply_fades(processed, settings.sample_rate_hz, settings.fade_in_ms, settings.fade_out_ms)

    if not np.isfinite(processed).all():
        raise ValueError("Non-finite export audio")
    if ceiling_dbtp is not None:
        ceiling = 10**(ceiling_dbtp/20)
        peak = true_peak_linear(processed)
        if peak > ceiling * .999:
            processed *= ceiling * .999 / peak
    elif np.max(np.abs(processed)) > 1.0:
        raise ValueError("Export would clip; attenuate first")
    if settings.bit_depth == 16 and settings.dither == "tpdf":
        processed = _apply_tpdf_dither_16bit(processed)

    if np.max(np.abs(processed)) > 1.0:
        raise ValueError("Export would clip")

    if p.suffix.lower() not in (".wav", ".flac", ".aiff", ".aif"):
        raise ValueError("Unsupported export file extension")
    if sf is not None:
        ext = p.suffix.lower()
        if ext == ".flac":
            flac_subtype = "PCM_16" if settings.bit_depth == 16 else "PCM_24"
            sf.write(str(p), processed, settings.sample_rate_hz, subtype=flac_subtype, format="FLAC")
        else:
            subtype_map = {16: "PCM_16", 24: "PCM_24", 32: "FLOAT"}
            sf.write(str(p), processed, settings.sample_rate_hz, subtype=subtype_map[settings.bit_depth])
    else:
        if settings.bit_depth == 16:
            wavfile.write(str(p), settings.sample_rate_hz, (processed * 32767.0).astype(np.int16))
        else:
            wavfile.write(str(p), settings.sample_rate_hz, processed.astype(np.float32))
    return p

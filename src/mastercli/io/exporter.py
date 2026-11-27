from __future__ import annotations

from dataclasses import dataclass
from math import gcd
import os
from pathlib import Path
import tempfile

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from mastercli.io.loader import load_audio
from mastercli.metering.precision import db as _lin_to_db, measure_lufs_and_true_peak, true_peak_linear
from mastercli.schemas.recipe import ExportSettings

try:
    import soundfile as sf
except ImportError:
    sf = None

try:
    import soxr
except ImportError:
    soxr = None


@dataclass
class ExportVerification:
    output_path: Path
    post_dsp_true_peak_dbtp: float
    post_src_true_peak_dbtp: float
    exported_true_peak_dbtp: float
    exported_sample_peak_dbfs: float
    exported_integrated_lufs: float
    export_trim_applied_db: float
    sample_rate_hz: int
    bit_depth: int
    hard_clipped_samples: int
    all_finite: bool
    verified_audio: np.ndarray | None = None
    verified_loudness: dict[str, float] | None = None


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
        return audio.copy()
    if soxr is not None:
        return np.asarray(soxr.resample(audio, src_sr, dst_sr, quality="VHQ"), dtype=np.float64)
    g = gcd(src_sr, dst_sr)
    return np.asarray(resample_poly(audio, dst_sr // g, src_sr // g, axis=0), dtype=np.float64)


def _tpdf_dither_noise_16bit(shape: tuple[int, ...], seed: int = 42) -> np.ndarray:
    lsb = 1.0 / 32768.0
    rng = np.random.default_rng(seed)
    return (rng.random(shape) - rng.random(shape)) * lsb


def _apply_tpdf_dither_16bit(audio: np.ndarray) -> np.ndarray:
    noise = _tpdf_dither_noise_16bit(audio.shape)
    out = audio + noise
    peak = float(np.max(np.abs(out)))
    if peak > 0.999969:
        out *= 0.999969 / peak
    return out


def _write_audio_file(target_path: Path, processed: np.ndarray, settings: ExportSettings) -> None:
    ext = target_path.suffix.lower()
    if sf is not None:
        if ext == ".flac":
            flac_subtype = "PCM_16" if settings.bit_depth == 16 else "PCM_24"
            sf.write(str(target_path), processed, settings.sample_rate_hz, subtype=flac_subtype, format="FLAC")
        else:
            subtype_map = {16: "PCM_16", 24: "PCM_24", 32: "FLOAT"}
            sf.write(str(target_path), processed, settings.sample_rate_hz, subtype=subtype_map[settings.bit_depth])
    else:
        if settings.bit_depth == 16:
            wavfile.write(str(target_path), settings.sample_rate_hz, np.round(processed * 32767.0).astype(np.int16))
        else:
            wavfile.write(str(target_path), settings.sample_rate_hz, processed.astype(np.float32))


def export_audio_with_report(
    audio: np.ndarray,
    src_sr: int,
    out_path: str | Path,
    settings: ExportSettings,
    *,
    ceiling_dbtp: float | None = None,
    known_post_dsp_tp_lin: float | None = None,
) -> tuple[Path, ExportVerification]:
    """Apply SRC, fades, optional 16-bit TPDF dither, atomic write, and 3-stage True-Peak verification."""
    p = Path(out_path)
    if p.suffix.lower() not in (".wav", ".flac", ".aiff", ".aif"):
        raise ValueError("Unsupported export file extension")
    if audio.ndim != 2 or audio.shape[1] not in (1, 2) or len(audio) == 0 or not np.isfinite(audio).all():
        raise ValueError("Non-finite or invalid export audio")

    p.parent.mkdir(parents=True, exist_ok=True)

    # 1. Verify True Peak right after DSP processing
    post_dsp_tp_lin = float(known_post_dsp_tp_lin) if known_post_dsp_tp_lin is not None else true_peak_linear(audio, 4)
    post_dsp_tp_dbtp = round(float(_lin_to_db(post_dsp_tp_lin)), 2)

    # 2. Resample and verify True Peak right after SRC (reuse post_dsp True Peak when sample rate is unchanged)
    if src_sr == settings.sample_rate_hz:
        resampled = audio
        post_src_tp_lin = post_dsp_tp_lin
        post_src_tp_dbtp = post_dsp_tp_dbtp
    else:
        resampled = _resample(audio, src_sr, settings.sample_rate_hz)
        if not np.isfinite(resampled).all():
            raise ValueError("Non-finite audio after sample-rate conversion")
        post_src_tp_lin = true_peak_linear(resampled, 4)
        post_src_tp_dbtp = round(float(_lin_to_db(post_src_tp_lin)), 2)

    faded = _apply_fades(resampled, settings.sample_rate_hz, settings.fade_in_ms, settings.fade_out_ms)
    if not np.isfinite(faded).all():
        raise ValueError("Non-finite export audio")

    export_trim_db = 0.0
    processed = faded

    if ceiling_dbtp is not None:
        ceiling_lin = float(10.0 ** (ceiling_dbtp / 20.0))
        quant_margin = (3.0 / 32768.0) if settings.bit_depth == 16 else (4.0 / 8388608.0)
        safe_ceiling_lin = max(1e-6, ceiling_lin * 0.9985 - quant_margin)
        # Fades only attenuate endpoints, so if post_src_tp_lin is already <= safe_ceiling_lin no rescan is needed
        peak_before = post_src_tp_lin if post_src_tp_lin <= safe_ceiling_lin else true_peak_linear(processed, 4)
        if peak_before > safe_ceiling_lin:
            scale = safe_ceiling_lin / peak_before
            processed = processed * scale
            export_trim_db += float(_lin_to_db(scale))
    elif float(np.max(np.abs(processed))) > 1.0:
        raise ValueError("Export would clip; attenuate first")

    if settings.bit_depth == 16 and settings.dither == "tpdf":
        processed = _apply_tpdf_dither_16bit(processed)
        if ceiling_dbtp is not None:
            ceiling_lin = float(10.0 ** (ceiling_dbtp / 20.0))
            tp_after_dither = true_peak_linear(processed, 4)
            if tp_after_dither > ceiling_lin * 0.999:
                scale = (ceiling_lin * 0.9985) / tp_after_dither
                processed *= scale
                export_trim_db += float(_lin_to_db(scale))

    if float(np.max(np.abs(processed))) > 1.0:
        raise ValueError("Export would clip")

    # 3. Atomic write via unique temporary file + post-export verification
    tmp_file: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=str(p.parent),
            prefix=f".{p.stem}_tmp_",
            suffix=p.suffix,
            delete=False,
        ) as handle:
            tmp_file = Path(handle.name)

        _write_audio_file(tmp_file, processed, settings)
        verified_loaded = load_audio(tmp_file)
        from mastercli.metering.precision import measure_loudness_detailed
        det_metrics = measure_loudness_detailed(verified_loaded.data, verified_loaded.sample_rate)
        verified_metrics = {k: round(float(v), 2) for k, v in det_metrics.items()}
        exported_tp_lin = float(10.0 ** (det_metrics["true_peak_dbtp"] / 20.0)) if det_metrics["true_peak_dbtp"] > -119.0 else 0.0

        # If quantized PCM reconstruction still nudged above ceiling, apply exact micro-trim once
        if ceiling_dbtp is not None:
            ceiling_lin = float(10.0 ** (ceiling_dbtp / 20.0))
            if exported_tp_lin > ceiling_lin * 1.0005:
                micro_scale = (ceiling_lin * 0.9975) / exported_tp_lin
                processed = faded * float(10.0 ** (export_trim_db / 20.0)) * micro_scale
                export_trim_db += float(_lin_to_db(micro_scale))
                if settings.bit_depth == 16 and settings.dither == "tpdf":
                    processed = _apply_tpdf_dither_16bit(processed)
                _write_audio_file(tmp_file, processed, settings)
                verified_loaded = load_audio(tmp_file)
                verified_metrics = measure_lufs_and_true_peak(verified_loaded.data, verified_loaded.sample_rate)

        os.replace(str(tmp_file), str(p))
        tmp_file = None
    finally:
        if tmp_file is not None:
            tmp_file.unlink(missing_ok=True)

    hard_clipped = int(np.sum(np.abs(verified_loaded.data) >= 0.9999))
    report = ExportVerification(
        output_path=p,
        post_dsp_true_peak_dbtp=post_dsp_tp_dbtp,
        post_src_true_peak_dbtp=post_src_tp_dbtp,
        exported_true_peak_dbtp=float(verified_metrics["true_peak_dbtp"]),
        exported_sample_peak_dbfs=float(verified_metrics["sample_peak_dbfs"]),
        exported_integrated_lufs=float(verified_metrics["integrated_lufs"]),
        export_trim_applied_db=round(export_trim_db, 3),
        sample_rate_hz=verified_loaded.sample_rate,
        bit_depth=settings.bit_depth,
        hard_clipped_samples=hard_clipped,
        all_finite=bool(np.isfinite(verified_loaded.data).all()),
        verified_audio=verified_loaded.data,
        verified_loudness=dict(verified_metrics),
    )
    return p, report


def export_audio(
    audio: np.ndarray,
    src_sr: int,
    out_path: str | Path,
    settings: ExportSettings,
    *,
    ceiling_dbtp: float | None = None,
) -> Path:
    """Apply fades, optional SRC, optional 16-bit TPDF dither, and write lossless audio."""
    out, _ = export_audio_with_report(audio, src_sr, out_path, settings, ceiling_dbtp=ceiling_dbtp)
    return out

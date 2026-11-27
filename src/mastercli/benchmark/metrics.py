"""Quantitative audio DSP quality and artifact measurement functions."""
from __future__ import annotations

import time
import tracemalloc
from typing import Any, Callable

import numpy as np

from mastercli.core.optimizer import compute_transient_index_db


def _safe_db(val: float, floor: float = -180.0) -> float:
    return float(max(floor, 20.0 * np.log10(max(float(val), 10.0 ** (floor / 20.0)))))


def measure_execution_profile(fn: Callable[[], np.ndarray]) -> dict[str, Any]:
    """Execute `fn` while measuring wall-clock CPU time (ms) and peak Python/NumPy allocation (MB)."""
    tracemalloc.start()
    t0 = time.perf_counter()
    out = fn()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {
        "output": out,
        "processing_time_ms": round(elapsed_ms, 3),
        "peak_memory_mb": round(peak_bytes / (1024.0 * 1024.0), 3),
    }


def measure_dc_offset(audio: np.ndarray) -> float:
    arr = np.asarray(audio, dtype=np.float64)
    return float(np.max(np.abs(np.mean(arr, axis=0)))) if len(arr) else 0.0


def measure_noise_floor_dbfs(audio: np.ndarray) -> float:
    arr = np.asarray(audio, dtype=np.float64)
    if len(arr) == 0:
        return -180.0
    rms = float(np.sqrt(np.mean(arr * arr)))
    return round(_safe_db(rms), 2)


def measure_stereo_reconstruction_error_db(ref: np.ndarray, test: np.ndarray) -> float:
    diff = np.asarray(test, dtype=np.float64) - np.asarray(ref, dtype=np.float64)
    rms_diff = float(np.sqrt(np.mean(diff * diff))) if len(diff) else 0.0
    return round(_safe_db(rms_diff), 2)


def measure_frequency_response_at_tones(
    processor_fn: Callable[[np.ndarray, int], np.ndarray],
    sr: int,
    freqs_hz: list[float],
    expected_gains_db: list[float],
    amp_dbfs: float = -20.0,
) -> dict[str, Any]:
    """Measure steady-state sinusoidal magnitude response error across `freqs_hz`."""
    from .signals import generate_sine

    errors_db: list[float] = []
    per_freq: dict[str, float] = {}
    for f0, exp_db in zip(freqs_hz, expected_gains_db):
        if f0 >= 0.46 * sr:
            continue
        dur = 1.6 if f0 < 100.0 else 0.45
        x = generate_sine(freq_hz=f0, duration_sec=dur, sr=sr, amp_dbfs=amp_dbfs, taper_ms=5.0)
        y = processor_fn(x, sr)
        trim = max(64, len(x) // 4)
        rms_x = float(np.sqrt(np.mean(x[trim:-trim, 0] ** 2)))
        rms_y = float(np.sqrt(np.mean(y[trim:-trim, 0] ** 2)))
        meas_db = _safe_db(rms_y / max(rms_x, 1e-18))
        err = meas_db - float(exp_db)
        errors_db.append(abs(err))
        per_freq[f"{f0:g}_hz_err_db"] = round(err, 4)

    return {
        "max_abs_error_db": round(max(errors_db, default=0.0), 4),
        "per_frequency_errors_db": per_freq,
    }


def measure_thd_plus_n(audio: np.ndarray, sr: int, fund_hz: float) -> dict[str, float]:
    """Compute THD+N and harmonic-only THD (dB relative to fundamental) on steady-state interior."""
    arr = np.asarray(audio, dtype=np.float64)
    ch = arr[:, 0] if arr.ndim == 2 else arr
    trim = min(len(ch) // 6, max(128, round(0.05 * sr)))
    seg = ch[trim:-trim] if len(ch) > 3 * trim else ch
    n = len(seg)
    win = np.blackman(n)
    spec = np.abs(np.fft.rfft(seg * win)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    bw = max(25.0, 4.0 * sr / max(1, n))

    fund_mask = np.abs(freqs - fund_hz) <= bw
    dc_mask = freqs <= max(10.0, 1.5 * sr / max(1, n))
    fund_pow = float(np.sum(spec[fund_mask]))
    if fund_pow <= 1e-30:
        return {"thd_plus_n_db": 0.0, "thd_harmonics_db": -180.0}

    harm_mask = np.zeros_like(fund_mask)
    for k in range(2, 12):
        hf = k * fund_hz
        if hf < 0.495 * sr:
            harm_mask |= np.abs(freqs - hf) <= bw

    rem_mask = ~(fund_mask | dc_mask)
    thdn_pow = float(np.sum(spec[rem_mask]))
    harm_pow = float(np.sum(spec[harm_mask & (~fund_mask)]))
    return {
        "thd_plus_n_db": round(10.0 * np.log10(max(thdn_pow, 1e-30) / fund_pow), 2),
        "thd_harmonics_db": round(10.0 * np.log10(max(harm_pow, 1e-30) / fund_pow), 2),
    }


def measure_alias_energy_db(audio: np.ndarray, sr: int, fund_hz: float) -> float:
    """Measure non-harmonic aliased energy (dB relative to fundamental) for a high-frequency test tone."""
    arr = np.asarray(audio, dtype=np.float64)
    ch = arr[:, 0] if arr.ndim == 2 else arr
    trim = min(len(ch) // 6, max(128, round(0.05 * sr)))
    seg = ch[trim:-trim] if len(ch) > 3 * trim else ch
    n = len(seg)
    win = np.blackman(n)
    spec = np.abs(np.fft.rfft(seg * win)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    bw = max(35.0, 5.0 * sr / max(1, n))

    fund_mask = np.abs(freqs - fund_hz) <= bw
    fund_pow = float(np.sum(spec[fund_mask]))
    if fund_pow <= 1e-30:
        return -180.0

    # Exclude DC and any un-aliased in-band integer harmonics < Nyquist
    legit_mask = freqs <= 15.0
    for k in range(1, 10):
        if k * fund_hz < 0.5 * sr:
            legit_mask |= np.abs(freqs - k * fund_hz) <= bw

    alias_pow = float(np.sum(spec[~legit_mask]))
    return round(10.0 * np.log10(max(alias_pow, 1e-30) / fund_pow), 2)


def measure_imd_smpte_db(audio: np.ndarray, sr: int, f_low_hz: float = 60.0, f_high_hz: float = 7000.0) -> float:
    """Measure SMPTE intermodulation sidebands (`f_high +/- k * f_low`, k=1..4) relative to `f_high`."""
    arr = np.asarray(audio, dtype=np.float64)
    ch = arr[:, 0] if arr.ndim == 2 else arr
    trim = min(len(ch) // 6, max(128, round(0.05 * sr)))
    seg = ch[trim:-trim] if len(ch) > 3 * trim else ch
    n = len(seg)
    win = np.blackman(n)
    spec = np.abs(np.fft.rfft(seg * win)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    bw = max(12.0, 3.5 * sr / max(1, n))

    hi_pow = float(np.sum(spec[np.abs(freqs - f_high_hz) <= bw]))
    if hi_pow <= 1e-30:
        return -180.0

    sb_mask = np.zeros_like(freqs, dtype=bool)
    for k in range(1, 5):
        for sign in (-1.0, 1.0):
            fc = f_high_hz + sign * k * f_low_hz
            if 20.0 < fc < 0.49 * sr:
                sb_mask |= np.abs(freqs - fc) <= bw
    sb_pow = float(np.sum(spec[sb_mask]))
    return round(10.0 * np.log10(max(sb_pow, 1e-30) / hi_pow), 2)


def measure_impulse_phase_and_latency(x_imp: np.ndarray, y_imp: np.ndarray, sr: int) -> dict[str, float]:
    """Measure peak sample latency, pre/post symmetry ratio, and passband group delay spread (ms)."""
    in_idx = int(np.argmax(np.abs(x_imp[:, 0])))
    out_idx = int(np.argmax(np.abs(y_imp[:, 0])))
    latency_samples = out_idx - in_idx

    span = min(in_idx, len(y_imp) - out_idx - 1, 2048)
    if span > 4:
        pre = y_imp[out_idx - span : out_idx, 0][::-1]
        post = y_imp[out_idx + 1 : out_idx + 1 + span, 0]
        sym_err = float(np.max(np.abs(pre - post)))
        pre_energy_db = _safe_db(float(np.sqrt(np.mean(pre * pre))))
    else:
        sym_err = 0.0
        pre_energy_db = -180.0

    # Group delay estimate across 100 Hz .. 10 kHz from unwrapped phase of centered impulse response
    h = y_imp[:, 0]
    H = np.fft.rfft(h)
    freqs = np.fft.rfftfreq(len(h), d=1.0 / sr)
    # Compensate linear phase slope of impulse position `out_idx`
    H_centered = H * np.exp(1j * 2.0 * np.pi * freqs * (out_idx / float(sr)))
    phase = np.unwrap(np.angle(H_centered))
    df = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
    gd_sec = -np.gradient(phase, 2.0 * np.pi * df)
    mask = (freqs >= 120.0) & (freqs <= min(10000.0, 0.40 * sr))
    gd_spread_ms = float(np.percentile(gd_sec[mask], 95) - np.percentile(gd_sec[mask], 5)) * 1000.0 if np.any(mask) else 0.0

    return {
        "latency_samples": float(latency_samples),
        "symmetry_max_abs_diff": round(sym_err, 8),
        "pre_ringing_rms_dbfs": round(pre_energy_db, 2),
        "group_delay_spread_ms": round(max(0.0, gd_spread_ms), 4),
    }


def measure_transient_deviation_db(ref: np.ndarray, test: np.ndarray, sr: int) -> float:
    return round(compute_transient_index_db(test, sr) - compute_transient_index_db(ref, sr), 2)

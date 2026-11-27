"""Precision linear-phase polyphase oversampling for nonlinear mastering DSP and True-Peak metering."""
from __future__ import annotations

from functools import lru_cache
import time
import tracemalloc
from typing import Any

import numpy as np
from scipy.signal import firwin, freqz, upfirdn

OVERSAMPLING_VERSION = "polyphase_kaiser_v2"

# Maximum 1x frames per chunk so peak oversampled allocation stays bounded (~32-64 MB) on long tracks.
DEFAULT_CHUNK_FRAMES_1X = 262144


@lru_cache(maxsize=16)
def design_oversampling_fir(
    factor: int,
    *,
    half_len_1x: int | None = None,
    beta: float = 9.0,
    cutoff_nyq_ratio: float = 0.954,
) -> tuple[np.ndarray, int]:
    """Design a cached odd-length symmetric Kaiser-windowed sinc FIR for integer oversampling.

    With default `half_len_1x=64`, `beta=8.6`, and `cutoff_nyq_ratio=0.9575`:
    - Passband ripple < 0.003 dB up to 0.915 * Nyquist (20.18 kHz @ 44.1 kHz, 21.96 kHz @ 48 kHz).
    - Stopband attenuation > 86 dB from 1.00 * Nyquist upward, preventing alias foldback into [0, 20 kHz].
    - Exact integer group delay `delay = half_len_1x * factor` (zero net latency after centered trim).
    """
    fac = int(factor)
    if fac < 1:
        raise ValueError(f"Oversampling factor must be >= 1, got {factor}")
    if fac == 1:
        return np.array([1.0], dtype=np.float64), 0

    if half_len_1x is None:
        half_len_1x = 48 if fac >= 16 else 64
    h_1x = max(8, int(half_len_1x))
    delay_os = h_1x * fac
    numtaps = 2 * delay_os + 1
    eff_cutoff_ratio = 0.942 if fac >= 16 and cutoff_nyq_ratio > 0.945 else cutoff_nyq_ratio
    cutoff = float(np.clip(eff_cutoff_ratio, 0.70, 0.99)) / float(fac)
    h = firwin(numtaps, cutoff=cutoff, window=("kaiser", float(beta)), scale=True).astype(np.float64)
    return h, h_1x


_OS_FFT_N = 16384


@lru_cache(maxsize=16)
def _polyphase_rfft_banks(
    factor: int,
    half_len_1x: int | None,
    beta: float,
    nfft: int = _OS_FFT_N,
) -> tuple[np.ndarray, np.ndarray, int]:
    fac = int(factor)
    h, h_1x = design_oversampling_fir(fac, half_len_1x=half_len_1x, beta=beta)
    h_up = h * float(fac)
    # Contiguous row-major shape: (fac, nfft // 2 + 1) for fast C-order axis=-1 FFTs
    up_rows = np.ascontiguousarray(np.vstack([np.fft.rfft(h_up[p::fac], nfft) for p in range(fac)]))
    dn_rows = np.ascontiguousarray(
        np.vstack([np.fft.rfft(h[0::fac] if p == 0 else np.r_[0.0, h[(fac - p) :: fac]], nfft) for p in range(fac)])
    )
    return up_rows, dn_rows, h_1x


def oversample_up(
    x: np.ndarray,
    factor: int,
    *,
    half_len_1x: int | None = None,
    beta: float = 9.0,
) -> np.ndarray:
    """Upsample `(N, C)` or `(N,)` float64 signal by `factor` with zero net delay and low boundary error."""
    arr = np.asarray(x, dtype=np.float64)
    fac = int(factor)
    if fac <= 1 or len(arr) == 0:
        return arr.copy()

    h, h_1x = design_oversampling_fir(fac, half_len_1x=half_len_1x, beta=beta)
    n = arr.shape[0]
    if n >= 16384 and n > h_1x:
        up_rows, _, _ = _polyphase_rfft_banks(fac, h_1x, float(beta), _OS_FFT_N)
        is_1d = arr.ndim == 1
        arr2d = arr[:, None] if is_1d else arr
        ch = arr2d.shape[1]
        work_T = np.pad(np.ascontiguousarray(arr2d.T, dtype=np.float64), [(0, 0), (h_1x, h_1x)], mode="reflect")
        overlap = 2 * h_1x
        step = _OS_FFT_N - overlap
        out = np.empty((n * fac, ch), dtype=np.float64)
        pos = 0
        while pos < n:
            valid = min(step, n - pos)
            seg_T = work_T[:, pos : pos + valid + overlap]
            X = np.fft.rfft(seg_T, _OS_FFT_N, axis=-1)
            prod = (X[:, None, :] * up_rows[None, :, :]).reshape(ch * fac, -1)
            # Y has shape (ch, fac, valid) -> transpose to (valid, fac, ch) -> reshape (valid * fac, ch)
            Y = np.fft.irfft(prod, _OS_FFT_N, axis=-1)[:, overlap : overlap + valid].reshape(ch, fac, valid)
            out[(pos * fac) : ((pos + valid) * fac)] = np.transpose(Y, (2, 1, 0)).reshape(valid * fac, ch)
            pos += valid
        return out[:, 0] if is_1d else out

    h_up = h * float(fac)
    # Symmetric edge reflection (when n > 1) prevents artificial step discontinuities at boundaries
    pad = min(h_1x, n - 1) if n > 1 else 0
    if pad > 0:
        pad_width = [(pad, pad)] + [(0, 0)] * (arr.ndim - 1)
        work = np.pad(arr, pad_width, mode="reflect")
    else:
        work = arr

    full = upfirdn(h_up, work, up=fac, down=1, axis=0)
    start = (h_1x + pad) * fac
    return np.ascontiguousarray(full[start : start + n * fac], dtype=np.float64)


def oversample_down(
    y_up: np.ndarray,
    factor: int,
    target_len: int | None = None,
    *,
    half_len_1x: int | None = None,
    beta: float = 9.0,
) -> np.ndarray:
    """Downsample `(N * factor, C)` or `(N * factor,)` float64 signal by `factor` with anti-aliasing FIR."""
    arr = np.asarray(y_up, dtype=np.float64)
    fac = int(factor)
    if fac <= 1 or len(arr) == 0:
        return arr[:target_len].copy() if target_len is not None else arr.copy()

    h, h_1x = design_oversampling_fir(fac, half_len_1x=half_len_1x, beta=beta)
    n_out = target_len if target_len is not None else (arr.shape[0] // fac)
    if n_out == 0:
        return arr[:0].copy()

    if n_out >= 16384 and n_out > h_1x and arr.shape[0] >= n_out * fac:
        _, dn_rows, _ = _polyphase_rfft_banks(fac, h_1x, float(beta), _OS_FFT_N)
        is_1d = arr.ndim == 1
        arr2d = arr[:, None] if is_1d else arr
        ch = arr2d.shape[1]
        pad_os = h_1x * fac
        # work_T has shape (ch, N_os + 2*pad_os)
        work_T = np.pad(np.ascontiguousarray(arr2d.T, dtype=np.float64), [(0, 0), (pad_os, pad_os)], mode="reflect")
        overlap = 2 * h_1x
        step = _OS_FFT_N - overlap
        out = np.empty((n_out, ch), dtype=np.float64)
        pos = 0
        while pos < n_out:
            valid = min(step, n_out - pos)
            seg_1x = valid + overlap
            # Reshape (ch, seg_1x, fac) -> transpose (ch, fac, seg_1x) -> contiguous (ch * fac, seg_1x)
            seg_cf = np.ascontiguousarray(
                work_T[:, (pos * fac) : ((pos + seg_1x) * fac)]
                .reshape(ch, seg_1x, fac)
                .transpose(0, 2, 1)
                .reshape(ch * fac, seg_1x)
            )
            X_os = np.fft.rfft(seg_cf, _OS_FFT_N, axis=-1).reshape(ch, fac, -1)
            acc = np.sum(X_os * dn_rows[None, :, :], axis=1)
            Y_dn = np.fft.irfft(acc, _OS_FFT_N, axis=-1)[:, overlap : overlap + valid]
            out[pos : pos + valid] = Y_dn.T
            pos += valid
        return out[:, 0] if is_1d else out

    pad_os = min(h_1x * fac, arr.shape[0] - 1) if arr.shape[0] > 1 else 0
    # Ensure pad_os is an exact multiple of `fac` so polyphase phase alignment stays exact
    pad_1x = pad_os // fac
    pad_os = pad_1x * fac
    if pad_os > 0:
        pad_width = [(pad_os, pad_os)] + [(0, 0)] * (arr.ndim - 1)
        work = np.pad(arr, pad_width, mode="reflect")
    else:
        work = arr

    full = upfirdn(h, work, up=1, down=fac, axis=0)
    start = h_1x + pad_1x
    return np.ascontiguousarray(full[start : start + n_out], dtype=np.float64)


def apply_oversampled_chunked(
    x: np.ndarray,
    factor: int,
    nonlinear_fn,
    *,
    chunk_frames_1x: int = DEFAULT_CHUNK_FRAMES_1X,
    half_len_1x: int | None = None,
    beta: float = 9.0,
) -> np.ndarray:
    """Apply a memoryless or local oversampled nonlinearity in overlap-save chunks for bounded RAM."""
    arr = np.asarray(x, dtype=np.float64)
    fac = int(factor)
    n = arr.shape[0]
    if fac <= 1 or n == 0:
        return nonlinear_fn(arr.copy())

    _, h_1x = design_oversampling_fir(fac, half_len_1x=half_len_1x, beta=beta)
    if n <= chunk_frames_1x:
        up = oversample_up(arr, fac, half_len_1x=h_1x, beta=beta)
        proc = nonlinear_fn(up)
        return oversample_down(proc, fac, target_len=n, half_len_1x=h_1x, beta=beta)

    halo = 2 * h_1x + 8
    out = np.empty_like(arr, dtype=np.float64)
    pos = 0
    while pos < n:
        end = min(n, pos + chunk_frames_1x)
        ext_lo = max(0, pos - halo)
        ext_hi = min(n, end + halo)
        seg = arr[ext_lo:ext_hi]
        up_seg = oversample_up(seg, fac, half_len_1x=h_1x, beta=beta)
        proc_seg = nonlinear_fn(up_seg)
        down_seg = oversample_down(proc_seg, fac, target_len=len(seg), half_len_1x=h_1x, beta=beta)
        trim_lo = pos - ext_lo
        trim_hi = trim_lo + (end - pos)
        out[pos:end] = down_seg[trim_lo:trim_hi]
        pos = end
    return out


def evaluate_oversampling_profile(sr: int = 48000, factor: int = 4) -> dict[str, Any]:
    """Quantitatively audit passband ripple, 20 kHz droop, stopband attenuation, alias suppression, latency, CPU & RAM."""
    h, h_1x = design_oversampling_fir(factor)
    w, resp = freqz(h, worN=16384, fs=sr * factor)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(resp), 1e-15))

    pass_top_hz = min(20000.0, 0.453 * sr)
    pass_mask = w <= pass_top_hz
    stop_mask = w >= (0.5 * sr)

    passband_ripple_db = float(np.max(np.abs(mag_db[pass_mask]))) if np.any(pass_mask) else 0.0
    stopband_atten_db = float(-np.max(mag_db[stop_mask])) if np.any(stop_mask) else 0.0

    # Round-trip 20 kHz droop & impulse latency check
    dur = 1.0
    n = int(sr * dur)
    t = np.arange(n) / sr
    f_hi = min(20000.0, 0.4535 * sr)
    tone_hi = np.column_stack([0.25 * np.sin(2.0 * np.pi * f_hi * t)] * 2)

    tracemalloc.start()
    t0 = time.perf_counter()
    rt_hi = apply_oversampled_chunked(tone_hi, factor, lambda u: u)
    cpu_ms = (time.perf_counter() - t0) * 1000.0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    margin = min(2048, n // 6)
    rms_in = float(np.sqrt(np.mean(tone_hi[margin:-margin] ** 2)))
    rms_out = float(np.sqrt(np.mean(rt_hi[margin:-margin] ** 2)))
    roundtrip_droop_db = float(20.0 * np.log10(max(rms_out, 1e-18) / max(rms_in, 1e-18)))
    interior_err_db = float(
        20.0 * np.log10(max(float(np.max(np.abs(rt_hi[margin:-margin] - tone_hi[margin:-margin]))), 1e-15))
    )

    imp = np.zeros((4096, 2), dtype=np.float64)
    imp[2048] = 1.0
    imp_rt = apply_oversampled_chunked(imp, factor, lambda u: u)
    latency_samples = int(np.argmax(np.abs(imp_rt[:, 0])) - 2048)

    # High-frequency tanh saturation alias suppression test (f0 = 0.365 * sr -> 3*f0 = 1.095 * sr -> alias at 0.095 * sr)
    f_al = 0.365 * sr
    f_fold = abs(3.0 * f_al - sr)
    s_al = np.column_stack([0.5 * np.sin(2.0 * np.pi * f_al * t)] * 2)
    drive = 10.0 ** (9.0 / 20.0)
    sat_rt = apply_oversampled_chunked(s_al, factor, lambda u: np.tanh(u * drive) / drive)
    win = np.hanning(n - 2 * margin)
    spec = np.abs(np.fft.rfft(sat_rt[margin:-margin, 0] * win)) / (0.5 * np.sum(win))
    freqs = np.fft.rfftfreq(len(win), 1.0 / sr)
    fund_amp = float(np.max(spec[np.abs(freqs - f_al) < 80.0]))
    alias_amp = float(np.max(spec[np.abs(freqs - f_fold) < 80.0]))
    alias_rel_db = float(20.0 * np.log10(max(alias_amp, 1e-15) / max(fund_amp, 1e-15)))

    return {
        "version": OVERSAMPLING_VERSION,
        "sample_rate_hz": sr,
        "factor": factor,
        "num_taps": len(h),
        "half_len_1x": h_1x,
        "passband_ripple_db": round(passband_ripple_db, 5),
        "roundtrip_high_freq_hz": round(f_hi, 1),
        "roundtrip_droop_db": round(roundtrip_droop_db, 5),
        "stopband_attenuation_db": round(stopband_atten_db, 2),
        "alias_3rd_harmonic_rel_db": round(alias_rel_db, 2),
        "net_latency_samples": latency_samples,
        "unity_reconstruction_err_dbfs": round(interior_err_db, 2),
        "cpu_ms_per_sec_stereo": round(cpu_ms, 2),
        "peak_memory_mb": round(peak_bytes / (1024.0 * 1024.0), 3),
    }

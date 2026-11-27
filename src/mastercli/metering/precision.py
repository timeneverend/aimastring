"""Stereo/mono ITU-R BS.1770-5 / EBU Tech 3341 & 3342 loudness and True-Peak metering."""
from __future__ import annotations

from functools import lru_cache
import numpy as np
from scipy.signal import firwin, lfilter, upfirdn

FLOOR = -120.0
METERING_VERSION = "bs1770_5_tech3342_v2"
_TP_FFT_N = 32768


@lru_cache(maxsize=8)
def _tp_fir(factor: int) -> tuple[np.ndarray, int]:
    fac = int(factor)
    # Nyquist-L Kaiser-windowed sinc interpolator (64 taps/phase, 5.3x longer than BS.1770-5 Annex 2):
    # Flat (<0.0003 dB) past 0.95 * Nyquist, and phase 0 is exact identity (sinc(k) = delta[k]).
    h_1x = 32
    h = firwin(2 * h_1x * fac + 1, cutoff=1.0 / fac, window=("kaiser", 8.5), scale=False).astype(np.float64)
    h /= float(np.sum(h))
    return h * float(fac), h_1x


@lru_cache(maxsize=8)
def _tp_poly_rfft(factor: int, nfft: int = _TP_FFT_N) -> tuple[np.ndarray, int]:
    fac = int(factor)
    h_up, h_1x = _tp_fir(fac)
    # Phase p=0 is exact 1x sample identity (already captured by `sample_pk`); only p=1..fac-1 need FFT!
    rows = np.ascontiguousarray(np.vstack([np.fft.rfft(h_up[p::fac], nfft) for p in range(1, fac)]))
    return rows, h_1x


def _tp_upsample(seg: np.ndarray, factor: int) -> np.ndarray:
    fac = int(factor)
    h_up, h_1x = _tp_fir(fac)
    n = seg.shape[0]
    pad = min(h_1x, n - 1) if n > 1 else 0
    work = np.pad(seg, [(pad, pad)] + [(0, 0)] * (seg.ndim - 1), mode="reflect") if pad > 0 else seg
    full = upfirdn(h_up, work, up=fac, down=1, axis=0)
    start = (h_1x + pad) * fac
    return full[start : start + n * fac]


def db(x):
    return 20.0 * np.log10(np.maximum(x, 1e-12))


def k_weight(audio: np.ndarray, sr: int) -> np.ndarray:
    """Apply Stage 1 high-shelf + Stage 2 RLB high-pass K-weighting filter (De Man analytical parameterization)."""
    if sr < 8000:
        raise ValueError("Sample rate must be at least 8000 Hz")
    k = np.tan(np.pi * 1681.974450955533 / sr)
    q = 0.7071752369554196
    vh = 10.0 ** (3.999843853973347 / 20.0)
    vb = vh ** 0.499666774155
    a = 1.0 + k / q + k * k
    y = lfilter(
        [(vh + vb * k / q + k * k) / a, 2.0 * (k * k - vh) / a, (vh - vb * k / q + k * k) / a],
        [1.0, 2.0 * (k * k - 1.0) / a, (1.0 - k / q + k * k) / a],
        audio,
        axis=0,
    )
    k2 = np.tan(np.pi * 38.13547087602444 / sr)
    q2 = 0.5003270373238773
    a2 = 1.0 + k2 / q2 + k2 * k2
    return lfilter(
        [1.0, -2.0, 1.0],
        [1.0, 2.0 * (k2 * k2 - 1.0) / a2, (1.0 - k2 / q2 + k2 * k2) / a2],
        y,
        axis=0,
    )


def window_energy(power: np.ndarray, sr: int, seconds: float, hop: float) -> np.ndarray:
    n = max(1, round(sr * seconds))
    step = max(1, round(sr * hop))
    if len(power) < n:
        return np.array([power.sum() / n], dtype=np.float64)  # explicit zero-padding convention for short clips
    starts = np.arange(0, len(power) - n + 1, step)
    cumulative = np.r_[0.0, np.cumsum(power, dtype=np.float64)]
    return np.maximum(0.0, (cumulative[starts + n] - cumulative[starts]) / n)


def energy_lufs(x):
    return np.maximum(FLOOR, -0.691 + 10.0 * np.log10(np.maximum(x, 1e-15)))


def integrated_loudness(audio: np.ndarray, sr: int) -> float:
    kw = k_weight(audio, sr)
    power = np.sum(kw * kw, axis=1)
    e = window_energy(power, sr, 0.4, 0.1)
    abs_gated = e[energy_lufs(e) >= -70.0]
    if not len(abs_gated):
        return FLOOR
    gated = abs_gated[abs_gated >= abs_gated.mean() * 0.1]
    return float(energy_lufs(gated.mean())) if len(gated) else FLOOR


def true_peak_linear(audio: np.ndarray, factor: int = 4) -> float:
    """Measure inter-sample True Peak via precision linear-phase polyphase FIR in L2-cached overlap-save blocks."""
    arr = np.asarray(audio, dtype=np.float64)
    if len(arr) == 0:
        return 0.0
    sample_pk = float(np.max(np.abs(arr)))
    if sample_pk <= 0.0 or factor <= 1:
        return sample_pk

    n = arr.shape[0]
    if n <= 32768:
        return float(max(sample_pk, float(np.max(np.abs(_tp_upsample(arr, factor))))))

    arr2d = arr[:, None] if arr.ndim == 1 else arr
    fac = int(factor)
    n_inter = fac - 1
    ch = arr2d.shape[1]
    h_rows, h_1x = _tp_poly_rfft(fac, _TP_FFT_N)
    # Transpose once to (C, N + 2*h_1x) so all slices are contiguous along axis=-1 in L2/L3 cache
    work_T = np.pad(np.ascontiguousarray(arr2d.T, dtype=np.float64), [(0, 0), (h_1x, h_1x)], mode="reflect")
    overlap = 2 * h_1x
    step = _TP_FFT_N - overlap
    best_pk = sample_pk
    pos = 0
    while pos < n:
        valid = min(step, n - pos)
        seg_T = work_T[:, pos : pos + valid + overlap]
        X = np.fft.rfft(seg_T, _TP_FFT_N, axis=-1)
        prod = (X[:, None, :] * h_rows[None, :, :]).reshape(ch * n_inter, -1)
        Y = np.fft.irfft(prod, _TP_FFT_N, axis=-1)[:, overlap : overlap + valid]
        cand = max(float(Y.max()), -float(Y.min()))
        if cand > best_pk:
            best_pk = cand
        pos += valid
    return float(best_pk)


def measure_loudness_detailed(
    audio: np.ndarray,
    sr: int,
    *,
    known_true_peak_lin: float | None = None,
    precomputed_kw_power: np.ndarray | None = None,
) -> dict[str, float]:
    """High-precision unrounded loudness, LRA (100 ms step per EBU Tech 3342), and True-Peak metrics."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] not in (1, 2) or not len(arr) or not np.isfinite(arr).all():
        raise ValueError("Expected finite nonempty mono/stereo audio")

    if precomputed_kw_power is not None:
        power = precomputed_kw_power
    else:
        kw = k_weight(arr, sr)
        power = np.sum(kw * kw, axis=1)

    # Momentary (400 ms window, 100 ms hop = 75% overlap, 10 Hz update rate)
    e = window_energy(power, sr, 0.4, 0.1)
    abs_gated = e[energy_lufs(e) >= -70.0]
    gated = abs_gated[abs_gated >= abs_gated.mean() * 0.1] if len(abs_gated) else abs_gated
    integrated = float(energy_lufs(gated.mean())) if len(gated) else FLOOR

    # Short-Term (3.0 s window, 100 ms hop = 10 Hz update rate per EBU Tech 3341 & EBU Tech 3342)
    st = window_energy(power, sr, 3.0, 0.1)
    st_abs = st[energy_lufs(st) >= -70.0]
    st_gated = st_abs[st_abs >= st_abs.mean() * 0.01] if len(st_abs) else st_abs
    lra = (
        float(np.diff(np.percentile(energy_lufs(st_gated), [10.0, 95.0]))[0])
        if len(st_gated) > 1 and len(arr) >= 3 * sr
        else 0.0
    )

    peak_lin = float(np.max(np.abs(arr)))
    peak = float(db(peak_lin)) if peak_lin > 1e-12 else FLOOR
    tp_lin = float(known_true_peak_lin) if known_true_peak_lin is not None else true_peak_linear(arr, 4)
    tp_db = float(db(tp_lin)) if tp_lin > 1e-12 else FLOOR
    rms_lin = float(np.sqrt(np.mean(arr * arr)))
    rms = float(db(rms_lin)) if rms_lin > 1e-12 else FLOOR

    return {
        "integrated_lufs": integrated,
        "short_term_max_lufs": float(np.max(energy_lufs(st))),
        "momentary_max_lufs": float(np.max(energy_lufs(e))),
        "lra_lu": max(0.0, lra),
        "sample_peak_dbfs": peak,
        "true_peak_dbtp": tp_db,
        "crest_factor_db": max(0.0, peak - rms) if rms_lin > 1e-12 else 0.0,
    }


def measure_lufs_and_true_peak(
    audio: np.ndarray,
    sr: int,
    *,
    known_true_peak_lin: float | None = None,
    precomputed_kw_power: np.ndarray | None = None,
) -> dict[str, float]:
    detailed = measure_loudness_detailed(
        audio,
        sr,
        known_true_peak_lin=known_true_peak_lin,
        precomputed_kw_power=precomputed_kw_power,
    )
    return {k: round(float(v), 2) for k, v in detailed.items()}

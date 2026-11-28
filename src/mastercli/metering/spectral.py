from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import butter, sosfilt

from mastercli.metering.precision import FLOOR, energy_lufs, k_weight, window_energy
from mastercli.schemas.intelligence import (
    BandEnergyStats,
    BandStereoMetrics,
    LoudnessDistribution,
    ResonanceIndicator,
    SpectralIntelligence,
    ThirdOctaveBandValue,
    TransientAnalysis,
)

ISO_31_BANDS_HZ: list[float] = [
    20.0,
    25.0,
    31.5,
    40.0,
    50.0,
    63.0,
    80.0,
    100.0,
    125.0,
    160.0,
    200.0,
    250.0,
    315.0,
    400.0,
    500.0,
    630.0,
    800.0,
    1000.0,
    1250.0,
    1600.0,
    2000.0,
    2500.0,
    3150.0,
    4000.0,
    5000.0,
    6300.0,
    8000.0,
    10000.0,
    12500.0,
    16000.0,
    20000.0,
]

BROAD_8_BANDS: dict[str, tuple[float, float]] = {
    "sub_20_60": (20.0, 60.0),
    "bass_60_150": (60.0, 150.0),
    "low_mid_150_400": (150.0, 400.0),
    "mid_400_1k": (400.0, 1000.0),
    "upper_mid_1k_3k": (1000.0, 3000.0),
    "presence_3k_6k": (3000.0, 6000.0),
    "brilliance_6k_12k": (6000.0, 12000.0),
    "air_12k_20k": (12000.0, 20000.0),
}

STEREO_5_BANDS: list[tuple[str, float, float]] = [
    ("sub_20_90", 20.0, 90.0),
    ("bass_90_250", 90.0, 250.0),
    ("mid_250_2k", 250.0, 2000.0),
    ("presence_2k_8k", 2000.0, 8000.0),
    ("air_8k_20k", 8000.0, 20000.0),
]


def _p_dbfs(power: float | np.ndarray) -> float | np.ndarray:
    return np.maximum(FLOOR, 10.0 * np.log10(np.maximum(power, 1e-15)))


def compute_loudness_distribution(
    audio: np.ndarray,
    sr: int,
    loud_metrics: dict[str, float],
    *,
    precomputed_kw_power: np.ndarray | None = None,
) -> LoudnessDistribution:
    """Compute gated loudness percentiles, PLR, PSR, and short-window crest distribution."""
    if precomputed_kw_power is not None:
        power = precomputed_kw_power
    else:
        kw = k_weight(audio, sr)
        power = np.sum(kw * kw, axis=1)

    mom_e = window_energy(power, sr, 0.4, 0.1)
    mom_lufs = energy_lufs(mom_e)
    active_mask = mom_lufs > -65.0
    active_ratio = round(float(np.mean(active_mask)), 3) if len(mom_lufs) else 0.0

    mom_active = mom_lufs[active_mask] if np.any(active_mask) else mom_lufs
    st_e = window_energy(power, sr, 3.0, 0.5)
    st_lufs = energy_lufs(st_e)
    st_active = st_lufs[st_lufs > -65.0]
    if len(st_active) == 0:
        st_active = st_lufs

    st_pcts = np.percentile(st_active, [10, 25, 50, 75, 90, 95])
    mom_pcts = np.percentile(mom_active, [50, 95])

    # Local 400ms crest factor distribution across active windows
    win_n = max(4, round(0.4 * sr))
    n_win = max(1, len(audio) // win_n)
    if len(audio) >= win_n:
        trimmed = audio[: n_win * win_n].reshape(n_win, win_n, audio.shape[1])
        w_peak = np.max(np.abs(trimmed), axis=(1, 2))
        w_rms = np.sqrt(np.mean(trimmed * trimmed, axis=(1, 2)))
        valid_w = w_rms > 1e-5
        if np.any(valid_w):
            w_crest = np.maximum(0.0, 20.0 * np.log10(np.maximum(w_peak[valid_w], 1e-12) / w_rms[valid_w]))
            c_p10, c_p50, c_p90 = [float(v) for v in np.percentile(w_crest, [10, 50, 90])]
        else:
            c_p10 = c_p50 = c_p90 = 0.0
    else:
        c_p10 = c_p50 = c_p90 = float(loud_metrics["crest_factor_db"])

    integrated = float(loud_metrics["integrated_lufs"])
    tp = float(loud_metrics["true_peak_dbtp"])
    st_max = float(loud_metrics["short_term_max_lufs"])
    plr = 0.0 if integrated <= -119.0 else round(tp - integrated, 2)
    psr = 0.0 if st_max <= -119.0 else round(tp - st_max, 2)

    return LoudnessDistribution(
        plr_db=plr,
        psr_db=psr,
        short_term_p10_lufs=round(float(st_pcts[0]), 2),
        short_term_p25_lufs=round(float(st_pcts[1]), 2),
        short_term_p50_lufs=round(float(st_pcts[2]), 2),
        short_term_p75_lufs=round(float(st_pcts[3]), 2),
        short_term_p90_lufs=round(float(st_pcts[4]), 2),
        short_term_p95_lufs=round(float(st_pcts[5]), 2),
        momentary_p50_lufs=round(float(mom_pcts[0]), 2),
        momentary_p95_lufs=round(float(mom_pcts[1]), 2),
        crest_p10_db=round(c_p10, 2),
        crest_p50_db=round(c_p50, 2),
        crest_p90_db=round(c_p90, 2),
        active_frame_ratio=active_ratio,
    )


def compute_band_crest_factors(audio: np.ndarray, sr: int) -> dict[str, float]:
    """Compute frequency-dependent crest factors across low (20-200 Hz), mid (200-3k Hz), and high (3k+ Hz)."""
    if len(audio) < 16 or float(np.max(np.abs(audio))) < 1e-7:
        return {"low_20_200": 0.0, "mid_200_3k": 0.0, "high_3k_20k": 0.0}

    # Bound memory on very long tracks by analyzing up to 2.5M samples (~52 s at 48 kHz) evenly strided chunks
    max_samples = int(50 * sr)
    if len(audio) > max_samples:
        chunk_len = int(5 * sr)
        starts = np.linspace(0, len(audio) - chunk_len, 10, dtype=int)
        work = np.concatenate([audio[s : s + chunk_len] for s in starts], axis=0)
    else:
        work = audio

    nyq = 0.5 * sr

    def _crest(sig: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(sig * sig)))
        if rms < 1e-7:
            return 0.0
        pk = float(np.max(np.abs(sig)))
        return round(float(max(0.0, 20.0 * np.log10(max(pk, 1e-12) / rms))), 2)

    f_lo = min(200.0, 0.40 * sr)
    sos_lo = butter(2, f_lo / nyq, btype="lowpass", output="sos")
    low = sosfilt(sos_lo, work, axis=0)

    if 3000.0 < 0.44 * sr:
        sos_mid = butter(2, [f_lo / nyq, 3000.0 / nyq], btype="bandpass", output="sos")
        sos_hi = butter(2, 3000.0 / nyq, btype="highpass", output="sos")
        mid = sosfilt(sos_mid, work, axis=0)
        high = sosfilt(sos_hi, work, axis=0)
        high_c = _crest(high)
    else:
        sos_mid = butter(2, f_lo / nyq, btype="highpass", output="sos")
        mid = sosfilt(sos_mid, work, axis=0)
        high_c = 0.0

    return {
        "low_20_200": _crest(low),
        "mid_200_3k": _crest(mid),
        "high_3k_20k": high_c,
    }


def compute_transient_analysis(
    audio: np.ndarray,
    sr: int,
    band_crests: dict[str, float] | None = None,
) -> TransientAnalysis:
    """Compute loudness-invariant transient punch, onset density (events/s), and band crests."""
    bc = band_crests if band_crests is not None else compute_band_crest_factors(audio, sr)
    arr = np.asarray(audio, dtype=np.float64)
    if len(arr) < 8 or float(np.max(np.abs(arr))) < 1e-6:
        return TransientAnalysis(
            transient_punch_db=0.0,
            transient_crest_p50_db=0.0,
            transient_density_per_sec=0.0,
            percussive_activity_ratio=0.0,
            low_band_crest_db=bc.get("low_20_200", 0.0),
            mid_band_crest_db=bc.get("mid_200_3k", 0.0),
            high_band_crest_db=bc.get("high_3k_20k", 0.0),
        )

    # Bound work buffer on very long tracks (> 60 s) using 10 deterministic 6 s slices across the track
    max_t_samples = int(60 * sr)
    if len(arr) > max_t_samples:
        c_len = int(6 * sr)
        t_starts = np.linspace(0, len(arr) - c_len, 10, dtype=int)
        arr = np.concatenate([arr[s : s + c_len] for s in t_starts], axis=0)

    sub_n = max(1, round(0.005 * sr))
    n_blocks = len(arr) // sub_n
    if n_blocks < 4:
        pk = float(np.max(np.abs(arr)))
        rms = float(np.sqrt(np.mean(arr * arr)))
        c = round(float(max(0.0, 20.0 * np.log10(max(pk, 1e-12) / max(rms, 1e-12)))), 2) if rms >= 1e-6 else 0.0
        return TransientAnalysis(
            transient_punch_db=c,
            transient_crest_p50_db=c,
            transient_density_per_sec=0.0,
            percussive_activity_ratio=0.0,
            low_band_crest_db=bc.get("low_20_200", 0.0),
            mid_band_crest_db=bc.get("mid_200_3k", 0.0),
            high_band_crest_db=bc.get("high_3k_20k", 0.0),
        )

    trimmed = arr[: n_blocks * sub_n].reshape(n_blocks, sub_n, arr.shape[1])
    fast_peak = np.max(np.abs(trimmed), axis=(1, 2))
    block_msq = np.mean(trimmed * trimmed, axis=(1, 2))
    slow_win = max(2, round(0.100 / 0.005))
    slow_rms = np.sqrt(np.maximum(0.0, uniform_filter1d(block_msq, size=slow_win, mode="nearest")))

    max_rms = float(np.max(slow_rms))
    if max_rms < 1e-6:
        return TransientAnalysis(
            transient_punch_db=0.0,
            transient_crest_p50_db=0.0,
            transient_density_per_sec=0.0,
            percussive_activity_ratio=0.0,
            low_band_crest_db=bc.get("low_20_200", 0.0),
            mid_band_crest_db=bc.get("mid_200_3k", 0.0),
            high_band_crest_db=bc.get("high_3k_20k", 0.0),
        )

    # Scale-invariant active threshold (relative to max_rms only!) so linear gain never changes results
    active = slow_rms >= (0.05 * max_rms)
    crest_db = np.maximum(0.0, 20.0 * np.log10(np.maximum(fast_peak, 1e-15) / np.maximum(slow_rms, 1e-15)))
    active_crest = crest_db[active] if np.any(active) else crest_db
    punch_p95 = round(float(np.percentile(active_crest, 95)), 2)
    punch_p50 = round(float(np.percentile(active_crest, 50)), 2)
    perc_ratio = round(float(np.mean(active_crest > 10.5)), 3)

    # Scale-invariant onset detection on 10ms log-energy frames
    hop_blocks = 2  # 10 ms
    m = (n_blocks // hop_blocks) * hop_blocks
    e_10ms = np.mean(block_msq[:m].reshape(-1, hop_blocks), axis=1)
    max_e = float(np.max(e_10ms))
    floor_e = max(1e-24, max_e * 1e-5)  # -50 dB relative floor -> strictly scale-invariant!
    log_e = 10.0 * np.log10(np.maximum(e_10ms, floor_e))
    local_bg = uniform_filter1d(log_e, size=12, mode="nearest")
    novelty = np.maximum(0.0, np.r_[0.0, np.diff(log_e)])
    prominence = log_e - local_bg

    # Refractory peak picking (min 60 ms = 6 frames apart)
    cand_idx = np.where((novelty >= 3.5) & (prominence >= 2.5) & (e_10ms >= max_e * 1e-3))[0]
    onset_count = 0
    last_idx = -100
    for idx in cand_idx:
        if idx - last_idx >= 6:
            onset_count += 1
            last_idx = int(idx)

    active_dur_sec = max(0.05, float(np.sum(active)) * 0.005)
    density = round(float(onset_count / active_dur_sec), 2)

    return TransientAnalysis(
        transient_punch_db=punch_p95,
        transient_crest_p50_db=punch_p50,
        transient_density_per_sec=density,
        percussive_activity_ratio=perc_ratio,
        low_band_crest_db=bc.get("low_20_200", 0.0),
        mid_band_crest_db=bc.get("mid_200_3k", 0.0),
        high_band_crest_db=bc.get("high_3k_20k", 0.0),
    )


def _single_sided_power_weights(n_fft: int, win_sum_sq: float) -> np.ndarray:
    n_bins = n_fft // 2 + 1
    weights = np.full(n_bins, 2.0 / (n_fft * win_sum_sq), dtype=np.float64)
    weights[0] = 1.0 / (n_fft * win_sum_sq)
    if n_fft % 2 == 0:
        weights[-1] = 1.0 / (n_fft * win_sum_sq)
    return weights


@dataclass
class UnifiedSpectrum:
    """Shared Parseval-normalized stereo, L/R, M/S, and mono-downmix spectral measurements."""

    freqs: np.ndarray
    p_left: np.ndarray
    p_right: np.ndarray
    p_stereo: np.ndarray
    p_mid: np.ndarray
    p_side: np.ndarray
    p_mono: np.ndarray
    cross_lr: np.ndarray
    n_fft: int
    sr: int
    eight_band_stereo_dbfs: dict[str, float]
    eight_band_stereo_rel_db: dict[str, float]
    eight_band_mono_dbfs: dict[str, float]
    eight_band_mono_rel_db: dict[str, float]
    eight_band_left_rel_db: dict[str, float]
    eight_band_right_rel_db: dict[str, float]
    eight_band_mid_dbfs: dict[str, float]
    eight_band_side_dbfs: dict[str, float]
    eight_band_s2m_db: dict[str, float]
    eight_band_available: dict[str, bool]


def _normalize_available_8band_rel(abs_dict: dict[str, float], avail_dict: dict[str, bool]) -> dict[str, float]:
    avail_vals = [abs_dict[b] for b in BROAD_8_BANDS if avail_dict.get(b, False)]
    if not avail_vals:
        return {b: 0.0 for b in BROAD_8_BANDS}
    max_v = max(avail_vals)
    if max_v <= -118.0:
        return {b: 0.0 for b in BROAD_8_BANDS}
    mean_v = float(np.mean(avail_vals))
    return {b: (round(abs_dict[b] - mean_v, 2) if avail_dict.get(b, False) else 0.0) for b in BROAD_8_BANDS}


def compute_unified_spectrum(
    audio: np.ndarray,
    sr: int,
    *,
    n_fft_max: int = 32768,
    max_windows: int = 128,
) -> UnifiedSpectrum:
    """Compute unified Parseval-normalized L/R/M/S/stereo/mono spectra and 8-band energy with availability."""
    arr = np.asarray(audio, dtype=np.float64)
    n_samples = len(arr)
    if arr.ndim == 1:
        L = arr
        R = arr
    else:
        L = arr[:, 0]
        R = arr[:, 1] if arr.shape[1] > 1 else arr[:, 0]

    target_hi = min(n_fft_max, max(64, 1 << int(np.floor(np.log2(max(64, n_samples))))))
    if n_samples < 64:
        target_hi = 64
    win_hi = np.hanning(target_hi)
    win_hi_sq = float(np.sum(win_hi * win_hi))
    if win_hi_sq <= 0.0:
        win_hi = np.ones(target_hi, dtype=np.float64)
        win_hi_sq = float(target_hi)
    weights_hi = _single_sided_power_weights(target_hi, win_hi_sq)
    freqs_hi = np.fft.rfftfreq(target_hi, d=1.0 / sr)

    if n_samples == 0:
        zeros = np.zeros(len(freqs_hi), dtype=np.float64)
        p_L = p_R = p_M = p_S = p_stereo = cross_LR = zeros
    elif n_samples < target_hi:
        seg_l = np.pad(L, (0, target_hi - len(L)))
        seg_r = np.pad(R, (0, target_hi - len(R)))
        xl = np.fft.rfft(seg_l * win_hi)
        xr = np.fft.rfft(seg_r * win_hi)
        xm = 0.5 * (xl + xr)
        xs = 0.5 * (xl - xr)
        p_L = (np.abs(xl) ** 2) * weights_hi
        p_R = (np.abs(xr) ** 2) * weights_hi
        p_M = (np.abs(xm) ** 2) * weights_hi
        p_S = (np.abs(xs) ** 2) * weights_hi
        cross_LR = np.real(xl * np.conj(xr)) * weights_hi
        p_stereo = 0.5 * (p_L + p_R)
    else:
        raw_step = max(1, target_hi // 2)
        n_possible = (n_samples - target_hi) // raw_step + 1
        starts_hi = (
            np.linspace(0, n_samples - target_hi, max_windows, dtype=int)
            if n_possible > max_windows
            else np.arange(0, n_samples - target_hi + 1, raw_step, dtype=int)
        )
        idx_hi = starts_hi[:, None] + np.arange(target_hi, dtype=int)[None, :]
        xl = np.fft.rfft(L[idx_hi] * win_hi[None, :], axis=1)
        xr = np.fft.rfft(R[idx_hi] * win_hi[None, :], axis=1)
        xm = 0.5 * (xl + xr)
        xs = 0.5 * (xl - xr)
        p_L = np.mean(np.abs(xl) ** 2, axis=0) * weights_hi
        p_R = np.mean(np.abs(xr) ** 2, axis=0) * weights_hi
        p_M = np.mean(np.abs(xm) ** 2, axis=0) * weights_hi
        p_S = np.mean(np.abs(xs) ** 2, axis=0) * weights_hi
        cross_LR = np.mean(np.real(xl * np.conj(xr)), axis=0) * weights_hi
        p_stereo = 0.5 * (p_L + p_R)

    nyq_limit = 0.485 * sr
    stereo_abs: dict[str, float] = {}
    mono_abs: dict[str, float] = {}
    left_abs: dict[str, float] = {}
    right_abs: dict[str, float] = {}
    mid_abs: dict[str, float] = {}
    side_abs: dict[str, float] = {}
    s2m_8: dict[str, float] = {}
    avail_8: dict[str, bool] = {}

    for bname, (lo, hi) in BROAD_8_BANDS.items():
        if lo >= nyq_limit:
            avail_8[bname] = False
            stereo_abs[bname] = mono_abs[bname] = left_abs[bname] = right_abs[bname] = mid_abs[bname] = side_abs[bname] = FLOOR
            s2m_8[bname] = 0.0
            continue
        mask = (freqs_hi >= lo) & (freqs_hi < min(hi, 0.49 * sr))
        if not np.any(mask):
            avail_8[bname] = False
            stereo_abs[bname] = mono_abs[bname] = left_abs[bname] = right_abs[bname] = mid_abs[bname] = side_abs[bname] = FLOOR
            s2m_8[bname] = 0.0
            continue
        avail_8[bname] = True
        ps_tot = float(np.sum(p_stereo[mask]))
        pl = float(np.sum(p_L[mask]))
        pr = float(np.sum(p_R[mask]))
        pm = float(np.sum(p_M[mask]))
        ps = float(np.sum(p_S[mask]))
        stereo_abs[bname] = round(float(_p_dbfs(ps_tot)), 2)
        mono_abs[bname] = round(float(_p_dbfs(pm)), 2)
        left_abs[bname] = float(_p_dbfs(pl))
        right_abs[bname] = float(_p_dbfs(pr))
        mid_abs[bname] = round(float(_p_dbfs(pm)), 2)
        side_abs[bname] = round(float(_p_dbfs(ps)), 2)
        if pm < 1e-13 and ps < 1e-13:
            s2m_8[bname] = 0.0
        else:
            s2m_8[bname] = round(float(10.0 * np.log10(max(ps, 1e-15) / max(pm, 1e-15))), 2)

    return UnifiedSpectrum(
        freqs=freqs_hi,
        p_left=p_L,
        p_right=p_R,
        p_stereo=p_stereo,
        p_mid=p_M,
        p_side=p_S,
        p_mono=p_M,
        cross_lr=cross_LR,
        n_fft=target_hi,
        sr=sr,
        eight_band_stereo_dbfs=stereo_abs,
        eight_band_stereo_rel_db=_normalize_available_8band_rel(stereo_abs, avail_8),
        eight_band_mono_dbfs=mono_abs,
        eight_band_mono_rel_db=_normalize_available_8band_rel(mono_abs, avail_8),
        eight_band_left_rel_db=_normalize_available_8band_rel(left_abs, avail_8),
        eight_band_right_rel_db=_normalize_available_8band_rel(right_abs, avail_8),
        eight_band_mid_dbfs=mid_abs,
        eight_band_side_dbfs=side_abs,
        eight_band_s2m_db=s2m_8,
        eight_band_available=avail_8,
    )


def compute_spectral_intelligence(
    audio: np.ndarray,
    sr: int,
    band_crests: dict[str, float] | None = None,
    precomputed_unified: UnifiedSpectrum | None = None,
) -> SpectralIntelligence:
    """Compute 31-band RTA, L/R & M/S spectra, frequency-dependent correlation, flux, centroid, and resonances."""
    arr = np.asarray(audio, dtype=np.float64)
    n_samples = len(arr)
    L = arr[:, 0]
    R = arr[:, 1] if arr.shape[1] > 1 else arr[:, 0]

    # 1. Reuse unified Parseval-normalized stereo/L/R/M/S power spectrum
    uni = precomputed_unified if precomputed_unified is not None else compute_unified_spectrum(arr, sr)
    target_hi = uni.n_fft
    freqs_hi = uni.freqs
    p_L = uni.p_left
    p_R = uni.p_right
    p_M = uni.p_mid
    p_S = uni.p_side
    cross_LR = uni.cross_lr
    p_stereo = uni.p_stereo

    # 2. ISO 31-Band 1/3-Octave Spectrum (distinguishing unavailable vs low-energy bands)
    nyq_limit = 0.485 * sr
    third_octave_raw: list[tuple[float, bool, float]] = []
    unavailable_hz: list[float] = []
    two_sixth = 2.0 ** (1.0 / 6.0)

    for fc in ISO_31_BANDS_HZ:
        lo = fc / two_sixth
        hi = fc * two_sixth
        if fc >= nyq_limit or lo >= nyq_limit:
            third_octave_raw.append((fc, False, FLOOR))
            unavailable_hz.append(fc)
            continue
        hi_clamped = min(hi, nyq_limit)
        mask = (freqs_hi >= lo) & (freqs_hi < hi_clamped)
        if not np.any(mask):
            # If clip is too short to place a bin inside narrow low band, mark unavailable honestly
            third_octave_raw.append((fc, False, FLOOR))
            unavailable_hz.append(fc)
            continue
        band_power = float(np.sum(p_stereo[mask]))
        third_octave_raw.append((fc, True, float(_p_dbfs(band_power))))

    avail_dbs = [db_val for _, avail, db_val in third_octave_raw if avail]
    max_avail_db = max(avail_dbs) if avail_dbs else FLOOR
    if max_avail_db <= -118.0:
        ref_mean_31 = FLOOR
    else:
        meaningful = [v for v in avail_dbs if v >= max(max_avail_db - 65.0, -115.0)]
        ref_mean_31 = float(np.mean(meaningful)) if meaningful else max_avail_db

    third_octave_models: list[ThirdOctaveBandValue] = []
    for fc, avail, abs_db in third_octave_raw:
        if not avail:
            third_octave_models.append(ThirdOctaveBandValue(freq_hz=fc, available=False, rel_db=None, abs_dbfs=None))
        else:
            rel = 0.0 if max_avail_db <= -118.0 else round(max(-80.0, abs_db - ref_mean_31), 2)
            third_octave_models.append(
                ThirdOctaveBandValue(freq_hz=fc, available=True, rel_db=rel, abs_dbfs=round(abs_db, 2))
            )

    # 3. Compact 48-point log-smoothed spectral curve (20 Hz .. min(20 kHz, 0.48*sr))
    hi_curve_max = min(20000.0, max(100.0, 0.48 * sr))
    grid_hz = np.geomspace(20.0, hi_curve_max, 48)
    psd_db_bins = 10.0 * np.log10(np.maximum(p_stereo, 1e-15))
    interp_db = np.interp(grid_hz, freqs_hi, psd_db_bins)
    smoothed_db = uniform_filter1d(interp_db, size=3, mode="nearest")
    if float(np.max(p_stereo)) < 1e-12:
        smoothed_rel = np.zeros_like(smoothed_db)
    else:
        smoothed_rel = smoothed_db - float(np.mean(smoothed_db))

    # 4. Separate L/R and M/S 8-Band Spectra (reused from unified spectrum)
    mid_8_abs = dict(uni.eight_band_mid_dbfs)
    side_8_abs = dict(uni.eight_band_side_dbfs)
    s2m_8 = dict(uni.eight_band_s2m_db)
    left_8_rel = dict(uni.eight_band_left_rel_db)
    right_8_rel = dict(uni.eight_band_right_rel_db)

    # 5. Frequency-Dependent Stereo Correlation & Mono Compatibility (5 Bands)
    band_stereo_list: list[BandStereoMetrics] = []
    for bname, lo, hi in STEREO_5_BANDS:
        if lo >= 0.485 * sr:
            band_stereo_list.append(BandStereoMetrics(band=bname, low_hz=lo, high_hz=hi, available=False))
            continue
        mask = (freqs_hi >= lo) & (freqs_hi < min(hi, 0.49 * sr))
        if not np.any(mask):
            band_stereo_list.append(BandStereoMetrics(band=bname, low_hz=lo, high_hz=hi, available=False))
            continue
        el = float(np.sum(p_L[mask]))
        er = float(np.sum(p_R[mask]))
        em = float(np.sum(p_M[mask]))
        es = float(np.sum(p_S[mask]))
        ex = float(np.sum(cross_LR[mask]))
        e_tot = 0.5 * (el + er)
        if e_tot < 1e-13:
            band_stereo_list.append(
                BandStereoMetrics(
                    band=bname,
                    low_hz=lo,
                    high_hz=hi,
                    available=True,
                    correlation=1.0,
                    mono_loss_db=0.0,
                    side_to_mid_db=0.0,
                    lr_balance_db=0.0,
                )
            )
            continue
        denom = float(np.sqrt(max(el * er, 1e-30)))
        corr = float(np.clip(ex / denom, -1.0, 1.0)) if (el > 1e-15 and er > 1e-15) else 0.0
        mono_loss = float(max(-120.0, 10.0 * np.log10(max(em, 1e-18) / max(e_tot, 1e-18))))
        s2m = float(np.clip(10.0 * np.log10(max(es, 1e-18) / max(em, 1e-18)), -60.0, 60.0))
        lr_bal = float(np.clip(10.0 * np.log10(max(el, 1e-18) / max(er, 1e-18)), -60.0, 60.0))
        band_stereo_list.append(
            BandStereoMetrics(
                band=bname,
                low_hz=lo,
                high_hz=hi,
                available=True,
                correlation=round(corr, 3),
                mono_loss_db=round(mono_loss, 2),
                side_to_mid_db=round(s2m, 2),
                lr_balance_db=round(lr_bal, 2),
            )
        )

    # 6. Spectral Centroid & Spectral Roll-off (85% and 95%)
    valid_spec_mask = (freqs_hi >= 20.0) & (freqs_hi <= min(20000.0, 0.49 * sr))
    p_valid = p_stereo[valid_spec_mask]
    f_valid = freqs_hi[valid_spec_mask]
    tot_p = float(np.sum(p_valid))
    if tot_p > 1e-13 and len(f_valid) > 0:
        centroid_hz = round(float(np.sum(f_valid * p_valid) / tot_p), 1)
        csum = np.cumsum(p_valid) / tot_p
        r85_idx = int(np.searchsorted(csum, 0.85))
        r95_idx = int(np.searchsorted(csum, 0.95))
        rolloff_85 = round(float(f_valid[min(r85_idx, len(f_valid) - 1)]), 1)
        rolloff_95 = round(float(f_valid[min(r95_idx, len(f_valid) - 1)]), 1)
    else:
        centroid_hz = 0.0
        rolloff_85 = 0.0
        rolloff_95 = 0.0

    # 7. Frame-Level STFT Pass: Spectral Flux, Band Energy Distributions, and Resonance Persistence
    n_frame = min(4096, max(64, 1 << int(np.floor(np.log2(max(64, n_samples))))))
    hop_frame = max(16, min(n_frame // 2, round(0.10 * sr)))
    win_f = np.hanning(n_frame)
    win_f_sq = max(1e-9, float(np.sum(win_f * win_f)))
    weights_f = _single_sided_power_weights(n_frame, win_f_sq)
    freqs_f = np.fft.rfftfreq(n_frame, d=1.0 / sr)

    mono_sig = 0.5 * (L + R)
    if n_samples < n_frame:
        seg = np.pad(mono_sig, (0, n_frame - len(mono_sig)))
        xf = np.fft.rfft(seg * win_f)
        frame_pow = ((np.abs(xf) ** 2) * weights_f)[None, :]
        n_frames = 1
    else:
        n_poss_f = (n_samples - n_frame) // hop_frame + 1
        starts_f = (
            np.linspace(0, n_samples - n_frame, 400, dtype=int)
            if n_poss_f > 400
            else np.arange(0, n_samples - n_frame + 1, hop_frame, dtype=int)
        )
        n_frames = len(starts_f)
        idx_f_mat = starts_f[:, None] + np.arange(n_frame, dtype=int)[None, :]
        xf_mat = np.fft.rfft(mono_sig[idx_f_mat] * win_f[None, :], axis=1)
        frame_pow = (np.abs(xf_mat) ** 2) * weights_f[None, :]

    frame_tot_e = np.sum(frame_pow, axis=1)
    max_fe = float(np.max(frame_tot_e)) if len(frame_tot_e) else 0.0
    active_frames = frame_tot_e >= max(1e-12, max_fe * 1e-4)

    # Scale-invariant spectral flux (L1 normalized per-frame spectrum difference)
    if n_frames >= 2 and np.sum(active_frames) >= 2:
        norm_spec = frame_pow / np.maximum(frame_tot_e[:, None], 1e-18)
        diffs = np.maximum(0.0, norm_spec[1:] - norm_spec[:-1])
        pair_active = active_frames[1:] & active_frames[:-1]
        flux_series = np.sum(diffs, axis=1)
        valid_flux = flux_series[pair_active] if np.any(pair_active) else flux_series
        flux_mean = round(float(np.mean(valid_flux)), 4) if len(valid_flux) else 0.0
        flux_p95 = round(float(np.percentile(valid_flux, 95)), 4) if len(valid_flux) else 0.0
    else:
        flux_mean = 0.0
        flux_p95 = 0.0

    # Band energy temporal distributions
    band_dists: dict[str, BandEnergyStats] = {}
    act_pow = frame_pow[active_frames] if np.any(active_frames) else frame_pow
    for bname, (lo, hi) in BROAD_8_BANDS.items():
        m_f = (freqs_f >= lo) & (freqs_f < min(hi, 0.49 * sr))
        if np.any(m_f) and len(act_pow) > 0:
            b_series = _p_dbfs(np.sum(act_pow[:, m_f], axis=1))
            p10, p50, p90 = [round(float(v), 2) for v in np.percentile(b_series, [10, 50, 90])]
            band_dists[bname] = BandEnergyStats(
                p10_db=p10, p50_db=p50, p90_db=p90, spread_db=round(max(0.0, p90 - p10), 2)
            )
        else:
            band_dists[bname] = BandEnergyStats(p10_db=FLOOR, p50_db=FLOOR, p90_db=FLOOR, spread_db=0.0)

    # 8. Persistent Narrowband Resonance Detection (100 Hz .. min(14 kHz, 0.45*sr))
    resonances: list[ResonanceIndicator] = []
    res_hi = min(14000.0, 0.45 * sr)
    if tot_p > 1e-11 and res_hi > 150.0 and target_hi >= 1024:
        res_mask = (freqs_hi >= 90.0) & (freqs_hi <= res_hi)
        f_res = freqs_hi[res_mask]
        db_res = 10.0 * np.log10(np.maximum(p_stereo[res_mask], 1e-18))

        if len(f_res) >= 32:
            # Constant-Q log-frequency baseline via 512-pt log grid median filter (~1/3 octave)
            log_grid = np.geomspace(float(f_res[0]), float(f_res[-1]), 512)
            log_vals = np.interp(log_grid, f_res, db_res)
            log_base = median_filter(log_vals, size=33, mode="nearest")
            base_on_bins = np.interp(f_res, log_grid, log_base)
            prom_bins = db_res - base_on_bins

            max_db_res = float(np.max(db_res))
            bin_hz = float(sr) / float(target_hi)

            # Local maxima above +7.5 dB prominence and within 40 dB of spectral peak
            is_local_max = np.zeros(len(db_res), dtype=bool)
            is_local_max[1:-1] = (db_res[1:-1] > db_res[:-2]) & (db_res[1:-1] >= db_res[2:])
            cand_bins = np.where(is_local_max & (prom_bins >= 7.5) & (db_res >= max_db_res - 40.0))[0]

            # Sort strongest prominence first, keep well-separated peaks (> 6% apart in frequency)
            cand_bins = cand_bins[np.argsort(prom_bins[cand_bins])[::-1]]
            kept_freqs: list[float] = []

            act_frame_db = 10.0 * np.log10(np.maximum(act_pow, 1e-18)) if len(act_pow) else None

            for idx_b in cand_bins:
                f0 = float(f_res[idx_b])
                if any(abs(f0 - fk) / max(fk, 1.0) < 0.06 for fk in kept_freqs):
                    continue

                peak_db = float(db_res[idx_b])
                half_power_db = peak_db - 3.01
                left_i = idx_b
                while left_i > 0 and db_res[left_i] > half_power_db:
                    left_i -= 1
                right_i = idx_b
                while right_i < len(db_res) - 1 and db_res[right_i] > half_power_db:
                    right_i += 1
                bw_hz = max(bin_hz, float(f_res[right_i] - f_res[left_i]))
                est_q = round(float(np.clip(f0 / bw_hz, 0.5, 60.0)), 2)
                if est_q < 3.5:
                    continue

                # Temporal persistence across active STFT frames
                persistence = 1.0
                if act_frame_db is not None and len(act_frame_db) >= 3:
                    f_idx = int(np.argmin(np.abs(freqs_f - f0)))
                    lo_n = max(0, f_idx - 8)
                    hi_n = min(len(freqs_f), f_idx + 9)
                    neigh_indices = [k for k in range(lo_n, hi_n) if abs(k - f_idx) >= 2]
                    if neigh_indices:
                        frame_prom = act_frame_db[:, f_idx] - np.median(act_frame_db[:, neigh_indices], axis=1)
                        persistence = float(np.mean(frame_prom >= 4.5))

                if persistence < 0.45:
                    continue

                # Channel focus (Mid vs Side at resonance bin)
                orig_bin = int(np.where(res_mask)[0][idx_b])
                pm_bin = float(p_M[orig_bin])
                ps_bin = float(p_S[orig_bin])
                if pm_bin > ps_bin * 2.5:
                    focus = "mid"
                elif ps_bin > pm_bin * 2.0:
                    focus = "side"
                else:
                    focus = "stereo"

                prom_val = round(float(prom_bins[idx_b]), 2)
                conf = round(
                    float(
                        np.clip(
                            0.35 * min(1.0, (prom_val - 6.0) / 12.0)
                            + 0.30 * min(1.0, est_q / 12.0)
                            + 0.35 * persistence,
                            0.15,
                            0.98,
                        )
                    ),
                    2,
                )
                resonances.append(
                    ResonanceIndicator(
                        freq_hz=round(f0, 1),
                        prominence_db=prom_val,
                        estimated_q=est_q,
                        persistence_ratio=round(persistence, 2),
                        confidence=conf,
                        channel_focus=focus,
                    )
                )
                kept_freqs.append(f0)
                if len(resonances) >= 5:
                    break

    bc = band_crests if band_crests is not None else compute_band_crest_factors(audio, sr)

    return SpectralIntelligence(
        third_octave_31_bands=third_octave_models,
        unavailable_bands_hz=unavailable_hz,
        smoothed_curve_hz=[round(float(f), 1) for f in grid_hz],
        smoothed_curve_rel_db=[round(float(v), 2) for v in smoothed_rel],
        left_8band_rel_db=left_8_rel,
        right_8band_rel_db=right_8_rel,
        mid_8band_dbfs=mid_8_abs,
        side_8band_dbfs=side_8_abs,
        side_to_mid_8band_db=s2m_8,
        band_stereo=band_stereo_list,
        spectral_centroid_hz=centroid_hz,
        spectral_rolloff_85_hz=rolloff_85,
        spectral_rolloff_95_hz=rolloff_95,
        spectral_flux_mean=flux_mean,
        spectral_flux_p95=flux_p95,
        band_energy_distributions=band_dists,
        band_crest_factors_db=bc,
        resonances=resonances,
    )


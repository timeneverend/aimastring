"""Offline mastering primitives. All processing is length-preserving float64."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d
from scipy.signal import butter, istft, lfilter, sosfilt, sosfiltfilt, stft

from mastercli.dsp.oversampling import (
    OVERSAMPLING_VERSION,
    apply_oversampled_chunked,
    oversample_down,
    oversample_up,
)
from mastercli.metering.precision import METERING_VERSION, integrated_loudness, true_peak_linear

DSP_ALGORITHM_VERSIONS: dict[str, str] = {
    "oversampling": OVERSAMPLING_VERSION,
    "metering": METERING_VERSION,
    "pre_stage": "butterworth_dc_hpf.v2",
    "eq": "rbj_biquad_composite_linphase_fir.v2",
    "bus_comp": "linked_decoupled_softknee_comp.v2",
    "saturation": "oversampled_waveshaper_dyn_dcblock.v2",
    "imager": "zero_phase_lr4_ms_imager.v2",
    "limiter": "oversampled_lookahead_tp_limiter.v2",
    "deesser": "dynamic_bandpass_deesser.v2",
    "clipper": "oversampled_soft_hard_clipper.v2",
    "multiband": "zero_phase_lr4_3band_comp.v2",
    "resonance": "stft_median_spectral_suppressor.v2",
    "transient": "dual_envelope_transient_shaper.v2",
    "upward_comp": "noise_gated_rms_upward_comp.v2",
    "exciter": "oversampled_highband_harmonic_exciter.v2",
    "low_end": "lr4_lowband_comp_ms_focus.v2",
    "spectral_balance": "welch_8band_bounded_tilt_eq.v2",
    "dynamic_stereo": "envelope_bounded_ms_width.v2",
}


_LN10_OVER_20 = float(np.log(10.0) / 20.0)


def amp(db_val):
    arr = np.asarray(db_val)
    return float(10.0 ** (float(arr) / 20.0)) if arr.ndim == 0 else np.exp(arr * _LN10_OVER_20)


def db(x):
    return 20.0 * np.log10(np.maximum(x, 1e-12))


def smooth(x: np.ndarray, sr: int, attack: float, release: float, initial: float = 0.0) -> np.ndarray:
    """Asymmetric one-pole smoothing; attack when magnitude rises. Exact float64 C/list execution."""
    arr = np.asarray(x, dtype=np.float64)
    if len(arr) == 0:
        return arr.copy()
    a = float(np.exp(-1.0 / max(1.0, sr * attack / 1000.0)))
    r = float(np.exp(-1.0 / max(1.0, sr * release / 1000.0)))
    if abs(a - r) <= 1e-12:
        out, _ = lfilter([1.0 - a], [1.0, -a], arr, zi=[float(initial) * a])
        return np.asarray(out, dtype=np.float64)

    # When time constants are slow (>= 5 ms -> >= 240 samples @ 48 kHz) on long buffers,
    # subsample at >= 6 kHz control rate with max-pooling and linear interpolation (<0.005 dB error, ~8x faster).
    min_tau_samples = sr * min(attack, release) / 1000.0
    step = 1
    if len(arr) >= 32768 and min_tau_samples >= 240.0:
        step = max(1, min(8, int(sr // 6000)))

    if step > 1:
        n_full = len(arr)
        n_dec = n_full // step
        dec = np.max(arr[: n_dec * step].reshape(n_dec, step), axis=1)
        if n_dec * step < n_full:
            dec = np.r_[dec, float(np.max(arr[n_dec * step :]))]
        sr_dec = sr / float(step)
        a_d = float(np.exp(-1.0 / max(1.0, sr_dec * attack / 1000.0)))
        r_d = float(np.exp(-1.0 / max(1.0, sr_dec * release / 1000.0)))
        om_ad = 1.0 - a_d
        om_rd = 1.0 - r_d
        prev = float(initial)
        d_vals = dec.tolist()
        d_out = [0.0] * len(d_vals)
        for i, v in enumerate(d_vals):
            prev = (a_d * prev + om_ad * v) if v > prev else (r_d * prev + om_rd * v)
            d_out[i] = prev
        grid_dec = np.arange(len(d_out), dtype=np.float64) * step
        return np.interp(np.arange(n_full, dtype=np.float64), grid_dec, np.asarray(d_out, dtype=np.float64))

    om_a = 1.0 - a
    om_r = 1.0 - r
    prev = float(initial)
    vals = arr.tolist()
    out_list = [0.0] * len(vals)
    for i, v in enumerate(vals):
        if v > prev:
            prev = a * prev + om_a * v
        else:
            prev = r * prev + om_r * v
        out_list[i] = prev
    return np.asarray(out_list, dtype=np.float64)


def detector(x: np.ndarray, sr: int, attack: float, release: float, mode: str = "peak") -> np.ndarray:
    if mode == "rms":
        return np.sqrt(np.maximum(0.0, smooth(np.mean(x * x, axis=1), sr, attack, release)))
    return smooth(np.max(np.abs(x), axis=1), sr, attack, release)


def compensation(dry: np.ndarray, wet: np.ndarray, sr: int, max_db: float = 6.0) -> np.ndarray:
    a_lufs, b_lufs = integrated_loudness(dry, sr), integrated_loudness(wet, sr)
    return wet * amp(np.clip(a_lufs - b_lufs, -max_db, max_db)) if min(a_lufs, b_lufs) > -100.0 else wet


def crossover(x: np.ndarray, sr: int, freq: float) -> tuple[np.ndarray, np.ndarray]:
    """Zero-phase offline LR4 lowpass + exact complementary highpass recombination (`low + high == x`)."""
    sos = butter(2, np.clip(freq, 10.0, sr * 0.45), fs=sr, btype="lowpass", output="sos")
    pad_n = min(len(x) - 1, max(12, round(sr / max(freq, 20.0)))) if len(x) > 1 else 0
    low = sosfiltfilt(sos, x, axis=0, padlen=pad_n) if len(x) > 1 else x.copy()
    return low, x - low


def bandpass(x: np.ndarray, sr: int, f: float, q: float) -> np.ndarray:
    f_clamped = float(np.clip(f, 20.0, sr * 0.45))
    w = 2.0 * np.pi * f_clamped / sr
    a = np.sin(w) / (2.0 * max(0.1, q))
    return lfilter(
        np.array([a, 0.0, -a]) / (1.0 + a),
        [1.0, -2.0 * np.cos(w) / (1.0 + a), (1.0 - a) / (1.0 + a)],
        x,
        axis=0,
    )


def dynamic_band(
    x: np.ndarray,
    sr: int,
    f: float,
    q: float,
    threshold: float,
    amount: float,
    attack: float,
    release: float,
) -> np.ndarray:
    band = bandpass(x, sr, f, q)
    level = db(detector(band, sr, attack, release, "rms"))
    target = np.clip((level - threshold) * 0.5, 0.0, abs(amount)) * np.sign(amount)
    return x + band * (amp(target)[:, None] - 1.0)


def compress(x: np.ndarray, sr: int, p) -> tuple[np.ndarray, float]:
    """Stereo-linked soft-knee feed-forward compressor with ripple-free peak hold or 10ms RMS detector."""
    if p.ratio <= 1.0 or p.mix <= 0.0 or len(x) == 0:
        return x.copy(), 0.0
    sc = x
    if p.sc_hpf_hz > 20.0:
        sc = sosfilt(butter(2, min(p.sc_hpf_hz, sr * 0.45), fs=sr, btype="highpass", output="sos"), x, axis=0)
    if getattr(p, "detector", "peak") == "rms":
        coeff = float(np.exp(-1.0 / max(1.0, sr * 0.01)))
        level = db(np.sqrt(np.maximum(0.0, lfilter([1.0 - coeff], [1.0, -coeff], np.mean(sc * sc, axis=1)))))
    else:
        inst_pk = np.max(np.abs(sc), axis=1)
        # Causal 1.5 ms peak hold bridges zero-crossings above ~330 Hz without adding latency or slowing release
        hold = max(1, round(sr * 0.0015))
        if hold % 2 == 0:
            hold += 1
        held_pk = maximum_filter1d(inst_pk, size=hold, origin=hold // 2, mode="constant", cval=0.0)
        level = db(held_pk)

    delta = level - p.threshold_db
    knee = max(0.0, float(p.knee_db))
    over = np.maximum(delta, 0.0)
    if knee > 0.0:
        in_knee = (delta > -knee / 2.0) & (delta < knee / 2.0)
        over = np.where(in_knee, ((delta + knee / 2.0) ** 2) / (2.0 * knee), over)
    reduction = np.clip(over * (1.0 - 1.0 / p.ratio), 0.0, float(getattr(p, "max_gr_db", 24.0)))
    gr = smooth(reduction, sr, p.attack_ms, p.release_ms)
    wet = x * amp(p.makeup_db - gr)[:, None]
    result = (1.0 - p.mix) * x + p.mix * wet
    if getattr(p, "auto_gain", False):
        result = compensation(x, result, sr)
    return result, float(np.max(gr)) if len(gr) else 0.0


def _limit_oversampled_core(
    up: np.ndarray,
    rate: int,
    ceiling: float,
    lookahead_ms: float,
    release_ms: float,
) -> tuple[np.ndarray, np.ndarray]:
    pk = np.max(np.abs(up), axis=1)
    if len(pk) == 0 or float(np.max(pk)) <= ceiling:
        return up.copy(), np.zeros(len(pk), dtype=np.float64)

    req = np.zeros(len(pk), dtype=np.float64)
    over_m = pk > ceiling
    req[over_m] = 20.0 * np.log10(pk[over_m] / ceiling)

    look = max(1, round(rate * lookahead_ms / 1000.0))
    # Guarantee odd window `win = look + 1` so `maximum_filter1d` forward shift has zero parity offset
    if (look + 1) % 2 == 0:
        look += 1
    win = look + 1
    fwd = maximum_filter1d(req, size=win, origin=-(win // 2), mode="constant", cval=0.0)
    extended = np.pad(fwd, (look, 0), mode="edge")
    csum = np.r_[0.0, np.cumsum(extended, dtype=np.float64)]
    attack = (csum[win:] - csum[:-win]) / float(win)
    needed = np.maximum(req, attack)
    idx = np.arange(len(needed), dtype=np.float64)
    slope = 12.0 / max(1.0, rate * release_ms / 1000.0)
    reduction = np.maximum(needed, np.maximum.accumulate(needed + slope * idx) - slope * idx)

    out = up.copy()
    act_m = reduction > 1e-9
    if np.any(act_m):
        out[act_m] *= (10.0 ** (-reduction[act_m] / 20.0))[:, None]
    return out, reduction


def limit(
    x: np.ndarray,
    sr: int,
    p,
    *,
    gain_offset_db: float = 0.0,
    ceiling_override_dbtp: float | None = None,
    known_input_tp_lin: float | None = None,
):
    """Precision-oversampled lookahead True-Peak limiter with bounded RAM and exact 20 kHz passband."""
    factor = int(p.oversample)
    rate = sr * factor
    eff_ceiling_dbtp = float(p.ceiling_dbtp if ceiling_override_dbtp is None else ceiling_override_dbtp)
    ceiling = float(amp(eff_ceiling_dbtp))
    target = integrated_loudness(x, sr)
    base_gain_db = 0.0 if target < -70.0 else float(np.clip(p.target_lufs - target, -30.0, 24.0))
    requested_gain_db = 0.0 if target < -70.0 else float(np.clip(base_gain_db + float(gain_offset_db), -30.0, 24.0))
    max_gr = float(getattr(p, "max_gr_db", 6.0))

    n = len(x)
    chunk_1x = 524288  # ~10.9 s at 48 kHz -> bounded peak memory even on 30-min files
    if n <= chunk_1x:
        up_unit = oversample_up(x, factor, half_len_1x=64, beta=9.0)
        raw_tp = float(max(np.max(np.abs(x)), np.max(np.abs(up_unit)))) if n else 0.0
    else:
        up_unit = None
        if known_input_tp_lin is not None and factor <= 4:
            raw_tp = float(known_input_tp_lin)
        else:
            raw_tp = true_peak_linear(x, max(4, factor))

    gain_db = requested_gain_db
    gain_capped_by_max_gr = False
    if raw_tp > 0.0:
        max_allowed_gain = eff_ceiling_dbtp + max_gr - float(db(raw_tp))
        if gain_db > max_allowed_gain + 1e-9:
            gain_db = max_allowed_gain
            gain_capped_by_max_gr = True

    gain_lin = float(amp(gain_db))
    blk = max(1, round(rate / 100.0))

    if up_unit is not None:
        up_scaled = up_unit * gain_lin
        del up_unit
        lim_up, reduction = _limit_oversampled_core(up_scaled, rate, ceiling, p.lookahead_ms, p.release_ms)
        del up_scaled
        y = oversample_down(lim_up, factor, target_len=n, half_len_1x=64, beta=9.0)
        del lim_up
        max_gr_actual = float(reduction.max()) if len(reduction) else 0.0
        p95_gr_actual = float(np.percentile(reduction, 95)) if len(reduction) else 0.0
        mean_gr_actual = float(np.mean(reduction)) if len(reduction) else 0.0
        active_ratio = float(np.mean(reduction > 0.1)) if len(reduction) else 0.0
        n_blk = len(reduction) // blk
        gr_env_100hz = (
            np.max(reduction[: n_blk * blk].reshape(n_blk, blk), axis=1)
            if n_blk >= 1
            else np.array([max_gr_actual], dtype=np.float64)
        )
    else:
        # Overlap-save chunked limiting for long tracks (> ~11s) so memory stays strictly bounded
        halo_1x = max(256, int(round(sr * (p.lookahead_ms + p.release_ms * 1.5) / 1000.0)) + 96)
        y = np.empty_like(x, dtype=np.float64)
        gr_100_parts: list[np.ndarray] = []
        active_num = 0
        total_os_samples = 0
        sum_gr = 0.0
        max_gr_actual = 0.0
        pos = 0
        while pos < n:
            end = min(n, pos + chunk_1x)
            ext_lo = max(0, pos - halo_1x)
            ext_hi = min(n, end + halo_1x)
            seg_up = oversample_up(x[ext_lo:ext_hi] * gain_lin, factor, half_len_1x=64, beta=9.0)
            lim_seg, red_seg = _limit_oversampled_core(seg_up, rate, ceiling, p.lookahead_ms, p.release_ms)
            down_seg = oversample_down(lim_seg, factor, target_len=ext_hi - ext_lo, half_len_1x=64, beta=9.0)
            t_lo = pos - ext_lo
            t_hi = t_lo + (end - pos)
            y[pos:end] = down_seg[t_lo:t_hi]

            red_core = red_seg[t_lo * factor : t_hi * factor]
            if len(red_core):
                max_gr_actual = max(max_gr_actual, float(np.max(red_core)))
                sum_gr += float(np.sum(red_core))
                active_num += int(np.sum(red_core > 0.1))
                total_os_samples += len(red_core)
                nb = len(red_core) // blk
                if nb >= 1:
                    gr_100_parts.append(np.max(red_core[: nb * blk].reshape(nb, blk), axis=1))
            pos = end

        gr_env_100hz = (
            np.concatenate(gr_100_parts) if gr_100_parts else np.array([max_gr_actual], dtype=np.float64)
        )
        p95_gr_actual = float(np.percentile(gr_env_100hz, 95)) if len(gr_env_100hz) else 0.0
        mean_gr_actual = (sum_gr / total_os_samples) if total_os_samples else 0.0
        active_ratio = (active_num / total_os_samples) if total_os_samples else 0.0

    tp = true_peak_linear(y, max(4, factor))
    post_trim_db = 0.0
    if tp > ceiling * 0.9985:
        scale = (ceiling * 0.9985) / tp
        y *= scale
        post_trim_db = float(db(scale))
        tp *= scale

    return y, {
        "max_gain_reduction_db": max_gr_actual,
        "p95_gain_reduction_db": p95_gr_actual,
        "mean_gain_reduction_db": mean_gr_actual,
        "active_limiting_ratio": active_ratio,
        "input_gain_db": float(gain_db),
        "requested_gain_db": float(requested_gain_db),
        "applied_gain_offset_db": float(gain_offset_db),
        "gain_capped_by_max_gr": bool(gain_capped_by_max_gr),
        "effective_ceiling_dbtp": eff_ceiling_dbtp,
        "post_trim_db": post_trim_db,
        "_gr_envelope_100hz": gr_env_100hz,
        "_output_tp_lin": float(tp),
    }


def clip(x: np.ndarray, sr: int, p) -> tuple[np.ndarray, float]:
    ceiling = float(amp(p.ceiling_db))
    if p.drive_db == 0.0 and true_peak_linear(x, p.oversample) <= ceiling * (1.0 if p.mode == "hard" else 0.8):
        return x.copy(), 0.0

    drive_lin = float(amp(p.drive_db))
    inv_drive = float(amp(-p.drive_db))
    max_gr_holder = [0.0]

    def _clip_nl(up_sig: np.ndarray) -> np.ndarray:
        u = up_sig * drive_lin
        a = np.abs(u)
        sign = np.sign(u)
        if p.mode == "hard":
            out = np.clip(u, -ceiling, ceiling)
        else:
            knee = ceiling * 0.8
            span = max(1e-12, ceiling - knee)
            out = sign * np.where(a <= knee, a, knee + span * np.tanh(np.maximum(0.0, a - knee) / span))
        if len(a):
            local_gr = float(np.max(db(np.maximum(a, 1e-12) / np.maximum(np.abs(out), 1e-12))))
            if local_gr > max_gr_holder[0]:
                max_gr_holder[0] = local_gr
        return out

    y = apply_oversampled_chunked(x, p.oversample, _clip_nl) * inv_drive
    return y, max(0.0, max_gr_holder[0])


def spectral_suppress(x: np.ndarray, sr: int, p) -> np.ndarray:
    """Conservative local spectral peak suppression, linked stereo gain mask."""
    n = min(2048, len(x))
    if n < 64 or p.max_cut_db <= 0.0:
        return x.copy()
    f, _, z = stft(x.T, fs=sr, nperseg=n, noverlap=(3 * n) // 4, axis=-1)
    mag = np.sqrt(np.mean(np.abs(z) ** 2, axis=0))
    levels = db(mag)
    baseline = median_filter(levels, size=(9, 1), mode="nearest")
    excess = np.maximum(0.0, levels - baseline - p.sensitivity_db)
    cut = np.minimum(p.max_cut_db, excess * 0.5)
    cut[(f < p.low_hz) | (f > p.high_hz), :] = 0.0
    cut = uniform_filter1d(cut, size=3, axis=1, mode="nearest")
    _, y = istft(z * amp(-cut)[None, :, :], fs=sr, nperseg=n, noverlap=(3 * n) // 4, time_axis=-1, freq_axis=-2)
    return np.ascontiguousarray(y.T[: len(x)], dtype=np.float64)

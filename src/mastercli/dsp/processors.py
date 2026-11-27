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


class PreStageProcessor:
    name = "pre_stage"
    engine_label = "Built-in"

    def __init__(self, params: PreStageParams) -> None:
        self.params = params

    def process(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        out = audio.copy()
        if self.params.remove_dc:
            out -= np.mean(out, axis=0, keepdims=True)
        if self.params.hpf_hz > 0.0:
            order = max(2, self.params.hpf_slope_db // 6)
            sos = butter(order, self.params.hpf_hz / (0.5 * sample_rate), btype="highpass", output="sos")
            out = sosfilt(sos, out, axis=0)
        if self.params.gain_db != 0.0:
            out *= _db_to_lin(self.params.gain_db)
        return out


class EqProcessor:
    name = "eq"
    engine_label = "Built-in"

    def __init__(self, params: EqParams) -> None:
        self.params = params

    def process(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        if not self.params.bands:
            return audio
        out = audio.copy()
        for band in self.params.bands:
            if band.type in ("bell", "low_shelf", "high_shelf") and abs(band.gain_db) < 1e-3:
                continue
            b, a = _biquad_coeffs(band, sample_rate)
            if band.channel == "stereo":
                out = lfilter(b, a, out, axis=0)
            else:
                mid = 0.5 * (out[:, 0] + out[:, 1])
                side = 0.5 * (out[:, 0] - out[:, 1])
                if band.channel == "mid":
                    mid = lfilter(b, a, mid)
                else:
                    side = lfilter(b, a, side)
                out = np.column_stack([mid + side, mid - side])
        return out


class BusCompProcessor:
    name = "bus_comp"
    engine_label = "Built-in"

    def __init__(self, params: BusCompParams) -> None:
        self.params = params

    def process(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        p = self.params
        if p.ratio <= 1.01 or p.mix <= 0.0:
            return audio

        # Sidechain detector with HPF
        sc = audio.copy()
        if p.sc_hpf_hz > 20.0:
            sos = butter(2, min(p.sc_hpf_hz, 0.45 * sample_rate) / (0.5 * sample_rate), btype="highpass", output="sos")
            sc = sosfilt(sos, sc, axis=0)

        mono_env = np.max(np.abs(sc), axis=1)
        # Smooth envelope via fast/slow IIR approximation
        tau_ms = max(5.0, 0.5 * (p.attack_ms + p.release_ms))
        alpha = np.exp(-1.0 / (sample_rate * tau_ms / 1000.0))
        env = lfilter([1.0 - alpha], [1.0, -alpha], mono_env)

        env_db = 20.0 * np.log10(np.maximum(env, 1e-12))
        over = np.maximum(0.0, env_db - p.threshold_db)
        gr_db = -over * (1.0 - 1.0 / p.ratio)
        gain = (10.0 ** ((gr_db + p.makeup_db) / 20.0))[:, None]
        wet = audio * gain
        return (1.0 - p.mix) * audio + p.mix * wet


class SaturationProcessor:
    name = "saturation"
    engine_label = "Built-in"

    def __init__(self, params: SaturationParams) -> None:
        self.params = params

    def process(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        p = self.params
        if p.drive_db <= 0.01 or p.mix <= 0.0:
            return audio
        os_factor = p.oversample
        up = resample_poly(audio, os_factor, 1, axis=0)
        drive = _db_to_lin(p.drive_db)
        x = up * drive
        if p.mode == "tube":
            shaped = np.tanh(x + 0.08 * (x ** 2)) / np.tanh(drive)
        elif p.mode == "soft_clip":
            shaped = (x / (1.0 + np.abs(x))) * (1.0 + drive) / drive
        else:  # tape
            shaped = np.tanh(x) / np.tanh(drive)
        wet = resample_poly(shaped, 1, os_factor, axis=0)[: audio.shape[0]]
        return (1.0 - p.mix) * audio + p.mix * wet


class ImagerProcessor:
    name = "imager"
    engine_label = "Built-in"

    def __init__(self, params: ImagerParams) -> None:
        self.params = params

    def process(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        p = self.params
        nyq = 0.5 * sample_rate
        low_fc = min(p.mono_below_hz, 0.4 * sample_rate) / nyq
        hi_fc = min(max(p.high_crossover_hz, p.mono_below_hz + 100.0), 0.45 * sample_rate) / nyq

        sos_lp = butter(2, low_fc, btype="lowpass", output="sos")
        sos_hp_hi = butter(2, hi_fc, btype="highpass", output="sos")

        low = sosfiltfilt(sos_lp, audio, axis=0)
        high = sosfiltfilt(sos_hp_hi, audio, axis=0)
        mid_band = audio - low - high

        # Sum low band to mono
        low_mono = 0.5 * (low[:, 0] + low[:, 1])
        low_out = np.column_stack([low_mono, low_mono])

        def _widen(band: np.ndarray, width: float) -> np.ndarray:
            m = 0.5 * (band[:, 0] + band[:, 1])
            s = 0.5 * (band[:, 0] - band[:, 1]) * width
            return np.column_stack([m + s, m - s])

        return low_out + _widen(mid_band, p.mid_width) + _widen(high, p.high_width)


class LimiterProcessor:
    name = "limiter"
    engine_label = "Built-in"

    def __init__(self, params: LimiterParams) -> None:
        self.params = params

    def process(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        p = self.params
        ceiling = _db_to_lin(p.ceiling_dbtp)
        out = audio.copy()

        # 2-pass gain staging toward target_lufs + 4x oversampled true-peak ceiling enforcement
        for _ in range(2):
            metrics = measure_lufs_and_true_peak(out, sample_rate)
            delta_db = np.clip(p.target_lufs - metrics["integrated_lufs"], -18.0, 18.0)
            out *= _db_to_lin(delta_db)

            # 4x oversampled peak envelope limiting
            up = resample_poly(out, p.oversample, 1, axis=0)
            peak_env = np.max(np.abs(up), axis=1)
            # Smooth gain reduction slightly with release filter
            req_gain = np.minimum(1.0, ceiling / np.maximum(peak_env, 1e-12))
            rel_alpha = np.exp(-1.0 / (sample_rate * p.oversample * max(5.0, p.release_ms) / 1000.0))
            smooth_gain = np.minimum(req_gain, lfilter([1.0 - rel_alpha], [1.0, -rel_alpha], req_gain))
            # Hard safety cap at ceiling so true peaks never exceed ceiling_dbtp
            final_gain = np.minimum(req_gain, smooth_gain)
            limited_up = up * final_gain[:, None]
            out = resample_poly(limited_up, 1, p.oversample, axis=0)[: audio.shape[0]]

        # Final true-peak safety trim
        tp_check = np.max(np.abs(resample_poly(out, 4, 1, axis=0)))
        if tp_check > ceiling:
            out *= (ceiling * 0.995) / tp_check
        return out

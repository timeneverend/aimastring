"""Upgraded implementations with the existing processor class interface."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, fftconvolve, firwin2, freqz, lfilter, sosfilt, sosfiltfilt

from .effects import Effect
from .oversampling import apply_oversampled_chunked
from .pro import amp, compensation, compress, crossover, dynamic_band, limit


def _apply_linear_phase_bands(z: np.ndarray, bands: list, sr: int) -> np.ndarray:
    """Synthesize a single zero-latency symmetric Type-I FIR from exact DFT magnitude response."""
    from .processors import _biquad_coeffs

    if not bands or len(z) == 0:
        return z.copy()

    min_bw_hz = float(sr) * 0.5
    for band in bands:
        if band.dynamic_db:
            raise ValueError("Dynamic EQ requires a minimum-phase bell band")
        bw_hz = max(4.0, float(band.freq_hz) / max(0.25, float(band.q)))
        if bw_hz < min_bw_hz:
            min_bw_hz = bw_hz

    sr_scale = max(1.0, float(sr) / 48000.0)
    min_taps = int(round(2048.0 * sr_scale)) | 1
    max_taps = int(round(65536.0 * sr_scale)) | 1
    needed_taps = int(round(8.0 * float(sr) / max(4.0, min_bw_hz))) | 1
    taps = int(np.clip(needed_taps, min_taps, max_taps)) | 1

    n_fft = max(65536, 1 << int(np.ceil(np.log2(max(4096, taps * 2)))))
    w_rad = np.linspace(0.0, np.pi, n_fft // 2 + 1)
    mag_total = np.ones(len(w_rad), dtype=np.float64)
    for band in bands:
        b, a = _biquad_coeffs(band, sr)
        _, h = freqz(b, a, worN=w_rad)
        mag_total *= np.abs(h)

    h_ideal = np.fft.irfft(mag_total, n=n_fft)
    half = taps // 2
    fir_raw = np.concatenate((h_ideal[-half:], h_ideal[: half + 1]))
    fir = (fir_raw * np.hamming(taps)).astype(np.float64)
    return np.ascontiguousarray(fftconvolve(z, fir[:, None], mode="same", axes=0), dtype=np.float64)


class PreStageProcessor(Effect):
    name = "pre_stage"

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        p = self.params
        y = x.copy()
        if p.remove_dc:
            y -= y.mean(axis=0, keepdims=True)
        if p.hpf_hz > 0.0:
            y = sosfilt(
                butter(p.hpf_slope_db // 6, min(p.hpf_hz, sr * 0.45), fs=sr, btype="highpass", output="sos"),
                y,
                axis=0,
            )
        y *= amp(p.gain_db)
        return y


class EqProcessor(Effect):
    name = "eq"

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        from .processors import _biquad_coeffs

        p = self.params
        if not p.bands or len(x) == 0:
            return x.copy()

        y = x.copy()
        if p.phase_mode == "linear":
            stereo_bands = [b for b in p.bands if b.channel == "stereo"]
            mid_bands = [b for b in p.bands if b.channel == "mid"]
            side_bands = [b for b in p.bands if b.channel == "side"]
            for b in p.bands:
                if b.dynamic_db:
                    raise ValueError("Dynamic EQ requires a minimum-phase bell band")
            if stereo_bands:
                y = _apply_linear_phase_bands(y, stereo_bands, sr)
            if mid_bands or side_bands:
                mid = ((y[:, 0] + y[:, 1]) * 0.5)[:, None]
                side = ((y[:, 0] - y[:, 1]) * 0.5)[:, None]
                if mid_bands:
                    mid = _apply_linear_phase_bands(mid, mid_bands, sr)
                if side_bands:
                    side = _apply_linear_phase_bands(side, side_bands, sr)
                y = np.column_stack((mid[:, 0] + side[:, 0], mid[:, 0] - side[:, 0]))
            return compensation(x, y, sr) if getattr(p, "auto_gain", False) else y

        for band in p.bands:
            def apply_min(z: np.ndarray) -> np.ndarray:
                b, a = _biquad_coeffs(band, sr)
                out = lfilter(b, a, z, axis=0)
                if band.dynamic_db:
                    if band.type != "bell":
                        raise ValueError("Dynamic EQ requires a minimum-phase bell band")
                    out = dynamic_band(
                        out,
                        sr,
                        band.freq_hz,
                        band.q,
                        band.dynamic_threshold_db,
                        band.dynamic_db,
                        band.dynamic_attack_ms,
                        band.dynamic_release_ms,
                    )
                return out

            if band.channel == "stereo":
                y = apply_min(y)
            else:
                mid = (y[:, 0] + y[:, 1]) * 0.5
                side = (y[:, 0] - y[:, 1]) * 0.5
                if band.channel == "mid":
                    mid = apply_min(mid[:, None])[:, 0]
                else:
                    side = apply_min(side[:, None])[:, 0]
                y = np.column_stack((mid + side, mid - side))
        return compensation(x, y, sr) if getattr(p, "auto_gain", False) else y


class BusCompProcessor(Effect):
    name = "bus_comp"

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        y, gr = compress(x, sr, self.params)
        self.stats = {"max_gain_reduction_db": gr}
        return y


class SaturationProcessor(Effect):
    name = "saturation"

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        p = self.params
        if p.drive_db <= 0.0 or p.mix <= 0.0 or len(x) == 0:
            return x.copy()
        drive = float(amp(p.drive_db))

        def _waveshape(u_raw: np.ndarray) -> np.ndarray:
            up = u_raw * drive
            if p.mode == "tube":
                return np.tanh(up + 0.08 * up * up) / drive
            if p.mode == "soft_clip":
                return (up / np.sqrt(1.0 + up * up)) / drive
            return np.tanh(up) / drive

        wet = apply_oversampled_chunked(x, p.oversample, _waveshape)
        if p.mode == "tube":
            # Dynamic zero-phase 5 Hz DC blocker removes signal-dependent rectified DC without polluting silent sections
            if len(wet) > 32:
                sos_dc = butter(2, min(5.0, sr * 0.05), fs=sr, btype="highpass", output="sos")
                pad_n = min(len(wet) - 1, max(16, round(sr * 0.05)))
                wet_ac = sosfiltfilt(sos_dc, wet - x, axis=0, padlen=pad_n)
                wet = x + wet_ac
            else:
                wet -= wet.mean(axis=0, keepdims=True) - x.mean(axis=0, keepdims=True)
        y = x * (1.0 - p.mix) + wet * p.mix
        return compensation(x, y, sr) if getattr(p, "auto_gain", False) else y


class ImagerProcessor(Effect):
    name = "imager"

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        p = self.params
        mid = (x[:, 0] + x[:, 1]) * 0.5
        side_1d = (x[:, 0] - x[:, 1]) * 0.5
        if len(x) == 0 or float(np.max(np.abs(side_1d))) <= 1e-12:
            return x.copy()
        side = side_1d[:, None]
        low, rest = crossover(side, sr, p.mono_below_hz)
        middle, high = crossover(rest, sr, p.high_crossover_hz)
        s = (low * getattr(p, "low_width", 0.0) + middle * p.mid_width + high * p.high_width)[:, 0]
        if getattr(p, "protect_mono", False):
            m_norm = float(np.linalg.norm(mid))
            old_norm = float(np.linalg.norm(side))
            new_norm = float(np.linalg.norm(s))
            max_side = max(old_norm, m_norm)
            if new_norm > max_side and new_norm > 1e-12:
                s *= max_side / new_norm
        return np.column_stack((mid + s, mid - s))


class LimiterProcessor(Effect):
    name = "limiter"

    def __init__(
        self,
        params,
        *,
        gain_offset_db: float = 0.0,
        ceiling_override_dbtp: float | None = None,
        known_input_tp_lin: float | None = None,
    ):
        super().__init__(params)
        self.gain_offset_db = float(gain_offset_db)
        self.ceiling_override_dbtp = ceiling_override_dbtp
        self.known_input_tp_lin = known_input_tp_lin

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        y, self.stats = limit(
            x,
            sr,
            self.params,
            gain_offset_db=self.gain_offset_db,
            ceiling_override_dbtp=self.ceiling_override_dbtp,
            known_input_tp_lin=self.known_input_tp_lin,
        )
        return y

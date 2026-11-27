"""Shared built-in effect processors; no additional dependencies."""
from __future__ import annotations

import numpy as np

from .oversampling import apply_oversampled_chunked
from .pro import amp, clip, compress, crossover, db, detector, dynamic_band, smooth, spectral_suppress


class Effect:
    engine_label = "Built-in"

    def __init__(self, params):
        self.params = params
        self.stats = {}


class Deesser(Effect):
    name = "deesser"

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        p = self.params
        return dynamic_band(x, sr, p.freq_hz, p.q, p.threshold_db, -p.max_cut_db, p.attack_ms, p.release_ms)


class Clipper(Effect):
    name = "clipper"

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        y, gr = clip(x, sr, self.params)
        self.stats = {"max_peak_reduction_db": gr}
        return y


class Multiband(Effect):
    name = "multiband"

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        p = self.params
        low, rest = crossover(x, sr, p.low_hz)
        mid, high = crossover(rest, sr, p.high_hz)
        out = []
        self.stats = {}
        for key, band in [("low", low), ("mid", mid), ("high", high)]:
            y, gr = compress(band, sr, getattr(p, key))
            out.append(y)
            self.stats[key + "_max_gr_db"] = gr
        return sum(out)


class Resonance(Effect):
    name = "resonance"

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        if self.params.low_hz >= self.params.high_hz:
            raise ValueError("Invalid resonance frequency range")
        return spectral_suppress(x, sr, self.params)


class Transient(Effect):
    name = "transient"

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        p = self.params
        fast = detector(x, sr, p.fast_ms, p.fast_ms * 2.0)
        slow = detector(x, sr, p.slow_ms, p.slow_ms)
        delta = np.clip(db(fast / np.maximum(slow, 1e-8)) / 12.0, -1.0, 1.0)
        gain = p.attack_db * np.maximum(delta, 0.0) + p.sustain_db * np.maximum(-delta, 0.0)
        return x * amp(smooth(gain, sr, 3.0, 30.0))[:, None]


class Upward(Effect):
    name = "upward_comp"

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        p = self.params
        level = db(detector(x, sr, p.attack_ms, p.release_ms, "rms"))
        boost = np.clip((p.threshold_db - level) * (1.0 - 1.0 / p.ratio), 0.0, p.max_boost_db)
        boost *= np.clip((level + 75.0) / 15.0, 0.0, 1.0)  # avoid boosting silence/noise floor
        return x * amp(smooth(boost, sr, p.attack_ms, p.release_ms))[:, None]


class Exciter(Effect):
    name = "exciter"

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        p = self.params
        if p.mix == 0.0 or p.drive_db == 0.0 or len(x) == 0:
            return x.copy()
        _, high = crossover(x, sr, p.crossover_hz)
        drive = float(amp(p.drive_db))
        # Difference from the linear signal in precision oversampled domain, not a second full-band copy.
        delta = apply_oversampled_chunked(high, p.oversample, lambda up: np.tanh(up * drive) / drive - up)
        return x + p.mix * delta


EFFECTS = {p.name: p for p in (Deesser, Clipper, Multiband, Resonance, Transient, Upward, Exciter)}


class LowEnd(Effect):
    name = "low_end"

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        p = self.params
        low, rest = crossover(x, sr, p.crossover_hz)
        low, gr = compress(low, sr, p.dynamics)
        m = (low[:, 0] + low[:, 1]) * 0.5
        s = (low[:, 0] - low[:, 1]) * 0.5 * p.width
        self.stats = {"low_max_gr_db": gr}
        return rest + np.column_stack((m + s, m - s))


class SpectralBalance(Effect):
    name = "spectral_balance"

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        from types import SimpleNamespace
        from scipy.signal import lfilter, welch
        from .processors import _biquad_coeffs

        p = self.params
        if len(x) < 128 or p.strength == 0.0 or p.max_change_db == 0.0:
            return x.copy()
        # Eight relative bands matching analysis.v1. The target is never inferred from genre.
        f, power = welch(x, fs=sr, nperseg=min(16384, len(x)), axis=0)
        power = power.mean(axis=1)
        edges = [20, 60, 150, 400, 1000, 3000, 6000, 12000, 20000]
        vals = []
        available = []
        for lo, hi in zip(edges, edges[1:]):
            m = (f >= lo) & (f < min(hi, sr * 0.49))
            available.append(bool(m.any()))
            vals.append(float(np.mean(10.0 * np.log10(np.maximum(power[m], 1e-20)))) if m.any() else -100.0)
        mask = np.array(available)
        vals_arr = np.array(vals)
        target = np.array(p.target_relative_db)
        if not mask.any() or not np.isfinite(target).all():
            return x.copy()
        vals_arr -= vals_arr[mask].mean()
        target -= target[mask].mean()
        delta = np.clip((target - vals_arr) * p.strength, -p.max_change_db, p.max_change_db)
        y = x.copy()
        changes = []
        for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
            if not mask[i]:
                continue
            center = np.sqrt(lo * hi)
            b, a = _biquad_coeffs(SimpleNamespace(freq_hz=center, q=0.8, type="bell", gain_db=delta[i]), sr)
            y = lfilter(b, a, y, axis=0)
            changes.append({"freq_hz": float(center), "gain_db": float(delta[i])})
        self.stats = {"suggested_band_changes": changes}
        return y


class DynamicStereo(Effect):
    name = "dynamic_stereo"

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        p = self.params
        mid = (x[:, 0] + x[:, 1]) * 0.5
        side = ((x[:, 0] - x[:, 1]) * 0.5)[:, None]
        low, high = crossover(side, sr, p.crossover_hz)
        proposed = (low * p.low_width + high * p.high_width)[:, 0]
        m = np.sqrt(np.maximum(0.0, smooth(mid * mid, sr, 20.0, p.release_ms)))
        s = np.sqrt(np.maximum(0.0, smooth(proposed * proposed, sr, 20.0, p.release_ms)))
        ratio = np.minimum(1.0, (m * p.max_side_mid_ratio + 1e-8) / (s + 1e-8))
        g = smooth(ratio, sr, 20.0, p.release_ms, initial=1.0)
        final = proposed * g
        return np.column_stack((mid + final, mid - final))


EFFECTS.update({p.name: p for p in (LowEnd, SpectralBalance, DynamicStereo)})

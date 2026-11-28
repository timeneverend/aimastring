"""Offline isolated-vocal audio restoration processors (Noise Reduction, De-Hum, De-Click, De-Clip)."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import butter, iirnotch, istft, lfilter, sosfilt, stft

from .effects import Effect
from .pro import amp, db


class NoiseReductionProcessor(Effect):
    """Conservative STFT Wiener vocal noise reduction with adaptive/region noise profile and transient protection."""

    name = "noise_reduction"
    latency_samples = 0

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        p = self.params
        if len(x) < 128 or p.reduction_db <= 0.0 or p.strength <= 0.0 or p.mix <= 0.0:
            self.stats = {
                "estimated_noise_reduction_db": 0.0,
                "noise_floor_before_dbfs": -120.0,
                "noise_floor_after_dbfs": -120.0,
                "profile_mode": p.noise_profile_mode,
            }
            return x.copy()

        n_fft = min(2048, max(256, 1 << int(np.floor(np.log2(len(x))))))
        hop = n_fft // 4
        freqs, times, Z = stft(x.T, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, axis=-1)
        # Power across channels: shape (n_freq, n_frames)
        mag2 = np.mean(np.abs(Z) ** 2, axis=0)
        frame_energy = np.sum(mag2, axis=0)
        if float(np.max(frame_energy)) < 1e-16:
            self.stats = {"estimated_noise_reduction_db": 0.0, "noise_floor_before_dbfs": -120.0, "noise_floor_after_dbfs": -120.0}
            return x.copy()

        # Estimate noise PSD profile
        if p.noise_profile_mode == "region" and p.noise_region_sec and len(p.noise_region_sec) == 2:
            t0, t1 = float(p.noise_region_sec[0]), float(p.noise_region_sec[1])
            rmask = (times >= t0) & (times <= t1)
            if np.any(rmask):
                noise_psd = np.mean(mag2[:, rmask], axis=1, keepdims=True)
            else:
                q_idx = frame_energy <= np.percentile(frame_energy, 15)
                noise_psd = np.mean(mag2[:, q_idx], axis=1, keepdims=True)
        else:
            # Adaptive: lowest 15% energy frames (never assuming loud voiced frames are noise)
            q_idx = frame_energy <= np.percentile(frame_energy, 15)
            noise_psd = np.mean(mag2[:, q_idx], axis=1, keepdims=True)

        # Cap noise PSD so we never treat strong signal as noise if recording has no quiet pauses
        floor_cap_lin = (float(amp(p.noise_floor_db)) ** 2) / max(1, len(freqs))
        if p.noise_profile_mode == "adaptive":
            noise_psd = np.minimum(noise_psd, max(floor_cap_lin * 8.0, float(np.percentile(mag2, 10)) * 2.0))

        # Wiener gain with over-subtraction scaled conservatively by strength
        alpha = 1.0 + 1.5 * float(p.strength)
        snr_post = mag2 / np.maximum(noise_psd, 1e-18)
        gain_raw = np.maximum(0.0, 1.0 - alpha / np.maximum(snr_post, 1e-9))

        # Protect rapid consonant/onset transients from smearing
        if p.transient_protection > 0.0 and mag2.shape[1] >= 3:
            flux = np.maximum(0.0, np.diff(np.log10(np.maximum(frame_energy, 1e-18)), prepend=0.0))
            trans_mask = np.clip(flux / 0.35, 0.0, 1.0) * float(p.transient_protection)
            gain_raw = gain_raw + (1.0 - gain_raw) * trans_mask[None, :]

        # Floor gain to max reduction_db to prevent artificial dead silence & musical noise
        min_gain = float(amp(-p.reduction_db))
        gain = np.clip(gain_raw, min_gain, 1.0)

        # Spectral & temporal smoothing to suppress musical-noise islands
        if p.spectral_smoothing > 0.0:
            k_f = max(3, int(round(3 + 4 * p.spectral_smoothing)) | 1)
            gain = uniform_filter1d(gain, size=k_f, axis=0, mode="nearest")
        dt_ms = 1000.0 * hop / float(sr)
        k_t = max(1, int(round(p.release_ms / max(dt_ms, 1.0) * 0.25)))
        if k_t > 1:
            gain = uniform_filter1d(gain, size=k_t, axis=1, mode="nearest")

        _, y_t = istft(Z * gain[None, :, :], fs=sr, nperseg=n_fft, noverlap=n_fft - hop, time_axis=-1, freq_axis=-2)
        wet = np.ascontiguousarray(y_t.T[: len(x)], dtype=np.float64)
        y = (1.0 - float(p.mix)) * x + float(p.mix) * wet

        # Measure before/after quiet-frame noise floor
        q_idx = frame_energy <= np.percentile(frame_energy, 15)
        before_nf = float(db(np.sqrt(max(float(np.mean(frame_energy[q_idx])), 1e-18))))
        after_energy = np.sum(mag2 * (gain ** 2), axis=0)
        after_nf = float(db(np.sqrt(max(float(np.mean(after_energy[q_idx])), 1e-18))))

        self.stats = {
            "estimated_noise_reduction_db": round(max(0.0, before_nf - after_nf), 2),
            "noise_floor_before_dbfs": round(before_nf, 2),
            "noise_floor_after_dbfs": round(after_nf, 2),
            "profile_mode": p.noise_profile_mode,
        }
        return y


class DeHumProcessor(Effect):
    """Targeted 50/60 Hz electrical hum notch filter with harmonic confidence verification."""

    name = "de_hum"
    latency_samples = 0

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        p = self.params
        if len(x) < 256 or p.max_attenuation_db <= 0.0:
            self.stats = {"detected_hum_hz": None, "hum_confidence": 0.0, "notches_applied": 0}
            return x.copy()

        # Analyze full-buffer persistence at 50 Hz vs 60 Hz harmonics
        mono = np.mean(x, axis=1)
        n_fft = min(32768, max(2048, 1 << int(np.floor(np.log2(len(mono))))))
        win = np.hanning(n_fft)
        if len(mono) <= n_fft:
            seg = np.pad(mono, (0, n_fft - len(mono)))
            spec = np.abs(np.fft.rfft(seg * win)) ** 2
        else:
            step = n_fft // 2
            starts = np.linspace(0, len(mono) - n_fft, min(32, (len(mono) - n_fft) // step + 1), dtype=int)
            idx = starts[:, None] + np.arange(n_fft)[None, :]
            spec = np.mean(np.abs(np.fft.rfft(mono[idx] * win[None, :], axis=1)) ** 2, axis=0)
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        spec_db = 10.0 * np.log10(spec + 1e-18)

        def _score_base(f0: float) -> float:
            proms = []
            for h in range(1, min(p.harmonics, 4) + 1):
                fh = f0 * h
                if fh >= 0.45 * sr:
                    break
                i0 = int(np.argmin(np.abs(freqs - fh)))
                neigh = np.concatenate([spec_db[max(0, i0 - 6) : max(0, i0 - 2)], spec_db[i0 + 3 : i0 + 7]])
                if len(neigh):
                    proms.append(float(spec_db[i0] - np.median(neigh)))
            if not proms:
                return 0.0
            # Require strong fundamental prominence (> 8 dB) so musical notes don't trigger false hum detection
            return float(np.clip((proms[0] - 6.0) / 14.0, 0.0, 1.0))

        if p.mode == "50hz":
            base_hz = 50.0
            conf = _score_base(50.0)
        elif p.mode == "60hz":
            base_hz = 60.0
            conf = _score_base(60.0)
        else:
            c50, c60 = _score_base(50.0), _score_base(60.0)
            if c50 >= c60:
                base_hz, conf = 50.0, c50
            else:
                base_hz, conf = 60.0, c60

        if conf < float(p.min_confidence):
            self.stats = {
                "detected_hum_hz": None,
                "hum_confidence": round(conf, 3),
                "notches_applied": 0,
                "note": "Hum confidence below threshold; bypassed to preserve vocal fundamentals.",
            }
            return x.copy()

        # Apply bounded narrowband notches (blending dry/notched by max_attenuation_db)
        blend = 1.0 - float(amp(-p.max_attenuation_db))
        y = x.copy()
        applied = 0
        for h in range(1, int(p.harmonics) + 1):
            fh = base_hz * h
            if fh >= 0.45 * sr:
                break
            b, a = iirnotch(fh, float(p.q), fs=sr)
            notched = lfilter(b, a, y, axis=0)
            y = (1.0 - blend) * y + blend * notched
            applied += 1

        self.stats = {
            "detected_hum_hz": base_hz,
            "hum_confidence": round(conf, 3),
            "notches_applied": applied,
        }
        return y


class DeClickProcessor(Effect):
    """Conservative localized mouth-click / impulsive-artifact detector and interpolator."""

    name = "de_click"
    latency_samples = 0

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        p = self.params
        if len(x) < 64 or p.sensitivity <= 0.0:
            self.stats = {"repaired_count": 0, "uncertain_count": 0, "repaired_regions_sec": []}
            return x.copy()

        # High-frequency 2nd-difference prediction residual isolates sharp clicks without touching vowels
        hp = sosfilt(butter(2, min(2500.0, sr * 0.42), fs=sr, btype="highpass", output="sos"), x, axis=0)
        resid = np.zeros_like(hp)
        resid[2:] = hp[2:] - 2.0 * hp[1:-1] + hp[:-2]
        mag = np.max(np.abs(resid), axis=1)

        # Local robust scale via 15 ms moving median
        med_win = max(9, round(0.015 * sr) | 1)
        local_med = median_filter(mag, size=med_win, mode="nearest") + 1e-6
        ratio = mag / local_med

        # Threshold scaled by sensitivity + consonant protection
        thresh = 16.0 - 9.0 * float(p.sensitivity) + 4.0 * float(p.consonant_protection)
        max_len = max(2, round(sr * float(p.max_click_ms) / 1000.0))

        hits = np.where(ratio > thresh)[0]
        if len(hits) == 0:
            self.stats = {"repaired_count": 0, "uncertain_count": 0, "repaired_regions_sec": []}
            return x.copy()

        # Group contiguous/nearby outlier indices into candidate click spans
        spans: list[tuple[int, int]] = []
        s0 = int(hits[0])
        prev = s0
        for idx in hits[1:]:
            if int(idx) - prev <= 6:
                prev = int(idx)
            else:
                spans.append((s0, prev))
                s0 = prev = int(idx)
        spans.append((s0, prev))

        y = x.copy()
        repaired_sec: list[list[float]] = []
        uncertain = 0
        for a, b in spans:
            span_len = b - a + 1
            if span_len > max_len:
                # Longer broadband burst is likely a consonant/plosive -> report uncertain, do not auto-remove
                uncertain += 1
                continue
            lo = max(1, a - 2)
            hi = min(len(x) - 2, b + 2)
            if p.repair_mode == "attenuate":
                att = float(amp(-p.max_attenuation_db))
                y[lo : hi + 1] *= att
            else:
                t_interp = np.linspace(0.0, 1.0, hi - lo + 1)[:, None]
                y[lo : hi + 1] = (1.0 - t_interp) * x[lo - 1 : lo] + t_interp * x[hi + 1 : hi + 2]
            repaired_sec.append([round(lo / sr, 4), round(hi / sr, 4)])

        self.stats = {
            "repaired_count": len(repaired_sec),
            "uncertain_count": uncertain,
            "repaired_regions_sec": repaired_sec[:32],
        }
        return y


class DeClipProcessor(Effect):
    """Optional flat-top waveform repair for mildly clipped vocal recordings (never guarantees exact recovery)."""

    name = "de_clip"
    latency_samples = 0

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        p = self.params
        if len(x) < 16:
            self.stats = {"repaired_runs": 0, "unrepairable_severe_runs": 0, "repaired_samples": 0}
            return x.copy()

        thr = float(p.clip_threshold)
        max_peak = float(amp(p.max_reconstructed_peak_db))
        y = x.copy()
        repaired_runs = 0
        severe_runs = 0
        repaired_samples = 0

        for ch in range(x.shape[1]):
            col = x[:, ch]
            clipped = np.abs(col) >= thr
            if not np.any(clipped):
                continue
            idx = np.where(clipped)[0]
            # Group contiguous clipped samples
            s0 = int(idx[0])
            prev = s0
            runs: list[tuple[int, int]] = []
            for k in idx[1:]:
                if int(k) == prev + 1:
                    prev = int(k)
                else:
                    runs.append((s0, prev))
                    s0 = prev = int(k)
            runs.append((s0, prev))

            for a, b in runs:
                run_len = b - a + 1
                if run_len < 2:
                    continue
                if run_len > int(p.max_run_samples):
                    severe_runs += 1
                    continue
                if a < 2 or b >= len(col) - 2:
                    continue
                # Smooth parabolic/Hermite arch respecting boundary values and slopes
                sign = 1.0 if col[a] >= 0.0 else -1.0
                slope_in = col[a - 1] - col[a - 2]
                slope_out = col[b + 2] - col[b + 1]
                u = np.linspace(0.0, 1.0, run_len)
                # Parabolic bump scaled by boundary slope magnitude, strictly bounded by max_peak
                bump_amp = min(max_peak - thr, 0.25 * run_len * 0.5 * (abs(slope_in) + abs(slope_out)))
                arch = (1.0 - u) * col[a - 1] + u * col[b + 1] + sign * bump_amp * (4.0 * u * (1.0 - u))
                y[a : b + 1, ch] = np.clip(arch, -max_peak, max_peak)
                repaired_runs += 1
                repaired_samples += run_len

        if repaired_runs > 0 and p.headroom_trim_db < 0.0:
            y *= float(amp(p.headroom_trim_db))

        self.stats = {
            "repaired_runs": repaired_runs,
            "unrepairable_severe_runs": severe_runs,
            "repaired_samples": repaired_samples,
            "headroom_trim_applied_db": float(p.headroom_trim_db) if repaired_runs > 0 else 0.0,
            "limitation": "Waveform interpolation estimates clipped peaks; exact original waveform recovery is impossible.",
        }
        return y


RESTORATION_EFFECTS = {
    cls.name: cls
    for cls in (NoiseReductionProcessor, DeHumProcessor, DeClickProcessor, DeClipProcessor)
}


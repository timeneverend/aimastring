"""Creative isolated-vocal production processors (Pitch Correction, Doubler, FDN Reverb, Filtered Delay, Ducking)."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import minimum_filter1d
from scipy.signal import butter, sosfilt

from mastercli.metering.pitch import _yin_frame_f0, hz_to_midi, nearest_scale_midi
from .effects import Effect
from .pro import _envelope_detect_ch, amp, db, smooth


class PitchCorrectProcessor(Effect):
    """Conservative offline voiced-frame pitch corrector preserving unvoiced consonants, vibrato, and alignment."""

    name = "pitch_correct"
    latency_samples = 0

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        p = self.params
        if len(x) < 1024 or p.amount <= 0.0 or p.max_correction_cents <= 0.0 or p.mix <= 0.0:
            self.stats = {"corrected_frames": 0, "mean_applied_cents": 0.0, "max_applied_cents": 0.0}
            return x.copy()

        from scipy.signal import istft, stft

        mono = np.mean(x, axis=1)
        n_fft = 2048
        hop_n = n_fft // 4
        tau_min = max(2, int(sr / 1100.0))
        tau_max = min(n_fft // 2, int(sr / 70.0))

        mode_scale = {"transparent": 0.65, "natural": 0.85, "stylized": 1.0}[p.mode]
        eff_amount = float(p.amount) * mode_scale
        max_cents = float(p.max_correction_cents)

        _, _, Z = stft(x.T, fs=sr, nperseg=n_fft, noverlap=n_fft - hop_n, axis=-1)
        n_ch, n_freq, n_frames = Z.shape
        if n_frames < 2:
            self.stats = {"corrected_frames": 0, "mean_applied_cents": 0.0, "max_applied_cents": 0.0}
            return x.copy()

        # Estimate smooth per-frame pitch shift ratio on high-confidence voiced frames
        ratios = np.ones(n_frames, dtype=np.float64)
        applied_cents_list: list[float] = []
        prev_shift_c = 0.0
        alpha_speed = float(np.exp(-(1000.0 * hop_n / sr) / max(5.0, float(p.speed_ms))))

        for f_idx in range(n_frames):
            center = f_idx * hop_n
            lo = max(0, center - n_fft // 2)
            hi = min(len(mono), lo + n_fft)
            seg = mono[lo:hi]
            target_shift_c = 0.0
            if len(seg) >= 512:
                f0, conf = _yin_frame_f0(seg, sr, tau_min, min(tau_max, len(seg) // 2), 0.14)
                if 70.0 < f0 < 1100.0 and conf >= 0.78:
                    m_val = hz_to_midi(f0)
                    t_midi = nearest_scale_midi(m_val, key=p.key, scale=p.scale)
                    raw_err_c = (t_midi - m_val) * 100.0
                    if abs(raw_err_c) > 5.0 and abs(raw_err_c) <= max_cents * 1.5:
                        target_shift_c = float(
                            np.clip(
                                raw_err_c * eff_amount * (1.0 - 0.35 * p.vibrato_preservation),
                                -max_cents,
                                max_cents,
                            )
                        )
            shift_c = alpha_speed * prev_shift_c + (1.0 - alpha_speed) * target_shift_c
            prev_shift_c = shift_c
            if abs(shift_c) > 2.0:
                ratios[f_idx] = float(2.0 ** (shift_c / 1200.0))
                applied_cents_list.append(abs(shift_c))

        # Phase-coherent frequency-bin pitch shifting across STFT frames
        bins = np.arange(n_freq, dtype=np.float64)
        omega_bin = 2.0 * np.pi * hop_n * bins / float(n_fft)
        Z_out = np.zeros_like(Z)

        for ch in range(n_ch):
            mag = np.abs(Z[ch])
            phs = np.angle(Z[ch])
            # Instantaneous frequency per bin per frame
            dphi = np.zeros_like(phs)
            dphi[:, 1:] = phs[:, 1:] - phs[:, :-1] - omega_bin[:, None]
            dphi[:, 1:] = (dphi[:, 1:] + np.pi) % (2.0 * np.pi) - np.pi
            true_freq = omega_bin[:, None] + dphi  # radians per hop

            syn_phase = phs[:, 0].copy()
            Z_out[ch, :, 0] = Z[ch, :, 0]
            for f_idx in range(1, n_frames):
                r = ratios[f_idx]
                if abs(r - 1.0) < 1e-4:
                    syn_phase = phs[:, f_idx]
                    Z_out[ch, :, f_idx] = Z[ch, :, f_idx]
                    continue
                src_bins = bins / r
                valid_b = src_bins <= (n_freq - 1)
                new_mag = np.zeros(n_freq, dtype=np.float64)
                new_freq = omega_bin.copy()
                new_mag[valid_b] = np.interp(src_bins[valid_b], bins, mag[:, f_idx])
                new_freq[valid_b] = np.interp(src_bins[valid_b], bins, true_freq[:, f_idx]) * r
                syn_phase = syn_phase + new_freq
                Z_out[ch, :, f_idx] = new_mag * np.exp(1j * syn_phase)

        _, y_t = istft(Z_out, fs=sr, nperseg=n_fft, noverlap=n_fft - hop_n, time_axis=-1, freq_axis=-2)
        wet = np.ascontiguousarray(y_t.T[: len(x)], dtype=np.float64)
        y = (1.0 - float(p.mix)) * x + float(p.mix) * wet

        self.stats = {
            "corrected_frames": len(applied_cents_list),
            "mean_applied_cents": round(float(np.mean(applied_cents_list)), 2) if applied_cents_list else 0.0,
            "max_applied_cents": round(float(np.max(applied_cents_list)), 2) if applied_cents_list else 0.0,
            "key_scale": f"{p.key} {p.scale}",
        }
        return y


class VocalDoublerProcessor(Effect):
    """Deterministic stereo micro-delayed vocal doubler with HPF/LPF and mono compatibility reporting."""

    name = "vocal_doubler"
    latency_samples = 0

    def process_wet(self, x: np.ndarray, sr: int) -> np.ndarray:
        p = self.params
        n = len(x)
        if n == 0:
            return x.copy()
        mono = np.mean(x, axis=1)
        idx = np.arange(n, dtype=np.float64)
        t = idx / float(sr)

        # Deterministic opposing LFO modulation (cents detune translates to gentle delay modulation)
        depth_samp = float(sr) * (float(p.mod_depth_ms) + 0.04 * float(p.detune_cents)) / 1000.0
        l_delay = float(sr) * float(p.delay_left_ms) / 1000.0 + depth_samp * np.sin(2.0 * np.pi * float(p.mod_rate_hz) * t)
        r_delay = float(sr) * float(p.delay_right_ms) / 1000.0 + depth_samp * np.cos(2.0 * np.pi * (float(p.mod_rate_hz) * 1.13) * t)

        l_pos = np.clip(idx - np.maximum(0.0, l_delay), 0.0, max(0.0, n - 1.0))
        r_pos = np.clip(idx - np.maximum(0.0, r_delay), 0.0, max(0.0, n - 1.0))
        wet = np.column_stack((np.interp(l_pos, idx, mono), np.interp(r_pos, idx, mono)))

        if p.hpf_hz > 20.0:
            wet = sosfilt(butter(2, min(p.hpf_hz, sr * 0.45), fs=sr, btype="highpass", output="sos"), wet, axis=0)
        if p.lpf_hz > p.hpf_hz and p.lpf_hz < sr * 0.48:
            wet = sosfilt(butter(2, p.lpf_hz, fs=sr, btype="lowpass", output="sos"), wet, axis=0)

        m = (wet[:, 0] + wet[:, 1]) * 0.5
        s = (wet[:, 0] - wet[:, 1]) * 0.5 * float(p.stereo_width)
        return np.column_stack((m + s, m - s))

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        p = self.params
        if len(x) == 0 or p.mix <= 0.0:
            self.stats = {"mono_sum_loss_db": 0.0}
            return x.copy()
        wet = self.process_wet(x, sr)
        y = x + float(p.mix) * wet
        st_rms = float(np.sqrt(0.5 * (np.mean(y[:, 0] ** 2) + np.mean(y[:, 1] ** 2))))
        mo_rms = float(np.sqrt(np.mean(((y[:, 0] + y[:, 1]) * 0.5) ** 2)))
        mono_loss = float(20.0 * np.log10(max(mo_rms, 1e-12) / max(st_rms, 1e-12))) if st_rms > 1e-9 else 0.0
        self.stats = {"mono_sum_loss_db": round(mono_loss, 2)}
        return y


class VocalReverbProcessor(Effect):
    """Unconditionally stable 4-channel Hadamard FDN algorithmic vocal reverb with damping and filtering."""

    name = "vocal_reverb"
    latency_samples = 0

    def process_wet_tail(self, x: np.ndarray, sr: int, tail_samples: int = 0) -> np.ndarray:
        p = self.params
        n_in = len(x)
        n_tot = n_in + max(0, int(tail_samples))
        if n_tot == 0:
            return np.zeros((0, 2), dtype=np.float64)

        mono_in = np.zeros(n_tot, dtype=np.float64)
        mono_in[:n_in] = np.mean(x, axis=1)

        # Pre-delay
        pre_n = min(n_tot - 1, max(0, round(sr * float(p.pre_delay_ms) / 1000.0)))
        if pre_n > 0:
            src = np.concatenate((np.zeros(pre_n, dtype=np.float64), mono_in[:-pre_n]))
        else:
            src = mono_in

        # Profile scaling for delay lengths (mutually prime ms)
        prof_scale = {
            "short_room": 0.65,
            "vocal_plate": 0.90,
            "intimate_ambience": 0.75,
            "hall": 1.35,
            "dark_atmospheric": 1.50,
        }[p.profile]
        base_ms = np.array([29.7, 37.1, 41.9, 47.3], dtype=np.float64) * prof_scale
        delays = [max(16, int(round(sr * ms / 1000.0))) for ms in base_ms]
        rt60 = max(0.15, float(p.decay_sec))
        # Exact per-line feedback gain for RT60, strictly bounded < 0.96 so Hadamard FDN is unconditionally stable
        gains = [float(np.clip(10.0 ** (-3.0 * d / (rt60 * sr)), 0.0, 0.955)) for d in delays]
        damp = float(np.clip(p.damping, 0.05, 0.9))

        # Block-processed FDN (block size = min(delays)) -> ~25x faster than sample-by-sample in Python!
        blk = max(16, min(delays))
        d_bufs = [np.zeros(d, dtype=np.float64) for d in delays]
        lp_state = np.zeros(4, dtype=np.float64)
        wet_l = np.zeros(n_tot, dtype=np.float64)
        wet_r = np.zeros(n_tot, dtype=np.float64)

        # Early reflections tap bank
        if p.early_level > 0.0:
            for tap_ms, tap_g, pan in ((11.0, 0.45, -0.5), (17.5, 0.35, 0.55), (23.2, 0.25, -0.35)):
                tn = round(sr * tap_ms * prof_scale / 1000.0)
                if 0 < tn < n_tot:
                    wet_l[tn:] += src[:-tn] * (tap_g * p.early_level * (1.0 - max(0.0, pan)))
                    wet_r[tn:] += src[:-tn] * (tap_g * p.early_level * (1.0 + min(0.0, pan)))

        pos = 0
        diff_g = float(p.diffusion)
        while pos < n_tot:
            end = min(n_tot, pos + blk)
            m = end - pos
            s_blk = src[pos:end]
            # Read m samples from the front of each delay line
            r0 = d_bufs[0][:m]
            r1 = d_bufs[1][:m]
            r2 = d_bufs[2][:m]
            r3 = d_bufs[3][:m]

            # One-pole low-pass damping per line (vectorized via simple block filter)
            # y[k] = (1-d)*x[k] + d*y[k-1] approximated smoothly per block with state continuity
            d0 = (1.0 - damp) * r0 + damp * np.r_[lp_state[0], r0[:-1]]
            d1 = (1.0 - damp) * r1 + damp * np.r_[lp_state[1], r1[:-1]]
            d2 = (1.0 - damp) * r2 + damp * np.r_[lp_state[2], r2[:-1]]
            d3 = (1.0 - damp) * r3 + damp * np.r_[lp_state[3], r3[:-1]]
            lp_state[:] = [d0[-1], d1[-1], d2[-1], d3[-1]]

            # Orthogonal 4x4 Hadamard mixing matrix (unitary -> norm preserving!)
            h0 = 0.5 * (d0 + d1 + d2 + d3)
            h1 = 0.5 * (d0 - d1 + d2 - d3)
            h2 = 0.5 * (d0 + d1 - d2 - d3)
            h3 = 0.5 * (d0 - d1 - d2 + d3)

            # Write new samples to back of each delay line
            inj = s_blk * (0.5 * diff_g)
            d_bufs[0] = np.concatenate((d_bufs[0][m:], inj + gains[0] * h0))
            d_bufs[1] = np.concatenate((d_bufs[1][m:], inj + gains[1] * h1))
            d_bufs[2] = np.concatenate((d_bufs[2][m:], inj + gains[2] * h2))
            d_bufs[3] = np.concatenate((d_bufs[3][m:], inj + gains[3] * h3))

            wet_l[pos:end] += 0.5 * (r0 + r2)
            wet_r[pos:end] += 0.5 * (r1 + r3)
            pos = end

        wet = np.column_stack((wet_l, wet_r))
        if p.hpf_hz > 20.0:
            wet = sosfilt(butter(2, min(p.hpf_hz, sr * 0.45), fs=sr, btype="highpass", output="sos"), wet, axis=0)
        if p.lpf_hz > p.hpf_hz and p.lpf_hz < sr * 0.48:
            wet = sosfilt(butter(2, p.lpf_hz, fs=sr, btype="lowpass", output="sos"), wet, axis=0)

        m_ch = (wet[:, 0] + wet[:, 1]) * 0.5
        s_ch = (wet[:, 0] - wet[:, 1]) * 0.5 * float(p.stereo_width)
        return np.column_stack((m_ch + s_ch, m_ch - s_ch))

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        p = self.params
        wet = self.process_wet_tail(x, sr, tail_samples=0)
        self.stats = {"profile": p.profile, "decay_sec": float(p.decay_sec), "stable": True}
        return float(p.dry_level) * x + float(p.wet_level) * wet


class VocalDelayProcessor(Effect):
    """Bounded-feedback stereo / ping-pong filtered vocal delay with optional tempo sync."""

    name = "vocal_delay"
    latency_samples = 0

    def effective_delay_ms(self) -> float:
        p = self.params
        if p.bpm is not None and p.subdivision is not None:
            quarter_ms = 60000.0 / float(p.bpm)
            mult = {"1/4": 1.0, "1/8": 0.5, "1/8d": 0.75, "1/16": 0.25}[p.subdivision]
            return float(np.clip(quarter_ms * mult, 20.0, 2000.0))
        return float(p.delay_ms)

    def process_wet_tail(self, x: np.ndarray, sr: int, tail_samples: int = 0) -> np.ndarray:
        p = self.params
        n_in = len(x)
        n_tot = n_in + max(0, int(tail_samples))
        if n_tot == 0:
            return np.zeros((0, 2), dtype=np.float64)

        d_ms = self.effective_delay_ms()
        d_n = max(1, round(sr * d_ms / 1000.0))
        fb = float(np.clip(p.feedback, 0.0, 0.85))

        buf = np.zeros((n_tot, 2), dtype=np.float64)
        buf[:n_in] = x
        wet = np.zeros((n_tot, 2), dtype=np.float64)

        # Iterative echo taps until gain < -60 dB (vectorized & strictly bounded)
        cur = buf.copy()
        if p.mode == "ping_pong":
            # Start ping-pong from mono sum fed into Left
            m = np.mean(buf, axis=1)
            cur = np.column_stack((m, np.zeros_like(m)))

        g = 1.0
        tap = 1
        while g > 1e-3 and tap * d_n < n_tot and tap <= 32:
            shift = tap * d_n
            if p.mode == "ping_pong":
                if tap % 2 == 1:
                    wet[shift:, 0] += cur[:-shift, 0] * g
                else:
                    wet[shift:, 1] += cur[:-shift, 0] * g
            else:
                wet[shift:] += cur[:-shift] * g
            g *= fb
            tap += 1

        if p.hpf_hz > 20.0:
            wet = sosfilt(butter(2, min(p.hpf_hz, sr * 0.45), fs=sr, btype="highpass", output="sos"), wet, axis=0)
        if p.lpf_hz > p.hpf_hz and p.lpf_hz < sr * 0.48:
            wet = sosfilt(butter(2, p.lpf_hz, fs=sr, btype="lowpass", output="sos"), wet, axis=0)
        return wet

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        p = self.params
        if len(x) == 0 or p.mix <= 0.0:
            self.stats = {"effective_delay_ms": self.effective_delay_ms(), "stable": True}
            return x.copy()
        wet = self.process_wet_tail(x, sr, tail_samples=0)
        self.stats = {"effective_delay_ms": round(self.effective_delay_ms(), 2), "mode": p.mode, "stable": True}
        return x + float(p.mix) * wet


def apply_spatial_ducking(
    wet_bus: np.ndarray,
    dry_vocal: np.ndarray,
    sr: int,
    params,
) -> tuple[np.ndarray, dict[str, float]]:
    """Sidechain-duck spatial effects bus from dry vocal activity (never modifies dry vocal)."""
    if not getattr(params, "enabled", False) or float(params.max_duck_db) <= 0.0 or len(wet_bus) == 0:
        return wet_bus.copy(), {"max_duck_db": 0.0, "mean_duck_db": 0.0}

    n_tot = len(wet_bus)
    sc = np.zeros((n_tot, dry_vocal.shape[1]), dtype=np.float64)
    sc[: min(n_tot, len(dry_vocal))] = dry_vocal[: min(n_tot, len(dry_vocal))]

    env_db = np.max(_envelope_detect_ch(sc, sr, mode="rms", rms_window_ms=15.0, peak_hold_ms=0.0), axis=1)
    over = np.maximum(0.0, env_db - float(params.threshold_db))
    raw_duck = np.clip(over * 0.75, 0.0, float(params.max_duck_db))

    if float(params.hold_ms) > 0.0:
        hold_n = max(1, round(sr * float(params.hold_ms) / 1000.0))
        if hold_n % 2 == 0:
            hold_n += 1
        # Hold ducking briefly so brief syllable gaps don't pump reverb
        from scipy.ndimage import maximum_filter1d

        raw_duck = maximum_filter1d(raw_duck, size=hold_n, origin=-(hold_n // 2), mode="nearest")

    duck_env = smooth(raw_duck, sr, float(params.attack_ms), float(params.release_ms))
    out = wet_bus * amp(-duck_env)[:, None]
    return out, {
        "max_duck_db": round(float(np.max(duck_env)), 2),
        "mean_duck_db": round(float(np.mean(duck_env)), 2),
    }

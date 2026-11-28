"""Professional vocal enhancement, leveling, downward expansion, and restoration processors."""
from __future__ import annotations

from types import SimpleNamespace
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import butter, lfilter, sosfilt

from .effects import Effect
from .pro import (
    _envelope_detect_ch,
    _soft_knee_over,
    amp,
    bandpass,
    compensation,
    crossover,
    db,
    deess_pro,
    dynamic_eq_band,
    smooth,
)


def _rate_limit_envelope(env_db: np.ndarray, sr: int, max_rate_db_per_sec: float) -> np.ndarray:
    """Enforce deterministic slew-rate limit (dB/sec) on a 1D gain envelope."""
    if len(env_db) <= 1:
        return env_db.copy()
    step = max(1, round(sr / 1000.0))  # 1 ms control grid for speed & smoothness
    ds = env_db[::step]
    max_delta = float(max_rate_db_per_sec) * (float(step) / float(sr))
    vals = ds.tolist()
    out = [vals[0]] * len(vals)
    prev = vals[0]
    for i in range(1, len(vals)):
        v = vals[i]
        diff = v - prev
        if diff > max_delta:
            prev += max_delta
        elif diff < -max_delta:
            prev -= max_delta
        else:
            prev = v
        out[i] = prev
    if step == 1:
        return np.asarray(out, dtype=np.float64)
    grid = np.arange(len(out), dtype=np.float64) * step
    return np.interp(np.arange(len(env_db), dtype=np.float64), grid, np.asarray(out, dtype=np.float64))


class VocalLevelerProcessor(Effect):
    """Activity-aware, noise-floor-protected adaptive vocal phrase leveler."""

    name = "vocal_leveler"

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        p = self.params
        if len(x) == 0 or p.mix <= 0.0 or (p.max_boost_db <= 0.0 and p.max_cut_db <= 0.0):
            self.stats = {
                "max_boost_db": 0.0,
                "max_cut_db": 0.0,
                "mean_gain_db": 0.0,
                "active_ratio": 0.0,
                "noise_floor_estimated_db": float(p.noise_floor_db),
            }
            return x.copy()

        mono_pow = np.mean(x * x, axis=1)
        win_n = max(16, round(sr * p.analysis_window_ms / 1000.0))
        rms_pow = uniform_filter1d(mono_pow, size=win_n, mode="nearest")
        level_db = db(np.sqrt(np.maximum(0.0, rms_pow)))

        # Estimate quiet floor and guard against amplifying noise/breaths
        valid_lvl = level_db[level_db > -100.0]
        est_floor = float(np.percentile(valid_lvl, 10)) if len(valid_lvl) else float(p.noise_floor_db)
        eff_floor = max(float(p.noise_floor_db), est_floor + 3.0)
        eff_act = max(float(p.activity_threshold_db), eff_floor + 4.0)

        active_raw = level_db >= eff_act
        # Minimum active-event duration (60 ms) to ignore brief clicks/breaths
        min_ev = max(1, round(sr * 0.060))
        if np.any(active_raw):
            # Dilate/erode via uniform filter to bridge tiny consonant gaps while rejecting <60ms spikes
            smoothed_act = uniform_filter1d(active_raw.astype(np.float64), size=min_ev, mode="nearest")
            active = smoothed_act >= 0.5
        else:
            active = active_raw

        desired_gain = np.where(active, float(p.target_level_db) - level_db, 0.0)
        # Preserve phrase dynamics (0 = full leveling, 1 = completely bypassed)
        desired_gain *= (1.0 - float(p.preserve_phrase_dynamics))
        desired_gain = np.clip(desired_gain, -float(p.max_cut_db), float(p.max_boost_db))

        # Fade gain smoothly to 0 dB near noise floor
        floor_ramp = np.clip((level_db - eff_floor) / max(1.0, eff_act - eff_floor), 0.0, 1.0)
        desired_gain *= floor_ramp

        sm_gain = smooth(desired_gain, sr, p.smoothing_ms, p.smoothing_ms)
        rate_limited = _rate_limit_envelope(sm_gain, sr, float(p.max_gain_rate_db_per_sec))

        wet = x * amp(rate_limited)[:, None]
        y = (1.0 - float(p.mix)) * x + float(p.mix) * wet

        self.stats = {
            "max_boost_db": round(float(max(0.0, np.max(rate_limited))), 3),
            "max_cut_db": round(float(max(0.0, -np.min(rate_limited))), 3),
            "mean_gain_db": round(float(np.mean(rate_limited)), 3),
            "active_ratio": round(float(np.mean(active)), 4),
            "noise_floor_estimated_db": round(est_floor, 2),
        }
        return y


class ExpanderProcessor(Effect):
    """Transparent downward expander for noise control (never a hard gate)."""

    name = "expander"

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        p = self.params
        if len(x) == 0 or p.ratio <= 1.0 or p.max_attenuation_db <= 0.0 or p.mix <= 0.0:
            self.stats = {"max_attenuation_db": 0.0, "mean_attenuation_db": 0.0, "active_ratio": 0.0}
            return x.copy()

        # Vocal-band-weighted detection so consonant articulation & tails aren't prematurely cut
        det_sig = x
        if p.activity_protection:
            det_sig = sosfilt(butter(2, min(150.0, sr * 0.4), fs=sr, btype="highpass", output="sos"), x, axis=0)
        env_db = _envelope_detect_ch(det_sig, sr, mode="rms", rms_window_ms=15.0, peak_hold_ms=0.0)
        env_linked = np.max(env_db, axis=1)

        eff_thresh = float(p.threshold_db)
        if p.adaptive_noise_floor and len(env_linked) > 16:
            valid = env_linked[env_linked > -110.0]
            if len(valid):
                floor_p10 = float(np.percentile(valid, 10))
                eff_thresh = max(eff_thresh, min(eff_thresh + 6.0, floor_p10 + 4.0))

        # Soft-knee downward expansion below threshold
        under = eff_thresh - env_linked
        # Hysteresis prevents rapid chatter near threshold
        hyst = float(p.hysteresis_db)
        over_knee = _soft_knee_over(under - hyst * 0.5, float(p.knee_db))
        slope = 1.0 - 1.0 / float(p.ratio)
        raw_att = np.clip(over_knee * slope, 0.0, float(p.max_attenuation_db))

        # Hold window prevents truncating consonant tails between words
        if p.hold_ms > 0.0:
            hold_n = max(1, round(sr * p.hold_ms / 1000.0))
            if hold_n % 2 == 0:
                hold_n += 1
            # Minimum attenuation over hold window = hold open before releasing into attenuation
            from scipy.ndimage import minimum_filter1d

            raw_att = minimum_filter1d(raw_att, size=hold_n, origin=-(hold_n // 2), mode="nearest")

        # Attack here is recovery (gain rising -> attenuation falling), release is attenuation engaging
        att_env = smooth(raw_att, sr, p.release_ms, p.attack_ms)
        wet = x * amp(-att_env)[:, None]
        y = (1.0 - float(p.mix)) * x + float(p.mix) * wet

        self.stats = {
            "max_attenuation_db": round(float(np.max(att_env)), 3),
            "mean_attenuation_db": round(float(np.mean(att_env)), 3),
            "active_ratio": round(float(np.mean(att_env > 0.25)), 4),
            "effective_threshold_db": round(eff_thresh, 2),
        }
        return y


class VocalPresenceProcessor(Effect):
    """Composable vocal presence & clarity engine reusing validated EQ, Dynamic EQ, Saturation, and De-Esser."""

    name = "vocal_presence"

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        p = self.params
        if len(x) == 0 or p.mix <= 0.0:
            self.stats = {"resolved_effective_stages": []}
            return x.copy()

        is_stereo_mix = p.input_mode == "stereo_mix"
        max_chg = float(p.maximum_tonal_change_db)
        # On stereo mixes, keep tonal moves conservative and target Mid channel gently with center_protection
        scale = 0.65 if is_stereo_mix else 1.0
        eq_chan = "mid" if (is_stereo_mix and p.center_protection >= 0.3) else "stereo"
        center_scale = (1.0 - 0.35 * float(p.center_protection)) if is_stereo_mix else 1.0

        from mastercli.dsp.core_upgrade import EqProcessor, SaturationProcessor
        from mastercli.schemas.recipe import EqBand, EqParams, SaturationParams

        bands: list[EqBand] = []
        # 1. Low-mid corrective / warmth balance (preserving body!)
        mud_cut = -min(max_chg * 0.6, 1.5 * float(p.clarity_strength) * scale * (1.0 - 0.5 * float(p.body_preservation)))
        if abs(mud_cut) >= 0.1:
            bands.append(
                EqBand(
                    channel=eq_chan,
                    type="bell",
                    freq_hz=300.0,
                    gain_db=round(mud_cut * center_scale, 2),
                    q=1.2,
                    dynamic_db=round(mud_cut * 0.5, 2),
                    dynamic_threshold_db=-26.0,
                    dynamic_attack_ms=15.0,
                    dynamic_release_ms=120.0,
                )
            )
        if p.warmth_strength > 0.0:
            warm_gain = min(max_chg * 0.6, 1.8 * float(p.warmth_strength) * scale * center_scale)
            bands.append(EqBand(channel=eq_chan, type="bell", freq_hz=180.0, gain_db=round(warm_gain, 2), q=0.9))

        # 2. Clarity & Presence-band enhancement (2.2 kHz - 4 kHz) with harshness protection
        if p.clarity_strength > 0.0:
            clar_gain = min(max_chg, 2.2 * float(p.clarity_strength) * scale * center_scale)
            bands.append(EqBand(channel=eq_chan, type="bell", freq_hz=2400.0, gain_db=round(clar_gain, 2), q=1.1))
        if p.presence_strength > 0.0:
            pres_gain = min(max_chg, 2.0 * float(p.presence_strength) * scale * center_scale)
            bands.append(EqBand(channel=eq_chan, type="bell", freq_hz=3800.0, gain_db=round(pres_gain, 2), q=1.2))
        if p.harshness_protection > 0.1:
            harsh_dyn = -min(max_chg, 2.0 * float(p.harshness_protection) * scale)
            bands.append(
                EqBand(
                    channel=eq_chan,
                    type="bell",
                    freq_hz=3200.0,
                    gain_db=0.0,
                    q=2.2,
                    dynamic_db=round(harsh_dyn, 2),
                    dynamic_threshold_db=-24.0,
                    dynamic_attack_ms=8.0,
                    dynamic_release_ms=90.0,
                    dynamic_mode="relative",
                )
            )
        if p.air_strength > 0.0:
            air_gain = min(max_chg, 2.2 * float(p.air_strength) * scale * center_scale)
            bands.append(EqBand(channel=eq_chan, type="high_shelf", freq_hz=10500.0, gain_db=round(air_gain, 2), q=0.7))

        resolved_stages: list[dict[str, object]] = []
        work = x.copy()
        if bands:
            eq_params = EqParams(phase_mode="minimum", bands=bands, auto_gain=False)
            eq_proc = EqProcessor(eq_params)
            work = eq_proc.process(work, sr)
            resolved_stages.append({"module": "eq", "bands": len(bands), "stats": eq_proc.stats})

        # 3. Frequency-selective harmonic warmth/presence
        if p.warmth_strength > 0.15 or p.presence_strength > 0.25:
            drive = round(min(4.0, 1.0 + 2.0 * max(float(p.warmth_strength), float(p.presence_strength))), 2)
            sat_params = SaturationParams(
                mode="mixed",
                drive_db=drive,
                mix=round(0.12 * scale, 3),
                oversample=4,
                band_focus="upper_presence" if p.presence_strength > p.warmth_strength else "low_mid_warmth",
            )
            sat_proc = SaturationProcessor(sat_params)
            work = sat_proc.process(work, sr)
            resolved_stages.append({"module": "saturation", "drive_db": drive, "band_focus": sat_params.band_focus})

        # 4. Adaptive sibilance protection
        if p.sibilance_protection > 0.05:
            max_cut = round(min(4.0 if is_stereo_mix else 8.0, (2.5 if is_stereo_mix else 6.0) * float(p.sibilance_protection)), 2)
            deess_spec = SimpleNamespace(
                freq_hz=6800.0,
                q=1.8,
                threshold_db=-28.0,
                max_cut_db=max_cut,
                attack_ms=2.0,
                release_ms=55.0,
                mode="split_band",
                detector_mode="relative",
                detector_type="rms",
                bandwidth_hz=None,
                relative_threshold_db=-6.0,
                ratio=3.0,
                channel="mid" if is_stereo_mix else "stereo",
                stereo_link=1.0,
                adaptive_threshold=True,
                mix=1.0,
            )
            work, ds_stats = deess_pro(work, sr, deess_spec)
            resolved_stages.append({"module": "deesser", "max_cut_db": max_cut, "stats": ds_stats})

        # 5. Gain compensation + wet/dry mix
        work = compensation(x, work, sr, max_db=4.0)
        y = (1.0 - float(p.mix)) * x + float(p.mix) * work
        self.stats = {"resolved_effective_stages": resolved_stages, "input_mode": p.input_mode}
        return y


class PlosiveControlProcessor(Effect):
    """Localized low-frequency plosive burst attenuator (avoids excessive full-track HPF)."""

    name = "plosive_control"

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        p = self.params
        if len(x) == 0 or p.max_cut_db <= 0.0:
            self.stats = {"max_gain_reduction_db": 0.0, "detected_plosives": 0}
            return x.copy()
        low, rest = crossover(x, sr, float(p.freq_hz))
        low_env = np.max(_envelope_detect_ch(low, sr, mode="peak", peak_hold_ms=3.0), axis=1)
        mid_bp = bandpass(x, sr, 600.0, 0.8)
        mid_env = np.max(_envelope_detect_ch(mid_bp, sr, mode="rms", rms_window_ms=30.0, peak_hold_ms=0.0), axis=1)
        # Plosive: low-end burst exceeds threshold AND exceeds midband energy by > 4 dB
        over = np.maximum(0.0, np.minimum(low_env - float(p.threshold_db), (low_env - mid_env) - 4.0))
        raw_gr = np.clip(over * 0.7, 0.0, float(p.max_cut_db))
        gr = smooth(raw_gr, sr, p.attack_ms, p.release_ms)
        self.stats = {
            "max_gain_reduction_db": round(float(np.max(gr)), 3),
            "active_ratio": round(float(np.mean(gr > 0.3)), 4),
        }
        return rest + low * amp(-gr)[:, None]


class BreathControlProcessor(Effect):
    """Conservative breath attenuator for isolated vocals (preserves consonants and natural breathing)."""

    name = "breath_control"

    def process(self, x: np.ndarray, sr: int) -> np.ndarray:
        p = self.params
        if len(x) == 0 or p.max_attenuation_db <= 0.0:
            self.stats = {"detected_breaths": 0, "ambiguous_detections": 0, "max_attenuation_db": 0.0}
            return x.copy()
        # Voiced harmonic core (120-800 Hz) vs unvoiced/breath HF (1.5-8 kHz)
        voiced_bp = bandpass(x, sr, 320.0, 0.7)
        breath_bp = bandpass(x, sr, 3500.0, 0.6)
        v_env = np.max(_envelope_detect_ch(voiced_bp, sr, mode="rms", rms_window_ms=25.0, peak_hold_ms=0.0), axis=1)
        b_env = np.max(_envelope_detect_ch(breath_bp, sr, mode="rms", rms_window_ms=25.0, peak_hold_ms=0.0), axis=1)

        # Breath heuristic: moderate HF energy (-52..-22 dBFS) with low voiced core (b_env > v_env - 2 dB)
        sens_shift = (float(p.sensitivity) - 0.5) * 6.0
        is_breath_cand = (b_env > (-52.0 - sens_shift)) & (b_env < -20.0) & ((b_env - v_env) > (-2.0 - sens_shift * 0.5))
        # Duration gating: only regions between min_breath_ms and max_breath_ms
        step = max(1, round(sr * 0.010))  # 10 ms frames
        frames = is_breath_cand[::step]
        gain_frames = np.zeros(len(frames), dtype=np.float64)
        min_f = max(1, round(p.min_breath_ms / 10.0))
        max_f = max(min_f + 1, round(p.max_breath_ms / 10.0))

        detected = 0
        ambiguous = 0
        i = 0
        while i < len(frames):
            if frames[i]:
                j = i
                while j < len(frames) and frames[j]:
                    j += 1
                dur_f = j - i
                if min_f <= dur_f <= max_f:
                    gain_frames[i:j] = float(p.max_attenuation_db)
                    detected += 1
                elif dur_f < min_f and dur_f >= max(2, min_f // 2):
                    ambiguous += 1
                i = j
            else:
                i += 1

        grid = np.arange(len(gain_frames), dtype=np.float64) * step
        att_full = np.interp(np.arange(len(x), dtype=np.float64), grid, gain_frames)
        att_sm = smooth(att_full, sr, 25.0, 40.0)
        self.stats = {
            "detected_breaths": detected,
            "ambiguous_detections": ambiguous,
            "max_attenuation_db": round(float(np.max(att_sm)), 3),
        }
        return x * amp(-att_sm)[:, None]


VOCAL_EFFECTS = {
    cls.name: cls
    for cls in (
        VocalLevelerProcessor,
        ExpanderProcessor,
        VocalPresenceProcessor,
        PlosiveControlProcessor,
        BreathControlProcessor,
    )
}

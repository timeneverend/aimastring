"""Vocal Intelligence Analyzer, Vocal Frequency Regions, Stem Masking, Profiles, and Vocal QC."""
from __future__ import annotations

from typing import Any, Literal, Optional
import numpy as np
from scipy.ndimage import uniform_filter1d

from mastercli.metering.precision import FLOOR
from mastercli.metering.spectral import UnifiedSpectrum, compute_unified_spectrum
from mastercli.schemas.intelligence import (
    MaskingAnalysis,
    MusicalSectionProfile,
    SpectralIntelligence,
    VocalFinding,
    VocalIntelligenceAnalysis,
    VocalRegionMetric,
)

VOCAL_8_REGIONS: dict[str, tuple[float, float]] = {
    "subsonic_plosive_20_100": (20.0, 100.0),
    "body_warmth_100_250": (100.0, 250.0),
    "muddiness_250_500": (250.0, 500.0),
    "boxiness_nasal_500_1k5": (500.0, 1500.0),
    "intelligibility_1k5_3k": (1500.0, 3000.0),
    "presence_harshness_3k_5k": (3000.0, 5000.0),
    "sibilance_5k_10k": (5000.0, 10000.0),
    "air_10k_20k": (10000.0, 20000.0),
}

VOCAL_PROCESSING_PROFILES: dict[str, dict[str, Any]] = {
    "clean_natural": {
        "intended_input_type": "isolated_vocal | supplied_vocal_stem | stereo_proxy",
        "objective": "Transparent clarity and dynamic stability with minimal tonal coloration.",
        "processor_order": ["pre_stage", "expander", "vocal_leveler", "eq", "deesser", "bus_comp", "limiter"],
        "activation_criteria": "Use when source already has balanced tone and needs gentle dynamic/sibilance polish.",
        "conservative_ranges": {"eq_db": [-2.0, 2.0], "comp_ratio": [1.5, 2.5], "deesser_max_cut_db": [1.5, 4.0]},
        "risks": ["Over-deessing can dull natural consonant articulation."],
        "required_qc_checks": ["presence_delta_db", "sibilance_burst_delta", "crest_factor_delta_db"],
        "bypass_conditions": {"expander": "noise_floor_dbfs < -65", "vocal_leveler": "input_mode == stereo_proxy"},
    },
    "modern_pop": {
        "intended_input_type": "isolated_vocal | supplied_vocal_stem | stereo_proxy",
        "objective": "Forward intelligibility, controlled sibilance, and smooth phrase consistency.",
        "processor_order": ["pre_stage", "vocal_leveler", "eq", "deesser", "bus_comp", "vocal_presence", "exciter", "limiter"],
        "activation_criteria": "Use when presence_harshness_3k_5k or intelligibility_1k5_3k trails target balance.",
        "conservative_ranges": {"eq_db": [-2.5, 3.0], "comp_ratio": [2.0, 3.8], "deesser_max_cut_db": [2.0, 6.0]},
        "risks": ["3-5 kHz boost combined with exciter can cause listening fatigue or harsh sibilance."],
        "required_qc_checks": ["presence_delta_db", "sibilance_delta_db", "mono_compatibility"],
        "bypass_conditions": {"exciter": "air_10k_20k_rel_db > 1.5"},
    },
    "warm_intimate": {
        "intended_input_type": "isolated_vocal | supplied_vocal_stem | stereo_proxy",
        "objective": "Preserve 100-250 Hz body and smooth upper-mid glare with gentle even-harmonic warmth.",
        "processor_order": ["pre_stage", "eq", "bus_comp", "saturation", "deesser", "limiter"],
        "activation_criteria": "Use when vocal sounds thin or upper-mid forward.",
        "conservative_ranges": {"eq_db": [-2.0, 2.5], "saturation_drive_db": [0.5, 2.5], "comp_ratio": [1.5, 2.5]},
        "risks": ["Excessive 150-350 Hz boost can increase muddiness and mask intelligibility."],
        "required_qc_checks": ["body_warmth_delta_db", "muddiness_delta_db"],
        "bypass_conditions": {"saturation": "harmonic_distortion_elevated"},
    },
    "bright_airy": {
        "intended_input_type": "isolated_vocal | supplied_vocal_stem | stereo_proxy",
        "objective": "Open top-end air (10-16 kHz) without boosting 5-8 kHz sibilance.",
        "processor_order": ["pre_stage", "eq", "deesser", "exciter", "limiter"],
        "activation_criteria": "Use when air_10k_20k is available and attenuated relative to presence.",
        "conservative_ranges": {"high_shelf_db": [0.5, 2.5], "exciter_mix": [0.05, 0.2], "deesser_max_cut_db": [2.0, 5.0]},
        "risks": ["Boosting air on lossy/bandlimited sources amplifies high-frequency noise or artifacts."],
        "required_qc_checks": ["air_delta_db", "sibilance_burst_delta", "noise_floor_delta_db"],
        "bypass_conditions": {"exciter": "air_10k_20k_available == False or suspected_lossy_source"},
    },
    "powerful_rock": {
        "intended_input_type": "isolated_vocal | supplied_vocal_stem | stereo_proxy",
        "objective": "Cut through dense guitars/drums via 1.5-4 kHz articulation and controlled saturation.",
        "processor_order": ["pre_stage", "eq", "bus_comp", "saturation", "deesser", "limiter"],
        "activation_criteria": "Use when midrange_crowding or dense-section masking reduces vocal intelligibility.",
        "conservative_ranges": {"eq_db": [-2.5, 3.0], "comp_ratio": [2.0, 4.0], "saturation_drive_db": [1.0, 3.5]},
        "risks": ["Aggressive 2-4 kHz boost on stereo mix elevates guitar harshness."],
        "required_qc_checks": ["intelligibility_delta_db", "center_stability", "crest_factor_delta_db"],
        "bypass_conditions": {"saturation": "crest_factor_delta_db < -4.0"},
    },
    "rap_hip_hop": {
        "intended_input_type": "isolated_vocal | supplied_vocal_stem | stereo_proxy",
        "objective": "Tight transient articulation, plosive control, and crisp consonant presence.",
        "processor_order": ["pre_stage", "plosive_control", "vocal_leveler", "bus_comp", "eq", "deesser", "limiter"],
        "activation_criteria": "Use for rhythmic speech/rap with fast consonant transients and plosive bursts.",
        "conservative_ranges": {"comp_ratio": [2.5, 4.0], "deesser_max_cut_db": [2.0, 6.0], "plosive_max_cut_db": [2.0, 5.0]},
        "risks": ["Over-compression smears syllable attacks; excessive de-essing lisps fast consonants."],
        "required_qc_checks": ["transient_articulation_delta_db", "sibilance_delta_db"],
        "bypass_conditions": {"plosive_control": "plosive_burst_count == 0"},
    },
    "soft_acoustic": {
        "intended_input_type": "isolated_vocal | supplied_vocal_stem | stereo_proxy",
        "objective": "Gentle noise-floor management and natural dynamic preservation.",
        "processor_order": ["pre_stage", "expander", "eq", "bus_comp", "limiter"],
        "activation_criteria": "Use for sparse acoustic arrangements with wide phrase dynamics.",
        "conservative_ranges": {"expander_ratio": [1.2, 2.0], "comp_ratio": [1.2, 2.0], "eq_db": [-1.5, 2.0]},
        "risks": ["Expander or leveler can chop quiet breaths and delicate vocal tails."],
        "required_qc_checks": ["noise_floor_delta_db", "phrase_dynamic_spread_delta_db"],
        "bypass_conditions": {"expander": "noise_floor_dbfs < -62"},
    },
    "buried_in_stereo_mix": {
        "intended_input_type": "stereo_proxy",
        "objective": "Conservative Mid-channel clarity and low-mid congestion relief without hollowing the mix.",
        "processor_order": ["pre_stage", "eq", "vocal_presence", "deesser", "bus_comp", "limiter"],
        "activation_criteria": "Use when center intelligibility lags surrounding side/low-mid energy in stereo_proxy mode.",
        "conservative_ranges": {"mid_eq_db": [-2.0, 2.0], "maximum_tonal_change_db": [1.0, 2.5]},
        "risks": ["Mid-channel EQ affects kick, snare, and bass; never treat Mid as an isolated vocal."],
        "required_qc_checks": ["center_stability", "mono_sum_loss_db", "body_warmth_delta_db"],
        "bypass_conditions": {"vocal_presence": "presence_harshness_3k_5k_rel_db > 2.5"},
    },
    "harsh_or_sibilant": {
        "intended_input_type": "isolated_vocal | supplied_vocal_stem | stereo_proxy",
        "objective": "Targeted dynamic resonance suppression and adaptive split-band de-essing.",
        "processor_order": ["pre_stage", "eq", "resonance", "deesser", "bus_comp", "limiter"],
        "activation_criteria": "Use when sibilance_burst_density_per_sec or 3-5 kHz glare is elevated.",
        "conservative_ranges": {"dynamic_eq_db": [-4.0, -1.0], "deesser_max_cut_db": [2.0, 6.0]},
        "risks": ["Static cuts in 3-8 kHz make vocals sound muffled; prefer dynamic attenuation."],
        "required_qc_checks": ["sibilance_delta_db", "presence_delta_db"],
        "bypass_conditions": {"resonance": "no_midrange_resonances_detected"},
    },
    "cinematic_atmospheric": {
        "intended_input_type": "isolated_vocal | supplied_vocal_stem",
        "objective": "Lush spacious vocal tail with ducked dark hall reverb and preserved dry articulation.",
        "processor_order": ["pre_stage", "noise_reduction", "eq", "deesser", "bus_comp", "vocal_reverb", "vocal_delay"],
        "activation_criteria": "Use for cinematic/ambient isolated vocals requesting spacious depth.",
        "conservative_ranges": {"reverb_decay_sec": [2.0, 4.5], "reverb_wet_level": [0.15, 0.35], "duck_max_db": [3.0, 8.0]},
        "risks": ["Excessive un-ducked reverb washes out consonant intelligibility and clogs midrange."],
        "required_qc_checks": ["mono_compatibility", "peak_headroom_dbfs", "effect_tail_behavior"],
        "bypass_conditions": {"vocal_reverb": "existing_room_reverb_high"},
    },
    "spacious_ballad": {
        "intended_input_type": "isolated_vocal | supplied_vocal_stem",
        "objective": "Warm, intimate lead with smooth plate reverb and gentle tempo-synced slap/quarter delay.",
        "processor_order": ["pre_stage", "vocal_leveler", "eq", "deesser", "bus_comp", "vocal_reverb", "vocal_delay"],
        "activation_criteria": "Use for expressive ballads where phrase dynamics and smooth tails matter.",
        "conservative_ranges": {"reverb_decay_sec": [1.4, 2.8], "delay_mix": [0.08, 0.2], "comp_ratio": [1.8, 3.0]},
        "risks": ["Heavy leveling or fast compression flattens emotional ballad crescendos."],
        "required_qc_checks": ["phrase_dynamic_spread_delta_db", "sibilance_delta_db"],
        "bypass_conditions": {"vocal_delay": "bpm_not_provided"},
    },
    "transparent_restoration": {
        "intended_input_type": "isolated_vocal | supplied_vocal_stem",
        "objective": "Clean recording defects (hum, clicks, mild clipping, steady noise) with minimal tonal change.",
        "processor_order": ["de_clip", "de_hum", "de_click", "noise_reduction", "pre_stage"],
        "activation_criteria": "Use when analysis detects hum, impulsive clicks, flat-top clipping, or elevated noise floor.",
        "conservative_ranges": {"noise_reduction_db": [4.0, 12.0], "de_hum_max_db": [6.0, 18.0]},
        "risks": ["Over-denoising introduces musical noise and strips quiet consonant tails."],
        "required_qc_checks": ["estimated_noise_reduction_db", "harmonic_preservation", "repaired_regions"],
        "bypass_conditions": {"de_hum": "hum_confidence < 0.6", "de_clip": "hard_clipped_samples == 0"},
    },
}


def _compute_vocal_regions(uni: UnifiedSpectrum, sr: int) -> dict[str, VocalRegionMetric]:
    nyq_lim = 0.485 * sr
    raw_abs: dict[str, float] = {}
    avail_map: dict[str, bool] = {}
    mid_map: dict[str, float] = {}
    s2m_map: dict[str, float] = {}

    for rname, (lo, hi) in VOCAL_8_REGIONS.items():
        if lo >= nyq_lim:
            avail_map[rname] = False
            raw_abs[rname] = FLOOR
            continue
        mask = (uni.freqs >= lo) & (uni.freqs < min(hi, 0.49 * sr))
        if not np.any(mask):
            avail_map[rname] = False
            raw_abs[rname] = FLOOR
            continue
        avail_map[rname] = True
        p_st = float(np.sum(uni.p_stereo[mask]))
        p_m = float(np.sum(uni.p_mid[mask]))
        p_s = float(np.sum(uni.p_side[mask]))
        raw_abs[rname] = round(float(max(FLOOR, 10.0 * np.log10(max(p_st, 1e-15)))), 2)
        mid_map[rname] = round(float(max(FLOOR, 10.0 * np.log10(max(p_m, 1e-15)))), 2)
        s2m_map[rname] = round(float(10.0 * np.log10(max(p_s, 1e-15) / max(p_m, 1e-15))), 2)

    avail_vals = [raw_abs[r] for r in VOCAL_8_REGIONS if avail_map[r]]
    mean_v = float(np.mean(avail_vals)) if avail_vals else FLOOR
    is_sil = not avail_vals or max(avail_vals) <= -118.0

    regions: dict[str, VocalRegionMetric] = {}
    for rname, (lo, hi) in VOCAL_8_REGIONS.items():
        if not avail_map[rname]:
            regions[rname] = VocalRegionMetric(region_id=rname, low_hz=lo, high_hz=hi, available=False)
        else:
            rel = 0.0 if is_sil else round(raw_abs[rname] - mean_v, 2)
            regions[rname] = VocalRegionMetric(
                region_id=rname,
                low_hz=lo,
                high_hz=hi,
                available=True,
                rel_db=rel,
                abs_dbfs=raw_abs[rname],
                mid_dbfs=mid_map[rname],
                side_to_mid_db=s2m_map[rname],
            )
    return regions


def compute_vocal_intelligence(
    audio: np.ndarray,
    sr: int,
    *,
    input_mode: Literal["stereo_proxy", "isolated_vocal", "supplied_vocal_stem", "estimated_vocal_stem"] = "stereo_proxy",
    unified_spec: Optional[UnifiedSpectrum] = None,
    spectral: Optional[SpectralIntelligence] = None,
    masking: Optional[MaskingAnalysis] = None,
    sections: Optional[list[MusicalSectionProfile]] = None,
) -> VocalIntelligenceAnalysis:
    """Analyze vocal-relevant spectral regions, bursts, dynamics, and center energy with explicit limitations."""
    from mastercli.dsp.pro import _envelope_detect_ch, bandpass, db

    arr = np.asarray(audio, dtype=np.float64)
    uni = unified_spec if unified_spec is not None else compute_unified_spectrum(arr, sr)
    regions = _compute_vocal_regions(uni, sr)

    limitations = [
        "All vocal findings in 'stereo_proxy' mode are aggregate center/band proxies, not isolated vocal extraction.",
        "Confidence values are heuristic engineering estimates derived from spectral/temporal ratios, not statistical probabilities.",
    ]

    if len(arr) < 32 or float(np.max(np.abs(arr))) < 1e-6:
        return VocalIntelligenceAnalysis(
            input_mode=input_mode,
            is_silent=True,
            region_metrics=regions,
            limitations=limitations,
        )

    # Center energy & stereo consistency in vocal core (250 Hz - 4 kHz)
    core_mask = (uni.freqs >= 250.0) & (uni.freqs <= min(4000.0, 0.48 * sr))
    p_m_core = float(np.sum(uni.p_mid[core_mask])) if np.any(core_mask) else 0.0
    p_s_core = float(np.sum(uni.p_side[core_mask])) if np.any(core_mask) else 0.0
    center_ratio = round(float(p_m_core / max(p_m_core + p_s_core, 1e-15)), 3)

    # Harmonic-like pitch/tonal prominence heuristic in 120-1200 Hz
    harm_mask = (uni.freqs >= 120.0) & (uni.freqs <= min(1200.0, 0.45 * sr))
    if np.any(harm_mask):
        p_h = uni.p_mid[harm_mask]
        peak_to_med = float(np.max(p_h) / max(float(np.median(p_h)), 1e-15))
        vocal_harm_like = round(float(np.clip(np.log10(max(1.0, peak_to_med)) / 2.5, 0.0, 1.0)), 3)
    else:
        vocal_harm_like = 0.0

    # Bound time-domain scans on long tracks (> 50 s) using 10 deterministic 5 s slices
    max_env_samples = int(50 * sr)
    if len(arr) > max_env_samples:
        c_len = int(5 * sr)
        e_starts = np.linspace(0, len(arr) - c_len, 10, dtype=int)
        env_src = np.concatenate([arr[s : s + c_len] for s in e_starts], axis=0)
    else:
        env_src = arr

    # Short-term dynamics & noise floor (vectorized)
    mono_env = 0.5 * (env_src[:, 0] + (env_src[:, 1] if env_src.shape[1] > 1 else env_src[:, 0]))
    win_n = max(16, round(0.15 * sr))
    n_win = len(mono_env) // win_n
    if n_win >= 2:
        blocks = mono_env[: n_win * win_n].reshape(n_win, win_n)
        rms_series = np.sqrt(np.mean(blocks * blocks, axis=1))
        rms_db = db(rms_series)
        noise_floor = round(float(np.percentile(rms_db, 10)), 2)
        active_rms = rms_db[rms_db > noise_floor + 6.0]
        phrase_spread = round(float(np.percentile(active_rms, 90) - np.percentile(active_rms, 10)), 2) if len(active_rms) >= 4 else 0.0
    else:
        noise_floor = round(float(db(np.sqrt(np.mean(mono_env * mono_env)))), 2)
        phrase_spread = 0.0

    # Sibilance (5-10 kHz vs 200-2000 Hz) & Plosive (20-100 Hz vs 300-1500 Hz) burst detection

    dur_sec = max(0.05, len(env_src) / float(sr))
    sib_bp = bandpass(env_src, sr, 7000.0, 1.4)
    body_bp = bandpass(env_src, sr, 700.0, 0.7)
    sib_env = np.max(_envelope_detect_ch(sib_bp, sr, mode="rms", rms_window_ms=8.0, peak_hold_ms=0.0), axis=1)
    body_env = np.max(_envelope_detect_ch(body_bp, sr, mode="rms", rms_window_ms=25.0, peak_hold_ms=0.0), axis=1)
    ds = max(1, round(0.010 * sr))
    sib_ds = sib_env[::ds]
    body_ds = body_env[::ds]
    sib_flags = (sib_ds > -45.0) & ((sib_ds - body_ds) > -4.0)
    sib_bursts = int(np.sum(np.diff(sib_flags.astype(int), prepend=0) == 1))
    sib_density = round(sib_bursts / dur_sec, 2)

    low_bp = bandpass(env_src, sr, 65.0, 0.8)
    low_env = np.max(_envelope_detect_ch(low_bp, sr, mode="peak", peak_hold_ms=3.0), axis=1)[::ds]
    plos_flags = (low_env > -30.0) & ((low_env - body_ds) > 6.0)
    plos_bursts = int(np.sum(np.diff(plos_flags.astype(int), prepend=0) == 1))

    breath_count = 0
    if input_mode in ("isolated_vocal", "supplied_vocal_stem"):
        br_flags = (sib_ds > -52.0) & (sib_ds < -24.0) & ((sib_ds - body_ds) > -1.5)
        breath_count = int(np.sum(np.diff(br_flags.astype(int), prepend=0) == 1))

    # Build evidence-based VocalFindings
    findings: list[VocalFinding] = []
    mode_conf_scale = 0.9 if input_mode in ("isolated_vocal", "supplied_vocal_stem") else 0.65

    mud = regions.get("muddiness_250_500")
    intel = regions.get("intelligibility_1k5_3k")
    pres = regions.get("presence_harshness_3k_5k")
    sib_r = regions.get("sibilance_5k_10k")

    if mud and mud.available and mud.rel_db is not None and mud.rel_db > 3.5:
        findings.append(
            VocalFinding(
                finding_id="vocal_low_mid_congestion",
                input_mode=input_mode,
                description=f"250-500 Hz energy ({mud.rel_db:+.1f} dB rel) is elevated, which may mask vocal clarity.",
                supporting_measurements={"muddiness_250_500_rel_db": mud.rel_db},
                frequency_range_hz=[250.0, 500.0],
                severity="moderate" if mud.rel_db > 6.0 else "advisory",
                confidence=round(min(0.88, 0.55 * mode_conf_scale + 0.05 * mud.rel_db), 2),
                suggested_processors=["eq", "vocal_presence"],
                potential_risks=["Over-cutting 250-400 Hz can thin vocal body and warmth."],
                limitations=limitations[0],
            )
        )

    if intel and intel.available and intel.rel_db is not None and intel.rel_db < -3.0:
        findings.append(
            VocalFinding(
                finding_id="vocal_intelligibility_dip",
                input_mode=input_mode,
                description=f"1.5-3 kHz intelligibility region ({intel.rel_db:+.1f} dB rel) sits below average band energy.",
                supporting_measurements={"intelligibility_1k5_3k_rel_db": intel.rel_db, "center_energy_ratio": center_ratio},
                frequency_range_hz=[1500.0, 3000.0],
                severity="advisory",
                confidence=round(min(0.85, 0.60 * mode_conf_scale + 0.04 * abs(intel.rel_db)), 2),
                suggested_processors=["eq", "vocal_presence"],
                potential_risks=["Excessive 2-3 kHz boost can increase listening fatigue on dense mixes."],
                limitations=limitations[0],
            )
        )

    if pres and pres.available and pres.rel_db is not None and pres.rel_db > 3.5:
        findings.append(
            VocalFinding(
                finding_id="vocal_presence_harshness_risk",
                input_mode=input_mode,
                description=f"3-5 kHz presence energy ({pres.rel_db:+.1f} dB rel) is elevated, indicating potential harshness.",
                supporting_measurements={"presence_harshness_3k_5k_rel_db": pres.rel_db},
                frequency_range_hz=[3000.0, 5000.0],
                severity="moderate" if pres.rel_db > 5.5 else "advisory",
                confidence=round(min(0.88, 0.55 * mode_conf_scale + 0.05 * pres.rel_db), 2),
                suggested_processors=["eq", "resonance"],
                potential_risks=["Static cuts in 3-5 kHz can dull vocal immediacy; prefer dynamic EQ."],
                limitations=limitations[0],
            )
        )

    if sib_bursts >= 2 and sib_density >= 0.4:
        findings.append(
            VocalFinding(
                finding_id="vocal_potential_sibilance",
                input_mode=input_mode,
                description=f"Detected {sib_bursts} intermittent 5-10 kHz bursts ({sib_density:.2f}/sec) relative to midband body.",
                supporting_measurements={
                    "sibilance_burst_count": float(sib_bursts),
                    "sibilance_burst_density_per_sec": sib_density,
                    "sibilance_5k_10k_rel_db": float(sib_r.rel_db) if (sib_r and sib_r.rel_db is not None) else 0.0,
                },
                frequency_range_hz=[5000.0, 10000.0],
                severity="moderate" if sib_density > 1.5 else "advisory",
                confidence=round(min(0.86, 0.50 * mode_conf_scale + 0.1 * min(3.0, sib_density)), 2),
                suggested_processors=["deesser"],
                potential_risks=["On stereo mixes, aggressive de-essing can dull cymbals and hi-hats."],
                limitations="In stereo_proxy mode, hi-hats/cymbals can trigger high-frequency burst counters.",
            )
        )

    return VocalIntelligenceAnalysis(
        input_mode=input_mode,
        is_silent=False,
        vocal_harmonic_likelihood=vocal_harm_like,
        center_energy_ratio=center_ratio,
        stereo_consistency=round(center_ratio, 3),
        noise_floor_dbfs=noise_floor,
        phrase_dynamic_spread_db=phrase_spread,
        transient_articulation_db=round(float(np.percentile(sib_env - body_env, 90)), 2) if len(sib_env) else 0.0,
        sibilance_burst_count=sib_bursts,
        sibilance_burst_density_per_sec=sib_density,
        plosive_burst_count=plos_bursts,
        breath_candidate_count=breath_count,
        region_metrics=regions,
        findings=findings,
        limitations=limitations,
    )


def compute_stem_vocal_masking(
    vocal_audio: np.ndarray,
    inst_audio: np.ndarray,
    sr: int,
) -> dict[str, Any]:
    """Compute vocal-to-instrument masking relationships when aligned stems are explicitly supplied."""
    v_uni = compute_unified_spectrum(vocal_audio, sr, n_fft_max=16384)
    i_uni = compute_unified_spectrum(inst_audio, sr, n_fft_max=16384)
    v_reg = _compute_vocal_regions(v_uni, sr)
    i_reg = _compute_vocal_regions(i_uni, sr)

    ratios: dict[str, Optional[float]] = {}
    target_duck_freqs: list[float] = []
    for rname, vm in v_reg.items():
        im = i_reg.get(rname)
        if not vm.available or not im or not im.available or vm.abs_dbfs is None or im.abs_dbfs is None:
            ratios[rname] = None
            continue
        diff = round(float(vm.abs_dbfs - im.abs_dbfs), 2)
        ratios[rname] = diff
        if rname in ("muddiness_250_500", "boxiness_nasal_500_1k5", "intelligibility_1k5_3k", "presence_harshness_3k_5k"):
            if diff < -3.0:
                target_duck_freqs.append(round(float(np.sqrt(vm.low_hz * vm.high_hz)), 1))

    v_rms = float(np.sqrt(np.mean(vocal_audio * vocal_audio)))
    i_rms = float(np.sqrt(np.mean(inst_audio * inst_audio)))
    overall_ratio_db = round(float(20.0 * np.log10(max(v_rms, 1e-12) / max(i_rms, 1e-12))), 2)

    # Time-dependent vocal activity
    win = max(16, round(0.1 * sr))
    n_w = len(vocal_audio) // win
    if n_w >= 1:
        v_w = np.sqrt(np.mean(vocal_audio[: n_w * win].reshape(n_w, win, -1) ** 2, axis=(1, 2)))
        act_ratio = round(float(np.mean(v_w > max(1e-5, float(np.max(v_w)) * 0.08))), 3)
    else:
        act_ratio = 1.0 if v_rms > 1e-5 else 0.0

    return {
        "overall_vocal_to_inst_db": overall_ratio_db,
        "vocal_activity_ratio": act_ratio,
        "region_vocal_to_inst_db": ratios,
        "suggested_instrumental_duck_freqs_hz": target_duck_freqs,
        "note": "Overlapping energy is not automatically undesirable; apply 0.5-2.0 dB vocal-sidechain ducking only when intelligibility is masked.",
    }


def compare_vocal_before_after(
    src_audio: np.ndarray,
    src_sr: int,
    mst_audio: np.ndarray,
    mst_sr: int,
    *,
    input_mode: Literal["stereo_proxy", "isolated_vocal", "supplied_vocal_stem", "estimated_vocal_stem"] = "stereo_proxy",
) -> dict[str, Any]:
    """Loudness-matched vocal-aware before/after QC comparison (no arbitrary universal score)."""
    src_vi = compute_vocal_intelligence(src_audio, src_sr, input_mode=input_mode)
    mst_vi = compute_vocal_intelligence(mst_audio, mst_sr, input_mode=input_mode)

    region_deltas: dict[str, Optional[float]] = {}
    for rname, sm in src_vi.region_metrics.items():
        mm = mst_vi.region_metrics.get(rname)
        if sm.available and mm and mm.available and sm.rel_db is not None and mm.rel_db is not None:
            region_deltas[rname] = round(float(mm.rel_db - sm.rel_db), 2)
        else:
            region_deltas[rname] = None

    return {
        "input_mode": input_mode,
        "loudness_matched_region_deltas_rel_db": region_deltas,
        "body_warmth_delta_db": region_deltas.get("body_warmth_100_250"),
        "intelligibility_delta_db": region_deltas.get("intelligibility_1k5_3k"),
        "presence_delta_db": region_deltas.get("presence_harshness_3k_5k"),
        "sibilance_delta_db": region_deltas.get("sibilance_5k_10k"),
        "sibilance_burst_count_before": src_vi.sibilance_burst_count,
        "sibilance_burst_count_after": mst_vi.sibilance_burst_count,
        "center_energy_ratio_before": src_vi.center_energy_ratio,
        "center_energy_ratio_after": mst_vi.center_energy_ratio,
        "phrase_dynamic_spread_delta_db": round(mst_vi.phrase_dynamic_spread_db - src_vi.phrase_dynamic_spread_db, 2),
        "noise_floor_delta_dbfs": round(mst_vi.noise_floor_dbfs - src_vi.noise_floor_dbfs, 2),
        "limitations": mst_vi.limitations,
    }

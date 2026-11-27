from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from mastercli.io.loader import load_audio
from mastercli.metering.precision import measure_lufs_and_true_peak
from mastercli.metering.psychoacoustic import (
    compute_auditory_masking_intelligence,
    compute_perceptual_dynamics_intelligence,
    compute_psychoacoustic_analysis,
)
from mastercli.metering.sections import detect_musical_sections
from mastercli.metering.spectral import (
    BROAD_8_BANDS,
    compute_band_crest_factors,
    compute_loudness_distribution,
    compute_spectral_intelligence,
    compute_transient_analysis,
)
from mastercli.schemas.analysis import LoudnessMetrics, SpectrumBands, StereoMetrics
from mastercli.schemas.compat import dump_model
from mastercli.schemas.intelligence import (
    LoudnessDistribution,
    MaskingAnalysis,
    MusicalSectionProfile,
    PerceptualDynamicsAnalysis,
    PsychoacousticAnalysis,
    ReferenceIntelligence,
    SpectralIntelligence,
    TransientAnalysis,
)

BAND_DEFS: dict[str, tuple[float, float]] = dict(BROAD_8_BANDS)


def compute_band_spectrum_rel_mean(audio: np.ndarray, sr: int) -> dict[str, float]:
    """Compute the 8-band mean-relative FFT power spectrum (dB) matching analysis.v1."""
    mono = 0.5 * (audio[:, 0] + audio[:, 1])
    n_fft = 16384
    step = n_fft // 2
    window = np.hanning(n_fft)
    psd = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    count = 0
    for start in range(0, max(1, len(mono) - n_fft + 1), step):
        seg = mono[start : start + n_fft]
        if len(seg) < n_fft:
            seg = np.pad(seg, (0, n_fft - len(seg)))
        mag = np.abs(np.fft.rfft(seg * window)) ** 2
        psd += mag
        count += 1
    psd /= max(1, count)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    db_spec = 10.0 * np.log10(psd + 1e-18)

    raw_bands: dict[str, float] = {}
    for band_name, (lo, hi) in BAND_DEFS.items():
        mask = (freqs >= lo) & (freqs < min(hi, sr * 0.49))
        raw_bands[band_name] = float(np.mean(db_spec[mask])) if np.any(mask) else -90.0

    mean_db = float(np.mean(list(raw_bands.values())))
    return {k: round(v - mean_db, 2) for k, v in raw_bands.items()}


def compute_reference_delta_from_arrays(
    mix_audio: np.ndarray,
    mix_sr: int,
    ref_audio: np.ndarray,
    ref_sr: int,
) -> dict[str, float]:
    """Compute 8-band spectral delta (reference minus mix, in dB)."""
    mix_bands = compute_band_spectrum_rel_mean(mix_audio, mix_sr)
    ref_bands = compute_band_spectrum_rel_mean(ref_audio, ref_sr)
    return {band: round(ref_bands[band] - mix_bands[band], 2) for band in BAND_DEFS}


def compute_reference_delta_from_spectrum(
    mix_spectrum: SpectrumBands | Mapping[str, float],
    ref_path: str | Path,
) -> dict[str, float]:
    """Compute 8-band spectral delta (reference minus mix) using a precomputed mix spectrum."""
    mix_dict = dump_model(mix_spectrum) if isinstance(mix_spectrum, SpectrumBands) else dict(mix_spectrum)
    ref_loaded = load_audio(ref_path)
    ref_bands = compute_band_spectrum_rel_mean(ref_loaded.data, ref_loaded.sample_rate)
    return {band: round(ref_bands[band] - float(mix_dict[band]), 2) for band in BAND_DEFS}


def compute_reference_delta(mix_path: str | Path, ref_path: str | Path) -> dict[str, float]:
    """Load mix and reference audio files and return their 8-band spectral delta (ref - mix, dB)."""
    mix_loaded = load_audio(mix_path)
    ref_loaded = load_audio(ref_path)
    return compute_reference_delta_from_arrays(
        mix_loaded.data,
        mix_loaded.sample_rate,
        ref_loaded.data,
        ref_loaded.sample_rate,
    )


def _aggregate_region_group(sections: list[MusicalSectionProfile]) -> dict[str, Any]:
    weights = np.array([max(0.1, s.duration_sec) for s in sections], dtype=np.float64)
    weights /= np.sum(weights)
    spec_avg: dict[str, float] = {}
    for bname in BAND_DEFS:
        vals = np.array([float(s.spectrum_8band_rel_db.get(bname, 0.0)) for s in sections], dtype=np.float64)
        spec_avg[bname] = round(float(np.sum(vals * weights)), 2)
    crest_avg = round(float(np.sum(np.array([s.crest_factor_db for s in sections]) * weights)), 2)
    punch_avg = round(float(np.sum(np.array([s.transient_punch_db for s in sections]) * weights)), 2)
    width_avg = round(float(np.sum(np.array([s.stereo_width_ratio for s in sections]) * weights)), 3)
    return {
        "spectrum_8band_rel_db": spec_avg,
        "crest_factor_db": crest_avg,
        "transient_punch_db": punch_avg,
        "stereo_width_ratio": width_avg,
        "total_duration_sec": round(float(sum(s.duration_sec for s in sections)), 2),
    }


def build_reference_intelligence(
    *,
    mix_loudness: LoudnessMetrics,
    mix_loud_dist: LoudnessDistribution,
    mix_transients: TransientAnalysis,
    mix_stereo: StereoMetrics,
    mix_spectrum_8: SpectrumBands,
    mix_spectral: SpectralIntelligence,
    mix_sections: list[MusicalSectionProfile],
    ref_path: str | Path,
    mix_psycho: Optional[PsychoacousticAnalysis] = None,
    mix_masking: Optional[MaskingAnalysis] = None,
    mix_perceptual_dyn: Optional[PerceptualDynamicsAnalysis] = None,
) -> tuple[dict[str, float], ReferenceIntelligence]:
    """Perform loudness-invariant physical + psychoacoustic spectral, masking, dynamic, stereo, and section reference comparison."""
    from mastercli.metering.analyzer import _stereo_metrics

    ref_loaded = load_audio(ref_path)
    ref_audio = ref_loaded.data
    ref_sr = ref_loaded.sample_rate

    ref_loud_dict = measure_lufs_and_true_peak(ref_audio, ref_sr)
    ref_loud = LoudnessMetrics(**ref_loud_dict)
    ref_loud_dist = compute_loudness_distribution(ref_audio, ref_sr, ref_loud_dict)
    ref_bc = compute_band_crest_factors(ref_audio, ref_sr)
    ref_trans = compute_transient_analysis(ref_audio, ref_sr, band_crests=ref_bc)
    ref_stereo = _stereo_metrics(ref_audio, ref_sr)
    ref_spec_8_dict = compute_band_spectrum_rel_mean(ref_audio, ref_sr)
    ref_spec_8_model = SpectrumBands(**ref_spec_8_dict)
    ref_spectral = compute_spectral_intelligence(ref_audio, ref_sr, band_crests=ref_bc)
    ref_sections = detect_musical_sections(
        ref_audio,
        ref_sr,
        track_lufs=ref_loud.integrated_lufs,
        track_spec_rel=ref_spec_8_dict,
    )
    ref_psycho = compute_psychoacoustic_analysis(ref_audio, ref_sr, integrated_lufs=ref_loud.integrated_lufs)
    ref_masking = compute_auditory_masking_intelligence(
        ref_audio,
        ref_sr,
        psycho=ref_psycho,
        spectrum_8=ref_spec_8_model,
        spectral=ref_spectral,
        sections=ref_sections,
    )
    ref_pdyn = compute_perceptual_dynamics_intelligence(
        ref_audio,
        ref_sr,
        loudness=ref_loud,
        loud_dist=ref_loud_dist,
        transients=ref_trans,
        sections=ref_sections,
    )

    mix_8_dict = dump_model(mix_spectrum_8)
    broad_8_delta = {b: round(float(ref_spec_8_dict[b]) - float(mix_8_dict[b]), 2) for b in BAND_DEFS}

    # 31-band loudness-invariant relative delta (None when unavailable in either track)
    mix_31_map = {b.freq_hz: b for b in mix_spectral.third_octave_31_bands}
    ref_31_map = {b.freq_hz: b for b in ref_spectral.third_octave_31_bands}
    delta_31: dict[str, Optional[float]] = {}
    for fc, mb in mix_31_map.items():
        rb = ref_31_map.get(fc)
        key = f"{fc:g}_hz"
        if rb is None or not mb.available or not rb.available or mb.rel_db is None or rb.rel_db is None:
            delta_31[key] = None
        else:
            delta_31[key] = round(float(rb.rel_db) - float(mb.rel_db), 2)

    # 24-band ERB perceptual auditory delta (loudness-matched relative perceptual spectrum)
    erb_delta: dict[str, Optional[float]] = {}
    if mix_psycho is not None and not mix_psycho.is_silent and not ref_psycho.is_silent:
        m_erb = {b.band_index: b for b in mix_psycho.erb_bands}
        r_erb = {b.band_index: b for b in ref_psycho.erb_bands}
        for b_idx, mb_e in m_erb.items():
            rb_e = r_erb.get(b_idx)
            k_erb = f"{mb_e.center_hz:g}_hz"
            if (
                rb_e is None
                or not mb_e.available
                or not rb_e.available
                or mb_e.perceptual_weighted_rel_db is None
                or rb_e.perceptual_weighted_rel_db is None
            ):
                erb_delta[k_erb] = None
            else:
                erb_delta[k_erb] = round(float(rb_e.perceptual_weighted_rel_db) - float(mb_e.perceptual_weighted_rel_db), 2)

    perc_mask_delta: dict[str, float] = {}
    if mix_masking is not None:
        perc_mask_delta = {
            "perceptual_clarity_delta_db": round(ref_masking.perceptual_clarity_index_db - mix_masking.perceptual_clarity_index_db, 2),
            "low_to_lowmid_spread_delta_db": round(ref_masking.low_to_lowmid_spread_db - mix_masking.low_to_lowmid_spread_db, 2),
            "midrange_crowding_delta_db": round(ref_masking.midrange_crowding_db - mix_masking.midrange_crowding_db, 2),
            "upper_mid_to_air_shadow_delta_db": round(ref_masking.upper_mid_to_air_shadow_db - mix_masking.upper_mid_to_air_shadow_db, 2),
        }

    perc_dyn_delta: dict[str, float] = {}
    if mix_perceptual_dyn is not None:
        perc_dyn_delta = {
            "loudness_invariant_punch_delta_db": round(
                ref_pdyn.loudness_invariant_punch_db - mix_perceptual_dyn.loudness_invariant_punch_db, 2
            ),
            "attack_to_sustain_delta_db": round(ref_pdyn.attack_to_sustain_db - mix_perceptual_dyn.attack_to_sustain_db, 2),
            "micro_contrast_50ms_delta_db": round(
                ref_pdyn.micro_contrast_50ms_db - mix_perceptual_dyn.micro_contrast_50ms_db, 2
            ),
            "macro_contrast_3s_delta_lu": round(
                ref_pdyn.macro_contrast_3s_lu - mix_perceptual_dyn.macro_contrast_3s_lu, 2
            ),
            "psr_delta_db": round(ref_loud_dist.psr_db - mix_loud_dist.psr_db, 2),
        }

    dynamics_delta = {
        "crest_factor_delta_db": round(ref_loud.crest_factor_db - mix_loudness.crest_factor_db, 2),
        "lra_delta_lu": round(ref_loud.lra_lu - mix_loudness.lra_lu, 2),
        "plr_delta_db": round(ref_loud_dist.plr_db - mix_loud_dist.plr_db, 2),
        "reference_integrated_lufs": ref_loud.integrated_lufs,
        "reference_crest_factor_db": ref_loud.crest_factor_db,
    }
    transient_delta = {
        "transient_punch_delta_db": round(ref_trans.transient_punch_db - mix_transients.transient_punch_db, 2),
        "transient_density_delta_per_sec": round(
            ref_trans.transient_density_per_sec - mix_transients.transient_density_per_sec, 2
        ),
        "low_band_crest_delta_db": round(ref_trans.low_band_crest_db - mix_transients.low_band_crest_db, 2),
        "high_band_crest_delta_db": round(ref_trans.high_band_crest_db - mix_transients.high_band_crest_db, 2),
    }
    stereo_delta = {
        "phase_correlation_avg_delta": round(ref_stereo.phase_correlation_avg - mix_stereo.phase_correlation_avg, 3),
        "low_end_corr_delta": round(ref_stereo.low_end_below_180hz_corr - mix_stereo.low_end_below_180hz_corr, 3),
        "mono_sum_loss_delta_db": round(ref_stereo.mono_sum_loss_db - mix_stereo.mono_sum_loss_db, 2),
        "lr_balance_delta_db": round(ref_stereo.lr_balance_db - mix_stereo.lr_balance_db, 2),
    }

    mix_bs = {b.band: b for b in mix_spectral.band_stereo}
    ref_bs = {b.band: b for b in ref_spectral.band_stereo}
    band_corr_delta: dict[str, Optional[float]] = {}
    for bname, mb in mix_bs.items():
        rb = ref_bs.get(bname)
        if rb is None or not mb.available or not rb.available or mb.correlation is None or rb.correlation is None:
            band_corr_delta[bname] = None
        else:
            band_corr_delta[bname] = round(float(rb.correlation) - float(mb.correlation), 3)

    mix_st_spread = mix_loud_dist.short_term_p90_lufs - mix_loud_dist.short_term_p10_lufs
    ref_st_spread = ref_loud_dist.short_term_p90_lufs - ref_loud_dist.short_term_p10_lufs
    loud_dist_delta = {
        "short_term_p90_minus_p10_delta_lu": round(ref_st_spread - mix_st_spread, 2),
        "crest_p50_delta_db": round(ref_loud_dist.crest_p50_db - mix_loud_dist.crest_p50_db, 2),
    }

    # Musically matched high-energy & low-energy region comparisons
    mix_act = [s for s in mix_sections if not s.is_silent]
    ref_act = [s for s in ref_sections if not s.is_silent]

    hi_comp: Optional[dict[str, Any]] = None
    lo_comp: Optional[dict[str, Any]] = None
    if mix_act and ref_act:
        mix_med = float(np.median([s.loudness_lufs for s in mix_act]))
        ref_med = float(np.median([s.loudness_lufs for s in ref_act]))
        mix_hi = [s for s in mix_act if s.loudness_lufs >= mix_med]
        ref_hi = [s for s in ref_act if s.loudness_lufs >= ref_med]
        if mix_hi and ref_hi:
            mh = _aggregate_region_group(mix_hi)
            rh = _aggregate_region_group(ref_hi)
            hi_comp = {
                "ref_minus_mix_8band_db": {
                    b: round(rh["spectrum_8band_rel_db"][b] - mh["spectrum_8band_rel_db"][b], 2) for b in BAND_DEFS
                },
                "crest_delta_db": round(rh["crest_factor_db"] - mh["crest_factor_db"], 2),
                "transient_punch_delta_db": round(rh["transient_punch_db"] - mh["transient_punch_db"], 2),
                "stereo_width_delta": round(rh["stereo_width_ratio"] - mh["stereo_width_ratio"], 3),
            }

        mix_lo = [s for s in mix_act if s.loudness_lufs < mix_med]
        ref_lo = [s for s in ref_act if s.loudness_lufs < ref_med]
        if mix_lo and ref_lo:
            ml = _aggregate_region_group(mix_lo)
            rl = _aggregate_region_group(ref_lo)
            lo_comp = {
                "ref_minus_mix_8band_db": {
                    b: round(rl["spectrum_8band_rel_db"][b] - ml["spectrum_8band_rel_db"][b], 2) for b in BAND_DEFS
                },
                "crest_delta_db": round(rl["crest_factor_db"] - ml["crest_factor_db"], 2),
                "transient_punch_delta_db": round(rl["transient_punch_db"] - ml["transient_punch_db"], 2),
                "stereo_width_delta": round(rl["stereo_width_ratio"] - ml["stereo_width_ratio"], 3),
            }

    max_broad_diff = max((abs(v) for v in broad_8_delta.values()), default=0.0)
    dens_diff = abs(transient_delta["transient_density_delta_per_sec"])
    crest_diff = abs(dynamics_delta["crest_factor_delta_db"])
    sim_conf = round(
        float(
            np.clip(
                0.90
                - 0.025 * max(0.0, max_broad_diff - 3.0)
                - 0.04 * max(0.0, dens_diff - 2.0)
                - 0.03 * max(0.0, crest_diff - 3.0),
                0.20,
                0.92,
            )
        ),
        2,
    )

    measurable_vs_artistic: list[str] = [
        "MEASURABLE TECHNICAL FACT: All spectral and ERB deltas are loudness-normalized (ref minus mix) so loudness differences never masquerade as tonal tilts.",
        "ARTISTIC PREFERENCE BOUNDARY: Tonal tilt, harmonic density, compression ratio, and stereo width reflect arrangement and production style; apply at most gentle +/-0.5 to 2.5 dB partial guidance (~25-40% of delta) rather than blind 1:1 curve cloning.",
    ]
    if ref_stereo.mono_sum_loss_db < -2.8 or ref_loud_dist.psr_db < 6.0:
        measurable_vs_artistic.append(
            "CAUTION ON REFERENCE ARTIFACTS: Reference exhibits tight PSR (<6 dB) or elevated mono fold-down loss; do not copy reference over-limiting or phase cancellation onto the source track."
        )

    cautions: list[str] = [
        "Treat reference deltas as directional tonal context (+/-0.5 to 2.5 dB musical moves), never as a blind 1:1 EQ curve target."
    ]
    if max_broad_diff >= 8.0:
        cautions.append(
            f"Large spectral divergence ({max_broad_diff:.1f} dB max band delta) suggests different instrumentation or key; preserve the mix's own identity."
        )
    if ref_loud.crest_factor_db < mix_loudness.crest_factor_db - 4.0:
        cautions.append(
            "Reference track is substantially more compressed than the source mix; avoid over-limiting purely to mimic reference density."
        )
    if mix_spectral.unavailable_bands_hz or ref_spectral.unavailable_bands_hz:
        cautions.append("Sample-rate or clip-length differences limit comparison in unavailable extreme frequency bands.")

    limitations = [
        "Loudness-normalized physical and ERB auditory comparisons cannot separate lead vocal level from backing instrumentation.",
        "Region comparisons group energetic vs quieter passages rather than bar-synchronized musical alignment.",
    ]

    intel = ReferenceIntelligence(
        broad_8band_delta_db=broad_8_delta,
        third_octave_31_delta_db=delta_31,
        erb_auditory_delta_db=erb_delta,
        perceptual_masking_delta=perc_mask_delta,
        perceptual_dynamics_delta=perc_dyn_delta,
        dynamics_delta=dynamics_delta,
        transient_delta=transient_delta,
        stereo_delta=stereo_delta,
        band_correlation_delta=band_corr_delta,
        loudness_distribution_delta=loud_dist_delta,
        high_energy_region_comparison=hi_comp,
        low_energy_region_comparison=lo_comp,
        measurable_vs_artistic_guidance=measurable_vs_artistic,
        structural_similarity_confidence=sim_conf,
        confidence=round(min(0.90, 0.45 + 0.5 * sim_conf), 2),
        cautions=cautions,
        limitations=limitations,
    )
    return broad_8_delta, intel

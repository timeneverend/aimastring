from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import Field
from mastercli.schemas.compat import StrictModel


class SourceFingerprint(StrictModel):
    sha256: str
    sample_rate_hz: int
    channels: int
    num_samples: int
    duration_sec: float
    analyzer_version: str = "intelligence.v3"


class LoudnessDistribution(StrictModel):
    plr_db: float
    psr_db: float
    short_term_p10_lufs: float
    short_term_p25_lufs: float
    short_term_p50_lufs: float
    short_term_p75_lufs: float
    short_term_p90_lufs: float
    short_term_p95_lufs: float
    momentary_p50_lufs: float
    momentary_p95_lufs: float
    crest_p10_db: float
    crest_p50_db: float
    crest_p90_db: float
    active_frame_ratio: float


class TransientAnalysis(StrictModel):
    transient_punch_db: float
    transient_crest_p50_db: float
    transient_density_per_sec: float
    percussive_activity_ratio: float
    low_band_crest_db: float
    mid_band_crest_db: float
    high_band_crest_db: float


class ThirdOctaveBandValue(StrictModel):
    freq_hz: float
    available: bool = True
    rel_db: Optional[float] = None
    abs_dbfs: Optional[float] = None


class BandStereoMetrics(StrictModel):
    band: str
    low_hz: float
    high_hz: float
    available: bool = True
    correlation: Optional[float] = None
    mono_loss_db: Optional[float] = None
    side_to_mid_db: Optional[float] = None
    lr_balance_db: Optional[float] = None


class ResonanceIndicator(StrictModel):
    freq_hz: float
    prominence_db: float
    estimated_q: float
    persistence_ratio: float
    confidence: float
    channel_focus: Literal["mid", "side", "stereo"] = "stereo"


class BandEnergyStats(StrictModel):
    p10_db: float
    p50_db: float
    p90_db: float
    spread_db: float


class SpectralIntelligence(StrictModel):
    third_octave_31_bands: list[ThirdOctaveBandValue] = Field(default_factory=list)
    unavailable_bands_hz: list[float] = Field(default_factory=list)
    smoothed_curve_hz: list[float] = Field(default_factory=list)
    smoothed_curve_rel_db: list[float] = Field(default_factory=list)
    left_8band_rel_db: dict[str, float] = Field(default_factory=dict)
    right_8band_rel_db: dict[str, float] = Field(default_factory=dict)
    mid_8band_dbfs: dict[str, float] = Field(default_factory=dict)
    side_8band_dbfs: dict[str, float] = Field(default_factory=dict)
    side_to_mid_8band_db: dict[str, float] = Field(default_factory=dict)
    band_stereo: list[BandStereoMetrics] = Field(default_factory=list)
    spectral_centroid_hz: float = 0.0
    spectral_rolloff_85_hz: float = 0.0
    spectral_rolloff_95_hz: float = 0.0
    spectral_flux_mean: float = 0.0
    spectral_flux_p95: float = 0.0
    band_energy_distributions: dict[str, BandEnergyStats] = Field(default_factory=dict)
    band_crest_factors_db: dict[str, float] = Field(default_factory=dict)
    resonances: list[ResonanceIndicator] = Field(default_factory=list)


class AuditoryBandValue(StrictModel):
    band_index: int
    center_hz: float
    cam_erb: float
    bark_z: float
    erb_bandwidth_hz: float
    available: bool = True
    physical_dbfs: Optional[float] = None
    physical_rel_db: Optional[float] = None
    ear_sensitivity_weight_db: float = 0.0
    perceptual_weighted_rel_db: Optional[float] = None
    excitation_rel_db: Optional[float] = None
    simultaneous_mask_rel_db: Optional[float] = None
    audible_margin_db: Optional[float] = None


class PsychoacousticAnalysis(StrictModel):
    model_version: str = "psychoacoustic_erb_bark.v1"
    calibrated_spl_available: bool = False
    is_silent: bool = False
    erb_bands: list[AuditoryBandValue] = Field(default_factory=list)
    bark_region_rel_db: dict[str, float] = Field(default_factory=dict)
    perceptual_centroid_hz: float = 0.0
    perceptual_centroid_cam: float = 0.0
    perceptual_warmth_to_glare_db: float = 0.0
    perceptual_spectral_contrast_db: float = 0.0
    temporal_excitation_variation_db: float = 0.0
    dominant_perceptual_bands_hz: list[float] = Field(default_factory=list)
    loudness_dependent_interpretation: list[str] = Field(default_factory=list)
    methodology_and_limitations: list[str] = Field(default_factory=list)


class MaskingFinding(StrictModel):
    finding_id: str
    masker_range_hz: list[float]
    masked_range_hz: list[float]
    time_ranges_sec: list[list[float]] = Field(default_factory=list)
    section_ids: list[str] = Field(default_factory=list)
    relative_energy_measurements: dict[str, float] = Field(default_factory=dict)
    estimated_masking_margin_db: float
    temporal_overlap_ratio: float = 0.0
    estimated_relationship: str
    arrangement_vs_masking_note: str
    confidence: float
    limitations: list[str] = Field(default_factory=list)
    suggested_processors: list[str] = Field(default_factory=list)
    adverse_processing_risks: list[str] = Field(default_factory=list)


class MaskingAnalysis(StrictModel):
    perceptual_clarity_index_db: float = 0.0
    low_to_lowmid_spread_db: float = 0.0
    midrange_crowding_db: float = 0.0
    upper_mid_to_air_shadow_db: float = 0.0
    findings: list[MaskingFinding] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class PerceptualDynamicsIndicator(StrictModel):
    indicator_id: Literal[
        "loss_of_punch",
        "excessive_flattening",
        "reduced_musical_contrast",
        "over_compression",
        "pumping_risk",
        "transient_smearing",
    ]
    severity: Literal["info", "advisory", "moderate", "high"]
    confidence: float
    supporting_measurements: dict[str, float] = Field(default_factory=dict)
    interpretation: str
    limitations: str = "Objective envelope evidence; evaluate alongside genre aesthetic and musical intent."


class PerceptualDynamicsAnalysis(StrictModel):
    loudness_invariant_punch_db: float = 0.0
    fast_transient_crest_2ms_db: float = 0.0
    short_transient_crest_5ms_db: float = 0.0
    attack_to_sustain_db: float = 0.0
    band_transient_to_sustain_db: dict[str, float] = Field(default_factory=dict)
    micro_contrast_50ms_db: float = 0.0
    meso_contrast_400ms_db: float = 0.0
    macro_contrast_3s_lu: float = 0.0
    dynamic_consistency_ratio: float = 1.0
    flat_top_peak_ratio: float = 0.0
    low_freq_pumping_modulation_db: float = 0.0
    crest_percentiles_db: dict[str, float] = Field(default_factory=dict)
    section_dynamic_arc_lu: float = 0.0
    indicators: list[PerceptualDynamicsIndicator] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class FatigueRiskIndicator(StrictModel):
    factor_id: str
    mechanism: str
    severity: Literal["low", "advisory", "elevated"]
    confidence: float
    contributing_measurements: dict[str, float] = Field(default_factory=dict)
    context_note: str
    limitations: str


class ListeningFatigueAnalysis(StrictModel):
    experimental: bool = True
    genre_context: str = "general"
    reference_provided: bool = False
    indicators: list[FatigueRiskIndicator] = Field(default_factory=list)
    elevated_factor_count: int = 0
    advisory_factor_count: int = 0
    limitations: list[str] = Field(default_factory=list)


class MusicalSectionProfile(StrictModel):
    section_id: str
    start_sec: float
    end_sec: float
    duration_sec: float
    probable_role: Optional[
        Literal[
            "intro",
            "outro",
            "high_energy_chorus_like",
            "moderate_verse_like",
            "breakdown_bridge_like",
            "quiet_passage",
            "sustained_program",
        ]
    ] = None
    role_confidence: float = 0.0
    is_silent: bool = False
    loudness_lufs: float
    relative_energy_lu: float
    sample_peak_dbfs: float
    true_peak_dbtp: float
    crest_factor_db: float
    transient_punch_db: float
    transient_density_per_sec: float
    spectrum_8band_rel_db: dict[str, float] = Field(default_factory=dict)
    spectral_delta_vs_track_db: dict[str, float] = Field(default_factory=dict)
    phase_correlation: float = 1.0
    mono_sum_loss_db: float = 0.0
    stereo_width_ratio: float = 0.0


class MasteringDiagnostic(StrictModel):
    finding_id: str
    domain: Literal["low_end", "midrange", "high_frequency", "dynamics", "stereo", "masking", "fatigue_experimental"]
    description: str
    severity: Literal["info", "advisory", "moderate", "high"]
    confidence: float
    supporting_measurements: dict[str, float] = Field(default_factory=dict)
    frequency_range_hz: Optional[list[float]] = None
    time_ranges_sec: list[list[float]] = Field(default_factory=list)
    recommended_processors: list[str] = Field(default_factory=list)
    potential_risks: list[str] = Field(default_factory=list)
    better_in_mix: bool = False


class ProcessorGuidanceItem(StrictModel):
    module: str
    capability_variant: Optional[str] = None
    action: Literal["engage_corrective", "engage_creative", "bypass_recommended", "mandatory_safety"]
    priority: Literal["primary", "secondary", "optional", "bypass"]
    confidence: float
    rationale: str
    supporting_finding_ids: list[str] = Field(default_factory=list)
    conservative_starting_params: dict[str, Any] = Field(default_factory=dict)
    conflicts_with: list[str] = Field(default_factory=list)
    tradeoffs: str = ""


class MasteringFeasibility(StrictModel):
    requested_target_lufs: float
    requested_ceiling_dbtp: float
    assumed_max_gr_budget_db: float = 6.0
    required_loudness_gain_db: float
    available_peak_headroom_db: float
    estimated_peak_reduction_db: float
    source_plr_db: float
    classification: Literal[
        "transparent",
        "moderate_limiting",
        "challenging_needs_crest_control",
        "unlikely_transparent",
        "not_applicable_silent",
    ]
    dynamics_tradeoff_summary: str
    conservative_alternative_target_lufs: Optional[float] = None
    confidence: float
    limitations: list[str] = Field(default_factory=list)
    prior_optimizer_summary: Optional[dict[str, Any]] = None


class ReferenceIntelligence(StrictModel):
    broad_8band_delta_db: dict[str, float] = Field(default_factory=dict)
    third_octave_31_delta_db: dict[str, Optional[float]] = Field(default_factory=dict)
    erb_auditory_delta_db: dict[str, Optional[float]] = Field(default_factory=dict)
    perceptual_masking_delta: dict[str, float] = Field(default_factory=dict)
    perceptual_dynamics_delta: dict[str, float] = Field(default_factory=dict)
    dynamics_delta: dict[str, float] = Field(default_factory=dict)
    transient_delta: dict[str, float] = Field(default_factory=dict)
    stereo_delta: dict[str, float] = Field(default_factory=dict)
    band_correlation_delta: dict[str, Optional[float]] = Field(default_factory=dict)
    loudness_distribution_delta: dict[str, float] = Field(default_factory=dict)
    high_energy_region_comparison: Optional[dict[str, Any]] = None
    low_energy_region_comparison: Optional[dict[str, Any]] = None
    measurable_vs_artistic_guidance: list[str] = Field(default_factory=list)
    structural_similarity_confidence: float = 0.5
    confidence: float = 0.7
    cautions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class SectionQcComparison(StrictModel):
    section_id: str
    start_sec: float
    end_sec: float
    duration_sec: float
    probable_role: Optional[str] = None
    source_lufs: float
    master_lufs: float
    loudness_delta_lu: float
    source_crest_db: float
    master_crest_db: float
    crest_delta_db: float
    source_transient_punch_db: float
    master_transient_punch_db: float
    transient_punch_delta_db: float
    tonal_8band_delta_db: dict[str, float] = Field(default_factory=dict)
    source_phase_correlation: float
    master_phase_correlation: float
    phase_correlation_delta: float
    source_mono_loss_db: float
    master_mono_loss_db: float
    mono_loss_delta_db: float
    source_stereo_width_ratio: float
    master_stereo_width_ratio: float
    stereo_width_delta: float
    limiter_max_gr_db: float = 0.0
    limiter_mean_gr_db: float = 0.0
    flags: list[str] = Field(default_factory=list)


class SectionQcSummary(StrictModel):
    section_count: int = 0
    source_contrast_lu: float = 0.0
    master_contrast_lu: float = 0.0
    contrast_delta_lu: float = 0.0
    sections: list[SectionQcComparison] = Field(default_factory=list)
    flagged_issues: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class VocalRegionMetric(StrictModel):
    region_id: str
    low_hz: float
    high_hz: float
    available: bool = True
    rel_db: Optional[float] = None
    abs_dbfs: Optional[float] = None
    mid_dbfs: Optional[float] = None
    side_to_mid_db: Optional[float] = None


class VocalFinding(StrictModel):
    finding_id: str
    input_mode: Literal["stereo_proxy", "isolated_vocal", "supplied_vocal_stem", "estimated_vocal_stem"]
    description: str
    supporting_measurements: dict[str, float] = Field(default_factory=dict)
    frequency_range_hz: list[float] = Field(default_factory=list)
    time_ranges_sec: list[list[float]] = Field(default_factory=list)
    severity: Literal["info", "advisory", "moderate", "high"] = "advisory"
    confidence: float
    confidence_basis: str = "heuristic_explicit"
    suggested_processors: list[str] = Field(default_factory=list)
    potential_risks: list[str] = Field(default_factory=list)
    limitations: str = ""


class VocalIntelligenceAnalysis(StrictModel):
    input_mode: Literal["stereo_proxy", "isolated_vocal", "supplied_vocal_stem", "estimated_vocal_stem"] = "stereo_proxy"
    is_silent: bool = False
    vocal_harmonic_likelihood: float = 0.0
    center_energy_ratio: float = 0.0
    stereo_consistency: float = 1.0
    noise_floor_dbfs: float = -120.0
    phrase_dynamic_spread_db: float = 0.0
    transient_articulation_db: float = 0.0
    sibilance_burst_count: int = 0
    sibilance_burst_density_per_sec: float = 0.0
    plosive_burst_count: int = 0
    breath_candidate_count: int = 0
    region_metrics: dict[str, VocalRegionMetric] = Field(default_factory=dict)
    findings: list[VocalFinding] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import Field
from mastercli.schemas.compat import StrictModel
from mastercli.schemas.intelligence import SectionQcSummary


class CodecCheckResult(StrictModel):
    status: Literal["PASS", "WARN", "SKIPPED"]
    threshold_dbtp: float = 0.0
    aac_256k_dbtp: Optional[float] = None
    mp3_320k_dbtp: Optional[float] = None
    aac_status: Literal["PASS", "WARN", "SKIPPED"] = "SKIPPED"
    mp3_status: Literal["PASS", "WARN", "SKIPPED"] = "SKIPPED"
    message: str = ""


class AppliedCorrection(StrictModel):
    iteration: int
    parameter: str
    previous_value: float
    new_value: float
    delta: float
    reason: str


class OptimizationIteration(StrictModel):
    iteration: int
    gain_offset_db: float
    effective_ceiling_dbtp: float
    actual_lufs: float
    lufs_delta_lu: float
    post_dsp_true_peak_dbtp: float
    post_src_true_peak_dbtp: float
    exported_true_peak_dbtp: float
    limiter_max_gr_db: float
    crest_factor_db: float
    lra_lu: float
    codec_status: Literal["PASS", "WARN", "SKIPPED", "NOT_RUN"] = "NOT_RUN"
    aac_256k_dbtp: Optional[float] = None
    mp3_320k_dbtp: Optional[float] = None
    valid: bool = True
    score: float = 0.0
    evaluation_notes: list[str] = Field(default_factory=list)


class OptimizationSummary(StrictModel):
    enabled: bool = True
    converged: bool = False
    loudness_target_reached: bool = False
    transparent_limit_reached: bool = False
    true_peak_safe: bool = True
    codec_safe: bool = True
    codec_verified: bool = False
    codec_policy: Literal["advisory", "required"] = "advisory"
    codec_status: Literal["PASS", "WARN", "SKIPPED", "NOT_RUN"] = "NOT_RUN"
    iterations_run: int = 0
    max_iterations: int = 5
    selected_iteration: int = 1
    stop_reason: str = ""
    applied_gain_offset_db: float = 0.0
    requested_ceiling_dbtp: float = -1.0
    effective_ceiling_dbtp: float = -1.0
    iteration_history: list[OptimizationIteration] = Field(default_factory=list)
    applied_corrections: list[AppliedCorrection] = Field(default_factory=list)
    correction_reasons: list[str] = Field(default_factory=list)
    unresolved_issues: list[str] = Field(default_factory=list)
    perceptual_optimization: Optional["PerceptualOptimizationSummary"] = None


class PerceptualCandidateRecord(StrictModel):
    candidate_id: str
    description: str
    parameter_overrides: dict[str, float] = Field(default_factory=dict)
    accepted_hard_constraints: bool = True
    rejection_reasons: list[str] = Field(default_factory=list)
    is_pareto_optimal: bool = False
    objectives: dict[str, float] = Field(default_factory=dict)
    actual_lufs: float = -120.0
    exported_true_peak_dbtp: float = -120.0
    limiter_max_gr_db: float = 0.0


class PerceptualOptimizationSummary(StrictModel):
    enabled: bool = False
    authorized_parameters: list[str] = Field(default_factory=list)
    candidates_evaluated: int = 0
    pareto_frontier_ids: list[str] = Field(default_factory=list)
    selected_candidate_id: str = "baseline"
    improved_over_baseline: bool = False
    selection_rationale: str = ""
    candidates: list[PerceptualCandidateRecord] = Field(default_factory=list)


class MasteringPassport(StrictModel):
    passport_version: Literal["passport.v1"] = "passport.v1"
    source_fingerprint: dict[str, Any] = Field(default_factory=dict)
    output_fingerprint: dict[str, Any] = Field(default_factory=dict)
    requested_recipe: dict[str, Any] = Field(default_factory=dict)
    effective_recipe: dict[str, Any] = Field(default_factory=dict)
    engine_versions: dict[str, Any] = Field(default_factory=dict)
    processing_engines: list["StageEngineInfo"] = Field(default_factory=list)
    optimization_history: dict[str, Any] = Field(default_factory=dict)
    physical_measurements: dict[str, Any] = Field(default_factory=dict)
    perceptual_diagnostics: dict[str, Any] = Field(default_factory=dict)
    section_comparisons: dict[str, Any] = Field(default_factory=dict)
    codec_verification: dict[str, Any] = Field(default_factory=dict)
    delivery_format: dict[str, Any] = Field(default_factory=dict)
    unresolved_issues: list[str] = Field(default_factory=list)
    measurement_limitations: list[str] = Field(default_factory=list)


class TechnicalIndicator(StrictModel):
    category: Literal[
        "limiter_gr",
        "crest_factor",
        "loudness_range",
        "transients",
        "stereo",
        "clipping",
        "non_finite",
        "spectral_balance",
        "loudness_target",
        "codec_overshoot",
    ]
    severity: Literal["info", "advisory", "warn"]
    metric: str
    value: float
    reference: Optional[float] = None
    note: str


class DynamicsAndArtifactsReport(StrictModel):
    note: str = (
        "Technical measurements and indicators for engineering review, "
        "not definitive judgments of artistic quality."
    )
    limiter_max_gr_db: float = 0.0
    limiter_p95_gr_db: float = 0.0
    limiter_mean_gr_db: float = 0.0
    limiter_active_ratio: float = 0.0
    limiter_max_gr_budget_db: float = 6.0
    crest_factor_source_db: float = 0.0
    crest_factor_pre_limiter_db: float = 0.0
    crest_factor_master_db: float = 0.0
    crest_factor_delta_db: float = 0.0
    lra_source_lu: float = 0.0
    lra_master_lu: float = 0.0
    lra_delta_lu: float = 0.0
    transient_source_db: float = 0.0
    transient_master_db: float = 0.0
    transient_delta_db: float = 0.0
    phase_correlation_avg: float = 1.0
    phase_correlation_min: float = 1.0
    low_end_below_180hz_corr: float = 1.0
    mono_sum_loss_db: float = 0.0
    lr_balance_db: float = 0.0
    stereo_compatibility_ok: bool = True
    source_hard_clipped_samples: int = 0
    master_hard_clipped_samples: int = 0
    unexpected_clipping: bool = False
    all_finite: bool = True
    spectral_band_deltas_db: dict[str, float] = Field(default_factory=dict)
    max_abs_spectral_deviation_db: float = 0.0
    indicators: list[TechnicalIndicator] = Field(default_factory=list)


class FinalVerificationReport(StrictModel):
    verified: bool = True
    independently_reverified: bool = False
    all_finite: bool = True
    no_unexpected_clipping: bool = True
    requested_ceiling_dbtp: float = -1.0
    effective_ceiling_dbtp: float = -1.0
    post_dsp_true_peak_dbtp: float = -120.0
    post_src_true_peak_dbtp: float = -120.0
    exported_true_peak_dbtp: float = -120.0
    exported_sample_peak_dbfs: float = -120.0
    ceiling_headroom_db: float = 0.0
    export_trim_applied_db: float = 0.0
    sample_rate_hz: int = 48000
    bit_depth: int = 24
    codec_verification_status: Literal["PASS", "WARN", "SKIPPED", "NOT_RUN"] = "NOT_RUN"


class StageEngineInfo(StrictModel):
    module: str
    bypass: bool = False
    requested_engine: str = "Built-in"
    effective_engine: str = "Built-in"
    plugin_name: Optional[str] = None
    plugin_path: Optional[str] = None
    fallback_used: bool = False
    fallback_type: Literal["none", "python_exception", "native_crash", "init_error"] = "none"
    fallback_reason: Optional[str] = None


class BeforeAfterComparison(StrictModel):
    source: dict[str, Any] = Field(default_factory=dict)
    pre_limiter: dict[str, Any] = Field(default_factory=dict)
    master: dict[str, Any] = Field(default_factory=dict)
    deltas: dict[str, float] = Field(default_factory=dict)


class QcReport(StrictModel):
    schema_version: Literal["qc_delta.v1"] = "qc_delta.v1"
    status: Literal["PASS", "WARN", "FAIL"]
    target_lufs: float
    actual_lufs: float
    lufs_delta_lu: float
    ceiling_dbtp: float
    actual_true_peak_dbtp: float
    lra_lu: float
    phase_correlation_avg: float
    mono_sum_loss_db: float
    platform_offsets_db: dict[str, float] = Field(default_factory=dict)
    codec_check: Optional[CodecCheckResult] = None
    warnings: list[str] = Field(default_factory=list)
    output_file: str = ""
    stage_measurements: list[dict] = Field(default_factory=list)
    source_measurements: dict[str, float] = Field(default_factory=dict)
    source_fingerprint: Optional[dict[str, Any]] = None
    requested_recipe: Optional[dict] = None
    effective_recipe: Optional[dict] = None
    effective_parameters: dict[str, Any] = Field(default_factory=dict)
    before_after: Optional[BeforeAfterComparison] = None
    optimization: Optional[OptimizationSummary] = None
    dynamics_and_artifacts: Optional[DynamicsAndArtifactsReport] = None
    final_verification: Optional[FinalVerificationReport] = None
    processing_engines: list[StageEngineInfo] = Field(default_factory=list)
    section_qc: Optional[SectionQcSummary] = None
    vocal_qc: Optional[dict[str, Any]] = None
    unresolved_issues: list[str] = Field(default_factory=list)
    quality_passport: Optional[MasteringPassport] = None


OptimizationSummary.model_rebuild()
MasteringPassport.model_rebuild()

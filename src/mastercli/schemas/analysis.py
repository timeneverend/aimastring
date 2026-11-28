from __future__ import annotations

from typing import Literal, Optional
from pydantic import Field
from mastercli.schemas.compat import StrictModel
from mastercli.schemas.intelligence import (
    ListeningFatigueAnalysis,
    LoudnessDistribution,
    MaskingAnalysis,
    MasteringDiagnostic,
    MasteringFeasibility,
    MusicalSectionProfile,
    PerceptualDynamicsAnalysis,
    ProcessorGuidanceItem,
    PsychoacousticAnalysis,
    ReferenceIntelligence,
    SourceFingerprint,
    SpectralIntelligence,
    TransientAnalysis,
    VocalIntelligenceAnalysis,
)


class FileInfo(StrictModel):
    name: str
    duration_sec: float
    sample_rate_hz: int
    bit_depth: int
    channels: int


class LoudnessMetrics(StrictModel):
    integrated_lufs: float
    short_term_max_lufs: float
    momentary_max_lufs: float
    lra_lu: float
    sample_peak_dbfs: float
    true_peak_dbtp: float
    crest_factor_db: float


class StereoMetrics(StrictModel):
    phase_correlation_avg: float
    phase_correlation_min: float
    low_end_below_180hz_corr: float
    mono_sum_loss_db: float
    lr_balance_db: float


class SpectrumBands(StrictModel):
    sub_20_60: float
    bass_60_150: float
    low_mid_150_400: float
    mid_400_1k: float
    upper_mid_1k_3k: float
    presence_3k_6k: float
    brilliance_6k_12k: float
    air_12k_20k: float


class DiagnosticsInfo(StrictModel):
    hard_clipped_samples: int
    dc_offset: float
    mains_hum_detected_hz: Optional[int] = None
    suspected_lossy_source: bool = False
    hf_cutoff_hz: float


class TargetContext(StrictModel):
    genre: str = "general"
    platform_target_lufs: float = -14.0
    ceiling_dbtp: float = -1.0
    reference_delta_db: Optional[dict[str, float]] = None


class AnalysisReport(StrictModel):
    schema_version: Literal["analysis.v1"] = "analysis.v1"
    file: FileInfo
    loudness: LoudnessMetrics
    stereo: StereoMetrics
    spectrum_db_rel_mean: SpectrumBands
    diagnostics: DiagnosticsInfo
    target_context: TargetContext = Field(default_factory=TargetContext)
    source_fingerprint: Optional[SourceFingerprint] = None
    loudness_distribution: Optional[LoudnessDistribution] = None
    transients: Optional[TransientAnalysis] = None
    spectral_intelligence: Optional[SpectralIntelligence] = None
    psychoacoustics: Optional[PsychoacousticAnalysis] = None
    masking_intelligence: Optional[MaskingAnalysis] = None
    perceptual_dynamics: Optional[PerceptualDynamicsAnalysis] = None
    listening_fatigue: Optional[ListeningFatigueAnalysis] = None
    musical_sections: list[MusicalSectionProfile] = Field(default_factory=list)
    mastering_diagnostics: list[MasteringDiagnostic] = Field(default_factory=list)
    processor_guidance: list[ProcessorGuidanceItem] = Field(default_factory=list)
    feasibility: Optional[MasteringFeasibility] = None
    reference_intelligence: Optional[ReferenceIntelligence] = None
    vocal_intelligence: Optional[VocalIntelligenceAnalysis] = None

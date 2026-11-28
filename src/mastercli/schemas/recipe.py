from __future__ import annotations

from typing import Annotated, Literal, Optional, Union
from pydantic import Field
from mastercli.schemas.compat import StrictModel
from mastercli.schemas.effects import (DeesserModule, ClipperModule, MultibandModule, ResonanceModule, TransientModule, UpwardModule, ExciterModule, LowEndModule, SpectralBalanceModule, DynamicStereoModule)
from mastercli.schemas.vocal import (
    BreathControlModule,
    ExpanderModule,
    PlosiveControlModule,
    VocalLevelerModule,
    VocalPresenceModule,
)


class PreStageParams(StrictModel):
    gain_db: float = 0.0
    remove_dc: bool = True
    hpf_hz: float = 25.0
    hpf_slope_db: Literal[12, 18, 24] = 18


class EqBand(StrictModel):
    channel: Literal["stereo", "mid", "side"] = "stereo"
    type: Literal["bell", "low_shelf", "high_shelf", "low_cut", "high_cut"] = "bell"
    freq_hz: float
    gain_db: float = 0.0
    q: float = 1.0
    dynamic_db: float = 0.0
    dynamic_threshold_db: float = -30.0
    dynamic_attack_ms: float = 10.0
    dynamic_release_ms: float = 100.0
    dynamic_ratio: float = 2.0
    dynamic_knee_db: float = 3.0
    dynamic_detector: Literal["peak", "rms"] = "rms"
    dynamic_mode: Literal["absolute", "relative"] = "absolute"
    dynamic_det_freq_hz: Optional[float] = None
    dynamic_det_q: Optional[float] = None
    dynamic_stereo_link: float = 1.0
    dynamic_sidechain: Literal["internal", "external"] = "internal"


class EqParams(StrictModel):
    phase_mode: Literal["minimum", "linear"] = "minimum"
    bands: list[EqBand] = Field(default_factory=list)
    auto_gain: bool = False


class BusCompParams(StrictModel):
    threshold_db: float = -16.0
    ratio: float = 1.6
    attack_ms: float = 40.0
    release_ms: float = 180.0
    knee_db: float = 4.0
    sc_hpf_hz: float = 100.0
    makeup_db: float = 0.0
    mix: float = 1.0
    detector: Literal["peak", "rms"] = "peak"
    max_gr_db: float = 6.0
    auto_gain: bool = False
    rms_window_ms: float = 10.0
    peak_hold_ms: float = 1.5
    program_dependent_release: bool = False
    dual_stage_release: bool = False
    sc_band_hz: Optional[float] = None
    sc_band_gain_db: float = 0.0
    stereo_link: float = 1.0


class SaturationParams(StrictModel):
    mode: Literal["tape", "tube", "soft_clip", "odd", "even", "mixed"] = "tape"
    drive_db: float = 1.5
    mix: float = 0.25
    oversample: Literal[2, 4, 8] = 4
    auto_gain: bool = False
    input_hpf_hz: float = 0.0
    input_lpf_hz: float = 0.0
    output_hpf_hz: float = 0.0
    output_lpf_hz: float = 0.0
    band_focus: Literal["full", "low_mid_warmth", "mid_density", "upper_presence", "high_air"] = "full"


class ImagerParams(StrictModel):
    mono_below_hz: float = 160.0
    mid_width: float = 1.0
    high_width: float = 1.05
    high_crossover_hz: float = 2000.0
    low_width: float = 0.0
    protect_mono: bool = False


class LimiterParams(StrictModel):
    target_lufs: float = -14.0
    ceiling_dbtp: float = -1.0
    lookahead_ms: float = 2.0
    release_ms: float = 80.0
    oversample: Literal[4, 8] = 4
    max_gr_db: float = 6.0


class PreStageModule(StrictModel):
    module: Literal["pre_stage"] = "pre_stage"
    bypass: bool = False
    params: PreStageParams = Field(default_factory=PreStageParams)


class EqModule(StrictModel):
    module: Literal["eq"] = "eq"
    bypass: bool = False
    params: EqParams = Field(default_factory=EqParams)


class BusCompModule(StrictModel):
    module: Literal["bus_comp"] = "bus_comp"
    bypass: bool = False
    params: BusCompParams = Field(default_factory=BusCompParams)


class SaturationModule(StrictModel):
    module: Literal["saturation"] = "saturation"
    bypass: bool = False
    params: SaturationParams = Field(default_factory=SaturationParams)


class ImagerModule(StrictModel):
    module: Literal["imager"] = "imager"
    bypass: bool = False
    params: ImagerParams = Field(default_factory=ImagerParams)


class LimiterModule(StrictModel):
    module: Literal["limiter"] = "limiter"
    bypass: bool = False
    params: LimiterParams = Field(default_factory=LimiterParams)


ChainModule = Annotated[
    Union[
        PreStageModule,
        EqModule,
        BusCompModule,
        SaturationModule,
        ImagerModule,
        LimiterModule,
        DeesserModule, ClipperModule, MultibandModule, ResonanceModule, TransientModule, UpwardModule, ExciterModule, LowEndModule, SpectralBalanceModule, DynamicStereoModule,
        VocalLevelerModule, ExpanderModule, VocalPresenceModule, PlosiveControlModule, BreathControlModule,
    ],
    Field(discriminator="module"),
]


class TrackMetadata(StrictModel):
    title: Optional[str] = None
    artist: Optional[str] = None
    album: Optional[str] = None
    isrc: Optional[str] = None


class ExportSettings(StrictModel):
    format: Literal["wav", "flac", "aiff", "mp3", "aac"] = "wav"
    sample_rate_hz: int = 48000
    bit_depth: Literal[16, 24, 32] = 24
    dither: Literal["none", "tpdf"] = "none"
    fade_in_ms: float = 10.0
    fade_out_ms: float = 100.0
    metadata: TrackMetadata = Field(default_factory=TrackMetadata)


AuthorizedPerceptualParam = Literal[
    "eq.dynamic_db",
    "bus_comp.ratio",
    "bus_comp.threshold_db",
    "saturation.drive_db",
    "clipper.drive_db",
    "limiter.gain_offset_db",
    "limiter.ceiling_dbtp",
]


class PerceptualOptimizationConfig(StrictModel):
    enabled: bool = False
    authorized_parameters: list[AuthorizedPerceptualParam] = Field(default_factory=list)
    max_candidates: int = Field(4, ge=1, le=8)
    parameter_bounds: dict[str, list[float]] = Field(default_factory=dict)


class MasteringRecipe(StrictModel):
    schema_version: Literal["recipe.v1"] = "recipe.v1"
    rationale: str = ""
    input_mode: Literal["stereo_mix", "stereo_proxy", "isolated_vocal", "supplied_vocal_stem"] = "stereo_mix"
    codec_policy: Literal["advisory", "required"] = "advisory"
    chain: list[ChainModule]
    export: ExportSettings = Field(default_factory=ExportSettings)
    perceptual_optimization: Optional[PerceptualOptimizationConfig] = None

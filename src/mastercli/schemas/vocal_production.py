"""Strict Pydantic contracts for optional isolated-vocal production and audio restoration (`vocal_recipe.v1`)."""
from __future__ import annotations

from typing import Annotated, Literal, Optional, Union
from pydantic import Field

from mastercli.schemas.compat import StrictModel
from mastercli.schemas.effects import DeesserModule, ResonanceModule
from mastercli.schemas.recipe import BusCompModule, EqModule, PreStageModule, SaturationModule
from mastercli.schemas.vocal import (
    BreathControlModule,
    ExpanderModule,
    PlosiveControlModule,
    VocalLevelerModule,
    VocalPresenceModule,
)


class NoiseReductionParams(StrictModel):
    reduction_db: float = Field(8.0, ge=0.0, le=24.0)
    strength: float = Field(0.5, ge=0.0, le=1.0)
    noise_floor_db: float = Field(-55.0, ge=-90.0, le=-20.0)
    noise_profile_mode: Literal["adaptive", "region"] = "adaptive"
    noise_region_sec: Optional[list[float]] = None
    attack_ms: float = Field(10.0, ge=1.0, le=100.0)
    release_ms: float = Field(120.0, ge=20.0, le=500.0)
    spectral_smoothing: float = Field(0.5, ge=0.0, le=1.0)
    transient_protection: float = Field(0.7, ge=0.0, le=1.0)
    mix: float = Field(1.0, ge=0.0, le=1.0)


class DeHumParams(StrictModel):
    mode: Literal["auto", "50hz", "60hz"] = "auto"
    harmonics: int = Field(4, ge=1, le=8)
    q: float = Field(35.0, ge=10.0, le=80.0)
    max_attenuation_db: float = Field(12.0, ge=0.0, le=30.0)
    min_confidence: float = Field(0.6, ge=0.0, le=1.0)


class DeClickParams(StrictModel):
    sensitivity: float = Field(0.45, ge=0.0, le=1.0)
    max_click_ms: float = Field(3.5, ge=0.5, le=10.0)
    repair_mode: Literal["interpolate", "attenuate"] = "interpolate"
    max_attenuation_db: float = Field(10.0, ge=0.0, le=18.0)
    consonant_protection: float = Field(0.8, ge=0.0, le=1.0)


class DeClipParams(StrictModel):
    clip_threshold: float = Field(0.995, ge=0.95, le=0.9999)
    max_run_samples: int = Field(32, ge=2, le=128)
    max_reconstructed_peak_db: float = Field(3.0, ge=0.0, le=6.0)
    headroom_trim_db: float = Field(-3.0, ge=-12.0, le=0.0)


class PitchCorrectParams(StrictModel):
    mode: Literal["transparent", "natural", "stylized"] = "transparent"
    key: Literal["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"] = "C"
    scale: Literal["chromatic", "major", "minor"] = "chromatic"
    amount: float = Field(0.5, ge=0.0, le=1.0)
    speed_ms: float = Field(45.0, ge=5.0, le=200.0)
    max_correction_cents: float = Field(65.0, ge=0.0, le=200.0)
    vibrato_preservation: float = Field(0.8, ge=0.0, le=1.0)
    transition_protection: float = Field(0.7, ge=0.0, le=1.0)
    mix: float = Field(1.0, ge=0.0, le=1.0)


class VocalDoublerParams(StrictModel):
    delay_left_ms: float = Field(14.0, ge=6.0, le=35.0)
    delay_right_ms: float = Field(22.0, ge=6.0, le=35.0)
    detune_cents: float = Field(7.0, ge=0.0, le=25.0)
    mod_rate_hz: float = Field(0.45, ge=0.1, le=3.0)
    mod_depth_ms: float = Field(0.8, ge=0.0, le=3.0)
    hpf_hz: float = Field(220.0, ge=80.0, le=1000.0)
    lpf_hz: float = Field(8500.0, ge=2000.0, le=16000.0)
    stereo_width: float = Field(0.85, ge=0.0, le=1.0)
    mix: float = Field(0.18, ge=0.0, le=0.6)


class VocalReverbParams(StrictModel):
    profile: Literal["short_room", "vocal_plate", "intimate_ambience", "hall", "dark_atmospheric"] = "vocal_plate"
    pre_delay_ms: float = Field(20.0, ge=0.0, le=150.0)
    decay_sec: float = Field(1.4, ge=0.2, le=6.0)
    early_level: float = Field(0.35, ge=0.0, le=1.0)
    diffusion: float = Field(0.7, ge=0.1, le=0.95)
    damping: float = Field(0.45, ge=0.05, le=0.9)
    hpf_hz: float = Field(200.0, ge=60.0, le=1000.0)
    lpf_hz: float = Field(7500.0, ge=1500.0, le=18000.0)
    stereo_width: float = Field(0.9, ge=0.0, le=1.0)
    wet_level: float = Field(0.22, ge=0.0, le=1.0)
    dry_level: float = Field(1.0, ge=0.0, le=1.0)


class VocalDelayParams(StrictModel):
    mode: Literal["stereo", "ping_pong"] = "stereo"
    delay_ms: float = Field(250.0, ge=20.0, le=1200.0)
    bpm: Optional[float] = Field(None, ge=40.0, le=240.0)
    subdivision: Optional[Literal["1/4", "1/8", "1/8d", "1/16"]] = None
    feedback: float = Field(0.28, ge=0.0, le=0.85)
    hpf_hz: float = Field(300.0, ge=80.0, le=1500.0)
    lpf_hz: float = Field(4500.0, ge=1000.0, le=16000.0)
    mod_depth_ms: float = Field(0.0, ge=0.0, le=2.5)
    mix: float = Field(0.18, ge=0.0, le=0.6)


class SpatialDuckingParams(StrictModel):
    enabled: bool = False
    threshold_db: float = Field(-30.0, ge=-60.0, le=-5.0)
    max_duck_db: float = Field(6.0, ge=0.0, le=18.0)
    attack_ms: float = Field(8.0, ge=1.0, le=100.0)
    hold_ms: float = Field(40.0, ge=0.0, le=300.0)
    release_ms: float = Field(180.0, ge=20.0, le=1000.0)


class NoiseReductionModule(StrictModel):
    module: Literal["noise_reduction"] = "noise_reduction"
    bypass: bool = True
    params: NoiseReductionParams = Field(default_factory=NoiseReductionParams)


class DeHumModule(StrictModel):
    module: Literal["de_hum"] = "de_hum"
    bypass: bool = True
    params: DeHumParams = Field(default_factory=DeHumParams)


class DeClickModule(StrictModel):
    module: Literal["de_click"] = "de_click"
    bypass: bool = True
    params: DeClickParams = Field(default_factory=DeClickParams)


class DeClipModule(StrictModel):
    module: Literal["de_clip"] = "de_clip"
    bypass: bool = True
    params: DeClipParams = Field(default_factory=DeClipParams)


class PitchCorrectModule(StrictModel):
    module: Literal["pitch_correct"] = "pitch_correct"
    bypass: bool = True
    params: PitchCorrectParams = Field(default_factory=PitchCorrectParams)


class VocalDoublerModule(StrictModel):
    module: Literal["vocal_doubler"] = "vocal_doubler"
    bypass: bool = True
    params: VocalDoublerParams = Field(default_factory=VocalDoublerParams)


class VocalReverbModule(StrictModel):
    module: Literal["vocal_reverb"] = "vocal_reverb"
    bypass: bool = True
    params: VocalReverbParams = Field(default_factory=VocalReverbParams)


class VocalDelayModule(StrictModel):
    module: Literal["vocal_delay"] = "vocal_delay"
    bypass: bool = True
    params: VocalDelayParams = Field(default_factory=VocalDelayParams)


RestorationModule = Annotated[
    Union[NoiseReductionModule, DeHumModule, DeClickModule, DeClipModule],
    Field(discriminator="module"),
]

VocalTonalDynamicsModule = Annotated[
    Union[
        PreStageModule,
        EqModule,
        DeesserModule,
        ResonanceModule,
        BusCompModule,
        SaturationModule,
        VocalLevelerModule,
        ExpanderModule,
        VocalPresenceModule,
        PlosiveControlModule,
        BreathControlModule,
    ],
    Field(discriminator="module"),
]


class VocalEffectsSends(StrictModel):
    doubler: VocalDoublerModule = Field(default_factory=VocalDoublerModule)
    reverb: VocalReverbModule = Field(default_factory=VocalReverbModule)
    delay: VocalDelayModule = Field(default_factory=VocalDelayModule)
    ducking: SpatialDuckingParams = Field(default_factory=SpatialDuckingParams)


class VocalExportSettings(StrictModel):
    format: Literal["wav", "flac"] = "wav"
    sample_rate_hz: int = Field(48000, ge=8000, le=192000)
    bit_depth: Literal[16, 24, 32] = 24
    target_peak_headroom_dbfs: float = Field(-6.0, ge=-18.0, le=-1.0)
    tail_policy: Literal["preserve_tail", "trim_to_input"] = "preserve_tail"
    max_tail_sec: float = Field(4.0, ge=0.0, le=10.0)


class VocalProductionRecipe(StrictModel):
    """Strict contract for isolated-vocal restoration and production (kept separate from recipe.v1)."""

    schema_version: Literal["vocal_recipe.v1"] = "vocal_recipe.v1"
    input_mode: Literal["isolated_vocal", "supplied_vocal_stem"] = "isolated_vocal"
    rationale: str = ""
    restoration_chain: list[RestorationModule] = Field(default_factory=list)
    pitch_correction: PitchCorrectModule = Field(default_factory=PitchCorrectModule)
    tonal_dynamics_chain: list[VocalTonalDynamicsModule] = Field(default_factory=list)
    effects_sends: VocalEffectsSends = Field(default_factory=VocalEffectsSends)
    export: VocalExportSettings = Field(default_factory=VocalExportSettings)


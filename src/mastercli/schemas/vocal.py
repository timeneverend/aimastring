"""Strict Pydantic schemas for vocal enhancement, leveling, expansion, and restoration modules."""
from __future__ import annotations

from typing import Literal
from pydantic import Field

from mastercli.schemas.compat import StrictModel


class VocalLevelerParams(StrictModel):
    target_level_db: float = Field(-18.0, ge=-48.0, le=0.0)
    max_boost_db: float = Field(4.0, ge=0.0, le=12.0)
    max_cut_db: float = Field(4.0, ge=0.0, le=12.0)
    analysis_window_ms: float = Field(300.0, ge=50.0, le=2000.0)
    smoothing_ms: float = Field(150.0, ge=20.0, le=1000.0)
    max_gain_rate_db_per_sec: float = Field(6.0, ge=0.5, le=24.0)
    noise_floor_db: float = Field(-55.0, ge=-80.0, le=-20.0)
    activity_threshold_db: float = Field(-38.0, ge=-70.0, le=-10.0)
    preserve_phrase_dynamics: float = Field(0.35, ge=0.0, le=1.0)
    mix: float = Field(1.0, ge=0.0, le=1.0)


class ExpanderParams(StrictModel):
    threshold_db: float = Field(-42.0, ge=-75.0, le=-10.0)
    ratio: float = Field(1.8, ge=1.0, le=6.0)
    knee_db: float = Field(6.0, ge=0.0, le=18.0)
    max_attenuation_db: float = Field(12.0, ge=0.0, le=30.0)
    attack_ms: float = Field(5.0, ge=0.5, le=50.0)
    hold_ms: float = Field(80.0, ge=0.0, le=500.0)
    release_ms: float = Field(200.0, ge=20.0, le=1500.0)
    adaptive_noise_floor: bool = True
    hysteresis_db: float = Field(2.0, ge=0.0, le=6.0)
    activity_protection: bool = True
    mix: float = Field(1.0, ge=0.0, le=1.0)


class VocalPresenceParams(StrictModel):
    input_mode: Literal["stereo_mix", "isolated_vocal", "supplied_vocal_stem"] = "stereo_mix"
    clarity_strength: float = Field(0.25, ge=0.0, le=1.0)
    presence_strength: float = Field(0.20, ge=0.0, le=1.0)
    warmth_strength: float = Field(0.15, ge=0.0, le=1.0)
    air_strength: float = Field(0.15, ge=0.0, le=1.0)
    harshness_protection: float = Field(0.6, ge=0.0, le=1.0)
    sibilance_protection: float = Field(0.6, ge=0.0, le=1.0)
    body_preservation: float = Field(0.8, ge=0.0, le=1.0)
    center_protection: float = Field(0.7, ge=0.0, le=1.0)
    maximum_tonal_change_db: float = Field(2.5, ge=0.5, le=6.0)
    mix: float = Field(1.0, ge=0.0, le=1.0)


class PlosiveControlParams(StrictModel):
    freq_hz: float = Field(110.0, ge=40.0, le=200.0)
    threshold_db: float = Field(-24.0, ge=-60.0, le=0.0)
    max_cut_db: float = Field(4.0, ge=0.0, le=12.0)
    attack_ms: float = Field(2.0, ge=0.5, le=20.0)
    release_ms: float = Field(50.0, ge=10.0, le=300.0)


class BreathControlParams(StrictModel):
    max_attenuation_db: float = Field(6.0, ge=0.0, le=15.0)
    sensitivity: float = Field(0.5, ge=0.0, le=1.0)
    min_breath_ms: float = Field(120.0, ge=60.0, le=500.0)
    max_breath_ms: float = Field(900.0, ge=200.0, le=2000.0)


class VocalLevelerModule(StrictModel):
    module: Literal["vocal_leveler"] = "vocal_leveler"
    bypass: bool = True
    params: VocalLevelerParams = Field(default_factory=VocalLevelerParams)


class ExpanderModule(StrictModel):
    module: Literal["expander"] = "expander"
    bypass: bool = True
    params: ExpanderParams = Field(default_factory=ExpanderParams)


class VocalPresenceModule(StrictModel):
    module: Literal["vocal_presence"] = "vocal_presence"
    bypass: bool = True
    params: VocalPresenceParams = Field(default_factory=VocalPresenceParams)


class PlosiveControlModule(StrictModel):
    module: Literal["plosive_control"] = "plosive_control"
    bypass: bool = True
    params: PlosiveControlParams = Field(default_factory=PlosiveControlParams)


class BreathControlModule(StrictModel):
    module: Literal["breath_control"] = "breath_control"
    bypass: bool = True
    params: BreathControlParams = Field(default_factory=BreathControlParams)


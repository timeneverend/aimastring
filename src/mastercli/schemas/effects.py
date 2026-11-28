"""Additional optional recipe.v1 effects. Bounds are intentionally conservative."""
from typing import Literal, Optional
from pydantic import Field
from mastercli.schemas.compat import StrictModel

class DeesserParams(StrictModel):
    freq_hz: float = Field(6500, ge=2000, le=15000)
    q: float = Field(1.5, ge=0.3, le=8)
    threshold_db: float = Field(-30, ge=-70, le=0)
    max_cut_db: float = Field(3, ge=0, le=12)
    attack_ms: float = Field(2, ge=0.1, le=100)
    release_ms: float = Field(60, ge=5, le=1000)
    mode: Literal["legacy", "split_band", "wideband"] = "split_band"
    detector_mode: Literal["absolute", "relative"] = "relative"
    detector_type: Literal["peak", "rms"] = "rms"
    bandwidth_hz: Optional[float] = Field(None, ge=200, le=12000)
    relative_threshold_db: float = Field(-6.0, ge=-30.0, le=24.0)
    ratio: float = Field(3.0, ge=1.0, le=20.0)
    channel: Literal["stereo", "mid"] = "stereo"
    stereo_link: float = Field(1.0, ge=0.0, le=1.0)
    adaptive_threshold: bool = True
    mix: float = Field(1.0, ge=0.0, le=1.0)

class ClipperParams(StrictModel):
    mode: Literal['hard','soft'] = 'soft'
    ceiling_db: float = Field(-1,ge=-12,le=0)
    drive_db: float = Field(0,ge=0,le=6)
    oversample: Literal[4,8,16] = 4

class BandCompParams(StrictModel):
    threshold_db: float = Field(-20,ge=-60,le=0)
    ratio: float = Field(1.5,ge=1,le=4)
    attack_ms: float = Field(20,ge=1,le=150)
    release_ms: float = Field(150,ge=10,le=1000)
    knee_db: float = Field(4,ge=0,le=12)
    max_gr_db: float = Field(3,ge=0,le=8)
    sc_hpf_hz: float = Field(0,ge=0,le=200)
    makeup_db: float = Field(0,ge=-3,le=3)
    mix: float = Field(1,ge=0,le=1)
    detector: Literal['peak','rms'] = 'rms'
    auto_gain: bool = False

class MultibandParams(StrictModel):
    low_hz: float = Field(140,ge=40,le=500)
    high_hz: float = Field(3500,ge=1000,le=10000)
    low: BandCompParams = Field(default_factory=BandCompParams)
    mid: BandCompParams = Field(default_factory=BandCompParams)
    high: BandCompParams = Field(default_factory=BandCompParams)

class ResonanceParams(StrictModel):
    low_hz: float = Field(1000,ge=100,le=18000)
    high_hz: float = Field(12000,ge=1000,le=20000)
    sensitivity_db: float = Field(12,ge=6,le=30)
    max_cut_db: float = Field(1.5,ge=0,le=4)

class TransientParams(StrictModel):
    attack_db: float = Field(0,ge=-4,le=4)
    sustain_db: float = Field(0,ge=-3,le=3)
    fast_ms: float = Field(5,ge=1,le=20)
    slow_ms: float = Field(80,ge=30,le=300)

class UpwardParams(StrictModel):
    threshold_db: float = Field(-35,ge=-60,le=-10)
    ratio: float = Field(1.4,ge=1,le=3)
    max_boost_db: float = Field(2,ge=0,le=6)
    attack_ms: float = Field(20,ge=1,le=100)
    release_ms: float = Field(150,ge=10,le=1000)

class ExciterParams(StrictModel):
    crossover_hz: float = Field(4000, ge=1000, le=12000)
    drive_db: float = Field(2, ge=0, le=6)
    mix: float = Field(0.1, ge=0, le=0.5)
    oversample: Literal[2, 4, 8] = 4
    mode: Literal["odd", "even", "mixed"] = "mixed"
    preserve_fundamental: bool = True
    output_lpf_hz: float = Field(0.0, ge=0.0, le=20000.0)
    sibilance_guard: bool = False

class DeesserModule(StrictModel):
    module: Literal['deesser'] = 'deesser'
    bypass: bool = True
    params: DeesserParams = Field(default_factory=DeesserParams)
class ClipperModule(StrictModel):
    module: Literal['clipper'] = 'clipper'
    bypass: bool = True
    params: ClipperParams = Field(default_factory=ClipperParams)
class MultibandModule(StrictModel):
    module: Literal['multiband'] = 'multiband'
    bypass: bool = True
    params: MultibandParams = Field(default_factory=MultibandParams)
class ResonanceModule(StrictModel):
    module: Literal['resonance'] = 'resonance'
    bypass: bool = True
    params: ResonanceParams = Field(default_factory=ResonanceParams)
class TransientModule(StrictModel):
    module: Literal['transient'] = 'transient'
    bypass: bool = True
    params: TransientParams = Field(default_factory=TransientParams)
class UpwardModule(StrictModel):
    module: Literal['upward_comp'] = 'upward_comp'
    bypass: bool = True
    params: UpwardParams = Field(default_factory=UpwardParams)
class ExciterModule(StrictModel):
    module: Literal['exciter'] = 'exciter'
    bypass: bool = True
    params: ExciterParams = Field(default_factory=ExciterParams)

class LowEndParams(StrictModel):
    crossover_hz: float = Field(150,ge=60,le=250)
    dynamics: BandCompParams = Field(default_factory=BandCompParams)
    width: float = Field(.75,ge=0,le=1.2)

class SpectralBalanceParams(StrictModel):
    # Explicit target supplied by AI from analysis/reference, not a universal curve.
    target_relative_db: list[float] = Field(min_length=8,max_length=8)
    strength: float = Field(.35,ge=0,le=1)
    max_change_db: float = Field(2,ge=0,le=4)

class DynamicStereoParams(StrictModel):
    crossover_hz: float = Field(180,ge=60,le=500)
    low_width: float = Field(.8,ge=0,le=1)
    high_width: float = Field(1.1,ge=.5,le=1.5)
    max_side_mid_ratio: float = Field(1,ge=.2,le=2)
    release_ms: float = Field(120,ge=20,le=500)

class LowEndModule(StrictModel):
    module: Literal['low_end'] = 'low_end'
    bypass: bool = True
    params: LowEndParams = Field(default_factory=LowEndParams)
class SpectralBalanceModule(StrictModel):
    module: Literal['spectral_balance'] = 'spectral_balance'
    bypass: bool = True
    params: SpectralBalanceParams
class DynamicStereoModule(StrictModel):
    module: Literal['dynamic_stereo'] = 'dynamic_stereo'
    bypass: bool = True
    params: DynamicStereoParams = Field(default_factory=DynamicStereoParams)

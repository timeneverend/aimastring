import numpy as np
import pytest
from mastercli.metering.precision import measure_lufs_and_true_peak, integrated_loudness, true_peak_linear
from mastercli.dsp.pro import smooth, dynamic_band, crossover, limit, compress
from mastercli.dsp.effects import EFFECTS
from mastercli.dsp.core_upgrade import (PreStageProcessor, EqProcessor, BusCompProcessor, SaturationProcessor, ImagerProcessor, LimiterProcessor)
from mastercli.schemas.recipe import (PreStageParams, EqParams, EqBand, BusCompParams, SaturationParams, ImagerParams, LimiterParams)
from mastercli.schemas.effects import (DeesserParams, ClipperParams, MultibandParams, ResonanceParams, TransientParams, UpwardParams, ExciterParams, BandCompParams)

SR=48000

def tone(f=1000, seconds=1, amplitude=.2):
    t=np.arange(round(SR*seconds))/SR; y=amplitude*np.sin(2*np.pi*f*t)
    return np.column_stack((y,y))

def test_loudness_against_independent_reference():
    pyln=pytest.importorskip('pyloudnorm')
    audio=np.concatenate([tone(seconds=2,amplitude=.1),tone(seconds=2,amplitude=.3),tone(seconds=2,amplitude=.05)])
    ref=pyln.Meter(SR,filter_class='DeMan').integrated_loudness(audio)
    assert abs(ref-integrated_loudness(audio,SR))<.05

def test_silence_and_short_signal():
    m=measure_lufs_and_true_peak(np.zeros((3,2)),SR)
    assert m['integrated_lufs']==-120
    assert all(np.isfinite(v) for v in m.values())
    with pytest.raises(ValueError):measure_lufs_and_true_peak(np.array([[np.nan,0]]),SR)

def test_complementary_crossover():
    x=tone(100)+tone(5000)
    low,high=crossover(x,SR,500)
    np.testing.assert_allclose(low+high,x,atol=1e-14)

def test_independent_attack_release():
    x=np.r_[np.zeros(100),np.ones(1000),np.zeros(1000)]
    fast=smooth(x,SR,1,100); slow=smooth(x,SR,50,100); quick=smooth(x,SR,1,5)
    assert fast[200]>slow[200] and fast[-1]>quick[-1]

def test_compressor_gain_reduction_limit():
    x=tone(amplitude=.8)
    p=BusCompParams(threshold_db=-25,ratio=4,max_gr_db=2,attack_ms=1,release_ms=100)
    _,gr=compress(x,SR,p)
    assert 1.9<gr<=2.000001

def test_dynamic_eq_is_selective():
    x=tone(4000,amplitude=.5)
    y=dynamic_band(x,SR,4000,2,-35,-4,1,50)
    assert np.linalg.norm(y[5000:])<.8*np.linalg.norm(x[5000:])
    quiet=tone(4000,amplitude=.001)
    np.testing.assert_allclose(dynamic_band(quiet,SR,4000,2,-35,-4,1,50),quiet,atol=1e-12)

@pytest.mark.parametrize('look',[.5,2,2.01,10])
def test_limiter_ceiling_and_length(look):
    x=tone(997,amplitude=.85);x[SR//2:SR//2+3]=1.5
    y,stats=limit(x,SR,LimiterParams(target_lufs=-10,ceiling_dbtp=-1,lookahead_ms=look,max_gr_db=3))
    assert y.shape==x.shape and np.isfinite(y).all()
    assert true_peak_linear(y)<=10**(-1/20)*1.00001
    assert stats['max_gain_reduction_db']<=3.2

@pytest.mark.parametrize('name,p',[("deesser",DeesserParams()),("clipper",ClipperParams()),("multiband",MultibandParams()),("resonance",ResonanceParams()),("transient",TransientParams(attack_db=2)),("upward_comp",UpwardParams()),("exciter",ExciterParams())])
def test_new_effect_length_finite(name,p):
    x=tone(500,.15)+tone(6500,.15,.1)
    y=EFFECTS[name](p).process(x,SR)
    assert y.shape==x.shape and np.isfinite(y).all()
    assert np.max(np.abs(y))<2

@pytest.mark.parametrize('p',[PreStageProcessor(PreStageParams()),EqProcessor(EqParams(bands=[EqBand(freq_hz=1000,gain_db=-2)])),EqProcessor(EqParams(phase_mode='linear',bands=[EqBand(freq_hz=1000,gain_db=-2)])),BusCompProcessor(BusCompParams()),SaturationProcessor(SaturationParams()),ImagerProcessor(ImagerParams()),LimiterProcessor(LimiterParams())])
def test_core_processor_length_finite(p):
    x=tone(500,.1); y=p.process(x,SR)
    assert y.shape==x.shape and np.isfinite(y).all()

def test_imager_preserves_mono_sum():
    x=tone();x[:,1]*=.4
    y=ImagerProcessor(ImagerParams(low_width=.8,mid_width=1.2,high_width=.8)).process(x,SR)
    np.testing.assert_allclose(x.sum(axis=1),y.sum(axis=1),atol=1e-12)

def test_multiband_identity_when_ratio_one():
    p=BandCompParams(ratio=1)
    x=tone(200,.1)+tone(4000,.1)
    y=EFFECTS['multiband'](MultibandParams(low=p,mid=p,high=p)).process(x,SR)
    np.testing.assert_allclose(x,y,atol=1e-12)

def test_new_effect_schema_rejects_nonfinite():
    with pytest.raises(ValueError):DeesserParams(max_cut_db=float('nan'))


from mastercli.schemas.effects import LowEndParams, SpectralBalanceParams, DynamicStereoParams

@pytest.mark.parametrize('name,p',[("low_end",LowEndParams()),("spectral_balance",SpectralBalanceParams(target_relative_db=[0]*8)),("dynamic_stereo",DynamicStereoParams())])
def test_adaptive_effects(name,p):
    x=tone(100,.15)+tone(1000,.15,.05); x[:,1]*=.4
    y=EFFECTS[name](p).process(x,SR)
    assert y.shape==x.shape and np.isfinite(y).all()
    assert np.max(np.abs(y))<2
    if name=="dynamic_stereo": np.testing.assert_allclose(x.sum(axis=1),y.sum(axis=1),atol=1e-12)

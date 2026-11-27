"""Shared built-in effect processors; no additional dependencies."""
import numpy as np
from scipy.signal import resample_poly
from .pro import amp, db, dynamic_band, clip, compress, crossover, detector, smooth, spectral_suppress

class Effect:
    engine_label='Built-in'
    def __init__(self,params): self.params=params; self.stats={}

class Deesser(Effect):
    name='deesser'
    def process(self,x,sr):
        p=self.params
        return dynamic_band(x,sr,p.freq_hz,p.q,p.threshold_db,-p.max_cut_db,p.attack_ms,p.release_ms)
class Clipper(Effect):
    name='clipper'
    def process(self,x,sr):
        y,gr=clip(x,sr,self.params); self.stats={'max_peak_reduction_db':gr}; return y
class Multiband(Effect):
    name='multiband'
    def process(self,x,sr):
        p=self.params
        low,rest=crossover(x,sr,p.low_hz); mid,high=crossover(rest,sr,p.high_hz)
        out=[]; self.stats={}
        for key,band in [('low',low),('mid',mid),('high',high)]:
            y,gr=compress(band,sr,getattr(p,key)); out.append(y); self.stats[key+'_max_gr_db']=gr
        return sum(out)
class Resonance(Effect):
    name='resonance'
    def process(self,x,sr):
        if self.params.low_hz>=self.params.high_hz: raise ValueError('Invalid resonance frequency range')
        return spectral_suppress(x,sr,self.params)
class Transient(Effect):
    name='transient'
    def process(self,x,sr):
        p=self.params
        fast=detector(x,sr,p.fast_ms,p.fast_ms*2)
        slow=detector(x,sr,p.slow_ms,p.slow_ms)
        delta=np.clip(db(fast/np.maximum(slow,1e-8))/12,-1,1)
        gain=p.attack_db*np.maximum(delta,0)+p.sustain_db*np.maximum(-delta,0)
        return x*amp(smooth(gain,sr,3,30))[:,None]
class Upward(Effect):
    name='upward_comp'
    def process(self,x,sr):
        p=self.params; level=db(detector(x,sr,p.attack_ms,p.release_ms,'rms'))
        boost=np.clip((p.threshold_db-level)*(1-1/p.ratio),0,p.max_boost_db)
        boost*=np.clip((level+75)/15,0,1) # avoid boosting silence/noise floor
        return x*amp(smooth(boost,sr,p.attack_ms,p.release_ms))[:,None]
class Exciter(Effect):
    name='exciter'
    def process(self,x,sr):
        p=self.params
        if p.mix==0 or p.drive_db==0: return x.copy()
        _,high=crossover(x,sr,p.crossover_hz)
        up=resample_poly(high,p.oversample,1,axis=0); drive=float(amp(p.drive_db))
        # Difference from the linear signal, not a second full-band copy.
        nonlinear=np.tanh(up*drive)/drive-up
        delta=resample_poly(nonlinear,1,p.oversample,axis=0)[:len(x)]
        return x+p.mix*delta

EFFECTS={p.name:p for p in (Deesser,Clipper,Multiband,Resonance,Transient,Upward,Exciter)}

class LowEnd(Effect):
    name='low_end'
    def process(self,x,sr):
        p=self.params
        low,rest=crossover(x,sr,p.crossover_hz)
        low,gr=compress(low,sr,p.dynamics)
        m=(low[:,0]+low[:,1])/2; s=(low[:,0]-low[:,1])/2*p.width
        self.stats={'low_max_gr_db':gr}
        return rest+np.column_stack((m+s,m-s))

class SpectralBalance(Effect):
    name='spectral_balance'
    def process(self,x,sr):
        from scipy.signal import welch, lfilter
        from types import SimpleNamespace
        from .processors import _biquad_coeffs
        p=self.params
        if len(x)<128 or p.strength==0 or p.max_change_db==0: return x.copy()
        # Eight relative bands matching analysis.v1. The target is never inferred from genre.
        f,power=welch(x,fs=sr,nperseg=min(16384,len(x)),axis=0)
        power=power.mean(axis=1)
        edges=[20,60,150,400,1000,3000,6000,12000,20000]
        vals=[]; available=[]
        for lo,hi in zip(edges,edges[1:]):
            m=(f>=lo)&(f<min(hi,sr*.49)); available.append(bool(m.any()))
            vals.append(float(np.mean(10*np.log10(np.maximum(power[m],1e-20)))) if m.any() else -100.)
        mask=np.array(available); vals=np.array(vals); target=np.array(p.target_relative_db)
        if not mask.any() or not np.isfinite(target).all(): return x.copy()
        vals-=vals[mask].mean();target-=target[mask].mean()
        delta=np.clip((target-vals)*p.strength,-p.max_change_db,p.max_change_db)
        y=x.copy(); changes=[]
        for i,(lo,hi) in enumerate(zip(edges,edges[1:])):
            if not mask[i]:continue
            center=np.sqrt(lo*hi)
            b,a=_biquad_coeffs(SimpleNamespace(freq_hz=center,q=.8,type='bell',gain_db=delta[i]),sr)
            y=lfilter(b,a,y,axis=0);changes.append({'freq_hz':float(center),'gain_db':float(delta[i])})
        self.stats={'suggested_band_changes':changes}
        return y

class DynamicStereo(Effect):
    name='dynamic_stereo'
    def process(self,x,sr):
        p=self.params
        mid=(x[:,0]+x[:,1])/2
        side=((x[:,0]-x[:,1])/2)[:,None]
        low,high=crossover(side,sr,p.crossover_hz)
        proposed=(low*p.low_width+high*p.high_width)[:,0]
        m=np.sqrt(np.maximum(0,smooth(mid*mid,sr,20,p.release_ms)))
        s=np.sqrt(np.maximum(0,smooth(proposed*proposed,sr,20,p.release_ms)))
        # Optional width reduction when side energy exceeds the requested local ratio.
        ratio=np.minimum(1,(m*p.max_side_mid_ratio+1e-8)/(s+1e-8))
        g=smooth(ratio,sr,20,p.release_ms,initial=1)
        final=proposed*g
        return np.column_stack((mid+final,mid-final))

EFFECTS.update({p.name:p for p in (LowEnd,SpectralBalance,DynamicStereo)})

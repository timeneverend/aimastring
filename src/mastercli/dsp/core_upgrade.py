"""Upgraded implementations with the existing processor class interface."""
import numpy as np
from scipy.signal import butter,sosfilt,lfilter,freqz,firwin2,fftconvolve,resample_poly
from .pro import amp, db, compress, compensation, crossover, dynamic_band, limit
from .effects import Effect

class PreStageProcessor(Effect):
    name='pre_stage'
    def process(self,x,sr):
        p=self.params; y=x.copy()
        if p.remove_dc: y-=y.mean(axis=0,keepdims=True)
        if p.hpf_hz>0: y=sosfilt(butter(p.hpf_slope_db//6,min(p.hpf_hz,sr*.45),fs=sr,btype='highpass',output='sos'),y,axis=0)
        y*=amp(p.gain_db)
        return y

class EqProcessor(Effect):
    name='eq'
    def process(self,x,sr):
        from .processors import _biquad_coeffs
        p=self.params; y=x.copy()
        for band in p.bands:
            def apply(z):
                b,a=_biquad_coeffs(band,sr)
                if p.phase_mode=='linear':
                    # Symmetric FIR magnitude approximation, delay compensated offline.
                    f,h=freqz(b,a,worN=4097,include_nyquist=True)
                    taps=8193 if band.freq_hz<150 else 2049
                    fir=firwin2(taps,f/np.pi,np.abs(h))
                    out=fftconvolve(z,fir[:,None],mode='same',axes=0)
                else: out=lfilter(b,a,z,axis=0)
                if band.dynamic_db:
                    if p.phase_mode!='minimum' or band.type!='bell': raise ValueError('Dynamic EQ requires a minimum-phase bell band')
                    out=dynamic_band(out,sr,band.freq_hz,band.q,band.dynamic_threshold_db,band.dynamic_db,band.dynamic_attack_ms,band.dynamic_release_ms)
                return out
            if band.channel=='stereo': y=apply(y)
            else:
                mid=(y[:,0]+y[:,1])/2; side=(y[:,0]-y[:,1])/2
                if band.channel=='mid': mid=apply(mid[:,None])[:,0]
                else: side=apply(side[:,None])[:,0]
                y=np.column_stack((mid+side,mid-side))
        return compensation(x,y,sr) if getattr(p,'auto_gain',False) else y

class BusCompProcessor(Effect):
    name='bus_comp'
    def process(self,x,sr):
        y,gr=compress(x,sr,self.params); self.stats={'max_gain_reduction_db':gr}; return y
class SaturationProcessor(Effect):
    name='saturation'
    def process(self,x,sr):
        p=self.params
        if p.drive_db<=0 or p.mix<=0: return x.copy()
        drive=float(amp(p.drive_db)); up=resample_poly(x,p.oversample,1,axis=0)*drive
        if p.mode=='tube': wet=np.tanh(up+.08*up*up)/drive
        elif p.mode=='soft_clip': wet=up/np.sqrt(1+up*up)/drive
        else: wet=np.tanh(up)/drive
        wet=resample_poly(wet,1,p.oversample,axis=0)[:len(x)]
        if p.mode=='tube': wet-=wet.mean(axis=0,keepdims=True)-x.mean(axis=0,keepdims=True)
        y=x*(1-p.mix)+wet*p.mix
        return compensation(x,y,sr) if getattr(p,'auto_gain',False) else y
class ImagerProcessor(Effect):
    name='imager'
    def process(self,x,sr):
        p=self.params
        mid=(x[:,0]+x[:,1])/2; side=((x[:,0]-x[:,1])/2)[:,None]
        low,rest=crossover(side,sr,p.mono_below_hz); middle,high=crossover(rest,sr,p.high_crossover_hz)
        s=(low*getattr(p,'low_width',0.)+middle*p.mid_width+high*p.high_width)[:,0]
        # Preserve exact mono sum, bound side energy if requested.
        if getattr(p,'protect_mono',False):
            m=np.linalg.norm(mid); old=np.linalg.norm(side); new=np.linalg.norm(s)
            max_side=max(old,m)
            if new>max_side: s*=max_side/new
        return np.column_stack((mid+s,mid-s))
class LimiterProcessor(Effect):
    name='limiter'
    def __init__(self, params, *, gain_offset_db: float = 0.0, ceiling_override_dbtp: float | None = None):
        super().__init__(params)
        self.gain_offset_db = float(gain_offset_db)
        self.ceiling_override_dbtp = ceiling_override_dbtp
    def process(self,x,sr):
        y,self.stats=limit(
            x,
            sr,
            self.params,
            gain_offset_db=self.gain_offset_db,
            ceiling_override_dbtp=self.ceiling_override_dbtp,
        )
        return y

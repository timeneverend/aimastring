"""Offline mastering primitives. All processing is length-preserving float64."""
import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt, lfilter, freqz, firwin2, fftconvolve, resample_poly, stft, istft
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d
from mastercli.metering.precision import integrated_loudness, true_peak_linear

def amp(db): return 10**(np.asarray(db)/20)
def db(x): return 20*np.log10(np.maximum(x,1e-12))

def smooth(x, sr, attack, release, initial=0.):
    """Asymmetric one-pole smoothing; attack when magnitude rises."""
    a=np.exp(-1/max(1,sr*attack/1000)); r=np.exp(-1/max(1,sr*release/1000))
    out=np.empty_like(x,dtype=float); prev=initial
    for i,v in enumerate(x):
        c=a if v>prev else r
        prev=c*prev+(1-c)*v; out[i]=prev
    return out

def detector(x,sr,attack,release,mode='peak'):
    if mode=='rms': return np.sqrt(np.maximum(0,smooth(np.mean(x*x,axis=1),sr,attack,release)))
    return smooth(np.max(np.abs(x),axis=1),sr,attack,release)

def compensation(dry,wet,sr,max_db=6.):
    a,b=integrated_loudness(dry,sr),integrated_loudness(wet,sr)
    return wet*amp(np.clip(a-b,-max_db,max_db)) if min(a,b)>-100 else wet

def crossover(x,sr,freq):
    """Zero-phase offline band split with exact complementary recombination."""
    sos=butter(2,np.clip(freq,10,sr*.45),fs=sr,btype='lowpass',output='sos')
    low=sosfiltfilt(sos,x,axis=0,padlen=min(len(x)-1,12)) if len(x)>1 else x.copy()
    return low,x-low

def bandpass(x,sr,f,q):
    f=np.clip(f,20,sr*.45); w=2*np.pi*f/sr; a=np.sin(w)/(2*q)
    return lfilter(np.array([a,0,-a])/(1+a),[1,-2*np.cos(w)/(1+a),(1-a)/(1+a)],x,axis=0)

def dynamic_band(x,sr,f,q,threshold,amount,attack,release):
    band=bandpass(x,sr,f,q)
    level=db(detector(band,sr,attack,release,'rms'))
    target=np.clip((level-threshold)*.5,0,abs(amount))*np.sign(amount)
    return x+band*(amp(target)[:,None]-1)

def compress(x,sr,p):
    if p.ratio<=1 or p.mix<=0: return x.copy(),0.
    sc=x
    if p.sc_hpf_hz>20: sc=sosfilt(butter(2,min(p.sc_hpf_hz,sr*.45),fs=sr,btype='highpass',output='sos'),x,axis=0)
    if getattr(p,'detector','peak')=='rms':
        coeff=np.exp(-1/max(1,sr*.01))
        level=db(np.sqrt(np.maximum(0,lfilter([1-coeff],[1,-coeff],np.mean(sc*sc,axis=1)))))
    else:
        level=db(np.max(np.abs(sc),axis=1))
    delta=level-p.threshold_db; knee=max(0,p.knee_db)
    over=np.maximum(delta,0)
    if knee>0: over=np.where((delta>-knee/2)&(delta<knee/2),(delta+knee/2)**2/(2*knee),over)
    reduction=np.clip(over*(1-1/p.ratio),0,getattr(p,'max_gr_db',24.))
    gr=smooth(reduction,sr,p.attack_ms,p.release_ms)
    wet=x*amp(p.makeup_db-gr)[:,None]
    result=(1-p.mix)*x+p.mix*wet
    if getattr(p,'auto_gain',False): result=compensation(x,result,sr)
    return result,float(np.max(gr))

def limit(x,sr,p):
    """Lookahead peak envelope, bounded loudness gain and final oversampled safety trim."""
    factor=p.oversample; rate=sr*factor; ceiling=float(amp(p.ceiling_dbtp))
    target=integrated_loudness(x,sr)
    gain_db=0 if target<-100 else float(np.clip(p.target_lufs-target,-30,24))
    max_gr=getattr(p,'max_gr_db',6.)
    raw_tp=true_peak_linear(x)
    # Prefer quieter output to demanding more peak reduction than budgeted.
    if raw_tp>0: gain_db=min(gain_db,p.ceiling_dbtp+max_gr-float(db(raw_tp)))
    up=resample_poly(x*amp(gain_db),factor,1,axis=0)
    req=np.maximum(0,db(np.max(np.abs(up),axis=1)/ceiling))
    look=max(1,round(rate*p.lookahead_ms/1000))
    # A future max followed by a trailing mean yields a lookahead attack ramp.
    fwd=maximum_filter1d(req,size=look+1,origin=-( (look+1)//2 ),mode='constant',cval=0)
    extended=np.pad(fwd,(look,0),mode='edge')
    csum=np.r_[0.,np.cumsum(extended)]
    attack=(csum[look+1:]-csum[:-(look+1)])/(look+1)
    needed=np.maximum(req,attack)
    idx=np.arange(len(needed),dtype=float); slope=12/max(1,rate*p.release_ms/1000)
    reduction=np.maximum(needed,np.maximum.accumulate(needed+slope*idx)-slope*idx)
    y=resample_poly(up*amp(-reduction)[:,None],1,factor,axis=0)[:len(x)]
    tp=true_peak_linear(y)
    if tp>ceiling: y*=ceiling*.999/tp
    return y,{'max_gain_reduction_db':float(reduction.max()),'input_gain_db':gain_db}

def clip(x,sr,p):
    if p.drive_db==0 and true_peak_linear(x,p.oversample)<=amp(p.ceiling_db)*(1 if p.mode=='hard' else .8): return x.copy(),0.
    up=resample_poly(x*amp(p.drive_db),p.oversample,1,axis=0)
    ceiling=float(amp(p.ceiling_db)); a=np.abs(up); sign=np.sign(up)
    if p.mode=='hard': out=np.clip(up,-ceiling,ceiling)
    else:
        knee=ceiling*.8; span=ceiling-knee
        out=sign*np.where(a<=knee,a,knee+span*np.tanh(np.maximum(0,a-knee)/span))
    gr=float(np.max(db(np.maximum(a,1e-12)/np.maximum(np.abs(out),1e-12))))
    y=resample_poly(out,1,p.oversample,axis=0)[:len(x)]*amp(-p.drive_db)
    return y,max(0,gr)

def spectral_suppress(x,sr,p):
    """Conservative local spectral peak suppression, linked stereo gain mask."""
    n=min(2048,len(x));
    if n<64 or p.max_cut_db<=0: return x.copy()
    f,t,z=stft(x.T,fs=sr,nperseg=n,noverlap=n//2,axis=-1)
    mag=np.sqrt(np.mean(np.abs(z)**2,axis=0)); levels=db(mag)
    baseline=median_filter(levels,size=(9,1),mode='nearest')
    excess=np.maximum(0,levels-baseline-p.sensitivity_db)
    cut=np.minimum(p.max_cut_db,excess*.5)
    cut[(f<p.low_hz)|(f>p.high_hz),:]=0
    cut=uniform_filter1d(cut,size=3,axis=1,mode='nearest')
    _,y=istft(z*amp(-cut)[None,:,:],fs=sr,nperseg=n,noverlap=n//2,time_axis=-1,freq_axis=-2)
    return y.T[:len(x)]

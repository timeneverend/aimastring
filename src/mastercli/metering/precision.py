"""Stereo/mono BS.1770-style metering; independent reference validation required."""
import numpy as np
from scipy.signal import lfilter, resample_poly

FLOOR = -120.0

def db(x):
    return 20 * np.log10(np.maximum(x, 1e-12))

def k_weight(audio, sr):
    if sr < 8000:
        raise ValueError('Sample rate must be at least 8000 Hz')
    k = np.tan(np.pi * 1681.974450955533 / sr)
    q = .7071752369554196
    vh = 10 ** (3.999843853973347 / 20)
    vb = vh ** .499666774155
    a = 1 + k/q + k*k
    y = lfilter([(vh+vb*k/q+k*k)/a, 2*(k*k-vh)/a, (vh-vb*k/q+k*k)/a],
                [1, 2*(k*k-1)/a, (1-k/q+k*k)/a], audio, axis=0)
    k = np.tan(np.pi * 38.13547087602444 / sr)
    q = .5003270373238773
    a = 1+k/q+k*k
    return lfilter([1,-2,1], [1,2*(k*k-1)/a,(1-k/q+k*k)/a], y, axis=0)

def window_energy(power, sr, seconds, hop):
    n = max(1, round(sr*seconds)); step = max(1, round(sr*hop))
    if len(power) < n:
        return np.array([power.sum()/n])  # explicit zero-padding convention for short clips
    starts = np.arange(0, len(power)-n+1, step)
    cumulative = np.r_[0., np.cumsum(power, dtype=np.float64)]
    return np.maximum(0, (cumulative[starts+n]-cumulative[starts])/n)

def energy_lufs(x):
    return np.maximum(FLOOR, -.691 + 10*np.log10(np.maximum(x, 1e-15)))

def integrated_loudness(audio, sr):
    kw = k_weight(audio, sr)
    power = np.sum(kw*kw, axis=1)
    e = window_energy(power, sr, .4, .1)
    abs_gated = e[energy_lufs(e) >= -70]
    if not len(abs_gated): return FLOOR
    gated = abs_gated[abs_gated >= abs_gated.mean()*.1]
    return float(energy_lufs(gated.mean()))

def true_peak_linear(audio, factor=4):
    return float(max(np.max(np.abs(audio)), np.max(np.abs(resample_poly(audio, factor, 1, axis=0)))))

def measure_lufs_and_true_peak(audio, sr):
    audio = np.asarray(audio, dtype=np.float64)
    if audio.ndim != 2 or audio.shape[1] not in (1,2) or not len(audio) or not np.isfinite(audio).all():
        raise ValueError('Expected finite nonempty mono/stereo audio')
    kw = k_weight(audio, sr); power = np.sum(kw*kw, axis=1)
    e = window_energy(power, sr, .4, .1)
    abs_gated = e[energy_lufs(e) >= -70]
    gated = abs_gated[abs_gated >= abs_gated.mean()*.1] if len(abs_gated) else abs_gated
    integrated = float(energy_lufs(gated.mean())) if len(gated) else FLOOR
    st = window_energy(power, sr, 3., 1.)
    st_abs = st[energy_lufs(st) >= -70]
    st_gated = st_abs[st_abs >= st_abs.mean()*.01] if len(st_abs) else st_abs
    lra = float(np.diff(np.percentile(energy_lufs(st_gated), [10,95]))[0]) if len(st_gated)>1 and len(audio)>=3*sr else 0.
    peak = float(db(np.max(np.abs(audio))))
    rms = float(db(np.sqrt(np.mean(audio**2))))
    return {k:round(float(v),2) for k,v in dict(integrated_lufs=integrated,
        short_term_max_lufs=np.max(energy_lufs(st)),momentary_max_lufs=np.max(energy_lufs(e)),
        lra_lu=lra,sample_peak_dbfs=peak,true_peak_dbtp=db(true_peak_linear(audio)),
        crest_factor_db=max(0,peak-rms)).items()}

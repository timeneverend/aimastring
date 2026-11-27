"""Deterministic audio test signal generators for DSP benchmarking."""
from __future__ import annotations

import numpy as np
from scipy.signal import chirp


def _to_stereo(sig: np.ndarray) -> np.ndarray:
    arr = np.asarray(sig, dtype=np.float64)
    if arr.ndim == 1:
        return np.ascontiguousarray(np.column_stack([arr, arr]), dtype=np.float64)
    return np.ascontiguousarray(arr, dtype=np.float64)


def _db_to_lin(db_val: float) -> float:
    return float(10.0 ** (db_val / 20.0))


def generate_sine(
    freq_hz: float = 1000.0,
    duration_sec: float = 1.0,
    sr: int = 48000,
    amp_dbfs: float = -12.0,
    phase_rad: float = 0.0,
    taper_ms: float = 10.0,
) -> np.ndarray:
    n = max(16, int(round(duration_sec * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = _db_to_lin(amp_dbfs) * np.sin(2.0 * np.pi * freq_hz * t + phase_rad)
    fade = min(n // 6, int(round(sr * taper_ms / 1000.0)))
    if fade > 1:
        w = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / (fade - 1)))
        sig[:fade] *= w
        sig[-fade:] *= w[::-1]
    return _to_stereo(sig)


def generate_log_sweep(
    f_start_hz: float = 20.0,
    f_end_hz: float = 20000.0,
    duration_sec: float = 1.5,
    sr: int = 48000,
    amp_dbfs: float = -12.0,
) -> np.ndarray:
    n = max(64, int(round(duration_sec * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    f_hi = min(f_end_hz, 0.46 * sr)
    sig = _db_to_lin(amp_dbfs) * chirp(t, f0=f_start_hz, f1=f_hi, t1=duration_sec, method="logarithmic")
    fade = min(n // 8, max(8, int(round(0.015 * sr))))
    w = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / (fade - 1)))
    sig[:fade] *= w
    sig[-fade:] *= w[::-1]
    return _to_stereo(sig)


def generate_impulse(
    duration_sec: float = 0.5,
    sr: int = 48000,
    amp_lin: float = 0.5,
    position_ratio: float = 0.5,
) -> np.ndarray:
    n = max(32, int(round(duration_sec * sr)))
    sig = np.zeros(n, dtype=np.float64)
    idx = int(np.clip(round(n * position_ratio), 0, n - 1))
    sig[idx] = float(amp_lin)
    return _to_stereo(sig)


def generate_step(
    duration_sec: float = 0.5,
    sr: int = 48000,
    amp_lin: float = 0.25,
    position_ratio: float = 0.5,
) -> np.ndarray:
    n = max(32, int(round(duration_sec * sr)))
    sig = np.zeros(n, dtype=np.float64)
    idx = int(np.clip(round(n * position_ratio), 0, n - 1))
    sig[idx:] = float(amp_lin)
    return _to_stereo(sig)


def generate_multitone(
    freqs_hz: tuple[float, ...] = (63.0, 250.0, 1000.0, 4000.0, 12000.0),
    duration_sec: float = 1.0,
    sr: int = 48000,
    total_peak_dbfs: float = -6.0,
) -> np.ndarray:
    n = max(64, int(round(duration_sec * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    valid_f = [f for f in freqs_hz if f < 0.46 * sr]
    if not valid_f:
        return generate_digital_silence(duration_sec, sr)
    sig = np.zeros(n, dtype=np.float64)
    # Newman-style deterministic phases minimize artificial crest spikes
    n_tones = len(valid_f)
    for k, f in enumerate(valid_f, start=1):
        phase = np.pi * ((k - 1) ** 2) / max(1, n_tones)
        sig += np.sin(2.0 * np.pi * f * t + phase)
    pk = float(np.max(np.abs(sig)))
    if pk > 0.0:
        sig *= _db_to_lin(total_peak_dbfs) / pk
    return _to_stereo(sig)


def generate_white_noise(
    duration_sec: float = 1.0,
    sr: int = 48000,
    rms_dbfs: float = -20.0,
    seed: int = 101,
) -> np.ndarray:
    n = max(64, int(round(duration_sec * sr)))
    rng = np.random.default_rng(seed)
    raw = rng.standard_normal((n, 2))
    rms = float(np.sqrt(np.mean(raw * raw)))
    if rms > 0.0:
        raw *= _db_to_lin(rms_dbfs) / rms
    return np.ascontiguousarray(raw, dtype=np.float64)


def generate_pink_noise(
    duration_sec: float = 1.0,
    sr: int = 48000,
    rms_dbfs: float = -20.0,
    seed: int = 202,
) -> np.ndarray:
    n = max(64, int(round(duration_sec * sr)))
    rng = np.random.default_rng(seed)
    chans = []
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    scale = np.ones_like(freqs)
    nz = freqs > 0.0
    scale[nz] = 1.0 / np.sqrt(np.maximum(freqs[nz], 20.0))
    scale[0] = 0.0
    for _ in range(2):
        white = rng.standard_normal(n)
        spec = np.fft.rfft(white) * scale
        pink = np.fft.irfft(spec, n=n)
        chans.append(pink)
    out = np.column_stack(chans)
    rms = float(np.sqrt(np.mean(out * out)))
    if rms > 0.0:
        out *= _db_to_lin(rms_dbfs) / rms
    return np.ascontiguousarray(out, dtype=np.float64)


def generate_percussive_transients(
    duration_sec: float = 2.0,
    sr: int = 48000,
    hit_interval_sec: float = 0.25,
    peak_dbfs: float = -3.0,
    bed_dbfs: float = -26.0,
) -> np.ndarray:
    n = max(64, int(round(duration_sec * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    bed = _db_to_lin(bed_dbfs) * (0.7 * np.sin(2.0 * np.pi * 110.0 * t) + 0.3 * np.sin(2.0 * np.pi * 440.0 * t))
    sig = bed.copy()
    hit_amp = _db_to_lin(peak_dbfs)
    span = max(8, int(round(0.018 * sr)))
    ht = np.arange(span, dtype=np.float64) / float(sr)
    burst = hit_amp * np.exp(-ht / 0.0035) * np.sin(2.0 * np.pi * 180.0 * ht)
    for hs in np.arange(0.15, max(0.2, duration_sec - 0.05), hit_interval_sec):
        i0 = int(round(hs * sr))
        m = min(span, n - i0)
        if m > 0:
            sig[i0 : i0 + m] += burst[:m]
    return _to_stereo(sig)


def generate_dynamic_envelope(
    duration_sec: float = 3.0,
    sr: int = 48000,
    low_dbfs: float = -28.0,
    high_dbfs: float = -8.0,
    freq_hz: float = 1000.0,
) -> np.ndarray:
    n = max(96, int(round(duration_sec * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    n1 = n // 3
    n2 = (2 * n) // 3
    env = np.full(n, _db_to_lin(low_dbfs), dtype=np.float64)
    env[n1:n2] = _db_to_lin(high_dbfs)
    sig = env * np.sin(2.0 * np.pi * freq_hz * t)
    return _to_stereo(sig)


def generate_correlated_stereo(
    duration_sec: float = 1.0,
    sr: int = 48000,
    freq_hz: float = 440.0,
    amp_dbfs: float = -12.0,
) -> np.ndarray:
    return generate_sine(freq_hz=freq_hz, duration_sec=duration_sec, sr=sr, amp_dbfs=amp_dbfs)


def generate_antiphase_stereo(
    duration_sec: float = 1.0,
    sr: int = 48000,
    freq_hz: float = 440.0,
    amp_dbfs: float = -12.0,
) -> np.ndarray:
    s = generate_sine(freq_hz=freq_hz, duration_sec=duration_sec, sr=sr, amp_dbfs=amp_dbfs)[:, 0]
    return np.ascontiguousarray(np.column_stack([s, -s]), dtype=np.float64)


def generate_digital_silence(duration_sec: float = 1.0, sr: int = 48000) -> np.ndarray:
    n = max(16, int(round(duration_sec * sr)))
    return np.zeros((n, 2), dtype=np.float64)


def generate_near_nyquist(
    duration_sec: float = 1.0,
    sr: int = 48000,
    nyq_fraction: float = 0.90,
    amp_dbfs: float = -6.0,
    phase_rad: float = 0.39,
) -> np.ndarray:
    freq_hz = float(np.clip(nyq_fraction, 0.5, 0.98)) * 0.5 * float(sr)
    return generate_sine(freq_hz=freq_hz, duration_sec=duration_sec, sr=sr, amp_dbfs=amp_dbfs, phase_rad=phase_rad)


def generate_high_crest_signal(
    duration_sec: float = 2.0,
    sr: int = 48000,
    crest_target_db: float = 20.0,
) -> np.ndarray:
    n = max(128, int(round(duration_sec * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    body = 0.035 * np.sin(2.0 * np.pi * 220.0 * t)
    sig = body.copy()
    for hs in np.arange(0.2, duration_sec - 0.1, 0.4):
        idx = int(round(hs * sr))
        w = min(64, n - idx)
        if w > 4:
            sig[idx : idx + w] += 0.85 * np.hanning(w)
    rms = float(np.sqrt(np.mean(sig * sig)))
    pk = float(np.max(np.abs(sig)))
    cur_crest = 20.0 * np.log10(max(pk, 1e-12) / max(rms, 1e-12))
    # Deterministic high-crest signal (>= ~18 dB crest)
    _ = crest_target_db, cur_crest
    return _to_stereo(sig)


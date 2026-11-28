"""Monophonic YIN pitch estimation, vibrato analysis, and vocal activity/phrase tracking for isolated vocals."""
from __future__ import annotations

from typing import Any, Optional
import numpy as np

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
SCALE_INTERVALS: dict[str, tuple[int, ...]] = {
    "chromatic": tuple(range(12)),
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
}


def hz_to_midi(freq_hz: float) -> float:
    return float(69.0 + 12.0 * np.log2(max(freq_hz, 1e-6) / 440.0))


def midi_to_hz(midi: float) -> float:
    return float(440.0 * (2.0 ** ((midi - 69.0) / 12.0)))


def midi_to_note_name(midi_int: int) -> str:
    octave = (midi_int // 12) - 1
    return f"{NOTE_NAMES[midi_int % 12]}{octave}"


def nearest_scale_midi(midi_val: float, key: Optional[str] = None, scale: str = "chromatic") -> int:
    """Return nearest MIDI note in the specified key/scale (defaults to chromatic)."""
    if not key or scale == "chromatic" or key not in NOTE_NAMES:
        return int(round(midi_val))
    root = NOTE_NAMES.index(key)
    allowed = {(root + iv) % 12 for iv in SCALE_INTERVALS.get(scale, SCALE_INTERVALS["chromatic"])}
    base = int(round(midi_val))
    best_n = base
    best_d = 999.0
    for cand in range(base - 2, base + 3):
        if (cand % 12) in allowed:
            d = abs(midi_val - cand)
            if d < best_d:
                best_d = d
                best_n = cand
    return best_n


def _yin_frame_f0(frame: np.ndarray, sr: int, tau_min: int, tau_max: int, threshold: float) -> tuple[float, float]:
    """FFT-accelerated YIN pitch estimator on one frame. Returns `(f0_hz, confidence)`."""
    n = len(frame)
    max_lag = min(tau_max, n // 2)
    if max_lag <= tau_min + 2:
        return 0.0, 0.0
    x = frame - np.mean(frame)
    energy = float(np.dot(x, x))
    if energy < 1e-10:
        return 0.0, 0.0

    # Fast autocorrelation via zero-padded rFFT
    n_fft = 1 << int(np.ceil(np.log2(2 * n)))
    X = np.fft.rfft(x, n=n_fft)
    acf = np.fft.irfft(X * np.conj(X), n=n_fft)[: max_lag + 1]

    # Cumulative squared energy for difference function d(tau) = E_0 + E_tau - 2*acf(tau)
    sq = x * x
    csq = np.r_[0.0, np.cumsum(sq)]
    w_len = n - max_lag
    e0 = csq[w_len]
    taus = np.arange(0, max_lag + 1)
    # Exact YIN difference on window of length w_len
    d = np.zeros(max_lag + 1, dtype=np.float64)
    # Use standard full-overlap difference approximated with window energy
    e_prefix = csq[n - taus]
    e_suffix = csq[n] - csq[taus]
    d = np.maximum(0.0, e_prefix + e_suffix - 2.0 * acf)

    # Cumulative mean normalized difference function (CMNDF)
    cmndf = np.ones(max_lag + 1, dtype=np.float64)
    running = np.cumsum(d[1:])
    cmndf[1:] = d[1:] * np.arange(1, max_lag + 1) / np.maximum(running, 1e-18)

    search = cmndf[tau_min : max_lag + 1]
    if len(search) < 3:
        return 0.0, 0.0

    # First local minimum below threshold, else global minimum
    below = np.where(search < threshold)[0]
    if len(below) > 0:
        idx = int(below[0])
        while idx + 1 < len(search) and search[idx + 1] < search[idx]:
            idx += 1
    else:
        idx = int(np.argmin(search))

    tau = tau_min + idx
    min_val = float(cmndf[tau])
    conf = float(np.clip(1.0 - min_val, 0.0, 1.0))
    if min_val > max(threshold * 2.2, 0.35):
        return 0.0, conf

    # Parabolic interpolation around tau for sub-sample cent precision
    if 1 <= tau < max_lag:
        y0, y1, y2 = cmndf[tau - 1], cmndf[tau], cmndf[tau + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            shift = 0.5 * (y0 - y2) / denom
            tau_f = float(tau) + float(np.clip(shift, -0.5, 0.5))
        else:
            tau_f = float(tau)
    else:
        tau_f = float(tau)

    f0 = float(sr) / max(tau_f, 1.0)
    return f0, conf


def analyze_vocal_pitch_and_phrases(
    audio: np.ndarray,
    sr: int,
    *,
    fmin_hz: float = 70.0,
    fmax_hz: float = 1100.0,
    frame_ms: float = 40.0,
    hop_ms: float = 10.0,
    yin_threshold: float = 0.15,
    key: Optional[str] = None,
    scale: str = "chromatic",
) -> dict[str, Any]:
    """Perform monophonic YIN pitch estimation, vibrato measurement, and phrase segmentation."""
    arr = np.asarray(audio, dtype=np.float64)
    mono = arr if arr.ndim == 1 else np.mean(arr, axis=1)
    n = len(mono)
    frame_n = max(128, round(sr * frame_ms / 1000.0))
    hop_n = max(32, round(sr * hop_ms / 1000.0))
    tau_min = max(2, int(sr / max(fmax_hz, 50.0)))
    tau_max = min(frame_n // 2, int(sr / max(fmin_hz, 30.0)))

    if n < frame_n or float(np.max(np.abs(mono))) < 1e-5:
        return {
            "is_silent": True,
            "voiced_ratio": 0.0,
            "key_context": f"{key} {scale}" if key else "chromatic",
            "frames_analyzed": 0,
            "median_f0_hz": 0.0,
            "mean_abs_cents_deviation": 0.0,
            "p90_abs_cents_deviation": 0.0,
            "pitch_stability_cents": 0.0,
            "vibrato_rate_hz": 0.0,
            "vibrato_depth_cents": 0.0,
            "phrase_boundaries_sec": [],
            "limitations": [
                "Monophonic YIN estimator is intended for isolated vocals only.",
                "Expressive bends, slides, and vibrato are not automatic pitch defects.",
            ],
        }

    # Bound total frames on very long files to <= 1200 frames (~12s dense or evenly strided)
    n_poss = (n - frame_n) // hop_n + 1
    if n_poss > 1200:
        starts = np.linspace(0, n - frame_n, 1200, dtype=int)
    else:
        starts = np.arange(0, n - frame_n + 1, hop_n, dtype=int)

    rms_vals = np.array([float(np.sqrt(np.mean(mono[s : s + frame_n] ** 2))) for s in starts], dtype=np.float64)
    max_rms = float(np.max(rms_vals))
    act_thresh = max(1e-4, max_rms * 0.04)

    f0s: list[float] = []
    confs: list[float] = []
    cents_devs: list[float] = []
    voiced_flags: list[bool] = []
    times: list[float] = []

    for idx, s in enumerate(starts):
        t_s = float(s) / float(sr)
        times.append(t_s)
        if rms_vals[idx] < act_thresh:
            f0s.append(0.0)
            confs.append(0.0)
            cents_devs.append(0.0)
            voiced_flags.append(False)
            continue
        f0, conf = _yin_frame_f0(mono[s : s + frame_n], sr, tau_min, tau_max, yin_threshold)
        if f0 > 0.0 and fmin_hz <= f0 <= fmax_hz and conf >= 0.65:
            m_val = hz_to_midi(f0)
            target_m = nearest_scale_midi(m_val, key=key, scale=scale)
            c_dev = (m_val - target_m) * 100.0
            f0s.append(f0)
            confs.append(conf)
            cents_devs.append(c_dev)
            voiced_flags.append(True)
        else:
            f0s.append(0.0)
            confs.append(conf)
            cents_devs.append(0.0)
            voiced_flags.append(False)

    v_mask = np.array(voiced_flags, dtype=bool)
    f0_arr = np.array(f0s, dtype=np.float64)
    c_arr = np.array(cents_devs, dtype=np.float64)
    voiced_ratio = round(float(np.mean(v_mask)), 3)

    if np.any(v_mask):
        v_f0 = f0_arr[v_mask]
        v_abs_c = np.abs(c_arr[v_mask])
        med_f0 = round(float(np.median(v_f0)), 2)
        min_f0 = round(float(np.percentile(v_f0, 5)), 2)
        max_f0 = round(float(np.percentile(v_f0, 95)), 2)
        mean_abs_c = round(float(np.mean(v_abs_c)), 2)
        p90_abs_c = round(float(np.percentile(v_abs_c, 90)), 2)
        mean_conf = round(float(np.mean(np.array(confs)[v_mask])), 3)
        # Stability: median frame-to-frame delta on consecutive voiced frames
        v_midi = np.array([hz_to_midi(f) for f in v_f0], dtype=np.float64)
        diffs = np.abs(np.diff(v_midi)) * 100.0
        stable_diffs = diffs[diffs < 120.0]  # exclude note jumps > 1.2 semitones
        stability = round(float(np.median(stable_diffs)), 2) if len(stable_diffs) else 0.0
    else:
        med_f0 = min_f0 = max_f0 = mean_abs_c = p90_abs_c = mean_conf = stability = 0.0

    # Estimate vibrato (4-8 Hz oscillation in cents on sustained voiced segments)
    vib_rate = 0.0
    vib_depth = 0.0
    if np.sum(v_mask) >= 40 and n_poss <= 1200:
        fs_ctrl = 1000.0 / hop_ms
        # Find longest contiguous voiced run
        best_run = (0, 0)
        cur_s = -1
        for i, vf in enumerate(voiced_flags):
            if vf and cur_s < 0:
                cur_s = i
            elif not vf and cur_s >= 0:
                if i - cur_s > best_run[1] - best_run[0]:
                    best_run = (cur_s, i)
                cur_s = -1
        if cur_s >= 0 and len(voiced_flags) - cur_s > best_run[1] - best_run[0]:
            best_run = (cur_s, len(voiced_flags))
        if best_run[1] - best_run[0] >= 35:
            seg_c = c_arr[best_run[0] : best_run[1]]
            seg_c = seg_c - np.mean(seg_c)
            spec_v = np.abs(np.fft.rfft(seg_c * np.hanning(len(seg_c))))
            f_v = np.fft.rfftfreq(len(seg_c), d=1.0 / fs_ctrl)
            vmask = (f_v >= 4.0) & (f_v <= 8.5)
            if np.any(vmask):
                sub_s = spec_v[vmask]
                pk_i = int(np.argmax(sub_s))
                depth_est = float(np.std(seg_c) * np.sqrt(2.0))
                if depth_est >= 8.0 and sub_s[pk_i] > 2.0 * float(np.median(spec_v) + 1e-9):
                    vib_rate = round(float(f_v[vmask][pk_i]), 2)
                    vib_depth = round(depth_est, 1)

    # Phrase boundaries from active RMS frames (gap tolerance 250 ms)
    act_frames = rms_vals >= act_thresh
    phrases: list[list[float]] = []
    in_p = False
    p_start = 0.0
    last_act_t = 0.0
    for i, is_a in enumerate(act_frames):
        t_cur = times[i]
        if is_a:
            if not in_p:
                in_p = True
                p_start = t_cur
            last_act_t = t_cur
        elif in_p and (t_cur - last_act_t) >= 0.25:
            if last_act_t - p_start >= 0.12:
                phrases.append([round(p_start, 2), round(last_act_t, 2)])
            in_p = False
    if in_p and last_act_t - p_start >= 0.12:
        phrases.append([round(p_start, 2), round(last_act_t, 2)])

    return {
        "is_silent": False,
        "key_context": f"{key} {scale}" if key else "chromatic",
        "frames_analyzed": len(starts),
        "voiced_ratio": voiced_ratio,
        "mean_pitch_confidence": mean_conf,
        "median_f0_hz": med_f0,
        "median_note": midi_to_note_name(int(round(hz_to_midi(med_f0)))) if med_f0 > 0 else None,
        "pitch_range_hz": [min_f0, max_f0],
        "mean_abs_cents_deviation": mean_abs_c,
        "p90_abs_cents_deviation": p90_abs_c,
        "pitch_stability_cents": stability,
        "vibrato_rate_hz": vib_rate,
        "vibrato_depth_cents": vib_depth,
        "phrase_boundaries_sec": phrases[:24],
        "limitations": [
            "Monophonic YIN estimator is intended for isolated vocals; polyphonic mixes degrade pitch accuracy.",
            "A vocal melody alone does not uniquely establish a song's musical key.",
            "Expressive bends, scoops, and vibrato are not automatic pitch defects.",
        ],
    }


"""Deterministic psychoacoustic, auditory masking, perceptual dynamics, and listening fatigue engine.

All models distinguish physical digital measurements (dBFS, Hz, LUFS) from uncalibrated
relative perceptual estimates (ERB/Bark auditory excitation, relative ear-sensitivity transfer,
simultaneous masking margins, loudness-invariant dynamics, and experimental fatigue risk factors).
No machine-learning weights, network calls, or absolute SPL claims are used.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfilt

from mastercli.metering.precision import FLOOR, energy_lufs, k_weight, window_energy
from mastercli.metering.spectral import _single_sided_power_weights
from mastercli.schemas.analysis import DiagnosticsInfo, LoudnessMetrics, SpectrumBands
from mastercli.schemas.intelligence import (
    AuditoryBandValue,
    FatigueRiskIndicator,
    ListeningFatigueAnalysis,
    LoudnessDistribution,
    MaskingAnalysis,
    MaskingFinding,
    MusicalSectionProfile,
    PerceptualDynamicsAnalysis,
    PerceptualDynamicsIndicator,
    PsychoacousticAnalysis,
    ReferenceIntelligence,
    SpectralIntelligence,
    TransientAnalysis,
)

PSYCHOACOUSTIC_VERSION = "psychoacoustic_erb_bark.v1"


def hz_to_cam_erb(freq_hz: float | np.ndarray) -> float | np.ndarray:
    """Glasberg & Moore (1990) ERB-rate scale in Cam."""
    return 21.4 * np.log10(1.0 + 0.00437 * np.asarray(freq_hz, dtype=np.float64))


def cam_erb_to_hz(cam: float | np.ndarray) -> float | np.ndarray:
    """Inverse Glasberg & Moore (1990) ERB-rate scale from Cam to Hz."""
    return (10.0 ** (np.asarray(cam, dtype=np.float64) / 21.4) - 1.0) / 0.00437


def erb_bandwidth_hz(freq_hz: float | np.ndarray) -> float | np.ndarray:
    """Equivalent Rectangular Bandwidth in Hz (Glasberg & Moore, 1990)."""
    return 24.7 * (0.00437 * np.asarray(freq_hz, dtype=np.float64) + 1.0)


def hz_to_bark(freq_hz: float | np.ndarray) -> float | np.ndarray:
    """Traunmueller (1990) analytical Bark critical-band rate approximation."""
    f = np.maximum(1.0, np.asarray(freq_hz, dtype=np.float64))
    z = (26.81 * f) / (1960.0 + f) - 0.53
    z = np.where(z < 2.0, z + 0.15 * (2.0 - z), z)
    z = np.where(z > 20.1, z + 0.22 * (z - 20.1), z)
    return z


def relative_ear_sensitivity_db(freq_hz: float | np.ndarray) -> np.ndarray:
    """Relative outer/middle-ear sensitivity weighting normalized to 0.0 dB at 1000 Hz (Terhardt, 1979).

    Captures relative pinna/ear-canal resonance (~2.5-4 kHz) and low/extreme-high sensitivity roll-off
    without assuming a calibrated monitoring SPL.
    """
    f_khz = np.maximum(0.020, np.asarray(freq_hz, dtype=np.float64) / 1000.0)
    raw = (
        -3.64 * (f_khz ** -0.8)
        + 6.5 * np.exp(-0.6 * ((f_khz - 3.3) ** 2))
        - 1e-3 * (f_khz ** 4)
    )
    ref_1k = -3.64 * (1.0 ** -0.8) + 6.5 * np.exp(-0.6 * ((1.0 - 3.3) ** 2)) - 1e-3
    # Bound extreme 20 Hz / 20 kHz attenuation so relative digital analysis remains numerically well-conditioned
    return np.clip(raw - ref_1k, -28.0, 6.0)


# 24 deterministic ERB-spaced center frequencies from Cam 1.5 (~36 Hz) to Cam 40.3 (~17.1 kHz)
ERB_24_CAM_GRID: np.ndarray = np.linspace(1.5, 40.3, 24)
ERB_24_CENTERS_HZ: np.ndarray = np.round(cam_erb_to_hz(ERB_24_CAM_GRID), 1)


def _stft_power_frames(audio: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute bounded Parseval-normalized STFT power frames `(n_frames, n_bins)`, `freqs`, and `active_mask`."""
    arr = np.asarray(audio, dtype=np.float64)
    n_samples = len(arr)
    mono = 0.5 * (arr[:, 0] + (arr[:, 1] if arr.shape[1] > 1 else arr[:, 0]))
    if n_samples == 0:
        return np.zeros((1, 33), dtype=np.float64), np.linspace(0, sr * 0.5, 33), np.array([False])

    n_fft = min(4096, max(64, 1 << int(np.floor(np.log2(max(64, n_samples))))))
    hop = max(16, min(n_fft // 2, round(0.08 * sr)))
    win = np.hanning(n_fft)
    win_sq = max(1e-9, float(np.sum(win * win)))
    weights = _single_sided_power_weights(n_fft, win_sq)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    if n_samples <= n_fft:
        sl = arr[:, 0]
        sr_ch = arr[:, 1] if arr.shape[1] > 1 else sl
        if len(sl) < n_fft:
            sl = np.pad(sl, (0, n_fft - len(sl)))
            sr_ch = np.pad(sr_ch, (0, n_fft - len(sr_ch)))
        xl = np.fft.rfft(sl * win)
        xr = np.fft.rfft(sr_ch * win)
        frames = (0.5 * ((np.abs(xl) ** 2) + (np.abs(xr) ** 2)) * weights)[None, :]
    else:
        n_poss = (n_samples - n_fft) // hop + 1
        starts = (
            np.linspace(0, n_samples - n_fft, 320, dtype=int)
            if n_poss > 320
            else np.arange(0, n_samples - n_fft + 1, hop, dtype=int)
        )
        idx_mat = starts[:, None] + np.arange(n_fft, dtype=int)[None, :]
        l_mat = arr[:, 0][idx_mat] * win[None, :]
        xl = np.fft.rfft(l_mat, axis=1)
        if arr.shape[1] > 1:
            r_mat = arr[:, 1][idx_mat] * win[None, :]
            xr = np.fft.rfft(r_mat, axis=1)
            frames = 0.5 * ((np.abs(xl) ** 2) + (np.abs(xr) ** 2)) * weights[None, :]
        else:
            frames = (np.abs(xl) ** 2) * weights[None, :]

    tot_e = np.sum(frames, axis=1)
    max_e = float(np.max(tot_e)) if len(tot_e) else 0.0
    active = tot_e >= max(1e-13, max_e * 1e-4)
    return frames, freqs, active


def _gammatone_filterbank_weights(freqs: np.ndarray, centers_hz: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Build `(n_bands, n_bins)` 4th-order gammatone squared-magnitude auditory filterbank weights."""
    nyq_lim = 0.485 * sr
    n_bands = len(centers_hz)
    W = np.zeros((n_bands, len(freqs)), dtype=np.float64)
    avail = np.zeros(n_bands, dtype=bool)
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else float(sr)

    for k, fc in enumerate(centers_hz):
        if fc >= nyq_lim:
            avail[k] = False
            continue
        bw = 1.019 * float(erb_bandwidth_hz(fc))
        # Require filter bandwidth or frequency grid to resolve band meaningfully
        if fc < 0.6 * df and len(freqs) < 64:
            avail[k] = False
            continue
        u = (freqs - fc) / max(bw, 1.0)
        g2 = (1.0 + u * u) ** -4
        # Normalize peak passband gain to 1.0 so sinusoidal energy at fc maps directly to physical dBFS
        W[k] = g2
        avail[k] = True
    return W, avail


def compute_psychoacoustic_analysis(
    audio: np.ndarray,
    sr: int,
    *,
    integrated_lufs: float | None = None,
    precomputed_stft: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> PsychoacousticAnalysis:
    """Compute ERB/Bark auditory filterbank energy, relative ear-weighted excitation, and simultaneous masking."""
    arr = np.asarray(audio, dtype=np.float64)
    methodology = [
        "Auditory spectrum uses 24 Glasberg-Moore (1990) ERB-spaced 4th-order gammatone magnitude filters and Traunmueller Bark coordinates.",
        "Relative ear sensitivity applies an uncalibrated outer/middle-ear transfer curve normalized to 0 dB at 1 kHz; absolute dB SPL / phon / sone is intentionally not claimed because playback monitoring calibration is unknown.",
        "Simultaneous masking estimates upward/downward asymmetric Bark excitation spread on the stereo mix; it is an approximate engineering model rather than a full ISO/MPEG psychoacoustic standard certification.",
    ]
    if len(arr) == 0 or float(np.max(np.abs(arr))) < 1e-6 or (integrated_lufs is not None and integrated_lufs <= -70.0):
        empty_bands = [
            AuditoryBandValue(
                band_index=idx,
                center_hz=float(fc),
                cam_erb=round(float(hz_to_cam_erb(fc)), 2),
                bark_z=round(float(hz_to_bark(fc)), 2),
                erb_bandwidth_hz=round(float(erb_bandwidth_hz(fc)), 1),
                available=bool(fc < 0.485 * sr),
                ear_sensitivity_weight_db=round(float(relative_ear_sensitivity_db(fc)), 2),
            )
            for idx, fc in enumerate(ERB_24_CENTERS_HZ)
        ]
        return PsychoacousticAnalysis(
            is_silent=True,
            erb_bands=empty_bands,
            bark_region_rel_db={
                "low_0_4_bark": 0.0,
                "low_mid_4_9_bark": 0.0,
                "presence_9_17_bark": 0.0,
                "brilliance_17_24_bark": 0.0,
            },
            loudness_dependent_interpretation=["Signal is silent or below gating threshold; perceptual balance is inactive."],
            methodology_and_limitations=methodology,
        )

    frames, freqs, active = precomputed_stft if precomputed_stft is not None else _stft_power_frames(arr, sr)
    act_frames = frames[active] if np.any(active) else frames
    mean_psd = np.mean(act_frames, axis=0)

    W, avail = _gammatone_filterbank_weights(freqs, ERB_24_CENTERS_HZ, sr)
    band_pow = W @ mean_psd  # (24,)
    frame_band_pow = act_frames @ W.T  # (n_act, 24)

    phys_dbfs = np.where(avail, np.maximum(FLOOR, 10.0 * np.log10(np.maximum(band_pow, 1e-15))), FLOOR)
    ear_w = relative_ear_sensitivity_db(ERB_24_CENTERS_HZ)

    avail_idx = np.where(avail)[0]
    if len(avail_idx) == 0:
        return PsychoacousticAnalysis(is_silent=True, methodology_and_limitations=methodology)

    meaningful_phys = phys_dbfs[avail_idx]
    top_phys = float(np.max(meaningful_phys))
    ref_phys = float(np.mean(meaningful_phys[meaningful_phys >= max(top_phys - 60.0, -115.0)]))
    phys_rel = np.where(avail, np.maximum(-80.0, phys_dbfs - ref_phys), 0.0)

    perc_abs = phys_dbfs + ear_w
    top_perc = float(np.max(perc_abs[avail_idx]))
    valid_perc = perc_abs[avail_idx]
    ref_perc = float(np.mean(valid_perc[valid_perc >= max(top_perc - 60.0, -115.0)]))
    perc_rel = np.where(avail, np.maximum(-80.0, perc_abs - ref_perc), 0.0)

    # Asymmetric Bark-domain spreading for auditory excitation & neighbor simultaneous masking
    barks = hz_to_bark(ERB_24_CENTERS_HZ)
    n_b = len(ERB_24_CENTERS_HZ)
    perc_lin = np.where(avail, 10.0 ** (perc_rel / 10.0), 0.0)
    excitation_lin = np.zeros(n_b, dtype=np.float64)
    neighbor_mask_lin = np.zeros(n_b, dtype=np.float64)

    # Level-adaptive upward spread slope: louder low/mid levels spread slightly more shallowly upward
    lufs_est = float(integrated_lufs) if integrated_lufs is not None else -16.0
    level_boost = float(np.clip((lufs_est - (-20.0)) * 0.25, -2.0, 4.0))

    for i in avail_idx:
        tot_e = 0.0
        neigh_e = 0.0
        for j in avail_idx:
            dz = float(barks[i] - barks[j])  # dz > 0: band j (lower) spreading UP into band i (higher)
            if dz >= 0.0:
                slope_up = np.clip(-22.0 + level_boost + 0.12 * float(perc_rel[j]), -25.0, -11.0)
                att_db = slope_up * dz
            else:
                att_db = 27.0 * dz  # steep -27 dB/Bark downward spread
            contrib = perc_lin[j] * (10.0 ** (att_db / 10.0))
            tot_e += contrib
            if i != j:
                neigh_e += contrib
        excitation_lin[i] = tot_e
        # Simultaneous masking offset (-7.5 dB below spread neighbor excitation)
        neighbor_mask_lin[i] = neigh_e * (10.0 ** (-7.5 / 10.0))

    exc_rel_db = np.where(avail, 10.0 * np.log10(np.maximum(excitation_lin, 1e-12)), 0.0)
    mask_rel_db = np.where(avail, 10.0 * np.log10(np.maximum(neighbor_mask_lin, 1e-12)), 0.0)
    margin_db = np.where(avail, perc_rel - mask_rel_db, 0.0)

    # Build band models
    erb_models: list[AuditoryBandValue] = []
    for idx, fc in enumerate(ERB_24_CENTERS_HZ):
        is_av = bool(avail[idx])
        erb_models.append(
            AuditoryBandValue(
                band_index=idx,
                center_hz=float(fc),
                cam_erb=round(float(ERB_24_CAM_GRID[idx]), 2),
                bark_z=round(float(barks[idx]), 2),
                erb_bandwidth_hz=round(float(erb_bandwidth_hz(fc)), 1),
                available=is_av,
                physical_dbfs=round(float(phys_dbfs[idx]), 2) if is_av else None,
                physical_rel_db=round(float(phys_rel[idx]), 2) if is_av else None,
                ear_sensitivity_weight_db=round(float(ear_w[idx]), 2),
                perceptual_weighted_rel_db=round(float(perc_rel[idx]), 2) if is_av else None,
                excitation_rel_db=round(float(exc_rel_db[idx]), 2) if is_av else None,
                simultaneous_mask_rel_db=round(float(mask_rel_db[idx]), 2) if is_av else None,
                audible_margin_db=round(float(margin_db[idx]), 2) if is_av else None,
            )
        )

    # Bark macro-region relative summary
    def _bark_region_mean(z_lo: float, z_hi: float) -> float:
        m = avail & (barks >= z_lo) & (barks < z_hi)
        return round(float(np.mean(perc_rel[m])), 2) if np.any(m) else 0.0

    bark_regions = {
        "low_0_4_bark": _bark_region_mean(0.0, 4.0),
        "low_mid_4_9_bark": _bark_region_mean(4.0, 9.0),
        "presence_9_17_bark": _bark_region_mean(9.0, 17.0),
        "brilliance_17_24_bark": _bark_region_mean(17.0, 25.0),
    }

    # Perceptual spectral centroid (in Cam and Hz) weighted by auditory excitation power
    exc_w = excitation_lin[avail_idx]
    exc_sum = float(np.sum(exc_w))
    if exc_sum > 1e-12:
        cam_cent = float(np.sum(ERB_24_CAM_GRID[avail_idx] * exc_w) / exc_sum)
        hz_cent = float(cam_erb_to_hz(cam_cent))
    else:
        cam_cent = 0.0
        hz_cent = 0.0

    # Perceptual warmth (120-500 Hz) vs glare (2000-5500 Hz) balance
    warm_m = avail & (ERB_24_CENTERS_HZ >= 110.0) & (ERB_24_CENTERS_HZ <= 520.0)
    glare_m = avail & (ERB_24_CENTERS_HZ >= 1900.0) & (ERB_24_CENTERS_HZ <= 5600.0)
    warm_minus_glare = (
        round(float(np.mean(exc_rel_db[warm_m]) - np.mean(exc_rel_db[glare_m])), 2)
        if (np.any(warm_m) and np.any(glare_m))
        else 0.0
    )

    # Perceptual spectral contrast (mean local difference across auditory bands / audible margin spread)
    pos_margins = np.maximum(0.0, margin_db[avail_idx])
    perc_contrast = round(float(np.percentile(pos_margins, 80) - np.percentile(pos_margins, 20)), 2) if len(pos_margins) > 2 else 0.0

    # Temporal excitation variation across active frames
    if len(frame_band_pow) >= 3:
        fb_db = 10.0 * np.log10(np.maximum(frame_band_pow[:, avail_idx], 1e-15)) + ear_w[avail_idx]
        spreads = np.percentile(fb_db, 90, axis=0) - np.percentile(fb_db, 10, axis=0)
        temp_exc_var = round(float(np.mean(spreads)), 2)
    else:
        temp_exc_var = 0.0

    # Top 3 dominant perceptual bands
    sorted_dom = avail_idx[np.argsort(perc_rel[avail_idx])[::-1][:3]]
    dom_hz = [float(ERB_24_CENTERS_HZ[k]) for k in sorted_dom]

    # Loudness-dependent interpretation (ISO 226 equal-loudness guidance without claiming absolute SPL)
    ld_notes: list[str] = []
    if warm_minus_glare < -3.5:
        ld_notes.append(
            "Perceptual excitation is weighted toward 2-5.5 kHz ear-canal sensitivity; at loud playback levels this balance will sound noticeably brighter/more forward than at quiet background levels."
        )
    elif warm_minus_glare > 6.5:
        ld_notes.append(
            "Low/low-mid excitation substantially exceeds 2-5 kHz presence; at quiet playback levels equal-loudness roll-off will soften bass weight, whereas high-volume playback will emphasize low-end fullness."
        )
    else:
        ld_notes.append(
            "Relative warmth-to-presence auditory excitation is balanced; translation across moderate-to-loud playback levels should remain stable."
        )

    return PsychoacousticAnalysis(
        model_version=PSYCHOACOUSTIC_VERSION,
        calibrated_spl_available=False,
        is_silent=False,
        erb_bands=erb_models,
        bark_region_rel_db=bark_regions,
        perceptual_centroid_hz=round(hz_cent, 1),
        perceptual_centroid_cam=round(cam_cent, 2),
        perceptual_warmth_to_glare_db=warm_minus_glare,
        perceptual_spectral_contrast_db=perc_contrast,
        temporal_excitation_variation_db=temp_exc_var,
        dominant_perceptual_bands_hz=dom_hz,
        loudness_dependent_interpretation=ld_notes,
        methodology_and_limitations=methodology,
    )


def compute_auditory_masking_intelligence(
    audio: np.ndarray,
    sr: int,
    *,
    psycho: PsychoacousticAnalysis,
    spectrum_8: SpectrumBands,
    spectral: SpectralIntelligence,
    sections: list[MusicalSectionProfile],
    precomputed_stft: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> MaskingAnalysis:
    """Estimate potential spectral/temporal auditory masking vs intentional dense arrangement."""
    base_limitations = [
        "Masking indicators are estimated from composite stereo mix energy and excitation spread; a stereo file cannot identify which individual instrument or vocal stem is masking another.",
        "Dense musical arrangements (layered guitars, pads, synth basses, Brass) naturally exhibit broad excitation overlap; never cut frequency energy automatically without musical judgement.",
    ]
    if psycho.is_silent or len(audio) < 64:
        return MaskingAnalysis(limitations=base_limitations)

    frames, freqs, active = precomputed_stft if precomputed_stft is not None else _stft_power_frames(audio, sr)
    act_frames = frames[active] if np.any(active) else frames

    def _band_frame_db(f_lo: float, f_hi: float) -> np.ndarray:
        m = (freqs >= f_lo) & (freqs < min(f_hi, 0.485 * sr))
        if not np.any(m) or len(act_frames) == 0:
            return np.zeros(1, dtype=np.float64)
        return 10.0 * np.log10(np.maximum(np.sum(act_frames[:, m], axis=1), 1e-15))

    def _temporal_coactivation(f1_lo: float, f1_hi: float, f2_lo: float, f2_hi: float) -> float:
        s1 = _band_frame_db(f1_lo, f1_hi)
        s2 = _band_frame_db(f2_lo, f2_hi)
        if len(s1) < 3 or len(s2) < 3:
            return 0.5
        m1 = float(np.percentile(s1, 45))
        m2 = float(np.percentile(s2, 45))
        return round(float(np.mean((s1 >= m1) & (s2 >= m2))), 3)

    def _matching_sections(pred) -> tuple[list[list[float]], list[str]]:
        matched = [s for s in sections if not s.is_silent and pred(s)]
        return [[s.start_sec, s.end_sec] for s in matched[:6]], [s.section_id for s in matched[:6]]

    av_bands = [b for b in psycho.erb_bands if b.available and b.audible_margin_db is not None and b.excitation_rel_db is not None]
    if not av_bands:
        return MaskingAnalysis(limitations=base_limitations)

    def _avg_margin(f_lo: float, f_hi: float) -> float:
        sub = [b.audible_margin_db for b in av_bands if f_lo <= b.center_hz <= f_hi and b.audible_margin_db is not None]
        return round(float(np.mean(sub)), 2) if sub else 0.0

    def _avg_exc(f_lo: float, f_hi: float) -> float:
        sub = [b.excitation_rel_db for b in av_bands if f_lo <= b.center_hz <= f_hi and b.excitation_rel_db is not None]
        return round(float(np.mean(sub)), 2) if sub else 0.0

    clarity_idx = round(float(np.mean([max(-10.0, b.audible_margin_db or 0.0) for b in av_bands if 180.0 <= b.center_hz <= 8000.0])), 2)
    low_exc = _avg_exc(55.0, 175.0)
    lowmid_exc = _avg_exc(180.0, 480.0)
    lowmid_margin = _avg_margin(180.0, 480.0)
    mid_margin = _avg_margin(500.0, 2500.0)
    glare_exc = _avg_exc(2000.0, 5200.0)
    air_exc = _avg_exc(6500.0, 14000.0)
    air_margin = _avg_margin(6500.0, 14000.0)

    low_to_lowmid_spread = round(low_exc - lowmid_exc, 2)
    mid_crowding = round(-mid_margin, 2)
    um_to_air_shadow = round(glare_exc - air_exc, 2)

    findings: list[MaskingFinding] = []

    # 1. Upward masking from bass (60-180 Hz) into low-mids/fundamentals (180-500 Hz)
    co_low = _temporal_coactivation(60.0, 180.0, 180.0, 500.0)
    if (spectrum_8.bass_60_150 - spectrum_8.mid_400_1k >= 6.0 and lowmid_margin <= 1.2) or low_to_lowmid_spread >= 5.5:
        t_spans, s_ids = _matching_sections(
            lambda s: s.spectrum_8band_rel_db.get("bass_60_150", 0.0) - s.spectrum_8band_rel_db.get("mid_400_1k", 0.0) >= 5.5
        )
        findings.append(
            MaskingFinding(
                finding_id="mask_bass_upward_spread_into_lowmids",
                masker_range_hz=[60.0, 180.0],
                masked_range_hz=[180.0, 500.0],
                time_ranges_sec=t_spans,
                section_ids=s_ids,
                relative_energy_measurements={
                    "bass_60_150_rel_db": spectrum_8.bass_60_150,
                    "low_mid_150_400_rel_db": spectrum_8.low_mid_150_400,
                    "mid_400_1k_rel_db": spectrum_8.mid_400_1k,
                    "lowmid_audible_margin_db": lowmid_margin,
                },
                estimated_masking_margin_db=lowmid_margin,
                temporal_overlap_ratio=co_low,
                estimated_relationship=(
                    f"Strong 60-180 Hz energy spreads upward across ERB bands into 180-500 Hz "
                    f"(audible margin {lowmid_margin:+.2f} dB, temporal co-activation {co_low:.0%})."
                ),
                arrangement_vs_masking_note=(
                    "Warm bass-driven genres (electronic, hip-hop, dub, cinematic) intentionally carry dominant upper-bass weight; "
                    "intervene only if vocal/instrument fundamentals sound veiled."
                ),
                confidence=round(float(np.clip(0.55 + 0.04 * max(0.0, 3.0 - lowmid_margin) + 0.15 * co_low, 0.35, 0.88)), 2),
                limitations=base_limitations,
                suggested_processors=["eq", "low_end", "multiband"],
                adverse_processing_risks=[
                    "Broad static cuts >2 dB between 120-300 Hz can thin snare weight, bass body, and vocal warmth; prefer 1-2 dB dynamic bell or Mid-channel shaping."
                ],
            )
        )

    # 2. Persistent low-mid spectral concentration (160-420 Hz)
    lm_dist = spectral.band_energy_distributions.get("low_mid_150_400")
    lm_spread = lm_dist.spread_db if lm_dist is not None else 8.0
    lm_excess = round(spectrum_8.low_mid_150_400 - 0.5 * (spectrum_8.mid_400_1k + spectrum_8.upper_mid_1k_3k), 2)
    if lm_excess >= 5.0 and lm_spread <= 9.5:
        t_spans, s_ids = _matching_sections(lambda s: s.spectrum_8band_rel_db.get("low_mid_150_400", 0.0) >= spectrum_8.low_mid_150_400 - 0.5)
        findings.append(
            MaskingFinding(
                finding_id="mask_persistent_lowmid_concentration",
                masker_range_hz=[160.0, 420.0],
                masked_range_hz=[420.0, 1500.0],
                time_ranges_sec=t_spans,
                section_ids=s_ids,
                relative_energy_measurements={
                    "low_mid_vs_mid_db": lm_excess,
                    "low_mid_temporal_spread_db": lm_spread,
                },
                estimated_masking_margin_db=round(-0.4 * lm_excess, 2),
                temporal_overlap_ratio=round(float(np.clip(1.0 - lm_spread / 18.0, 0.3, 0.98)), 3),
                estimated_relationship=(
                    f"Sustained 160-420 Hz energy concentration (+{lm_excess:.1f} dB over midrange with tight {lm_spread:.1f} dB temporal spread) "
                    "reduces midrange definition."
                ),
                arrangement_vs_masking_note="Solo cello, warm piano, jazz guitar, or vintage tape mixes naturally center around 200-400 Hz.",
                confidence=round(float(np.clip(0.50 + 0.05 * lm_excess, 0.40, 0.85)), 2),
                limitations=base_limitations,
                suggested_processors=["eq"],
                adverse_processing_risks=["Excessive 250-350 Hz attenuation makes mixes sound hollow, brittle, and small."],
            )
        )

    # 3. Midrange energy competition (450-1200 Hz vs 1.2-3.5 kHz)
    co_mid = _temporal_coactivation(450.0, 1200.0, 1200.0, 3500.0)
    if mid_margin <= -0.5 and co_mid >= 0.55 and psycho.perceptual_spectral_contrast_db <= 4.2:
        t_spans, s_ids = _matching_sections(lambda s: s.relative_energy_lu >= 0.0)
        findings.append(
            MaskingFinding(
                finding_id="mask_midrange_spectral_competition",
                masker_range_hz=[450.0, 1500.0],
                masked_range_hz=[1200.0, 3500.0],
                time_ranges_sec=t_spans,
                section_ids=s_ids,
                relative_energy_measurements={
                    "mid_audible_margin_db": mid_margin,
                    "perceptual_spectral_contrast_db": psycho.perceptual_spectral_contrast_db,
                },
                estimated_masking_margin_db=mid_margin,
                temporal_overlap_ratio=co_mid,
                estimated_relationship=(
                    f"Dense simultaneous excitation across 450 Hz-3.5 kHz (margin {mid_margin:+.2f} dB, "
                    f"contrast {psycho.perceptual_spectral_contrast_db:.2f} dB, overlap {co_mid:.0%}) indicates midrange crowding."
                ),
                arrangement_vs_masking_note=(
                    "Wall-of-sound rock/shoegaze/orchestral tutti intentionally blend midrange layers; "
                    "subtle Mid/Side EQ separation (+/-0.8 to 1.5 dB) is safer than deep broadband cuts."
                ),
                confidence=round(float(np.clip(0.50 + 0.25 * co_mid + 0.05 * abs(mid_margin), 0.35, 0.82)), 2),
                limitations=base_limitations,
                suggested_processors=["eq", "imager"],
                adverse_processing_risks=["Boosting 2-3.5 kHz aggressively to force clarity can introduce harshness and listener fatigue."],
            )
        )

    # 4. Upper-mid / HF dominance or shadowing of air detail
    co_hf = _temporal_coactivation(2000.0, 5500.0, 6000.0, 14000.0)
    if um_to_air_shadow >= 9.0 and air_margin <= -1.5:
        t_spans, s_ids = _matching_sections(lambda s: s.spectrum_8band_rel_db.get("presence_3k_6k", 0.0) > spectrum_8.presence_3k_6k - 0.5)
        findings.append(
            MaskingFinding(
                finding_id="mask_upper_mid_shadowing_high_detail",
                masker_range_hz=[2000.0, 5500.0],
                masked_range_hz=[6500.0, 14000.0],
                time_ranges_sec=t_spans,
                section_ids=s_ids,
                relative_energy_measurements={
                    "upper_mid_to_air_exc_db": um_to_air_shadow,
                    "air_audible_margin_db": air_margin,
                },
                estimated_masking_margin_db=air_margin,
                temporal_overlap_ratio=co_hf,
                estimated_relationship=(
                    f"Forward 2-5.5 kHz ear-canal excitation exceeds 6.5-14 kHz excitation by {um_to_air_shadow:+.1f} dB, "
                    "upward-masking delicate high-frequency air."
                ),
                arrangement_vs_masking_note="Vintage, lo-fi, or horn/guitar-led mixes may intentionally roll off above 8 kHz.",
                confidence=0.68,
                limitations=base_limitations,
                suggested_processors=["eq", "deesser"],
                adverse_processing_risks=["Gently taming 2.5-4.5 kHz (-1 dB dynamic bell) often reveals air more cleanly than boosting a high shelf."],
            )
        )

    # 5. Section-dependent climax masking (loud sections much denser/flatter spectrally than moderate sections)
    non_sil = [s for s in sections if not s.is_silent]
    if len(non_sil) >= 2:
        loud_secs = [s for s in non_sil if s.relative_energy_lu >= 1.2]
        quiet_secs = [s for s in non_sil if s.relative_energy_lu <= -0.8]
        if loud_secs and quiet_secs:
            loud_um = float(np.mean([s.spectrum_8band_rel_db.get("upper_mid_1k_3k", 0.0) + s.spectrum_8band_rel_db.get("low_mid_150_400", 0.0) for s in loud_secs]))
            quiet_um = float(np.mean([s.spectrum_8band_rel_db.get("upper_mid_1k_3k", 0.0) + s.spectrum_8band_rel_db.get("low_mid_150_400", 0.0) for s in quiet_secs]))
            loud_crest = float(np.mean([s.crest_factor_db for s in loud_secs]))
            quiet_crest = float(np.mean([s.crest_factor_db for s in quiet_secs]))
            if (loud_um - quiet_um) >= 3.0 and (quiet_crest - loud_crest) >= 2.5:
                findings.append(
                    MaskingFinding(
                        finding_id="mask_section_climax_midrange_congestion",
                        masker_range_hz=[180.0, 3500.0],
                        masked_range_hz=[1000.0, 5000.0],
                        time_ranges_sec=[[s.start_sec, s.end_sec] for s in loud_secs[:4]],
                        section_ids=[s.section_id for s in loud_secs[:4]],
                        relative_energy_measurements={
                            "climax_mid_buildup_db": round(loud_um - quiet_um, 2),
                            "climax_crest_drop_db": round(loud_crest - quiet_crest, 2),
                        },
                        estimated_masking_margin_db=round(quiet_um - loud_um, 2),
                        temporal_overlap_ratio=0.80,
                        estimated_relationship=(
                            f"High-energy sections accumulate +{loud_um - quiet_um:.1f} dB denser low-mid/upper-mid energy "
                            f"with {quiet_crest - loud_crest:.1f} dB lower crest than quieter sections."
                        ),
                        arrangement_vs_masking_note="Choruses naturally add instruments; dynamic EQ engages only during dense climaxes while leaving sparse intros/verses untouched.",
                        confidence=0.74,
                        limitations=base_limitations,
                        suggested_processors=["eq", "dynamic_stereo"],
                        adverse_processing_risks=["Static EQ cuts tuned to loud choruses will thin out quiet verses."],
                    )
                )

    return MaskingAnalysis(
        perceptual_clarity_index_db=clarity_idx,
        low_to_lowmid_spread_db=low_to_lowmid_spread,
        midrange_crowding_db=mid_crowding,
        upper_mid_to_air_shadow_db=um_to_air_shadow,
        findings=findings,
        limitations=base_limitations,
    )


def _scale_invariant_envelope_ratio_db(sig: np.ndarray, sr: int, fast_sec: float, slow_sec: float) -> float:
    """Compute scale-invariant 95th-percentile fast-peak to slow-RMS ratio in dB."""
    n_fast = max(1, round(fast_sec * sr))
    n_blk = len(sig) // n_fast
    if n_blk < 4:
        pk = float(np.max(np.abs(sig))) if len(sig) else 0.0
        rms = float(np.sqrt(np.mean(sig * sig))) if len(sig) else 0.0
        return round(float(max(0.0, 20.0 * np.log10(max(pk, 1e-12) / max(rms, 1e-12)))), 2) if rms > 1e-7 else 0.0

    reshaped = sig[: n_blk * n_fast].reshape(n_blk, n_fast, -1)
    fast_pk = np.max(np.abs(reshaped), axis=(1, 2))
    msq = np.mean(reshaped * reshaped, axis=(1, 2))
    slow_w = max(2, round(slow_sec / fast_sec))
    slow_rms = np.sqrt(np.maximum(0.0, uniform_filter1d(msq, size=slow_w, mode="nearest")))
    max_r = float(np.max(slow_rms))
    if max_r < 1e-7:
        return 0.0
    act = slow_rms >= (0.05 * max_r)
    ratios = 20.0 * np.log10(np.maximum(fast_pk[act], 1e-15) / np.maximum(slow_rms[act], 1e-15))
    return round(float(max(0.0, np.percentile(ratios, 95))), 2) if len(ratios) else 0.0


def compute_perceptual_dynamics_intelligence(
    audio: np.ndarray,
    sr: int,
    *,
    loudness: LoudnessMetrics,
    loud_dist: LoudnessDistribution,
    transients: TransientAnalysis,
    sections: list[MusicalSectionProfile],
) -> PerceptualDynamicsAnalysis:
    """Evaluate loudness-invariant punch, attack/sustain balance, multi-scale contrast, and compression artifacts."""
    arr = np.asarray(audio, dtype=np.float64)
    lims = [
        "Perceptual dynamics indicators measure waveform/envelope structure and cannot distinguish intentional creative compression (e.g. modern EDM, dense pop/metal) from accidental over-limiting.",
        "Attack-to-sustain and punch metrics are normalized for linear gain invariance so louder masters receive no artificial bonus.",
    ]
    if len(arr) < 16 or float(np.max(np.abs(arr))) < 1e-6 or loudness.integrated_lufs <= -70.0:
        return PerceptualDynamicsAnalysis(limitations=lims)

    # Bound work slice on very long files for sub-millisecond transient envelope speed
    max_n = int(60 * sr)
    if len(arr) > max_n:
        c_len = int(6 * sr)
        starts = np.linspace(0, len(arr) - c_len, 10, dtype=int)
        work = np.concatenate([arr[s : s + c_len] for s in starts], axis=0)
    else:
        work = arr

    fast_2ms = _scale_invariant_envelope_ratio_db(work, sr, 0.002, 0.080)
    short_5ms = transients.transient_punch_db

    # Attack-to-sustain ratio: compare 10ms onset peak energy vs trailing 40-140ms sustain RMS
    blk_10 = max(1, round(0.010 * sr))
    nb10 = len(work) // blk_10
    if nb10 >= 16:
        r10 = np.sqrt(np.mean(work[: nb10 * blk_10].reshape(nb10, blk_10, work.shape[1]) ** 2, axis=(1, 2)))
        max_r10 = float(np.max(r10))
        if max_r10 > 1e-7:
            log_r = 20.0 * np.log10(np.maximum(r10, max_r10 * 1e-4))
            nov = np.r_[0.0, np.diff(log_r)]
            onsets = np.where((nov >= 3.0) & (r10 >= max_r10 * 0.08))[0]
            a2s_vals: list[float] = []
            for idx_o in onsets:
                if idx_o + 14 <= nb10:
                    att = float(np.max(r10[idx_o : idx_o + 2]))
                    sus = float(np.mean(r10[idx_o + 4 : idx_o + 14]))
                    if sus > max_r10 * 1e-4:
                        a2s_vals.append(20.0 * np.log10(att / sus))
            attack_to_sustain = round(float(np.median(a2s_vals)), 2) if a2s_vals else round(max(0.0, short_5ms - 6.0), 2)
        else:
            attack_to_sustain = 0.0
    else:
        attack_to_sustain = round(max(0.0, short_5ms - 6.0), 2)

    # Frequency-dependent transient-to-sustain ratios (strictly scale-invariant!)
    nyq = 0.5 * sr
    band_t2s: dict[str, float] = {}
    for b_key, b_lo, b_hi in [
        ("low_20_200", 20.0, 200.0),
        ("mid_200_2k", 200.0, 2000.0),
        ("presence_2k_6k", 2000.0, 6000.0),
        ("high_6k_20k", 6000.0, 20000.0),
    ]:
        if b_lo >= 0.44 * sr:
            band_t2s[b_key] = 0.0
            continue
        hi_c = min(b_hi, 0.45 * sr)
        if b_lo <= 25.0:
            sos = butter(2, hi_c / nyq, btype="lowpass", output="sos")
        elif hi_c >= 0.445 * sr:
            sos = butter(2, b_lo / nyq, btype="highpass", output="sos")
        else:
            sos = butter(2, [b_lo / nyq, hi_c / nyq], btype="bandpass", output="sos")
        b_sig = sosfilt(sos, work, axis=0)
        band_t2s[b_key] = _scale_invariant_envelope_ratio_db(b_sig, sr, 0.005, 0.100)

    # Multi-timescale temporal contrast (p90 - p10 in dB / LU, strictly scale-invariant!)
    def _window_spread_db(win_sec: float) -> float:
        wn = max(4, round(win_sec * sr))
        nw = len(work) // wn
        if nw < 3:
            return 0.0
        rms_w = np.sqrt(np.mean(work[: nw * wn].reshape(nw, wn, work.shape[1]) ** 2, axis=(1, 2)))
        mx = float(np.max(rms_w))
        if mx < 1e-7:
            return 0.0
        act_w = rms_w[rms_w >= mx * 0.03]
        if len(act_w) < 2:
            return 0.0
        db_w = 20.0 * np.log10(act_w / mx)
        return round(float(np.percentile(db_w, 90) - np.percentile(db_w, 10)), 2)

    micro_50ms = _window_spread_db(0.050)
    meso_400ms = _window_spread_db(0.400)
    macro_3s = round(max(0.0, loud_dist.short_term_p90_lufs - loud_dist.short_term_p10_lufs), 2)

    # Loudness-invariant punch composite (combines 2ms fast snap, 5ms punch, and onset attack/sustain)
    punch_inv = round(0.45 * short_5ms + 0.35 * fast_2ms + 0.20 * max(0.0, attack_to_sustain), 2)

    # Flat-top / sustained limiting density: fraction of samples sitting within 0.15 dB of global sample peak
    abs_pk = float(np.max(np.abs(work)))
    flat_top_ratio = round(float(np.mean(np.abs(work) >= abs_pk * 0.982)), 5) if abs_pk > 1e-5 else 0.0

    # Pumping modulation indicator: anti-correlation between low-end peaks (20-120 Hz) and high-mid sustain (1-6 kHz) on 50ms frames
    pumping_db = 0.0
    if 4000.0 < 0.45 * sr and len(work) >= sr:
        wn50 = max(8, round(0.050 * sr))
        nw50 = len(work) // wn50
        if nw50 >= 16:
            lo_s = sosfilt(butter(2, 120.0 / nyq, btype="lowpass", output="sos"), work[: nw50 * wn50], axis=0)
            hi_s = sosfilt(butter(2, [1000.0 / nyq, min(6000.0, 0.44 * sr) / nyq], btype="bandpass", output="sos"), work[: nw50 * wn50], axis=0)
            e_lo = np.sqrt(np.mean(lo_s.reshape(nw50, wn50, -1) ** 2, axis=(1, 2)))
            e_hi = np.sqrt(np.mean(hi_s.reshape(nw50, wn50, -1) ** 2, axis=(1, 2)))
            if float(np.std(e_lo)) > 1e-5 and float(np.std(e_hi)) > 1e-5:
                hi_db = 20.0 * np.log10(np.maximum(e_hi, float(np.max(e_hi)) * 1e-3))
                # Check high-band dip during top 20% bass hits vs post-hit recovery 100-200ms later
                top_bass = np.where(e_lo >= np.percentile(e_lo, 80))[0]
                dips = [
                    float(np.mean(hi_db[k + 2 : min(nw50, k + 5)]) - hi_db[k])
                    for k in top_bass
                    if k + 4 < nw50
                ]
                if dips:
                    pumping_db = round(max(0.0, float(np.percentile(dips, 80))), 2)

    # Crest-factor percentiles across 200ms windows
    wn200 = max(8, round(0.200 * sr))
    nw200 = len(work) // wn200
    if nw200 >= 2:
        tr200 = work[: nw200 * wn200].reshape(nw200, wn200, work.shape[1])
        pk2 = np.max(np.abs(tr200), axis=(1, 2))
        rm2 = np.sqrt(np.mean(tr200 * tr200, axis=(1, 2)))
        v2 = rm2 > float(np.max(rm2)) * 0.03
        if np.any(v2):
            cr_s = np.maximum(0.0, 20.0 * np.log10(np.maximum(pk2[v2], 1e-12) / rm2[v2]))
            cp10, cp25, cp50, cp75, cp95 = [round(float(v), 2) for v in np.percentile(cr_s, [10, 25, 50, 75, 95])]
        else:
            cp10 = cp25 = cp50 = cp75 = cp95 = loudness.crest_factor_db
    else:
        cp10 = cp25 = cp50 = cp75 = cp95 = loudness.crest_factor_db

    crest_pcts = {"p10": cp10, "p25": cp25, "p50": cp50, "p75": cp75, "p95": cp95}

    act_secs = [s for s in sections if not s.is_silent]
    sec_arc = (
        round(max(s.loudness_lufs for s in act_secs) - min(s.loudness_lufs for s in act_secs), 2)
        if len(act_secs) >= 2
        else 0.0
    )
    dyn_consistency = round(float(np.clip(1.0 - max(0.0, macro_3s - 6.0) / 16.0, 0.2, 1.0)), 3)

    indicators: list[PerceptualDynamicsIndicator] = []
    if punch_inv <= 6.2 and cp50 <= 8.0:
        indicators.append(
            PerceptualDynamicsIndicator(
                indicator_id="loss_of_punch",
                severity="moderate" if punch_inv <= 4.8 else "advisory",
                confidence=0.80,
                supporting_measurements={"loudness_invariant_punch_db": punch_inv, "crest_p50_db": cp50},
                interpretation="Low fast-to-slow transient punch and compressed median crest; avoid fast-attack compression or heavy clipping.",
            )
        )
    if loud_dist.psr_db <= 6.5 or flat_top_ratio >= 0.0025:
        indicators.append(
            PerceptualDynamicsIndicator(
                indicator_id="over_compression",
                severity="high" if (loud_dist.psr_db <= 5.0 or flat_top_ratio >= 0.008) else "moderate",
                confidence=0.88,
                supporting_measurements={"psr_db": loud_dist.psr_db, "flat_top_peak_ratio": flat_top_ratio},
                interpretation="Tight peak-to-short-term ratio or dense flat-top peak limiting detected; prioritize headroom preservation.",
            )
        )
    if len(arr) >= 12 * sr and macro_3s <= 1.2 and meso_400ms <= 2.2 and cp95 <= 9.5:
        indicators.append(
            PerceptualDynamicsIndicator(
                indicator_id="excessive_flattening",
                severity="advisory",
                confidence=0.72,
                supporting_measurements={"macro_contrast_3s_lu": macro_3s, "meso_contrast_400ms_db": meso_400ms},
                interpretation="Minimal micro- and macro-dynamic variation across sustained duration.",
            )
        )
    if pumping_db >= 2.8 and loud_dist.plr_db <= 10.5:
        indicators.append(
            PerceptualDynamicsIndicator(
                indicator_id="pumping_risk",
                severity="advisory",
                confidence=0.66,
                supporting_measurements={"low_freq_pumping_modulation_db": pumping_db, "plr_db": loud_dist.plr_db},
                interpretation="High-mid envelope dips during strong low-frequency hits followed by rapid recovery; may reflect intentional sidechain groove or wide-band limiter pumping.",
            )
        )
    if fast_2ms + 0.8 < short_5ms and cp50 <= 8.5 and band_t2s.get("high_6k_20k", 10.0) <= 6.5:
        indicators.append(
            PerceptualDynamicsIndicator(
                indicator_id="transient_smearing",
                severity="advisory",
                confidence=0.64,
                supporting_measurements={"fast_2ms_db": fast_2ms, "high_6k_20k_t2s_db": band_t2s.get("high_6k_20k", 0.0)},
                interpretation="Sub-2ms leading edges and high-band transient snap are softened relative to 5ms envelope.",
            )
        )

    return PerceptualDynamicsAnalysis(
        loudness_invariant_punch_db=punch_inv,
        fast_transient_crest_2ms_db=fast_2ms,
        short_transient_crest_5ms_db=short_5ms,
        attack_to_sustain_db=attack_to_sustain,
        band_transient_to_sustain_db=band_t2s,
        micro_contrast_50ms_db=micro_50ms,
        meso_contrast_400ms_db=meso_400ms,
        macro_contrast_3s_lu=macro_3s,
        dynamic_consistency_ratio=dyn_consistency,
        flat_top_peak_ratio=flat_top_ratio,
        low_freq_pumping_modulation_db=pumping_db,
        crest_percentiles_db=crest_pcts,
        section_dynamic_arc_lu=sec_arc,
        indicators=indicators,
        limitations=lims,
    )


def compare_perceptual_dynamics_before_after(
    orig_audio: np.ndarray,
    orig_sr: int,
    master_audio: np.ndarray,
    master_sr: int,
    *,
    orig_loud: dict[str, float],
    master_loud: dict[str, float],
    orig_sections: list[MusicalSectionProfile],
    precomputed_orig_pd: PerceptualDynamicsAnalysis | None = None,
    precomputed_master_pd: PerceptualDynamicsAnalysis | None = None,
) -> dict[str, float | list[dict[str, str | float]]]:
    """Evaluate loudness-invariant perceptual dynamic changes between original mix and master."""
    from mastercli.metering.spectral import compute_loudness_distribution, compute_transient_analysis

    if precomputed_orig_pd is not None:
        o_pd = precomputed_orig_pd
    else:
        o_lm = LoudnessMetrics(**orig_loud)
        o_ld = compute_loudness_distribution(orig_audio, orig_sr, orig_loud)
        o_tr = compute_transient_analysis(orig_audio, orig_sr)
        o_pd = compute_perceptual_dynamics_intelligence(
            orig_audio, orig_sr, loudness=o_lm, loud_dist=o_ld, transients=o_tr, sections=orig_sections
        )

    if precomputed_master_pd is not None:
        m_pd = precomputed_master_pd
    else:
        m_lm = LoudnessMetrics(**master_loud)
        m_ld = compute_loudness_distribution(master_audio, master_sr, master_loud)
        m_tr = compute_transient_analysis(master_audio, master_sr)
        m_pd = compute_perceptual_dynamics_intelligence(
            master_audio, master_sr, loudness=m_lm, loud_dist=m_ld, transients=m_tr, sections=orig_sections
        )

    punch_delta = round(m_pd.loudness_invariant_punch_db - o_pd.loudness_invariant_punch_db, 2)
    a2s_delta = round(m_pd.attack_to_sustain_db - o_pd.attack_to_sustain_db, 2)
    micro_delta = round(m_pd.micro_contrast_50ms_db - o_pd.micro_contrast_50ms_db, 2)
    macro_delta = round(m_pd.macro_contrast_3s_lu - o_pd.macro_contrast_3s_lu, 2)
    flat_delta = round(m_pd.flat_top_peak_ratio - o_pd.flat_top_peak_ratio, 5)
    pump_delta = round(m_pd.low_freq_pumping_modulation_db - o_pd.low_freq_pumping_modulation_db, 2)

    flags: list[dict[str, str | float]] = []
    if punch_delta <= -2.5:
        flags.append({"indicator": "loss_of_punch", "delta_db": punch_delta, "note": f"Loudness-invariant punch decreased by {punch_delta:+.2f} dB."})
    if o_pd.macro_contrast_3s_lu >= 3.0 and macro_delta <= -2.0:
        flags.append({"indicator": "reduced_musical_contrast", "delta_lu": macro_delta, "note": f"3s macro contrast contracted by {macro_delta:+.2f} LU."})
    if pump_delta >= 1.8 and m_pd.low_freq_pumping_modulation_db >= 2.8:
        flags.append({"indicator": "pumping_risk", "delta_db": pump_delta, "note": f"Low-triggered high-mid modulation increased by {pump_delta:+.2f} dB."})
    if a2s_delta <= -2.5:
        flags.append({"indicator": "transient_smearing", "delta_db": a2s_delta, "note": f"Onset attack-to-sustain ratio dropped by {a2s_delta:+.2f} dB."})

    return {
        "source_punch_db": o_pd.loudness_invariant_punch_db,
        "master_punch_db": m_pd.loudness_invariant_punch_db,
        "punch_delta_db": punch_delta,
        "attack_to_sustain_delta_db": a2s_delta,
        "micro_contrast_50ms_delta_db": micro_delta,
        "macro_contrast_3s_delta_lu": macro_delta,
        "flat_top_ratio_delta": flat_delta,
        "pumping_modulation_delta_db": pump_delta,
        "master_indicators": [ind.indicator_id for ind in m_pd.indicators],
        "change_flags": flags,
    }


def compute_listening_fatigue_indicators(
    *,
    psycho: PsychoacousticAnalysis,
    perceptual_dyn: PerceptualDynamicsAnalysis,
    loudness: LoudnessMetrics,
    loud_dist: LoudnessDistribution,
    transients: TransientAnalysis,
    spectrum_8: SpectrumBands,
    spectral: SpectralIntelligence,
    preflight: DiagnosticsInfo,
    duration_sec: float,
    genre: str = "general",
    ref_intel: ReferenceIntelligence | None = None,
) -> ListeningFatigueAnalysis:
    """Compute experimental, multi-factor listening fatigue risk indicators without an arbitrary universal score."""
    base_limitations = [
        "EXPERIMENTAL INDICATORS: Individual acoustic contributors are reported separately; no universal listening-fatigue percentage or score exists.",
        "Actual listener fatigue depends strongly on playback SPL (unknown without room/headphone calibration), transducer response, listening duration, and genre conventions.",
    ]
    if psycho.is_silent or loudness.integrated_lufs <= -70.0:
        return ListeningFatigueAnalysis(
            experimental=True,
            genre_context=genre,
            reference_provided=ref_intel is not None,
            limitations=base_limitations,
        )

    genre_l = (genre or "general").lower()
    dense_genre = any(k in genre_l for k in ("edm", "club", "metal", "electronic", "punk", "industrial", "dubstep", "dnb"))
    psr_warn_thresh = 5.2 if dense_genre else 6.5

    indicators: list[FatigueRiskIndicator] = []

    # 1. Persistent upper-mid ear-canal dominance (2-5 kHz)
    av_um = [b.excitation_rel_db for b in psycho.erb_bands if b.available and 2000.0 <= b.center_hz <= 5200.0 and b.excitation_rel_db is not None]
    um_exc = round(float(np.mean(av_um)), 2) if av_um else 0.0
    ref_um_delta = (
        round(
            0.5
            * (
                ref_intel.broad_8band_delta_db.get("upper_mid_1k_3k", 0.0)
                + ref_intel.broad_8band_delta_db.get("presence_3k_6k", 0.0)
            ),
            2,
        )
        if ref_intel is not None
        else 0.0
    )
    if um_exc >= 4.5 and psycho.perceptual_warmth_to_glare_db <= -3.5:
        sev = "elevated" if (um_exc >= 7.0 and (ref_intel is None or ref_um_delta <= -2.5)) else "advisory"
        indicators.append(
            FatigueRiskIndicator(
                factor_id="fatigue_upper_mid_ear_canal_dominance",
                mechanism="Sustained perceptual excitation in the 2-5.2 kHz human ear-canal peak sensitivity zone.",
                severity=sev,
                confidence=0.72,
                contributing_measurements={
                    "ear_canal_2_5khz_excitation_rel_db": um_exc,
                    "warmth_to_glare_balance_db": psycho.perceptual_warmth_to_glare_db,
                    "ref_minus_mix_presence_db": ref_um_delta,
                },
                context_note=(
                    "Reference track is also bright in 1-6 kHz; verify stylistic intent."
                    if (ref_intel is not None and ref_um_delta > -1.0)
                    else "Can sound strident on headphones and studio monitors above ~80 dB SPL."
                ),
                limitations="Solo vocals, brass, or forward rock guitars naturally peak in 2-4 kHz.",
            )
        )

    # 2. Excessive sustained high-frequency energy (6-14 kHz wash)
    if spectrum_8.brilliance_6k_12k >= 2.0 and transients.high_band_crest_db <= 9.5:
        indicators.append(
            FatigueRiskIndicator(
                factor_id="fatigue_sustained_hf_density",
                mechanism="Elevated 6-12 kHz energy combined with low high-frequency crest factor (continuous cymbal/synth wash).",
                severity="elevated" if spectrum_8.brilliance_6k_12k >= 4.5 else "advisory",
                confidence=0.68,
                contributing_measurements={
                    "brilliance_6k_12k_rel_db": spectrum_8.brilliance_6k_12k,
                    "high_band_crest_db": transients.high_band_crest_db,
                },
                context_note="Avoid adding harmonic exciter or static high-shelf boosts.",
                limitations="Bright synth pads or white-noise risers in electronic genres can trigger this intentionally.",
            )
        )

    # 3. Repeated aggressive HF/upper-mid transient bursts
    bril_dist = spectral.band_energy_distributions.get("brilliance_6k_12k")
    hf_surge = round(bril_dist.p90_db - bril_dist.p50_db, 2) if bril_dist is not None else 0.0
    if transients.transient_density_per_sec >= 5.5 and hf_surge >= 6.0:
        indicators.append(
            FatigueRiskIndicator(
                factor_id="fatigue_repetitive_sharp_transients",
                mechanism="High transient event rate paired with sharp 6-12 kHz sibilant/percussive surges.",
                severity="advisory",
                confidence=0.65,
                contributing_measurements={
                    "transient_density_per_sec": transients.transient_density_per_sec,
                    "brilliance_p90_minus_p50_db": hf_surge,
                },
                context_note="Gentle split-band de-essing (1-2 dB) can soften sharp ticks without losing groove.",
                limitations="Fast hi-hat patterns or acoustic percussive rhythms naturally produce high onset density.",
            )
        )

    # 4. Sustained high-energy hyper-compression
    if loud_dist.psr_db <= psr_warn_thresh and loud_dist.active_frame_ratio >= 0.75:
        indicators.append(
            FatigueRiskIndicator(
                factor_id="fatigue_sustained_hyper_compression",
                mechanism="Low peak-to-short-term loudness ratio (PSR) sustained across most of the track.",
                severity="elevated" if loud_dist.psr_db <= (psr_warn_thresh - 1.2) else "advisory",
                confidence=0.78,
                contributing_measurements={
                    "psr_db": loud_dist.psr_db,
                    "crest_p50_db": perceptual_dyn.crest_percentiles_db.get("p50", loudness.crest_factor_db),
                    "active_frame_ratio": loud_dist.active_frame_ratio,
                },
                context_note=f"Evaluated relative to '{genre}' genre context (threshold {psr_warn_thresh:.1f} dB PSR).",
                limitations="Loudness-normalized streaming (-14 LUFS) removes any loudness advantage of hyper-compressed masters.",
            )
        )

    # 5. Nonlinear clipping / flat-top distortion indicators
    if preflight.hard_clipped_samples >= 20 or perceptual_dyn.flat_top_peak_ratio >= 0.003:
        indicators.append(
            FatigueRiskIndicator(
                factor_id="fatigue_nonlinear_clipping_density",
                mechanism="Frequent full-scale clipped samples or sustained brickwall flat-top waveform plateaus.",
                severity="elevated" if preflight.hard_clipped_samples >= 120 else "advisory",
                confidence=0.82,
                contributing_measurements={
                    "hard_clipped_samples": float(preflight.hard_clipped_samples),
                    "flat_top_peak_ratio": perceptual_dyn.flat_top_peak_ratio,
                },
                context_note="Avoid additional saturation or hard clipping; allow clean True-Peak headroom.",
                limitations="Short intentional drum soft-clipping in mixdown can elevate flat-top ratio without audible harshness.",
            )
        )

    # 6. Reduced dynamic contrast / lack of dynamic respite on >= 15s program
    if duration_sec >= 15.0 and perceptual_dyn.macro_contrast_3s_lu <= 1.5 and loud_dist.psr_db <= 8.0:
        indicators.append(
            FatigueRiskIndicator(
                factor_id="fatigue_reduced_dynamic_respite",
                mechanism="Continuous wall-of-energy loudness with minimal short-term dynamic respite (< 1.5 LU p10-p90 spread).",
                severity="advisory",
                confidence=0.70,
                contributing_measurements={
                    "macro_contrast_3s_lu": perceptual_dyn.macro_contrast_3s_lu,
                    "lra_lu": loudness.lra_lu,
                    "duration_sec": round(duration_sec, 2),
                },
                context_note="Preserve any remaining quiet-to-loud transitions rather than applying upward compression.",
                limitations="Short DJ tool edits or steady ambient drones intentionally maintain constant energy.",
            )
        )

    # 7. Persistent narrowband resonances in high-sensitivity 1.2-5.5 kHz region
    ear_res = [r for r in spectral.resonances if 1200.0 <= r.freq_hz <= 5500.0 and r.prominence_db >= 8.5 and r.persistence_ratio >= 0.55]
    if ear_res:
        top_er = ear_res[0]
        indicators.append(
            FatigueRiskIndicator(
                factor_id="fatigue_persistent_ear_canal_resonance",
                mechanism=f"Persistent narrowband peak at {top_er.freq_hz:.0f} Hz ({top_er.prominence_db:+.1f} dB, {top_er.persistence_ratio:.0%} active frames) inside peak ear sensitivity.",
                severity="elevated" if top_er.prominence_db >= 12.0 else "advisory",
                confidence=top_er.confidence,
                contributing_measurements={
                    "freq_hz": top_er.freq_hz,
                    "prominence_db": top_er.prominence_db,
                    "persistence_ratio": top_er.persistence_ratio,
                    "estimated_q": top_er.estimated_q,
                },
                context_note="Target with a narrow minimum-phase dynamic bell (-1.0 to -2.5 dB) rather than a deep static notch.",
                limitations="Sustained lead synth, organ, or feedback guitar notes can register as intentional tonal peaks.",
            )
        )

    elev_n = sum(1 for ind in indicators if ind.severity == "elevated")
    adv_n = sum(1 for ind in indicators if ind.severity == "advisory")

    return ListeningFatigueAnalysis(
        experimental=True,
        genre_context=genre,
        reference_provided=ref_intel is not None,
        indicators=indicators,
        elevated_factor_count=elev_n,
        advisory_factor_count=adv_n,
        limitations=base_limitations,
    )


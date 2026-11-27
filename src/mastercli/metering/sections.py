from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.ndimage import uniform_filter1d

from mastercli.metering.precision import FLOOR, db as _lin_to_db, energy_lufs, k_weight, true_peak_linear
from mastercli.metering.spectral import BROAD_8_BANDS, _single_sided_power_weights, compute_transient_analysis
from mastercli.schemas.intelligence import (
    MusicalSectionProfile,
    SectionQcComparison,
    SectionQcSummary,
)


def _fast_slice_spectrum_8band(seg: np.ndarray, sr: int) -> dict[str, float]:
    n = len(seg)
    mono = 0.5 * (seg[:, 0] + (seg[:, 1] if seg.shape[1] > 1 else seg[:, 0]))
    if n < 32 or float(np.max(np.abs(mono))) < 1e-7:
        return {k: 0.0 for k in BROAD_8_BANDS}

    n_fft = min(8192, max(64, 1 << int(np.floor(np.log2(n)))))
    win = np.hanning(n_fft)
    win_sq = max(1e-9, float(np.sum(win * win)))
    weights = _single_sided_power_weights(n_fft, win_sq)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    step = max(1, n_fft // 2)
    if n <= n_fft:
        starts = np.array([0], dtype=int)
    else:
        n_poss = (n - n_fft) // step + 1
        starts = (
            np.linspace(0, n - n_fft, 32, dtype=int)
            if n_poss > 32
            else np.arange(0, n - n_fft + 1, step, dtype=int)
        )

    psd = np.zeros(len(freqs), dtype=np.float64)
    for st in starts:
        chunk = mono[st : st + n_fft]
        if len(chunk) < n_fft:
            chunk = np.pad(chunk, (0, n_fft - len(chunk)))
        psd += (np.abs(np.fft.rfft(chunk * win)) ** 2) * weights
    psd /= max(1, len(starts))

    raw: dict[str, float] = {}
    for bname, (lo, hi) in BROAD_8_BANDS.items():
        mask = (freqs >= lo) & (freqs < min(hi, 0.49 * sr))
        raw[bname] = float(max(FLOOR, 10.0 * np.log10(max(float(np.sum(psd[mask])), 1e-15)))) if np.any(mask) else FLOOR

    mean_v = float(np.mean(list(raw.values())))
    if mean_v <= -118.0:
        return {k: 0.0 for k in BROAD_8_BANDS}
    return {k: round(v - mean_v, 2) for k, v in raw.items()}


def _measure_section_slice(
    seg: np.ndarray,
    sr: int,
    *,
    section_id: str,
    start_sec: float,
    end_sec: float,
    track_lufs: float,
    track_spec_rel: dict[str, float],
    probable_role: Optional[str] = None,
    role_confidence: float = 0.0,
    precomputed_kw_power: Optional[np.ndarray] = None,
) -> MusicalSectionProfile:
    n = len(seg)
    dur = round(max(0.0, end_sec - start_sec), 2)
    if n == 0 or float(np.max(np.abs(seg))) < 1e-6:
        return MusicalSectionProfile(
            section_id=section_id,
            start_sec=round(start_sec, 2),
            end_sec=round(end_sec, 2),
            duration_sec=dur,
            probable_role="quiet_passage" if probable_role is None else probable_role,
            role_confidence=max(role_confidence, 0.9),
            is_silent=True,
            loudness_lufs=FLOOR,
            relative_energy_lu=0.0 if track_lufs <= -118.0 else round(FLOOR - track_lufs, 2),
            sample_peak_dbfs=FLOOR,
            true_peak_dbtp=FLOOR,
            crest_factor_db=0.0,
            transient_punch_db=0.0,
            transient_density_per_sec=0.0,
            spectrum_8band_rel_db={k: 0.0 for k in BROAD_8_BANDS},
            spectral_delta_vs_track_db={k: 0.0 for k in BROAD_8_BANDS},
            phase_correlation=1.0,
            mono_sum_loss_db=0.0,
            stereo_width_ratio=0.0,
        )

    if precomputed_kw_power is not None and len(precomputed_kw_power) == n:
        p_kw = precomputed_kw_power
    else:
        kw = k_weight(seg, sr)
        p_kw = np.sum(kw * kw, axis=1)
    # Use gated loudness for sections >= 0.8s, else direct mean K-weighted loudness
    if n >= round(0.8 * sr):
        win = round(0.4 * sr)
        hop = max(1, round(0.1 * sr))
        starts = np.arange(0, n - win + 1, hop)
        csum = np.r_[0.0, np.cumsum(p_kw, dtype=np.float64)]
        e_blocks = np.maximum(0.0, (csum[starts + win] - csum[starts]) / win)
        abs_g = e_blocks[energy_lufs(e_blocks) >= -70.0]
        if len(abs_g):
            rel_g = abs_g[abs_g >= abs_g.mean() * 0.1]
            sec_lufs = float(energy_lufs(rel_g.mean())) if len(rel_g) else FLOOR
        else:
            sec_lufs = FLOOR
    else:
        sec_lufs = float(energy_lufs(float(np.mean(p_kw))))

    is_silent = bool(sec_lufs <= -68.0)
    sample_pk = float(np.max(np.abs(seg)))
    # Fast localized 4x True Peak around the top peak region to avoid full-section 4x resampling on long sections
    if n > sr * 4:
        abs_max_ch = np.max(np.abs(seg), axis=1)
        top_idx = int(np.argmax(abs_max_ch))
        lo_i = max(0, top_idx - 2048)
        hi_i = min(n, top_idx + 2048)
        tp_lin = max(sample_pk, true_peak_linear(seg[lo_i:hi_i], 4))
    else:
        tp_lin = true_peak_linear(seg, 4)

    rms = float(np.sqrt(np.mean(seg * seg)))
    crest_db = round(float(max(0.0, 20.0 * np.log10(max(sample_pk, 1e-12) / max(rms, 1e-12)))), 2) if rms >= 1e-6 else 0.0

    trans = compute_transient_analysis(seg, sr, band_crests={"low_20_200": 0.0, "mid_200_3k": 0.0, "high_3k_20k": 0.0})
    spec_rel = _fast_slice_spectrum_8band(seg, sr)
    spec_delta = {k: round(spec_rel[k] - float(track_spec_rel.get(k, 0.0)), 2) for k in BROAD_8_BANDS}

    L = seg[:, 0]
    R = seg[:, 1] if seg.shape[1] > 1 else seg[:, 0]
    eps = 1e-12
    nl = float(np.linalg.norm(L))
    nr = float(np.linalg.norm(R))
    corr = float(np.dot(L, R) / (nl * nr + eps)) if (nl > 1e-9 and nr > 1e-9) else 1.0
    mid = 0.5 * (L + R)
    side = 0.5 * (L - R)
    stereo_rms = float(np.sqrt(0.5 * (np.mean(L * L) + np.mean(R * R)) + eps))
    mono_rms = float(np.sqrt(np.mean(mid * mid) + eps))
    mono_loss = float(max(-120.0, 20.0 * np.log10(mono_rms / stereo_rms)))
    width_ratio = float(np.clip(np.linalg.norm(side) / (np.linalg.norm(mid) + eps), 0.0, 10.0))

    rel_lu = 0.0 if (is_silent or track_lufs <= -70.0) else round(sec_lufs - track_lufs, 2)

    return MusicalSectionProfile(
        section_id=section_id,
        start_sec=round(start_sec, 2),
        end_sec=round(end_sec, 2),
        duration_sec=dur,
        probable_role="quiet_passage" if (is_silent and probable_role is None) else probable_role,
        role_confidence=round(role_confidence, 2),
        is_silent=is_silent,
        loudness_lufs=round(sec_lufs, 2),
        relative_energy_lu=rel_lu,
        sample_peak_dbfs=round(float(_lin_to_db(sample_pk)), 2),
        true_peak_dbtp=round(float(_lin_to_db(tp_lin)), 2),
        crest_factor_db=crest_db,
        transient_punch_db=trans.transient_punch_db,
        transient_density_per_sec=trans.transient_density_per_sec,
        spectrum_8band_rel_db=spec_rel,
        spectral_delta_vs_track_db=spec_delta,
        phase_correlation=round(corr, 3),
        mono_sum_loss_db=round(mono_loss, 2),
        stereo_width_ratio=round(width_ratio, 3),
    )


def detect_musical_sections(
    audio: np.ndarray,
    sr: int,
    *,
    track_lufs: float,
    track_spec_rel: dict[str, float],
    precomputed_kw_power: Optional[np.ndarray] = None,
) -> list[MusicalSectionProfile]:
    """Detect deterministic, non-fragmented musical regions from loudness, spectral, stereo, and transient novelty."""
    arr = np.asarray(audio, dtype=np.float64)
    n = len(arr)
    duration_sec = n / max(1, sr)

    if n == 0 or float(np.max(np.abs(arr))) < 1e-6 or track_lufs <= -70.0:
        return [
            _measure_section_slice(
                arr,
                sr,
                section_id="Quiet region",
                start_sec=0.0,
                end_sec=duration_sec,
                track_lufs=track_lufs,
                track_spec_rel=track_spec_rel,
                probable_role="quiet_passage",
                role_confidence=0.95,
            )
        ]

    # Short clips (< 6.0 s): single region without artificial splitting
    if duration_sec < 6.0:
        return [
            _measure_section_slice(
                arr,
                sr,
                section_id="Section A",
                start_sec=0.0,
                end_sec=duration_sec,
                track_lufs=track_lufs,
                track_spec_rel=track_spec_rel,
                probable_role=None,
                role_confidence=0.0,
            )
        ]

    # Non-overlapping 0.5 s frames prevent window bleed across sharp musical transitions
    hop_s = 0.5
    win_s = 0.5
    hop_n = max(1, round(hop_s * sr))
    win_n = hop_n
    starts = np.arange(0, max(1, n - win_n + 1), hop_n, dtype=int)
    n_frames = len(starts)

    if n_frames < 8:
        return [
            _measure_section_slice(
                arr,
                sr,
                section_id="Section A",
                start_sec=0.0,
                end_sec=duration_sec,
                track_lufs=track_lufs,
                track_spec_rel=track_spec_rel,
            )
        ]

    if precomputed_kw_power is not None and len(precomputed_kw_power) == n:
        p_kw = precomputed_kw_power
    else:
        kw = k_weight(arr, sr)
        p_kw = np.sum(kw * kw, axis=1)
    csum_kw = np.r_[0.0, np.cumsum(p_kw, dtype=np.float64)]
    frame_lufs = energy_lufs(np.maximum(0.0, (csum_kw[starts + win_n] - csum_kw[starts]) / win_n))

    # Frame spectral 4-band log features + stereo width
    n_fft = min(2048, win_n)
    win_fft = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    b_edges = [(20.0, 150.0), (150.0, 800.0), (800.0, 4000.0), (4000.0, 20000.0)]
    b_masks = [(freqs >= lo) & (freqs < min(hi, 0.49 * sr)) for lo, hi in b_edges]

    blocks = arr[: n_frames * win_n].reshape(n_frames, win_n, arr.shape[1])
    L_b = blocks[:, :, 0]
    R_b = blocks[:, :, 1] if arr.shape[1] > 1 else L_b
    mid_b = 0.5 * (L_b + R_b)
    side_b = 0.5 * (L_b - R_b)
    m_rms_b = np.sqrt(np.mean(mid_b * mid_b, axis=1)) + 1e-12
    s_rms_b = np.sqrt(np.mean(side_b * side_b, axis=1))
    width_series = np.where(m_rms_b > 1e-6, np.minimum(3.0, s_rms_b / m_rms_b), 0.0)
    pk_b = np.max(np.abs(blocks), axis=(1, 2))
    tot_rms_b = np.sqrt(np.mean(blocks * blocks, axis=(1, 2))) + 1e-12
    crest_series = np.where(
        tot_rms_b > 1e-6, np.maximum(0.0, 20.0 * np.log10(np.maximum(pk_b, 1e-12) / tot_rms_b)), 0.0
    )

    mag2_mat = np.abs(np.fft.rfft(mid_b[:, :n_fft] * win_fft[None, :], axis=1)) ** 2
    spec_cols = [
        (10.0 * np.log10(np.sum(mag2_mat[:, m], axis=1) + 1e-18) if np.any(m) else np.full(n_frames, -90.0))
        for m in b_masks
    ]
    spec_raw = np.column_stack(spec_cols)
    spec_vecs = spec_raw - np.mean(spec_raw, axis=1, keepdims=True)

    active_frames = frame_lufs > -65.0
    active_lufs = frame_lufs[active_frames] if np.any(active_frames) else frame_lufs
    loudness_spread = float(np.percentile(active_lufs, 95) - np.percentile(active_lufs, 5)) if len(active_lufs) > 1 else 0.0
    spec_spread = float(np.max(np.std(spec_vecs[active_frames], axis=0))) if np.sum(active_frames) > 2 else 0.0
    width_spread = float(np.std(width_series[active_frames])) if np.sum(active_frames) > 2 else 0.0
    has_silence_gap = bool(np.any(~active_frames) and np.any(active_frames))

    # Constant-energy detection: avoid inventing false sections on steady tracks
    if loudness_spread < 1.3 and spec_spread < 1.2 and width_spread < 0.08 and not has_silence_gap:
        return [
            _measure_section_slice(
                arr,
                sr,
                section_id="Section A",
                start_sec=0.0,
                end_sec=duration_sec,
                track_lufs=track_lufs,
                track_spec_rel=track_spec_rel,
                probable_role="sustained_program",
                role_confidence=0.85,
                precomputed_kw_power=p_kw,
            )
        ]

    # Compute kernel step novelty across +/- K frames (2.0 s before vs 2.0 s after)
    k_frames = min(4, max(2, n_frames // 6))
    novelty = np.zeros(n_frames, dtype=np.float64)
    clamped_lufs = np.maximum(frame_lufs, -70.0)

    for i in range(k_frames, n_frames - k_frames):
        l_before = float(np.mean(clamped_lufs[i - k_frames : i]))
        l_after = float(np.mean(clamped_lufs[i : i + k_frames]))
        loud_jump = abs(l_after - l_before)

        s_before = np.mean(spec_vecs[i - k_frames : i], axis=0)
        s_after = np.mean(spec_vecs[i : i + k_frames], axis=0)
        spec_jump = float(np.linalg.norm(s_after - s_before)) * 0.45

        w_jump = abs(float(np.mean(width_series[i : i + k_frames]) - np.mean(width_series[i - k_frames : i]))) * 4.0
        c_jump = abs(float(np.mean(crest_series[i : i + k_frames]) - np.mean(crest_series[i - k_frames : i]))) * 0.25

        # Explicit bonus for silence <-> activity boundary
        sil_jump = 3.0 if (bool(active_frames[i - 1]) != bool(active_frames[i])) else 0.0
        novelty[i] = loud_jump + spec_jump + w_jump + c_jump + sil_jump

    smooth_nov = uniform_filter1d(novelty, size=3, mode="nearest")
    min_sec = max(3.0, min(8.0, 0.12 * duration_sec))
    min_gap_frames = max(4, int(round(min_sec / hop_s)))
    max_sections = min(12, max(2, int(duration_sec // min_sec)))

    # Pick strongest local maxima above adaptive & absolute novelty threshold
    thresh = max(2.2, float(np.percentile(smooth_nov, 65)) * 1.15)
    local_peaks = [
        i
        for i in range(k_frames, n_frames - k_frames)
        if smooth_nov[i] >= thresh and smooth_nov[i] >= smooth_nov[i - 1] and smooth_nov[i] > smooth_nov[i + 1]
    ]
    local_peaks.sort(key=lambda idx: smooth_nov[idx], reverse=True)

    chosen_frames: list[int] = []
    for idx in local_peaks:
        t_cand = idx * hop_s
        if t_cand < min_sec or (duration_sec - t_cand) < min_sec:
            continue
        if all(abs(idx - prev) >= min_gap_frames for prev in chosen_frames):
            chosen_frames.append(idx)
            if len(chosen_frames) >= max_sections - 1:
                break

    chosen_frames.sort()
    boundaries_sec = [0.0] + [round(idx * hop_s, 2) for idx in chosen_frames] + [round(duration_sec, 2)]

    # Measure raw slices first, then assign neutral cluster IDs and cautious probable roles
    raw_slices: list[tuple[float, float, np.ndarray]] = []
    for s_t, e_t in zip(boundaries_sec[:-1], boundaries_sec[1:]):
        i0 = max(0, min(n, int(round(s_t * sr))))
        i1 = max(i0 + 1, min(n, int(round(e_t * sr))))
        raw_slices.append((s_t, e_t, arr[i0:i1]))

    prelim = [
        _measure_section_slice(
            seg,
            sr,
            section_id=f"Region {idx + 1}",
            start_sec=s_t,
            end_sec=e_t,
            track_lufs=track_lufs,
            track_spec_rel=track_spec_rel,
        )
        for idx, (s_t, e_t, seg) in enumerate(raw_slices)
    ]

    # Assign neutral structural labels (Section A, Section B, ... or Quiet region / High-energy region)
    # and cautious probable_role ONLY when strong structural + dynamic evidence exists.
    non_silent = [p for p in prelim if not p.is_silent]
    energy_spread = (
        max(p.loudness_lufs for p in non_silent) - min(p.loudness_lufs for p in non_silent)
        if len(non_silent) >= 2
        else 0.0
    )

    cluster_reps: list[tuple[str, float, np.ndarray]] = []
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    final_sections: list[MusicalSectionProfile] = []

    for idx, p in enumerate(prelim):
        if p.is_silent:
            sec_label = "Quiet region" if len(prelim) == 1 else f"Quiet region {idx + 1}"
            p.section_id = sec_label
            p.probable_role = "quiet_passage"
            p.role_confidence = 0.92
            final_sections.append(p)
            continue

        vec = np.array([float(p.spectrum_8band_rel_db[k]) for k in BROAD_8_BANDS], dtype=np.float64)
        matched_letter: Optional[str] = None
        for let, rep_lufs, rep_vec in cluster_reps:
            if abs(p.loudness_lufs - rep_lufs) <= 1.8 and float(np.mean(np.abs(vec - rep_vec))) <= 2.2:
                matched_letter = let
                break
        if matched_letter is None:
            matched_letter = letters[min(len(cluster_reps), len(letters) - 1)]
            cluster_reps.append((matched_letter, p.loudness_lufs, vec))

        # Use neutral Section X (with occurrence suffix if repeated)
        same_count = sum(1 for prev in final_sections if prev.section_id.startswith(f"Section {matched_letter}"))
        sec_id = f"Section {matched_letter}" if same_count == 0 else f"Section {matched_letter} ({same_count + 1})"

        role: Optional[str] = None
        conf = 0.0
        if len(prelim) >= 3 and duration_sec >= 24.0 and energy_spread >= 2.5:
            if idx == 0 and p.relative_energy_lu <= -2.0 and p.duration_sec <= 0.30 * duration_sec:
                role = "intro"
                conf = round(min(0.85, 0.55 + 0.06 * abs(p.relative_energy_lu)), 2)
            elif idx == len(prelim) - 1 and p.relative_energy_lu <= -2.0 and p.duration_sec <= 0.30 * duration_sec:
                role = "outro"
                conf = round(min(0.85, 0.55 + 0.06 * abs(p.relative_energy_lu)), 2)
            elif p.relative_energy_lu >= 1.5 and energy_spread >= 3.0:
                role = "high_energy_chorus_like"
                conf = round(min(0.82, 0.52 + 0.07 * p.relative_energy_lu), 2)
            elif -2.5 <= p.relative_energy_lu <= -0.5 and energy_spread >= 3.0:
                role = "moderate_verse_like"
                conf = 0.62
            elif p.relative_energy_lu < -2.5 and 0 < idx < len(prelim) - 1:
                role = "breakdown_bridge_like"
                conf = round(min(0.80, 0.52 + 0.05 * abs(p.relative_energy_lu)), 2)

        # Only expose probable_role when confidence >= 0.65; otherwise keep None and descriptive neutral ID
        if conf < 0.65:
            role = None
            conf = 0.0
            if energy_spread >= 3.0:
                if p.relative_energy_lu >= 1.5:
                    sec_id = f"{sec_id} [High-energy region]"
                elif p.relative_energy_lu <= -2.0:
                    sec_id = f"{sec_id} [Quiet region]"

        p.section_id = sec_id
        p.probable_role = role  # type: ignore[assignment]
        p.role_confidence = conf
        final_sections.append(p)

    return final_sections


def evaluate_section_qc(
    orig_audio: np.ndarray,
    orig_sr: int,
    master_audio: np.ndarray,
    master_sr: int,
    *,
    source_sections: Optional[list[MusicalSectionProfile]] = None,
    limiter_gr_db_series: Optional[np.ndarray] = None,
    limiter_series_sr: Optional[int] = None,
    source_track_lufs: Optional[float] = None,
    source_spec_rel: Optional[dict[str, float]] = None,
) -> SectionQcSummary:
    """Evaluate before/after mastering changes across identical source-aligned musical time regions."""
    if source_track_lufs is not None:
        orig_track_lufs = float(source_track_lufs)
    else:
        orig_loud_approx_kw = k_weight(orig_audio, orig_sr)
        orig_p = np.sum(orig_loud_approx_kw * orig_loud_approx_kw, axis=1)
        orig_track_lufs = float(energy_lufs(float(np.mean(orig_p)))) if len(orig_p) else FLOOR
    orig_spec_rel = source_spec_rel if source_spec_rel is not None else _fast_slice_spectrum_8band(orig_audio, orig_sr)

    sections = (
        source_sections
        if source_sections is not None
        else detect_musical_sections(
            orig_audio,
            orig_sr,
            track_lufs=orig_track_lufs,
            track_spec_rel=orig_spec_rel,
        )
    )

    mst_spec_rel = _fast_slice_spectrum_8band(master_audio, master_sr)
    comparisons: list[SectionQcComparison] = []
    flagged_issues: list[str] = []

    src_active_lufs: list[float] = []
    mst_active_lufs: list[float] = []

    for sec in sections:
        s_t = sec.start_sec
        e_t = sec.end_sec
        i0_s = max(0, min(len(orig_audio), int(round(s_t * orig_sr))))
        i1_s = max(i0_s + 1, min(len(orig_audio), int(round(e_t * orig_sr))))
        i0_m = max(0, min(len(master_audio), int(round(s_t * master_sr))))
        i1_m = max(i0_m + 1, min(len(master_audio), int(round(e_t * master_sr))))

        src_prof = (
            sec
            if source_sections is not None
            else _measure_section_slice(
                orig_audio[i0_s:i1_s],
                orig_sr,
                section_id=sec.section_id,
                start_sec=s_t,
                end_sec=e_t,
                track_lufs=orig_track_lufs,
                track_spec_rel=orig_spec_rel,
                probable_role=sec.probable_role,
                role_confidence=sec.role_confidence,
            )
        )
        mst_prof = _measure_section_slice(
            master_audio[i0_m:i1_m],
            master_sr,
            section_id=sec.section_id,
            start_sec=s_t,
            end_sec=e_t,
            track_lufs=orig_track_lufs,
            track_spec_rel=mst_spec_rel,
            probable_role=sec.probable_role,
            role_confidence=sec.role_confidence,
        )

        if not src_prof.is_silent:
            src_active_lufs.append(src_prof.loudness_lufs)
            mst_active_lufs.append(mst_prof.loudness_lufs)

        lim_max_gr = 0.0
        lim_mean_gr = 0.0
        if limiter_gr_db_series is not None and limiter_series_sr and len(limiter_gr_db_series) > 0:
            g0 = max(0, min(len(limiter_gr_db_series), int(round(s_t * limiter_series_sr))))
            g1 = max(g0 + 1, min(len(limiter_gr_db_series), int(round(e_t * limiter_series_sr))))
            g_slice = limiter_gr_db_series[g0:g1]
            if len(g_slice):
                lim_max_gr = round(float(np.max(g_slice)), 2)
                lim_mean_gr = round(float(np.mean(g_slice)), 2)

        loud_delta = 0.0 if src_prof.is_silent else round(mst_prof.loudness_lufs - src_prof.loudness_lufs, 2)
        crest_delta = round(mst_prof.crest_factor_db - src_prof.crest_factor_db, 2)
        punch_delta = round(mst_prof.transient_punch_db - src_prof.transient_punch_db, 2)
        tonal_delta = {
            k: round(mst_prof.spectrum_8band_rel_db[k] - src_prof.spectrum_8band_rel_db[k], 2)
            for k in BROAD_8_BANDS
        }
        corr_delta = round(mst_prof.phase_correlation - src_prof.phase_correlation, 3)
        mono_delta = round(mst_prof.mono_sum_loss_db - src_prof.mono_sum_loss_db, 2)
        width_delta = round(mst_prof.stereo_width_ratio - src_prof.stereo_width_ratio, 3)

        sec_flags: list[str] = []
        if not src_prof.is_silent:
            is_high_energy = sec.relative_energy_lu >= 1.0 or sec.probable_role == "high_energy_chorus_like" or len(sections) == 1
            if is_high_energy and (punch_delta <= -3.5 or crest_delta <= -5.0):
                msg = (
                    f"{sec.section_id} ({s_t:.1f}-{e_t:.1f}s): transient punch dropped {punch_delta:+.2f} dB "
                    f"(crest {crest_delta:+.2f} dB)."
                )
                sec_flags.append("excessive_transient_reduction")
                flagged_issues.append(msg)

            low_drop = min(tonal_delta["sub_20_60"], tonal_delta["bass_60_150"])
            if low_drop <= -3.5 and crest_delta <= -3.0:
                msg = f"{sec.section_id} ({s_t:.1f}-{e_t:.1f}s): low-end relative energy dropped {low_drop:+.2f} dB with {crest_delta:+.2f} dB crest reduction."
                sec_flags.append("excessive_bass_compression")
                flagged_issues.append(msg)

            harsh_jump = max(tonal_delta["upper_mid_1k_3k"], tonal_delta["presence_3k_6k"])
            if harsh_jump >= 3.5:
                msg = f"{sec.section_id} ({s_t:.1f}-{e_t:.1f}s): upper-mid/presence relative energy increased by {harsh_jump:+.2f} dB; verify for harshness."
                sec_flags.append("increased_hf_harshness_indicator")
                flagged_issues.append(msg)

            if mst_prof.mono_sum_loss_db < -3.0 and mono_delta <= -1.0:
                msg = f"{sec.section_id} ({s_t:.1f}-{e_t:.1f}s): mono downmix loss worsened to {mst_prof.mono_sum_loss_db:+.2f} dB ({mono_delta:+.2f} dB)."
                sec_flags.append("deteriorated_mono_compatibility")
                flagged_issues.append(msg)

            if src_prof.stereo_width_ratio >= 0.25 and mst_prof.stereo_width_ratio < 0.70 * src_prof.stereo_width_ratio:
                msg = (
                    f"{sec.section_id} ({s_t:.1f}-{e_t:.1f}s): stereo width narrowed from "
                    f"{src_prof.stereo_width_ratio:.2f} to {mst_prof.stereo_width_ratio:.2f}."
                )
                sec_flags.append("unintended_stereo_narrowing")
                flagged_issues.append(msg)

        comparisons.append(
            SectionQcComparison(
                section_id=sec.section_id,
                start_sec=sec.start_sec,
                end_sec=sec.end_sec,
                duration_sec=sec.duration_sec,
                probable_role=sec.probable_role,
                source_lufs=src_prof.loudness_lufs,
                master_lufs=mst_prof.loudness_lufs,
                loudness_delta_lu=loud_delta,
                source_crest_db=src_prof.crest_factor_db,
                master_crest_db=mst_prof.crest_factor_db,
                crest_delta_db=crest_delta,
                source_transient_punch_db=src_prof.transient_punch_db,
                master_transient_punch_db=mst_prof.transient_punch_db,
                transient_punch_delta_db=punch_delta,
                tonal_8band_delta_db=tonal_delta,
                source_phase_correlation=src_prof.phase_correlation,
                master_phase_correlation=mst_prof.phase_correlation,
                phase_correlation_delta=corr_delta,
                source_mono_loss_db=src_prof.mono_sum_loss_db,
                master_mono_loss_db=mst_prof.mono_sum_loss_db,
                mono_loss_delta_db=mono_delta,
                source_stereo_width_ratio=src_prof.stereo_width_ratio,
                master_stereo_width_ratio=mst_prof.stereo_width_ratio,
                stereo_width_delta=width_delta,
                limiter_max_gr_db=lim_max_gr,
                limiter_mean_gr_db=lim_mean_gr,
                flags=sec_flags,
            )
        )

    src_contrast = (max(src_active_lufs) - min(src_active_lufs)) if len(src_active_lufs) >= 2 else 0.0
    mst_contrast = (max(mst_active_lufs) - min(mst_active_lufs)) if len(mst_active_lufs) >= 2 else 0.0
    contrast_delta = round(mst_contrast - src_contrast, 2)

    if src_contrast >= 3.0 and contrast_delta <= -2.0:
        flagged_issues.append(
            f"Macro-dynamic section contrast shrank from {src_contrast:.2f} LU to {mst_contrast:.2f} LU "
            f"({contrast_delta:+.2f} LU); check whether quiet-to-loud section lift was over-compressed."
        )

    return SectionQcSummary(
        section_count=len(comparisons),
        source_contrast_lu=round(src_contrast, 2),
        master_contrast_lu=round(mst_contrast, 2),
        contrast_delta_lu=contrast_delta,
        sections=comparisons,
        flagged_issues=flagged_issues,
        notes=[
            "Before/after section metrics are evaluated on identical source-aligned time spans; "
            "flags indicate technical changes to review alongside musical intent."
        ],
    )

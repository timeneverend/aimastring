from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from mastercli.io.exporter import _resample, export_audio
from mastercli.io.loader import load_audio
from mastercli.metering.precision import db as _lin_to_db, measure_loudness_detailed, measure_lufs_and_true_peak, true_peak_linear
from mastercli.metering.psychoacoustic import compare_perceptual_dynamics_before_after, compute_psychoacoustic_analysis
from mastercli.metering.sections import detect_musical_sections, evaluate_section_qc
from mastercli.metering.spectral import BROAD_8_BANDS
from mastercli.schemas.recipe import ExportSettings


def dry_matched_output_path(master_output_wav: str | Path) -> Path:
    """Return the companion loudness-matched dry WAV path next to the master WAV."""
    p = Path(master_output_wav)
    return p.with_name(f"{p.stem}_dry_matched.wav")


def ab_comparison_report_path(master_output_wav: str | Path) -> Path:
    """Return the companion loudness-matched candidate comparison JSON path."""
    p = Path(master_output_wav)
    return p.with_name(f"{p.stem}_ab_comparison.json")


def verify_and_align_latency(
    ref_audio: np.ndarray,
    cand_audio: np.ndarray,
    sr: int,
    *,
    max_lag_ms: float = 40.0,
) -> tuple[np.ndarray, dict[str, float | int | bool]]:
    """Estimate sample lag via active-segment cross-correlation and time-align `cand_audio` to `ref_audio`."""
    ref = np.asarray(ref_audio, dtype=np.float64)
    cand = np.asarray(cand_audio, dtype=np.float64)
    n_target = len(ref)
    if n_target == 0 or len(cand) == 0:
        return cand[:n_target].copy(), {"estimated_lag_samples": 0, "estimated_lag_ms": 0.0, "compensation_applied": False}

    # Select up to 4 seconds around peak energy for fast, high-SNR cross-correlation
    ref_m = 0.5 * (ref[:, 0] + (ref[:, 1] if ref.shape[1] > 1 else ref[:, 0]))
    cand_m = 0.5 * (cand[:, 0] + (cand[:, 1] if cand.shape[1] > 1 else cand[:, 0]))
    max_shift = min(max(1, int(round(sr * max_lag_ms / 1000.0))), min(len(ref_m), len(cand_m)) // 4)
    if max_shift < 2 or float(np.max(np.abs(ref_m))) < 1e-6 or float(np.max(np.abs(cand_m))) < 1e-6:
        aligned = cand[:n_target] if len(cand) >= n_target else np.pad(cand, [(0, n_target - len(cand)), (0, 0)])
        return aligned, {"estimated_lag_samples": 0, "estimated_lag_ms": 0.0, "compensation_applied": False}

    win_len = min(len(ref_m), len(cand_m), int(4 * sr))
    peak_i = int(np.argmax(np.abs(ref_m)))
    i0 = int(np.clip(peak_i - win_len // 2, 0, min(len(ref_m), len(cand_m)) - win_len))
    r_seg = ref_m[i0 : i0 + win_len] - float(np.mean(ref_m[i0 : i0 + win_len]))
    c_seg = cand_m[i0 : i0 + win_len] - float(np.mean(cand_m[i0 : i0 + win_len]))

    n_fft = 1 << int(np.ceil(np.log2(2 * win_len)))
    xcorr = np.fft.irfft(np.fft.rfft(c_seg, n=n_fft) * np.conj(np.fft.rfft(r_seg, n=n_fft)), n=n_fft)
    # Positive lag `k` means `cand` is delayed by `k` samples relative to `ref` (`cand[t + k] ~ ref[t]`)
    pos_lags = xcorr[: max_shift + 1]
    neg_lags = xcorr[-max_shift:]
    combined = np.concatenate([neg_lags, pos_lags])
    lags = np.arange(-max_shift, max_shift + 1, dtype=int)
    best_idx = int(np.argmax(combined))
    lag = int(lags[best_idx])

    if lag == 0:
        aligned = cand[:n_target].copy() if len(cand) >= n_target else np.pad(cand, [(0, n_target - len(cand)), (0, 0)])
        return aligned, {"estimated_lag_samples": 0, "estimated_lag_ms": 0.0, "compensation_applied": False}

    if lag > 0:
        shifted = cand[lag:]
    else:
        shifted = np.pad(cand, [(-lag, 0), (0, 0)])
    if len(shifted) >= n_target:
        aligned = shifted[:n_target].copy()
    else:
        aligned = np.pad(shifted, [(0, n_target - len(shifted)), (0, 0)])

    return aligned, {
        "estimated_lag_samples": lag,
        "estimated_lag_ms": round(1000.0 * lag / float(sr), 3),
        "compensation_applied": True,
    }


def select_representative_excerpt(
    audio: np.ndarray,
    sr: int,
    *,
    preferred_duration_sec: float = 12.0,
) -> dict[str, Any]:
    """Select a consistent, deterministic representative excerpt (centered on the most energetic musical section)."""
    dur_total = len(audio) / max(1, sr)
    if dur_total <= preferred_duration_sec or dur_total <= 0.0:
        return {
            "start_sec": 0.0,
            "end_sec": round(dur_total, 3),
            "duration_sec": round(dur_total, 3),
            "section_id": "Full track",
        }

    loud = measure_lufs_and_true_peak(audio, sr)
    secs = detect_musical_sections(
        audio,
        sr,
        track_lufs=loud["integrated_lufs"],
        track_spec_rel={k: 0.0 for k in BROAD_8_BANDS},
    )
    non_sil = [s for s in secs if not s.is_silent] or secs
    best_sec = max(non_sil, key=lambda s: s.loudness_lufs)
    mid_t = 0.5 * (best_sec.start_sec + best_sec.end_sec)
    start_t = float(np.clip(mid_t - 0.5 * preferred_duration_sec, 0.0, max(0.0, dur_total - preferred_duration_sec)))
    end_t = min(dur_total, start_t + preferred_duration_sec)
    return {
        "start_sec": round(start_t, 3),
        "end_sec": round(end_t, 3),
        "duration_sec": round(end_t - start_t, 3),
        "section_id": best_sec.section_id,
    }


def compute_peak_safe_common_loudness(
    candidates: dict[str, np.ndarray],
    sr: int,
    *,
    ceiling_dbtp: float = -1.0,
) -> tuple[float, dict[str, dict[str, float | bool]]]:
    """Compute the highest common integrated LUFS achievable across all candidates without True-Peak clipping.

    Avoids louder-is-better bias by attenuating louder candidates down to the peak-safe ceiling of
    higher-crest candidates (such as the unmastered original mix), never clipping any comparison signal.
    """
    raw_info: dict[str, dict[str, float]] = {}
    max_safe_lufs_per_cand: list[float] = []

    for name, sig in candidates.items():
        det = measure_loudness_detailed(sig, sr)
        lufs = float(det["integrated_lufs"])
        tp = float(det["true_peak_dbtp"])
        raw_info[name] = {"raw_lufs": lufs, "raw_tp_dbtp": tp, "crest_db": float(det["crest_factor_db"])}
        if lufs > -70.0:
            # Maximum integrated LUFS this signal can reach via linear gain without exceeding `ceiling_dbtp`
            max_lufs_k = lufs + (ceiling_dbtp - tp)
            max_safe_lufs_per_cand.append(max_lufs_k)

    if not max_safe_lufs_per_cand:
        return -70.0, {
            k: {"raw_lufs": v["raw_lufs"], "applied_gain_db": 0.0, "matched_lufs": v["raw_lufs"], "matched_tp_dbtp": v["raw_tp_dbtp"], "peak_limited": False}
            for k, v in raw_info.items()
        }

    common_lufs = float(min(max_safe_lufs_per_cand))
    plan: dict[str, dict[str, float | bool]] = {}
    for name, v in raw_info.items():
        if v["raw_lufs"] <= -70.0:
            gain_db = 0.0
        else:
            gain_db = float(np.clip(common_lufs - v["raw_lufs"], -36.0, 24.0))
        plan[name] = {
            "raw_lufs": round(v["raw_lufs"], 3),
            "raw_tp_dbtp": round(v["raw_tp_dbtp"], 3),
            "applied_gain_db": round(gain_db, 3),
            "matched_lufs": round(v["raw_lufs"] + gain_db, 3) if v["raw_lufs"] > -70.0 else v["raw_lufs"],
            "matched_tp_dbtp": round(v["raw_tp_dbtp"] + gain_db, 3) if v["raw_tp_dbtp"] > -119.0 else v["raw_tp_dbtp"],
            "peak_safe": True,
        }
    return round(common_lufs, 3), plan


def build_candidate_comparison_report(
    input_wav: str | Path,
    master_output_wav: str | Path,
    *,
    extra_candidates: Optional[dict[str, str | Path | np.ndarray]] = None,
    comparison_ceiling_dbtp: float = -1.0,
) -> dict[str, Any]:
    """Compare original mix, master, and optional candidates with sample alignment, peak-safe loudness matching, and perceptual deltas.

    Strictly read-only with respect to `master_output_wav`: the delivery master file is NEVER modified.
    """
    dry_loaded = load_audio(input_wav)
    mst_loaded = load_audio(master_output_wav)
    cmp_sr = mst_loaded.sample_rate

    dry_rs = _resample(dry_loaded.data, dry_loaded.sample_rate, cmp_sr)
    mst_aligned, mst_align_info = verify_and_align_latency(dry_rs, mst_loaded.data, cmp_sr)

    signals: dict[str, np.ndarray] = {
        "original_mix": dry_rs,
        "delivery_master": mst_aligned,
    }
    alignment_map: dict[str, Any] = {
        "original_mix": {"estimated_lag_samples": 0, "estimated_lag_ms": 0.0, "compensation_applied": False},
        "delivery_master": mst_align_info,
    }

    if extra_candidates:
        for label, item in extra_candidates.items():
            if isinstance(item, (str, Path)):
                if not Path(item).is_file():
                    continue
                c_load = load_audio(item)
                c_arr = _resample(c_load.data, c_load.sample_rate, cmp_sr)
            else:
                c_arr = np.asarray(item, dtype=np.float64)
            c_al, c_info = verify_and_align_latency(dry_rs, c_arr, cmp_sr)
            signals[label] = c_al
            alignment_map[label] = c_info

    common_lufs, gain_plan = compute_peak_safe_common_loudness(signals, cmp_sr, ceiling_dbtp=comparison_ceiling_dbtp)
    excerpt = select_representative_excerpt(dry_rs, cmp_sr)

    dry_loud = measure_lufs_and_true_peak(dry_rs, cmp_sr)
    mst_loud = measure_lufs_and_true_peak(mst_aligned, cmp_sr)
    dry_secs = detect_musical_sections(
        dry_rs,
        cmp_sr,
        track_lufs=dry_loud["integrated_lufs"],
        track_spec_rel={k: 0.0 for k in BROAD_8_BANDS},
    )

    candidate_summaries: dict[str, Any] = {}
    for name, sig in signals.items():
        g_db = float(gain_plan[name]["applied_gain_db"])
        matched_sig = sig * float(10.0 ** (g_db / 20.0))
        m_loud = measure_lufs_and_true_peak(matched_sig, cmp_sr)
        psy = compute_psychoacoustic_analysis(matched_sig, cmp_sr, integrated_lufs=m_loud["integrated_lufs"])
        candidate_summaries[name] = {
            "alignment": alignment_map[name],
            "loudness_match": gain_plan[name],
            "verified_matched_lufs": m_loud["integrated_lufs"],
            "verified_matched_tp_dbtp": m_loud["true_peak_dbtp"],
            "crest_factor_db": m_loud["crest_factor_db"],
            "lra_lu": m_loud["lra_lu"],
            "perceptual_centroid_hz": psy.perceptual_centroid_hz,
            "perceptual_warmth_to_glare_db": psy.perceptual_warmth_to_glare_db,
            "perceptual_spectral_contrast_db": psy.perceptual_spectral_contrast_db,
        }
        if name != "original_mix":
            candidate_summaries[name]["perceptual_dynamics_vs_original"] = compare_perceptual_dynamics_before_after(
                dry_rs,
                cmp_sr,
                matched_sig,
                cmp_sr,
                orig_loud=dry_loud,
                master_loud=m_loud,
                orig_sections=dry_secs,
            )

    sec_qc = evaluate_section_qc(dry_rs, cmp_sr, mst_aligned, cmp_sr, source_sections=dry_secs)

    return {
        "schema_version": "ab_comparison.v1",
        "sample_rate_hz": cmp_sr,
        "common_comparison_lufs": common_lufs,
        "comparison_ceiling_dbtp": comparison_ceiling_dbtp,
        "delivery_master_unmodified": True,
        "consistent_excerpt": excerpt,
        "candidates": candidate_summaries,
        "section_aligned_summary": {
            "section_count": sec_qc.section_count,
            "source_contrast_lu": sec_qc.source_contrast_lu,
            "master_contrast_lu": sec_qc.master_contrast_lu,
            "contrast_delta_lu": sec_qc.contrast_delta_lu,
            "flagged_issues": sec_qc.flagged_issues,
        },
        "notes": [
            "All candidate metrics in `candidates` are evaluated at `common_comparison_lufs` with peak-safe linear gain so louder-is-better bias is eliminated.",
            "The actual delivery master WAV on disk is never attenuated or altered by comparison analysis.",
        ],
    }


def export_loudness_matched_dry(
    input_wav: str | Path,
    master_output_wav: str | Path,
    target_lufs: float = -14.0,
    export_settings: Optional[ExportSettings] = None,
    extra_candidates: Optional[dict[str, str | Path | np.ndarray]] = None,
) -> Path:
    """Scale the dry input mix to match the master's loudness (peak-safe) and write a companion WAV + comparison JSON."""
    loaded = load_audio(input_wav)
    metrics = measure_loudness_detailed(loaded.data, loaded.sample_rate)
    mst_path = Path(master_output_wav)
    if mst_path.exists():
        master = load_audio(mst_path)
        target_lufs = measure_loudness_detailed(master.data, master.sample_rate)["integrated_lufs"]
    measured_lufs = metrics["integrated_lufs"]

    if measured_lufs <= -69.5:
        gain_db = 0.0
    else:
        gain_db = float(np.clip(target_lufs - measured_lufs, -24.0, 24.0))

    gain_lin = float(10.0 ** (gain_db / 20.0))
    matched = loaded.data * gain_lin
    # Peak-safe ceiling protection using True Peak so dry comparison file never clips
    tp_lin = true_peak_linear(matched, 4)
    safe_lin = float(10.0 ** (-0.15 / 20.0))
    if tp_lin > safe_lin:
        matched *= safe_lin / tp_lin

    settings = export_settings or ExportSettings(
        format="wav",
        sample_rate_hz=loaded.sample_rate,
        bit_depth=24,
        dither="none",
        fade_in_ms=0.0,
        fade_out_ms=0.0,
    )
    out_path = dry_matched_output_path(master_output_wav)
    written = export_audio(matched, loaded.sample_rate, out_path, settings, ceiling_dbtp=-0.1)

    if mst_path.exists():
        cmp_report = build_candidate_comparison_report(
            input_wav,
            mst_path,
            extra_candidates=extra_candidates,
            comparison_ceiling_dbtp=min(-0.2, float(_lin_to_db(safe_lin))),
        )
        ab_comparison_report_path(mst_path).write_text(json.dumps(cmp_report, indent=2), encoding="utf-8")

    return written

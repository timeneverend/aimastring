from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass
from pathlib import Path
import platform
import shutil
import sys
import tempfile
from typing import Any, Callable, Optional

import numpy as np
import scipy
from scipy.ndimage import uniform_filter1d

from mastercli import __version__ as MASTERCLI_VERSION
from mastercli.dsp.core_upgrade import LimiterProcessor
from mastercli.dsp.pro import DSP_ALGORITHM_VERSIONS
from mastercli.guardrails.sanitizer import sanitize_recipe_text
from mastercli.io.exporter import ExportVerification, export_audio_with_report
from mastercli.io.loader import LoadedAudio, load_audio
from mastercli.metering.analyzer import _spectrum_and_diagnostics, _stereo_metrics
from mastercli.metering.cache import ANALYZER_VERSION, compute_source_fingerprint
from mastercli.metering.precision import (
    FLOOR,
    db as _lin_to_db,
    k_weight as _k_weight,
    measure_lufs_and_true_peak,
    true_peak_linear,
)
from mastercli.metering.psychoacoustic import (
    PSYCHOACOUSTIC_VERSION,
    compare_perceptual_dynamics_before_after,
    compute_auditory_masking_intelligence,
    compute_listening_fatigue_indicators,
    compute_perceptual_dynamics_intelligence,
    compute_psychoacoustic_analysis,
)
from mastercli.metering.sections import detect_musical_sections, evaluate_section_qc
from mastercli.metering.vocal_intelligence import compare_vocal_before_after
from mastercli.metering.spectral import (
    compute_band_crest_factors,
    compute_loudness_distribution,
    compute_spectral_intelligence,
    compute_transient_analysis,
)
from mastercli.plugins.registry import DEFAULT_REGISTRY_PATH, build_processor_for_module
from mastercli.schemas.analysis import LoudnessMetrics
from mastercli.schemas.compat import dump_model
from mastercli.schemas.qc import (
    AppliedCorrection,
    BeforeAfterComparison,
    CodecCheckResult,
    DynamicsAndArtifactsReport,
    FinalVerificationReport,
    MasteringPassport,
    OptimizationIteration,
    OptimizationSummary,
    PerceptualCandidateRecord,
    PerceptualOptimizationSummary,
    QcReport,
    StageEngineInfo,
    TechnicalIndicator,
)
from mastercli.schemas.recipe import MasteringRecipe, PerceptualOptimizationConfig
import mastercli.workflow.codec_sim as codec_sim

ProgressCallback = Callable[[str, int, str], None]

LOUDNESS_TOLERANCE_LU = 0.15
MIN_GAIN_OFFSET_DB = -12.0
MAX_GAIN_OFFSET_DB = 6.0
MIN_CEILING_DBTP = -3.0


def compute_transient_index_db(audio: np.ndarray, sr: int) -> float:
    """Compute a loudness-invariant transient crest index (95th-pct 5ms peak vs 100ms RMS in dB)."""
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim != 2 or len(arr) < 4 or not np.isfinite(arr).all():
        return 0.0
    if len(arr) > 60 * sr:
        c_len = 6 * sr
        t_starts = np.linspace(0, len(arr) - c_len, 10, dtype=int)
        arr = np.concatenate([arr[s : s + c_len] for s in t_starts], axis=0)
    sub_n = max(1, round(0.005 * sr))
    n_blocks = len(arr) // sub_n
    if n_blocks < 2:
        peak = float(np.max(np.abs(arr)))
        rms = float(np.sqrt(np.mean(arr * arr)))
        if rms < 1e-6:
            return 0.0
        return round(float(max(0.0, 20.0 * np.log10(max(peak, 1e-12) / max(rms, 1e-12)))), 2)

    trimmed = arr[: n_blocks * sub_n]
    reshaped = trimmed.reshape(n_blocks, sub_n, arr.shape[1])
    fast_peak = np.max(np.abs(reshaped), axis=(1, 2))
    block_msq = np.mean(reshaped * reshaped, axis=(1, 2))
    slow_win = max(2, round(0.100 / 0.005))
    slow_rms = np.sqrt(np.maximum(0.0, uniform_filter1d(block_msq, size=slow_win, mode="nearest")))

    max_rms = float(np.max(slow_rms))
    if max_rms < 1e-6:
        return 0.0

    active = slow_rms >= (0.05 * max_rms)
    if not np.any(active):
        return 0.0

    crest_db = 20.0 * np.log10(np.maximum(fast_peak[active], 1e-15) / np.maximum(slow_rms[active], 1e-15))
    return round(float(max(0.0, np.percentile(crest_db, 95))), 2)


@dataclass
class _CandidateRecord:
    iteration: int
    cand_path: Path
    gain_offset_db: float
    effective_ceiling_dbtp: float
    limiter_stats: dict[str, Any]
    limiter_gr_100hz: Optional[np.ndarray]
    after_limiter_loud: dict[str, float]
    export_ver: ExportVerification
    exported_loud: dict[str, float]
    exported_stereo: Any
    exported_spec: Any
    exported_diag: Any
    exported_transient_db: float
    codec_check: Optional[CodecCheckResult]
    valid: bool
    score: float
    notes: list[str]


def _public_limiter_stats(raw_stats: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in raw_stats.items() if not str(k).startswith("_")}


def _evaluate_dynamics_and_artifacts(
    *,
    source_loud: dict[str, float],
    source_spec_dict: dict[str, float],
    source_diag_clipped: int,
    source_transient_db: float,
    pre_limiter_loud: dict[str, float],
    master_loud: dict[str, float],
    master_stereo: Any,
    master_spec_dict: dict[str, float],
    master_diag_clipped: int,
    master_transient_db: float,
    limiter_stats: dict[str, Any],
    max_gr_budget_db: float,
    effective_ceiling_dbtp: float,
    all_finite: bool,
    target_lufs: float,
    loudness_target_reached: bool,
    transparent_limit_reached: bool,
    codec_check: Optional[CodecCheckResult],
) -> DynamicsAndArtifactsReport:
    indicators: list[TechnicalIndicator] = []

    lim_max_gr = round(float(limiter_stats.get("max_gain_reduction_db", 0.0)), 2)
    lim_p95_gr = round(float(limiter_stats.get("p95_gain_reduction_db", 0.0)), 2)
    lim_mean_gr = round(float(limiter_stats.get("mean_gain_reduction_db", 0.0)), 2)
    lim_active = round(float(limiter_stats.get("active_limiting_ratio", 0.0)), 3)

    crest_src = float(source_loud["crest_factor_db"])
    crest_pre = float(pre_limiter_loud["crest_factor_db"])
    crest_mst = float(master_loud["crest_factor_db"])
    crest_delta = round(crest_mst - crest_src, 2)

    lra_src = float(source_loud["lra_lu"])
    lra_mst = float(master_loud["lra_lu"])
    lra_delta = round(lra_mst - lra_src, 2)

    trans_delta = round(master_transient_db - source_transient_db, 2)

    band_deltas = {
        band: round(float(master_spec_dict[band]) - float(source_spec_dict[band]), 2)
        for band in source_spec_dict
        if band in master_spec_dict
    }
    max_spec_dev = round(max((abs(v) for v in band_deltas.values()), default=0.0), 2)

    if lim_max_gr > max(6.0, max_gr_budget_db + 0.25) or (lim_p95_gr > 4.0 and lim_active > 0.25):
        indicators.append(
            TechnicalIndicator(
                category="limiter_gr",
                severity="warn",
                metric="limiter_max_gr_db",
                value=lim_max_gr,
                reference=max_gr_budget_db,
                note=(
                    f"Technical indicator: peak limiter gain reduction reached {lim_max_gr:.2f} dB "
                    f"(95th-pct {lim_p95_gr:.2f} dB); inspect loud sections for limiting distortion."
                ),
            )
        )
    elif lim_max_gr > 3.5:
        indicators.append(
            TechnicalIndicator(
                category="limiter_gr",
                severity="info",
                metric="limiter_max_gr_db",
                value=lim_max_gr,
                reference=max_gr_budget_db,
                note=f"Technical indicator: moderate peak limiting ({lim_max_gr:.2f} dB max GR).",
            )
        )

    if transparent_limit_reached and not loudness_target_reached:
        indicators.append(
            TechnicalIndicator(
                category="loudness_target",
                severity="advisory",
                metric="actual_lufs",
                value=float(master_loud["integrated_lufs"]),
                reference=target_lufs,
                note=(
                    f"Technical indicator: target {target_lufs:.2f} LUFS was not reached transparently "
                    f"(achieved {master_loud['integrated_lufs']:.2f} LUFS) within dynamic/GR constraints."
                ),
            )
        )

    if crest_delta <= -5.0:
        indicators.append(
            TechnicalIndicator(
                category="crest_factor",
                severity="warn",
                metric="crest_factor_delta_db",
                value=crest_delta,
                reference=-5.0,
                note=(
                    f"Technical indicator: crest factor decreased by {abs(crest_delta):.2f} dB "
                    f"({crest_src:.2f} -> {crest_mst:.2f} dB); verify micro-dynamics by ear."
                ),
            )
        )
    elif crest_delta <= -3.0:
        indicators.append(
            TechnicalIndicator(
                category="crest_factor",
                severity="advisory",
                metric="crest_factor_delta_db",
                value=crest_delta,
                reference=-3.0,
                note=f"Technical indicator: crest factor changed by {crest_delta:+.2f} dB.",
            )
        )

    if lra_src >= 3.0 and (lra_delta <= -3.0 or lra_mst < 0.5 * lra_src):
        indicators.append(
            TechnicalIndicator(
                category="loudness_range",
                severity="advisory",
                metric="lra_delta_lu",
                value=lra_delta,
                reference=lra_src,
                note=(
                    f"Technical indicator: loudness range contracted from {lra_src:.2f} LU to "
                    f"{lra_mst:.2f} LU ({lra_delta:+.2f} LU); check macro-dynamic contrast."
                ),
            )
        )
    elif lra_delta >= 4.0:
        indicators.append(
            TechnicalIndicator(
                category="loudness_range",
                severity="advisory",
                metric="lra_delta_lu",
                value=lra_delta,
                reference=lra_src,
                note=f"Technical indicator: loudness range expanded by {lra_delta:+.2f} LU.",
            )
        )

    if trans_delta <= -3.0:
        indicators.append(
            TechnicalIndicator(
                category="transients",
                severity="warn" if trans_delta <= -4.5 else "advisory",
                metric="transient_delta_db",
                value=trans_delta,
                reference=0.0,
                note=(
                    f"Technical indicator: transient punch index shifted by {trans_delta:+.2f} dB "
                    f"({source_transient_db:.2f} -> {master_transient_db:.2f} dB); check percussive clarity."
                ),
            )
        )

    stereo_ok = True
    if (
        master_stereo.phase_correlation_avg < 0.20
        or master_stereo.phase_correlation_min < -0.30
        or master_stereo.low_end_below_180hz_corr < 0.50
        or master_stereo.mono_sum_loss_db < -3.0
        or abs(master_stereo.lr_balance_db) > 2.5
    ):
        stereo_ok = False
        indicators.append(
            TechnicalIndicator(
                category="stereo",
                severity="warn",
                metric="mono_sum_loss_db",
                value=float(master_stereo.mono_sum_loss_db),
                reference=-3.0,
                note=(
                    f"Technical indicator: check mono/stereo compatibility "
                    f"(avg corr {master_stereo.phase_correlation_avg:+.3f}, "
                    f"min corr {master_stereo.phase_correlation_min:+.3f}, "
                    f"low-end corr {master_stereo.low_end_below_180hz_corr:+.3f}, "
                    f"mono loss {master_stereo.mono_sum_loss_db:+.2f} dB)."
                ),
            )
        )

    unexpected_clipping = bool(
        (effective_ceiling_dbtp <= -0.1 and master_diag_clipped > 0)
        or (float(master_loud["true_peak_dbtp"]) > effective_ceiling_dbtp + 0.05)
    )
    if unexpected_clipping:
        indicators.append(
            TechnicalIndicator(
                category="clipping",
                severity="warn",
                metric="master_hard_clipped_samples",
                value=float(master_diag_clipped),
                reference=0.0,
                note=(
                    f"Technical indicator: detected {master_diag_clipped} near-full-scale samples or "
                    f"true-peak {master_loud['true_peak_dbtp']:+.2f} dBTP above effective ceiling {effective_ceiling_dbtp:+.2f} dBTP."
                ),
            )
        )

    if not all_finite:
        indicators.append(
            TechnicalIndicator(
                category="non_finite",
                severity="warn",
                metric="all_finite",
                value=0.0,
                reference=1.0,
                note="Technical indicator: non-finite (NaN/Inf) samples detected.",
            )
        )

    if max_spec_dev > 6.0 and source_loud["integrated_lufs"] > -70.0:
        worst_band = max(band_deltas, key=lambda b: abs(band_deltas[b]))
        indicators.append(
            TechnicalIndicator(
                category="spectral_balance",
                severity="advisory",
                metric=f"spectral_delta_{worst_band}_db",
                value=band_deltas[worst_band],
                reference=6.0,
                note=(
                    f"Technical indicator: relative 8-band spectral shift reached {band_deltas[worst_band]:+.2f} dB "
                    f"in {worst_band}; verify tonal intent."
                ),
            )
        )

    if codec_check is not None and codec_check.status == "WARN":
        peaks = [v for v in (codec_check.aac_256k_dbtp, codec_check.mp3_320k_dbtp) if v is not None]
        worst_codec = max(peaks) if peaks else 0.0
        indicators.append(
            TechnicalIndicator(
                category="codec_overshoot",
                severity="warn",
                metric="post_codec_true_peak_dbtp",
                value=float(worst_codec),
                reference=float(codec_check.threshold_dbtp),
                note=f"Technical indicator: lossy codec simulation reported {codec_check.message}",
            )
        )

    return DynamicsAndArtifactsReport(
        limiter_max_gr_db=lim_max_gr,
        limiter_p95_gr_db=lim_p95_gr,
        limiter_mean_gr_db=lim_mean_gr,
        limiter_active_ratio=lim_active,
        limiter_max_gr_budget_db=round(max_gr_budget_db, 2),
        crest_factor_source_db=round(crest_src, 2),
        crest_factor_pre_limiter_db=round(crest_pre, 2),
        crest_factor_master_db=round(crest_mst, 2),
        crest_factor_delta_db=crest_delta,
        lra_source_lu=round(lra_src, 2),
        lra_master_lu=round(lra_mst, 2),
        lra_delta_lu=lra_delta,
        transient_source_db=source_transient_db,
        transient_master_db=master_transient_db,
        transient_delta_db=trans_delta,
        phase_correlation_avg=float(master_stereo.phase_correlation_avg),
        phase_correlation_min=float(master_stereo.phase_correlation_min),
        low_end_below_180hz_corr=float(master_stereo.low_end_below_180hz_corr),
        mono_sum_loss_db=float(master_stereo.mono_sum_loss_db),
        lr_balance_db=float(master_stereo.lr_balance_db),
        stereo_compatibility_ok=stereo_ok,
        source_hard_clipped_samples=int(source_diag_clipped),
        master_hard_clipped_samples=int(master_diag_clipped),
        unexpected_clipping=unexpected_clipping,
        all_finite=all_finite,
        spectral_band_deltas_db=band_deltas,
        max_abs_spectral_deviation_db=max_spec_dev,
        indicators=indicators,
    )


def _generate_authorized_perceptual_specs(
    base_recipe: MasteringRecipe,
    po: PerceptualOptimizationConfig,
) -> list[tuple[str, str, MasteringRecipe, dict[str, float], float, Optional[float]]]:
    """Generate deterministic bounded variations ONLY for explicitly authorized active parameters.

    Returns tuples of `(cand_id, description, recipe_variant, overrides_dict, init_gain_offset_db, init_ceiling_override)`.
    Never enables a bypassed module (`mod.bypass` is never mutated).
    """
    specs: list[tuple[str, str, MasteringRecipe, dict[str, float], float, Optional[float]]] = [
        ("baseline", "Baseline recipe with automatic technical loudness/ceiling optimization.", copy.deepcopy(base_recipe), {}, 0.0, None)
    ]
    if not po.enabled or po.max_candidates <= 1 or not po.authorized_parameters:
        return specs

    global_bounds: dict[str, tuple[float, float]] = {
        "eq.dynamic_db": (-6.0, 6.0),
        "bus_comp.ratio": (1.0, 8.0),
        "bus_comp.threshold_db": (-36.0, 0.0),
        "saturation.drive_db": (0.0, 12.0),
        "clipper.drive_db": (0.0, 6.0),
        "limiter.gain_offset_db": (-12.0, 6.0),
        "limiter.ceiling_dbtp": (-3.0, -0.1),
    }

    def _bound(pkey: str, val: float) -> float:
        glo, ghi = global_bounds[pkey]
        if pkey in po.parameter_bounds and len(po.parameter_bounds[pkey]) == 2:
            lo = max(glo, float(po.parameter_bounds[pkey][0]))
            hi = min(ghi, float(po.parameter_bounds[pkey][1]))
        else:
            lo, hi = glo, ghi
        return round(float(np.clip(val, lo, hi)), 3)

    for pkey in po.authorized_parameters:
        if len(specs) >= po.max_candidates:
            break

        if pkey == "bus_comp.ratio":
            idx_m = next((i for i, m in enumerate(base_recipe.chain) if m.module == "bus_comp" and not m.bypass), None)
            if idx_m is not None:
                cur = float(base_recipe.chain[idx_m].params.ratio)
                cand_val = _bound(pkey, max(1.05, cur * 0.80))
                if abs(cand_val - cur) >= 0.05:
                    vr = copy.deepcopy(base_recipe)
                    vr.chain[idx_m].params.ratio = cand_val
                    specs.append((f"cand_comp_ratio_{len(specs)}", f"Gentler bus_comp.ratio={cand_val}", vr, {pkey: cand_val}, 0.0, None))

        elif pkey == "bus_comp.threshold_db":
            idx_m = next((i for i, m in enumerate(base_recipe.chain) if m.module == "bus_comp" and not m.bypass), None)
            if idx_m is not None:
                cur = float(base_recipe.chain[idx_m].params.threshold_db)
                cand_val = _bound(pkey, cur + 2.0)
                if abs(cand_val - cur) >= 0.2:
                    vr = copy.deepcopy(base_recipe)
                    vr.chain[idx_m].params.threshold_db = cand_val
                    specs.append((f"cand_comp_thresh_{len(specs)}", f"Higher bus_comp.threshold_db={cand_val} dB for transient relief", vr, {pkey: cand_val}, 0.0, None))

        elif pkey == "saturation.drive_db":
            idx_m = next((i for i, m in enumerate(base_recipe.chain) if m.module == "saturation" and not m.bypass), None)
            if idx_m is not None:
                cur = float(base_recipe.chain[idx_m].params.drive_db)
                cand_val = _bound(pkey, cur * 0.65 if cur > 0.4 else cur + 0.8)
                if abs(cand_val - cur) >= 0.15:
                    vr = copy.deepcopy(base_recipe)
                    vr.chain[idx_m].params.drive_db = cand_val
                    specs.append((f"cand_sat_drive_{len(specs)}", f"Adjusted saturation.drive_db={cand_val} dB", vr, {pkey: cand_val}, 0.0, None))

        elif pkey == "clipper.drive_db":
            idx_m = next((i for i, m in enumerate(base_recipe.chain) if m.module == "clipper" and not m.bypass), None)
            if idx_m is not None:
                cur = float(base_recipe.chain[idx_m].params.drive_db)
                cand_val = _bound(pkey, max(0.0, cur - 1.0) if cur >= 1.0 else cur + 1.0)
                if abs(cand_val - cur) >= 0.2:
                    vr = copy.deepcopy(base_recipe)
                    vr.chain[idx_m].params.drive_db = cand_val
                    specs.append((f"cand_clip_drive_{len(specs)}", f"Bounded clipper.drive_db={cand_val} dB", vr, {pkey: cand_val}, 0.0, None))

        elif pkey == "eq.dynamic_db":
            idx_m = next(
                (
                    i
                    for i, m in enumerate(base_recipe.chain)
                    if m.module == "eq" and not m.bypass and m.params.phase_mode == "minimum"
                ),
                None,
            )
            if idx_m is not None:
                eq_m = base_recipe.chain[idx_m]
                b_idx = next((bi for bi, b in enumerate(eq_m.params.bands) if b.type == "bell" and (b.dynamic_db != 0.0 or b.gain_db < 0.0)), None)
                if b_idx is not None:
                    cur = float(eq_m.params.bands[b_idx].dynamic_db)
                    cand_val = _bound(pkey, cur - 1.0 if cur <= 0.0 else cur * 0.7)
                    if abs(cand_val - cur) >= 0.2:
                        vr = copy.deepcopy(base_recipe)
                        vr.chain[idx_m].params.bands[b_idx].dynamic_db = cand_val
                        specs.append((f"cand_dyn_eq_{len(specs)}", f"Dynamic bell eq.dynamic_db={cand_val} dB", vr, {pkey: cand_val}, 0.0, None))

        elif pkey == "limiter.ceiling_dbtp":
            cur = float(base_recipe.chain[-1].params.ceiling_dbtp)
            cand_val = _bound(pkey, cur - 0.25)
            if abs(cand_val - cur) >= 0.05:
                vr = copy.deepcopy(base_recipe)
                vr.chain[-1].params.ceiling_dbtp = cand_val
                specs.append((f"cand_lim_ceil_{len(specs)}", f"Conservative limiter.ceiling_dbtp={cand_val} dBTP", vr, {pkey: cand_val}, 0.0, cand_val))

        elif pkey == "limiter.gain_offset_db":
            cand_val = _bound(pkey, -0.6)
            if abs(cand_val) >= 0.1:
                vr = copy.deepcopy(base_recipe)
                specs.append((f"cand_lim_offset_{len(specs)}", f"Relaxed limiter drive offset {cand_val:+.2f} dB", vr, {pkey: cand_val}, cand_val, None))

    return specs[: po.max_candidates]


def _compute_pareto_frontier(records: list[PerceptualCandidateRecord]) -> list[str]:
    """Identify Pareto-nondominated candidate IDs across all independent objective axes (minimize all)."""
    valid_recs = [r for r in records if r.accepted_hard_constraints and r.objectives]
    if not valid_recs:
        return []
    keys = list(valid_recs[0].objectives.keys())
    frontier: list[str] = []
    for a in valid_recs:
        dominated = False
        for b in valid_recs:
            if a.candidate_id == b.candidate_id:
                continue
            no_worse_all = all(b.objectives[k] <= a.objectives[k] + 0.02 for k in keys)
            strictly_better_one = any(b.objectives[k] < a.objectives[k] - 0.10 for k in keys)
            if no_worse_all and strictly_better_one:
                dominated = True
                break
        if not dominated:
            a.is_pareto_optimal = True
            frontier.append(a.candidate_id)
    return frontier


def run_closed_loop_mastering(
    input_wav: str | Path,
    recipe: MasteringRecipe,
    output_wav: str | Path,
    *,
    prefer_vst3: bool = True,
    progress_cb: Optional[ProgressCallback] = None,
    optimize: bool = True,
    max_iterations: int = 5,
    run_codec_sim: bool = True,
    reuse_upstream_cache: bool = True,
    vst3_crash_recovered: bool = False,
) -> QcReport:
    """Execute closed-loop mastering optimization: Analyze -> Render -> Measure -> Evaluate -> Correct -> Verify."""
    requested_snapshot = copy.deepcopy(dump_model(recipe))
    sanitized = sanitize_recipe_text(json.dumps(requested_snapshot))
    work_recipe = sanitized.recipe
    render_warnings: list[str] = list(sanitized.warnings)

    loaded: LoadedAudio = load_audio(input_wav)
    orig_audio = loaded.data.copy()
    sr = loaded.sample_rate
    fingerprint = compute_source_fingerprint(input_wav, orig_audio, sr, loaded.channels)

    # Step 1: Analyze original input mix & detect source musical sections + perceptual baseline once
    src_kw_arr = _k_weight(orig_audio, sr)
    src_kw_power = np.sum(src_kw_arr * src_kw_arr, axis=1)
    del src_kw_arr
    source_loud = measure_lufs_and_true_peak(orig_audio, sr, precomputed_kw_power=src_kw_power)
    source_loud_model = LoudnessMetrics(**source_loud)
    source_loud_dist = compute_loudness_distribution(orig_audio, sr, source_loud, precomputed_kw_power=src_kw_power)
    source_stereo = _stereo_metrics(orig_audio, sr)
    source_spec, source_diag = _spectrum_and_diagnostics(orig_audio, sr)
    source_spec_dict = dump_model(source_spec)
    source_sections = detect_musical_sections(
        orig_audio,
        sr,
        track_lufs=float(source_loud["integrated_lufs"]),
        track_spec_rel=source_spec_dict,
        precomputed_kw_power=src_kw_power,
    )
    del src_kw_power
    source_psycho = compute_psychoacoustic_analysis(orig_audio, sr, integrated_lufs=source_loud["integrated_lufs"])
    source_bc = compute_band_crest_factors(orig_audio, sr)
    source_trans_full = compute_transient_analysis(orig_audio, sr, band_crests=source_bc)
    source_transient_db = source_trans_full.transient_punch_db
    source_pdyn = compute_perceptual_dynamics_intelligence(
        orig_audio,
        sr,
        loudness=source_loud_model,
        loud_dist=source_loud_dist,
        transients=source_trans_full,
        sections=source_sections,
    )

    out_path = Path(output_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    reg_modules: dict[str, Any] = {}
    if DEFAULT_REGISTRY_PATH.exists():
        try:
            reg_modules = json.loads(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8")).get("modules", {})
        except Exception:
            reg_modules = {}

    # Stage-prefix cache keyed by exact serialized upstream stage sequence -> automatically invalidates
    # downstream cached audio whenever any upstream processor parameter changes!
    stage_prefix_cache: dict[tuple[str, ...], tuple[np.ndarray, list[dict[str, Any]], list[StageEngineInfo], list[str]]] = {}

    def _render_upstream_chain(
        upstream_mods: list[Any],
        total_active_count: int,
    ) -> tuple[np.ndarray, list[dict[str, Any]], list[StageEngineInfo], list[str]]:
        full_key = tuple(json.dumps(dump_model(m), sort_keys=True) for m in upstream_mods)
        if reuse_upstream_cache and full_key in stage_prefix_cache:
            c_buf, c_stats, c_engs, c_warns = stage_prefix_cache[full_key]
            return c_buf.copy(), copy.deepcopy(c_stats), copy.deepcopy(c_engs), list(c_warns)

        # Find longest valid cached prefix before the first modified upstream processor
        start_idx = 0
        buf = orig_audio.copy()
        local_stats: list[dict[str, Any]] = []
        local_engines: list[StageEngineInfo] = []
        local_warnings: list[str] = []

        if reuse_upstream_cache:
            for k in range(len(upstream_mods), 0, -1):
                sub_k = full_key[:k]
                if sub_k in stage_prefix_cache:
                    c_buf, c_stats, c_engs, c_warns = stage_prefix_cache[sub_k]
                    buf = c_buf.copy()
                    local_stats = copy.deepcopy(c_stats)
                    local_engines = copy.deepcopy(c_engs)
                    local_warnings = list(c_warns)
                    start_idx = k
                    break

        active_idx = sum(1 for m in upstream_mods[:start_idx] if not m.bypass)
        cur_loud = local_stats[-1]["after"] if local_stats else dict(source_loud)

        last_active_idx = max((i for i, m in enumerate(upstream_mods) if not m.bypass), default=-1)
        for idx_s in range(start_idx, len(upstream_mods)):
            mod = upstream_mods[idx_s]
            if mod.bypass:
                local_engines.append(
                    StageEngineInfo(
                        module=mod.module,
                        bypass=True,
                        requested_engine="Bypassed",
                        effective_engine="Bypassed",
                    )
                )
            else:
                active_idx += 1
                proc = build_processor_for_module(mod, prefer_vst3=prefer_vst3)
                if progress_cb:
                    pct = int(((active_idx - 1) / max(1, total_active_count)) * 65) + 5
                    progress_cb(mod.module, pct, f"Step {active_idx}/{total_active_count}: {mod.module} ({proc.engine_label})")

                req_eng = str(getattr(proc, "requested_engine", proc.engine_label))
                plug_name = getattr(proc, "plugin_name", None)
                raw_plug_path = getattr(proc, "plugin_path", None)
                plug_path = str(raw_plug_path) if raw_plug_path is not None else None
                fb_used = bool(getattr(proc, "fallback_used", False))
                fb_type = str(getattr(proc, "fallback_type", "none"))
                fb_reason = getattr(proc, "fallback_reason", None)

                reg_entry = reg_modules.get(mod.module, {})
                if vst3_crash_recovered and not prefer_vst3 and reg_entry.get("engine") == "vst3_or_fallback":
                    req_eng = "VST3"
                    plug_name = reg_entry.get("preferred_vst3")
                    fb_used = True
                    fb_type = "native_crash"
                    fb_reason = "Previous worker process crashed natively during VST3 execution; recovered via built-in DSP"
                    local_warnings.append(f"{mod.module}: {fb_reason}")
                elif fb_used and fb_reason:
                    local_warnings.append(f"{mod.module}: {fb_reason}")

                before = cur_loud
                try:
                    rendered = proc.process(buf.copy(), sr)
                    if rendered.shape != buf.shape:
                        raise RuntimeError(f"Module {mod.module} changed audio length or channels")
                    if not np.all(np.isfinite(rendered)):
                        raise RuntimeError(f"Module '{mod.module}' produced NaN/Inf audio.")
                    if float(np.max(np.abs(rendered))) > 8.0:
                        raise RuntimeError(f"Module '{mod.module}' exceeded +18 dBFS runaway safety limit.")
                except Exception as exc:
                    if proc.engine_label != "VST3":
                        raise
                    fb_used = True
                    fb_type = "python_exception"
                    fb_reason = f"VST3 failed ({exc}); used built-in fallback"
                    local_warnings.append(f"{mod.module}: {fb_reason}")
                    proc = build_processor_for_module(mod, prefer_vst3=False)
                    rendered = proc.process(buf.copy(), sr)
                    if rendered.shape != buf.shape:
                        raise RuntimeError(f"Module {mod.module} changed audio length or channels")
                    if not np.all(np.isfinite(rendered)):
                        raise RuntimeError(f"Module '{mod.module}' produced NaN/Inf audio.")
                    if float(np.max(np.abs(rendered))) > 8.0:
                        raise RuntimeError(f"Module '{mod.module}' exceeded +18 dBFS runaway safety limit.")

                buf = rendered
                # Full-buffer 4x True Peak is always measured on the final pre-limiter stage; on intermediate
                # stages of long tracks (> 45s), localized peak-window True Peak avoids redundant full-track 4x scans.
                if idx_s < last_active_idx and len(buf) > 45 * sr:
                    spk_i = float(np.max(np.abs(buf)))
                    top_i = int(np.argmax(np.max(np.abs(buf), axis=1)))
                    lo_i = max(0, top_i - 4096)
                    hi_i = min(len(buf), top_i + 4096)
                    est_tp_i = max(spk_i, true_peak_linear(buf[lo_i:hi_i], 4))
                    after = measure_lufs_and_true_peak(buf, sr, known_true_peak_lin=est_tp_i)
                else:
                    after = measure_lufs_and_true_peak(buf, sr)
                cur_loud = after
                local_stats.append(
                    {
                        "stage_index": idx_s,
                        "module": mod.module,
                        "engine": proc.engine_label,
                        "params": dump_model(mod.params),
                        "before": before,
                        "after": after,
                        "stats": _public_limiter_stats(getattr(proc, "stats", {})),
                    }
                )
                local_engines.append(
                    StageEngineInfo(
                        module=mod.module,
                        bypass=False,
                        requested_engine=req_eng,
                        effective_engine=proc.engine_label,
                        plugin_name=plug_name,
                        plugin_path=plug_path,
                        fallback_used=fb_used,
                        fallback_type=fb_type,  # type: ignore[arg-type]
                        fallback_reason=fb_reason,
                    )
                )

            if reuse_upstream_cache:
                stage_prefix_cache[full_key[: idx_s + 1]] = (
                    buf.copy(),
                    copy.deepcopy(local_stats),
                    copy.deepcopy(local_engines),
                    list(local_warnings),
                )

        return buf, local_stats, local_engines, local_warnings

    def _optimize_single_recipe_variant(
        variant_recipe: MasteringRecipe,
        *,
        init_gain_offset_db: float = 0.0,
        init_ceiling_override: Optional[float] = None,
        max_iters_for_variant: int,
        tag_prefix: str = "opt",
        temp_files_acc: list[Path],
    ) -> dict[str, Any]:
        active_mods = [m for m in variant_recipe.chain if not m.bypass]
        total_active = max(1, len(active_mods))
        upstream_all = variant_recipe.chain[:-1]
        limiter_mod = variant_recipe.chain[-1]

        pre_lim_audio, up_stats, proc_engines, up_warns = _render_upstream_chain(upstream_all, total_active)
        proc_engines.append(
            StageEngineInfo(
                module="limiter",
                bypass=False,
                requested_engine="Built-in",
                effective_engine="Built-in",
            )
        )
        pre_lim_loud = dict(up_stats[-1]["after"]) if up_stats else dict(source_loud)
        pre_lim_stereo = _stereo_metrics(pre_lim_audio, sr)

        target_lufs = float(limiter_mod.params.target_lufs)
        req_ceil = float(limiter_mod.params.ceiling_dbtp)
        max_gr_budget = float(limiter_mod.params.max_gr_db)

        eff_max_iters = max(1, min(8, int(max_iters_for_variant))) if optimize else 1
        gain_offset = float(init_gain_offset_db)
        eff_ceil = float(req_ceil if init_ceiling_override is None else init_ceiling_override)

        iter_hist: list[OptimizationIteration] = []
        app_corrs: list[AppliedCorrection] = []
        unres: list[str] = []
        cands: list[_CandidateRecord] = []
        trans_limit_hit = False
        stop_rsn = ""
        is_sil = bool(pre_lim_loud["integrated_lufs"] <= -70.0)

        for it in range(1, eff_max_iters + 1):
            if progress_cb and tag_prefix == "opt":
                pct = 72 + int((it / eff_max_iters) * 18)
                lbl = (
                    f"Step {total_active}/{total_active}: limiter (Built-in)"
                    if it == 1
                    else f"Optimizer pass {it}/{eff_max_iters}: verifying loudness/peaks..."
                )
                progress_cb("limiter", min(90, pct), lbl)

            stem_in = (
                pre_lim_audio.copy()
                if reuse_upstream_cache
                else _render_upstream_chain(upstream_all, total_active)[0]
            )
            pre_tp_lin = (
                float(10.0 ** (float(pre_lim_loud["true_peak_dbtp"]) / 20.0))
                if reuse_upstream_cache and float(pre_lim_loud["true_peak_dbtp"]) > -119.0
                else None
            )
            lim_proc = LimiterProcessor(
                limiter_mod.params,
                gain_offset_db=gain_offset,
                ceiling_override_dbtp=eff_ceil,
                known_input_tp_lin=pre_tp_lin,
            )
            limited = lim_proc.process(stem_in, sr)
            if limited.shape != stem_in.shape:
                raise RuntimeError("Module limiter changed audio length or channels")
            if not np.all(np.isfinite(limited)):
                raise RuntimeError("Module 'limiter' produced NaN/Inf audio.")
            if float(np.max(np.abs(limited))) > 8.0:
                raise RuntimeError("Module 'limiter' exceeded +18 dBFS runaway safety limit.")

            raw_lim_stats = dict(lim_proc.stats)
            gr_100hz = raw_lim_stats.pop("_gr_envelope_100hz", None)
            lim_out_tp_lin = raw_lim_stats.pop("_output_tp_lin", None)
            lim_stats = _public_limiter_stats(raw_lim_stats)

            after_lim_loud = measure_lufs_and_true_peak(limited, sr, known_true_peak_lin=lim_out_tp_lin)

            fd, tmp_name = tempfile.mkstemp(
                dir=str(out_path.parent),
                prefix=f".{out_path.stem}_{tag_prefix}{it}_",
                suffix=out_path.suffix,
            )
            os.close(fd)
            cand_path = Path(tmp_name)
            temp_files_acc.append(cand_path)

            _, export_ver = export_audio_with_report(
                limited,
                sr,
                cand_path,
                variant_recipe.export,
                ceiling_dbtp=eff_ceil,
                known_post_dsp_tp_lin=lim_out_tp_lin,
            )
            if export_ver.export_trim_applied_db < -0.05:
                app_corrs.append(
                    AppliedCorrection(
                        iteration=it,
                        parameter="export.true_peak_trim_db",
                        previous_value=0.0,
                        new_value=round(export_ver.export_trim_applied_db, 3),
                        delta=round(export_ver.export_trim_applied_db, 3),
                        reason=(
                            f"Post-SRC/quantization peak protection trimmed {export_ver.export_trim_applied_db:+.3f} dB "
                            f"to honor {eff_ceil:+.2f} dBTP ceiling."
                        ),
                    )
                )

            if export_ver.verified_audio is not None and export_ver.verified_loudness is not None:
                cand_data = export_ver.verified_audio
                exp_sr = export_ver.sample_rate_hz
                exp_loud = dict(export_ver.verified_loudness)
                export_ver.verified_audio = None  # release reference so candidate record stays lightweight
            else:
                cand_loaded = load_audio(cand_path)
                cand_data = cand_loaded.data
                exp_sr = cand_loaded.sample_rate
                exp_loud = measure_lufs_and_true_peak(cand_data, exp_sr)

            exp_stereo = _stereo_metrics(cand_data, exp_sr)
            exp_spec, exp_diag = _spectrum_and_diagnostics(cand_data, exp_sr)
            exp_transient_db = compute_transient_index_db(cand_data, exp_sr)

            actual_lufs = float(exp_loud["integrated_lufs"])
            actual_tp = float(exp_loud["true_peak_dbtp"])
            lufs_delta = round(actual_lufs - target_lufs, 2)

            lim_max_gr = float(lim_stats.get("max_gain_reduction_db", 0.0))
            lim_p95_gr = float(lim_stats.get("p95_gain_reduction_db", 0.0))
            lim_active = float(lim_stats.get("active_limiting_ratio", 0.0))
            gain_capped = bool(lim_stats.get("gain_capped_by_max_gr", False))

            crest_delta_pre = float(exp_loud["crest_factor_db"]) - float(pre_lim_loud["crest_factor_db"])
            trans_delta_src = exp_transient_db - source_transient_db
            lra_delta_src = float(exp_loud["lra_lu"]) - float(source_loud["lra_lu"])

            notes: list[str] = []
            boost_blocked_reason: Optional[str] = None
            if not is_sil and lufs_delta < -LOUDNESS_TOLERANCE_LU:
                if gain_capped or lim_max_gr >= max_gr_budget - 0.05:
                    boost_blocked_reason = (
                        f"Target loudness {target_lufs:.2f} LUFS could not be reached transparently "
                        f"(achieved {actual_lufs:.2f} LUFS); capped by max_gr_db={max_gr_budget:.2f} dB peak protection."
                    )
                elif lim_p95_gr >= min(max_gr_budget, 4.5) and lim_active >= 0.30:
                    boost_blocked_reason = (
                        f"Target loudness {target_lufs:.2f} LUFS could not be reached transparently "
                        f"(achieved {actual_lufs:.2f} LUFS); sustained limiting reached {lim_p95_gr:.2f} dB (95th-pct)."
                    )
                elif crest_delta_pre <= -4.5:
                    boost_blocked_reason = (
                        f"Target loudness {target_lufs:.2f} LUFS could not be reached transparently "
                        f"(achieved {actual_lufs:.2f} LUFS); halted to prevent excessive crest-factor collapse ({crest_delta_pre:+.2f} dB)."
                    )
                elif trans_delta_src <= -3.5 and lim_max_gr > 1.5:
                    boost_blocked_reason = (
                        f"Target loudness {target_lufs:.2f} LUFS could not be reached transparently "
                        f"(achieved {actual_lufs:.2f} LUFS); halted to preserve transient clarity ({trans_delta_src:+.2f} dB)."
                    )
                elif float(source_loud["lra_lu"]) >= 3.0 and float(exp_loud["lra_lu"]) < 0.55 * float(source_loud["lra_lu"]) and lra_delta_src <= -2.5:
                    boost_blocked_reason = (
                        f"Target loudness {target_lufs:.2f} LUFS could not be reached transparently "
                        f"(achieved {actual_lufs:.2f} LUFS); halted to preserve loudness range ({exp_loud['lra_lu']:.2f} LU)."
                    )
                elif gain_offset >= MAX_GAIN_OFFSET_DB - 1e-4:
                    boost_blocked_reason = (
                        f"Target loudness {target_lufs:.2f} LUFS could not be reached within bounded "
                        f"+{MAX_GAIN_OFFSET_DB:.1f} dB optimizer gain range (achieved {actual_lufs:.2f} LUFS)."
                    )

            pcm_settled = (
                not optimize
                or is_sil
                or abs(lufs_delta) <= LOUDNESS_TOLERANCE_LU
                or boost_blocked_reason is not None
                or it == eff_max_iters
                or eff_ceil < req_ceil - 1e-4
            )

            codec_res: Optional[CodecCheckResult] = None
            codec_overshoot_db = 0.0
            worst_codec_tp: Optional[float] = None
            if run_codec_sim and pcm_settled:
                codec_res = codec_sim.run_codec_simulation(cand_path)
                if codec_res.status == "WARN":
                    measured_peaks = [v for v in (codec_res.aac_256k_dbtp, codec_res.mp3_320k_dbtp) if v is not None]
                    if measured_peaks:
                        worst_codec_tp = max(measured_peaks)
                        codec_overshoot_db = max(0.0, worst_codec_tp - float(codec_res.threshold_dbtp))
                        if codec_overshoot_db > 0.0:
                            notes.append(
                                f"Post-codec True Peak {worst_codec_tp:+.2f} dBTP exceeded {codec_res.threshold_dbtp:+.1f} dBTP."
                            )

            codec_policy_mode = str(getattr(variant_recipe, "codec_policy", "advisory"))
            codec_required = codec_policy_mode == "required"

            tp_safe = bool(
                export_ver.all_finite
                and actual_tp <= req_ceil + 0.02
                and actual_tp <= eff_ceil + 0.02
            )
            unexpected_clip = bool(eff_ceil <= -0.1 and exp_diag.hard_clipped_samples > 0)
            gr_within_policy = bool(lim_max_gr <= max_gr_budget + 0.35)
            codec_policy_ok = True
            if codec_required and codec_res is not None:
                if codec_res.status == "WARN":
                    codec_policy_ok = False
                    notes.append("Candidate rejected: mandatory codec compliance failed (post-codec peak overshoot).")
                elif codec_res.status == "SKIPPED":
                    codec_policy_ok = False
                    notes.append("Candidate rejected: mandatory codec verification was SKIPPED.")
            valid = bool(tp_safe and not unexpected_clip and gr_within_policy and codec_policy_ok)

            tp_excess = max(0.0, actual_tp - eff_ceil) + max(0.0, actual_tp - req_ceil)
            dyn_excess = max(0.0, lim_max_gr - max_gr_budget) + max(0.0, -4.5 - crest_delta_pre)
            lufs_err = 0.0 if is_sil else abs(actual_lufs - target_lufs)
            codec_unverified_tiebreak = 0.05 if (run_codec_sim and codec_res is None) else 0.0
            score = round(
                200.0 * tp_excess
                + 50.0 * codec_overshoot_db
                + 20.0 * dyn_excess
                + lufs_err
                + codec_unverified_tiebreak,
                4,
            )

            if boost_blocked_reason:
                notes.append(boost_blocked_reason)
            if abs(lufs_delta) <= LOUDNESS_TOLERANCE_LU and not is_sil:
                notes.append(f"Loudness within +/-{LOUDNESS_TOLERANCE_LU:.2f} LU target window.")
            if not valid:
                notes.append("Candidate rejected by hard safety constraint (True-Peak ceiling, clipping, or GR budget).")

            iter_hist.append(
                OptimizationIteration(
                    iteration=it,
                    gain_offset_db=round(gain_offset, 3),
                    effective_ceiling_dbtp=round(eff_ceil, 3),
                    actual_lufs=actual_lufs,
                    lufs_delta_lu=lufs_delta,
                    post_dsp_true_peak_dbtp=export_ver.post_dsp_true_peak_dbtp,
                    post_src_true_peak_dbtp=export_ver.post_src_true_peak_dbtp,
                    exported_true_peak_dbtp=actual_tp,
                    limiter_max_gr_db=round(lim_max_gr, 2),
                    crest_factor_db=float(exp_loud["crest_factor_db"]),
                    lra_lu=float(exp_loud["lra_lu"]),
                    codec_status=codec_res.status if codec_res is not None else "NOT_RUN",
                    aac_256k_dbtp=codec_res.aac_256k_dbtp if codec_res is not None else None,
                    mp3_320k_dbtp=codec_res.mp3_320k_dbtp if codec_res is not None else None,
                    valid=valid,
                    score=score,
                    evaluation_notes=notes,
                )
            )
            cands.append(
                _CandidateRecord(
                    iteration=it,
                    cand_path=cand_path,
                    gain_offset_db=gain_offset,
                    effective_ceiling_dbtp=eff_ceil,
                    limiter_stats=lim_stats,
                    limiter_gr_100hz=gr_100hz,
                    after_limiter_loud=after_lim_loud,
                    export_ver=export_ver,
                    exported_loud=exp_loud,
                    exported_stereo=exp_stereo,
                    exported_spec=exp_spec,
                    exported_diag=exp_diag,
                    exported_transient_db=exp_transient_db,
                    codec_check=codec_res,
                    valid=valid,
                    score=score,
                    notes=notes,
                )
            )

            if not optimize:
                stop_rsn = "Optimization disabled; single-pass render verified."
                break
            if is_sil:
                stop_rsn = (
                    f"SILENT_SOURCE: Source audio is below loudness gating floor ({FLOOR:.1f} / -70.0 LUFS); "
                    "skipped loudness boost to avoid amplifying silence."
                )
                break

            if actual_tp > eff_ceil + 0.02 or actual_tp > req_ceil + 0.02:
                if it < eff_max_iters and eff_ceil > MIN_CEILING_DBTP + 1e-4:
                    ref_c = min(eff_ceil, req_ceil)
                    step = max(0.10, round((actual_tp - ref_c) + 0.08, 2))
                    next_ceil = max(MIN_CEILING_DBTP, round(ref_c - step, 2))
                    app_corrs.append(
                        AppliedCorrection(
                            iteration=it,
                            parameter="limiter.ceiling_dbtp",
                            previous_value=round(eff_ceil, 3),
                            new_value=next_ceil,
                            delta=round(next_ceil - eff_ceil, 3),
                            reason=f"Exported True Peak ({actual_tp:+.2f} dBTP) exceeded ceiling ({ref_c:+.2f} dBTP); lowered ceiling.",
                        )
                    )
                    eff_ceil = next_ceil
                    continue

            if codec_overshoot_db > 0.0 and worst_codec_tp is not None and codec_res is not None:
                if it < eff_max_iters and eff_ceil > MIN_CEILING_DBTP + 1e-4:
                    step = max(0.25, min(1.50, round(codec_overshoot_db + 0.20, 2)))
                    next_ceil = max(MIN_CEILING_DBTP, round(eff_ceil - step, 2))
                    if next_ceil < eff_ceil - 1e-4:
                        app_corrs.append(
                            AppliedCorrection(
                                iteration=it,
                                parameter="limiter.ceiling_dbtp",
                                previous_value=round(eff_ceil, 3),
                                new_value=next_ceil,
                                delta=round(next_ceil - eff_ceil, 3),
                                reason=(
                                    f"Post-codec True Peak ({worst_codec_tp:+.2f} dBTP) exceeded "
                                    f"{codec_res.threshold_dbtp:+.1f} dBTP; lowered ceiling conservatively by {step:.2f} dB."
                                ),
                            )
                        )
                        eff_ceil = next_ceil
                        continue
                if eff_ceil <= MIN_CEILING_DBTP + 1e-4:
                    stop_rsn = (
                        f"Minimum ceiling ({MIN_CEILING_DBTP:.1f} dBTP) reached while correcting "
                        f"post-codec True Peak ({worst_codec_tp:+.2f} dBTP)."
                    )
                    unres.append(stop_rsn)
                    break

            if abs(lufs_delta) <= LOUDNESS_TOLERANCE_LU and valid and codec_overshoot_db == 0.0:
                if run_codec_sim and codec_res is None:
                    codec_res = codec_sim.run_codec_simulation(cand_path)
                    cands[-1].codec_check = codec_res
                    iter_hist[-1].codec_status = codec_res.status
                    iter_hist[-1].aac_256k_dbtp = codec_res.aac_256k_dbtp
                    iter_hist[-1].mp3_320k_dbtp = codec_res.mp3_320k_dbtp
                    if codec_res.status == "WARN":
                        measured_peaks = [v for v in (codec_res.aac_256k_dbtp, codec_res.mp3_320k_dbtp) if v is not None]
                        if measured_peaks and max(measured_peaks) > float(codec_res.threshold_dbtp):
                            worst_codec_tp = max(measured_peaks)
                            codec_overshoot_db = worst_codec_tp - float(codec_res.threshold_dbtp)
                            cands[-1].score = round(cands[-1].score + 50.0 * codec_overshoot_db, 4)
                            iter_hist[-1].score = cands[-1].score
                            if it < eff_max_iters and eff_ceil > MIN_CEILING_DBTP + 1e-4:
                                step = max(0.25, min(1.50, round(codec_overshoot_db + 0.20, 2)))
                                next_ceil = max(MIN_CEILING_DBTP, round(eff_ceil - step, 2))
                                app_corrs.append(
                                    AppliedCorrection(
                                        iteration=it,
                                        parameter="limiter.ceiling_dbtp",
                                        previous_value=round(eff_ceil, 3),
                                        new_value=next_ceil,
                                        delta=round(next_ceil - eff_ceil, 3),
                                        reason=(
                                            f"Post-codec True Peak ({worst_codec_tp:+.2f} dBTP) exceeded "
                                            f"{codec_res.threshold_dbtp:+.1f} dBTP; lowered ceiling conservatively."
                                        ),
                                    )
                                )
                                eff_ceil = next_ceil
                                continue
                if codec_overshoot_db == 0.0:
                    stop_rsn = (
                        f"Converged within +/-{LOUDNESS_TOLERANCE_LU:.2f} LU of target ({target_lufs:.2f} LUFS) "
                        f"with verified {eff_ceil:+.2f} dBTP ceiling."
                    )
                    break

            if lufs_delta < -LOUDNESS_TOLERANCE_LU:
                if boost_blocked_reason is not None:
                    trans_limit_hit = True
                    stop_rsn = boost_blocked_reason
                    unres.append(boost_blocked_reason)
                    break

                if len(cands) >= 2:
                    prev = cands[-2]
                    if (
                        gain_offset > prev.gain_offset_db + 0.05
                        and abs(eff_ceil - prev.effective_ceiling_dbtp) < 1e-4
                        and (actual_lufs - float(prev.exported_loud["integrated_lufs"])) < 0.03
                    ):
                        trans_limit_hit = True
                        stop_rsn = (
                            f"Target loudness {target_lufs:.2f} LUFS could not be reached transparently "
                            f"(achieved {actual_lufs:.2f} LUFS); additional limiter drive yielded < 0.03 LU gain."
                        )
                        unres.append(stop_rsn)
                        break

                req_gain = float(lim_stats.get("requested_gain_db", 0.0))
                inp_gain = float(lim_stats.get("input_gain_db", 0.0))
                rem_gr = max(0.0, max_gr_budget - lim_max_gr)
                comp_factor = 1.08 if (0.05 < lim_active < 0.30) else 1.0
                desired_step = min(3.0, -lufs_delta * comp_factor)
                if req_gain > inp_gain + 1e-6:
                    desired_step = 0.0
                elif rem_gr < desired_step and lim_max_gr > 0.2:
                    desired_step = min(desired_step, rem_gr + 0.15)

                next_offset = float(np.clip(round(gain_offset + desired_step, 3), MIN_GAIN_OFFSET_DB, MAX_GAIN_OFFSET_DB))
                if next_offset - gain_offset < 0.03:
                    trans_limit_hit = True
                    stop_rsn = (
                        f"Target loudness {target_lufs:.2f} LUFS could not be reached transparently "
                        f"(achieved {actual_lufs:.2f} LUFS); reached transparent gain/GR limit."
                    )
                    unres.append(stop_rsn)
                    break

                if it < eff_max_iters:
                    app_corrs.append(
                        AppliedCorrection(
                            iteration=it,
                            parameter="limiter.gain_offset_db",
                            previous_value=round(gain_offset, 3),
                            new_value=next_offset,
                            delta=round(next_offset - gain_offset, 3),
                            reason=(
                                f"Rendered loudness ({actual_lufs:.2f} LUFS) missed target ({target_lufs:.2f} LUFS) "
                                f"by {lufs_delta:+.2f} LU; applied bounded limiter gain trim."
                            ),
                        )
                    )
                    gain_offset = next_offset
                    continue
            elif lufs_delta > LOUDNESS_TOLERANCE_LU:
                cut_step = min(6.0, 0.95 * lufs_delta)
                next_offset = float(np.clip(round(gain_offset - cut_step, 3), MIN_GAIN_OFFSET_DB, MAX_GAIN_OFFSET_DB))
                if abs(next_offset - gain_offset) < 0.03:
                    stop_rsn = "Reached minimum gain trim step resolution."
                    break
                if it < eff_max_iters:
                    app_corrs.append(
                        AppliedCorrection(
                            iteration=it,
                            parameter="limiter.gain_offset_db",
                            previous_value=round(gain_offset, 3),
                            new_value=next_offset,
                            delta=round(next_offset - gain_offset, 3),
                            reason=(
                                f"Rendered loudness ({actual_lufs:.2f} LUFS) exceeded target ({target_lufs:.2f} LUFS) "
                                f"by {lufs_delta:+.2f} LU; reduced limiter drive."
                            ),
                        )
                    )
                    gain_offset = next_offset
                    continue

            if it == eff_max_iters:
                stop_rsn = f"Reached maximum optimization iterations ({eff_max_iters}); retained best valid candidate."
                if abs(lufs_delta) > LOUDNESS_TOLERANCE_LU:
                    unres.append(
                        f"Loudness remained {lufs_delta:+.2f} LU from target ({actual_lufs:.2f} vs {target_lufs:.2f} LUFS) "
                        f"after {eff_max_iters} iterations."
                    )

        valid_cands = [c for c in cands if c.valid]
        best_cand = min(valid_cands, key=lambda c: c.score) if valid_cands else None
        if best_cand is not None and run_codec_sim and best_cand.codec_check is None:
            best_cand.codec_check = codec_sim.run_codec_simulation(best_cand.cand_path)
            for hist in iter_hist:
                if hist.iteration == best_cand.iteration:
                    hist.codec_status = best_cand.codec_check.status
                    hist.aac_256k_dbtp = best_cand.codec_check.aac_256k_dbtp
                    hist.mp3_320k_dbtp = best_cand.codec_check.mp3_320k_dbtp

        return {
            "recipe": variant_recipe,
            "upstream_stage_stats": up_stats,
            "processing_engines": proc_engines,
            "upstream_warnings": up_warns,
            "pre_limiter_loud": pre_lim_loud,
            "pre_limiter_stereo": pre_lim_stereo,
            "target_lufs": target_lufs,
            "requested_ceiling_dbtp": req_ceil,
            "max_gr_budget_db": max_gr_budget,
            "effective_max_iters": eff_max_iters,
            "iteration_history": iter_hist,
            "applied_corrections": app_corrs,
            "unresolved_issues": unres,
            "candidates": cands,
            "best": best_cand,
            "transparent_limit_reached": trans_limit_hit,
            "stop_reason": stop_rsn,
            "is_silent": is_sil,
        }

    temp_files: list[Path] = []
    backup_existing: Optional[Path] = None
    perceptual_opt_summary: Optional[PerceptualOptimizationSummary] = None

    try:
        baseline_run = _optimize_single_recipe_variant(
            work_recipe,
            max_iters_for_variant=max_iterations,
            tag_prefix="opt",
            temp_files_acc=temp_files,
        )
        chosen_run = baseline_run

        po_cfg = work_recipe.perceptual_optimization
        if po_cfg is not None and po_cfg.enabled and not baseline_run["is_silent"]:
            specs = _generate_authorized_perceptual_specs(work_recipe, po_cfg)
            perc_records: list[PerceptualCandidateRecord] = []
            run_by_id: dict[str, dict[str, Any]] = {"baseline": baseline_run}

            for c_id, c_desc, c_rec, c_over, c_goff, c_ceil in specs[1:]:
                run_by_id[c_id] = _optimize_single_recipe_variant(
                    c_rec,
                    init_gain_offset_db=c_goff,
                    init_ceiling_override=c_ceil,
                    max_iters_for_variant=min(max_iterations, 3),
                    tag_prefix=f"{c_id}_",
                    temp_files_acc=temp_files,
                )

            src_contrast_lu = (
                max(s.loudness_lufs for s in source_sections if not s.is_silent)
                - min(s.loudness_lufs for s in source_sections if not s.is_silent)
                if len([s for s in source_sections if not s.is_silent]) >= 2
                else 0.0
            )

            for c_id, c_desc, _c_rec, c_over, _g, _c in specs:
                r_info = run_by_id[c_id]
                b_cand: Optional[_CandidateRecord] = r_info["best"]
                if b_cand is None:
                    perc_records.append(
                        PerceptualCandidateRecord(
                            candidate_id=c_id,
                            description=c_desc,
                            parameter_overrides=c_over,
                            accepted_hard_constraints=False,
                            rejection_reasons=["Failed hard True-Peak, clipping, finiteness, or max_gr_db acceptance gate."],
                        )
                    )
                    continue

                codec_failed = bool(b_cand.codec_check is not None and b_cand.codec_check.status == "WARN")
                if codec_failed:
                    perc_records.append(
                        PerceptualCandidateRecord(
                            candidate_id=c_id,
                            description=c_desc,
                            parameter_overrides=c_over,
                            accepted_hard_constraints=False,
                            rejection_reasons=["Post-codec True Peak exceeded threshold."],
                            actual_lufs=float(b_cand.exported_loud["integrated_lufs"]),
                            exported_true_peak_dbtp=float(b_cand.exported_loud["true_peak_dbtp"]),
                            limiter_max_gr_db=round(float(b_cand.limiter_stats.get("max_gain_reduction_db", 0.0)), 2),
                        )
                    )
                    continue

                c_loaded = load_audio(b_cand.cand_path)
                c_psy = compute_psychoacoustic_analysis(
                    c_loaded.data, c_loaded.sample_rate, integrated_lufs=b_cand.exported_loud["integrated_lufs"]
                )
                c_spec_i = compute_spectral_intelligence(c_loaded.data, c_loaded.sample_rate)
                c_mask = compute_auditory_masking_intelligence(
                    c_loaded.data,
                    c_loaded.sample_rate,
                    psycho=c_psy,
                    spectrum_8=b_cand.exported_spec,
                    spectral=c_spec_i,
                    sections=source_sections,
                )
                c_sec_qc = evaluate_section_qc(
                    orig_audio, sr, c_loaded.data, c_loaded.sample_rate, source_sections=source_sections
                )

                lufs_err_lu = round(abs(float(b_cand.exported_loud["integrated_lufs"]) - r_info["target_lufs"]), 3)
                trans_loss = round(max(0.0, source_transient_db - b_cand.exported_transient_db), 3)
                mask_burden = round(max(0.0, 4.0 - c_mask.perceptual_clarity_index_db), 3)
                glare_strain = round(
                    max(0.0, -c_psy.perceptual_warmth_to_glare_db - 2.0)
                    + max(0.0, float(b_cand.limiter_stats.get("p95_gain_reduction_db", 0.0)) - 2.0),
                    3,
                )
                contrast_loss = round(max(0.0, src_contrast_lu - c_sec_qc.master_contrast_lu), 3)

                perc_records.append(
                    PerceptualCandidateRecord(
                        candidate_id=c_id,
                        description=c_desc,
                        parameter_overrides=c_over,
                        accepted_hard_constraints=True,
                        objectives={
                            "loudness_error_lu": lufs_err_lu,
                            "transient_loss_db": trans_loss,
                            "masking_crowding_db": mask_burden,
                            "glare_and_limiting_strain_db": glare_strain,
                            "section_contrast_loss_lu": contrast_loss,
                        },
                        actual_lufs=float(b_cand.exported_loud["integrated_lufs"]),
                        exported_true_peak_dbtp=float(b_cand.exported_loud["true_peak_dbtp"]),
                        limiter_max_gr_db=round(float(b_cand.limiter_stats.get("max_gain_reduction_db", 0.0)), 2),
                    )
                )

            frontier_ids = _compute_pareto_frontier(perc_records)
            base_rec = next((r for r in perc_records if r.candidate_id == "baseline"), None)
            selected_id = "baseline"
            improved = False
            rationale = "Retained baseline candidate."

            if base_rec is not None and base_rec.accepted_hard_constraints:
                best_gain = 0.0
                for cand_r in perc_records:
                    if cand_r.candidate_id == "baseline" or not cand_r.accepted_hard_constraints or not cand_r.is_pareto_optimal:
                        continue
                    # Must not degrade loudness target accuracy (>0.12 LU) or any perceptual objective (>0.20)
                    if cand_r.objectives["loudness_error_lu"] > base_rec.objectives["loudness_error_lu"] + 0.12:
                        continue
                    perc_keys = ("transient_loss_db", "masking_crowding_db", "glare_and_limiting_strain_db", "section_contrast_loss_lu")
                    if any(cand_r.objectives[k] > base_rec.objectives[k] + 0.20 for k in perc_keys):
                        continue
                    perceptual_improvement = sum(base_rec.objectives[k] - cand_r.objectives[k] for k in perc_keys)
                    max_single_imp = max(base_rec.objectives[k] - cand_r.objectives[k] for k in perc_keys)
                    if max_single_imp >= 0.20 and perceptual_improvement > best_gain:
                        best_gain = perceptual_improvement
                        selected_id = cand_r.candidate_id
                        improved = True
                        rationale = (
                            f"Selected Pareto-optimal authorized candidate '{cand_r.candidate_id}' "
                            f"({cand_r.description}) for +{perceptual_improvement:.2f} cumulative perceptual margin "
                            "without loudness or True-Peak regression."
                        )
                if not improved:
                    rationale = (
                        f"Evaluated {len(perc_records)} candidate(s); no authorized variation achieved >=0.20 dB/LU "
                        "perceptual gain without trade-off regression, so baseline was honestly retained."
                    )
            else:
                # Baseline failed hard constraints; pick first valid Pareto candidate if any exists
                alt_valid = next((r for r in perc_records if r.accepted_hard_constraints and r.is_pareto_optimal), None)
                if alt_valid is not None:
                    selected_id = alt_valid.candidate_id
                    improved = True
                    rationale = f"Baseline failed hard acceptance constraints; selected valid candidate '{selected_id}'."
                else:
                    rationale = "No evaluated perceptual candidate satisfied hard acceptance constraints."

            chosen_run = run_by_id[selected_id]
            perceptual_opt_summary = PerceptualOptimizationSummary(
                enabled=True,
                authorized_parameters=list(po_cfg.authorized_parameters),
                candidates_evaluated=len(perc_records),
                pareto_frontier_ids=frontier_ids,
                selected_candidate_id=selected_id,
                improved_over_baseline=improved,
                selection_rationale=rationale,
                candidates=perc_records,
            )

        candidates = chosen_run["candidates"]
        if not candidates:
            raise RuntimeError("Optimization failed to produce any candidate audio.")

        best: Optional[_CandidateRecord] = chosen_run["best"]
        if best is None:
            raise RuntimeError(
                "All candidate renders failed hard safety acceptance constraints "
                "(True-Peak ceiling, finiteness, clipping, or gain-reduction budget); "
                "refusing to overwrite output."
            )

        selected_recipe: MasteringRecipe = chosen_run["recipe"]
        upstream_stage_stats = chosen_run["upstream_stage_stats"]
        processing_engines = chosen_run["processing_engines"]
        render_warnings.extend(chosen_run["upstream_warnings"])
        pre_limiter_loud = chosen_run["pre_limiter_loud"]
        pre_limiter_stereo = chosen_run["pre_limiter_stereo"]
        target_lufs = chosen_run["target_lufs"]
        requested_ceiling_dbtp = chosen_run["requested_ceiling_dbtp"]
        max_gr_budget_db = chosen_run["max_gr_budget_db"]
        effective_max_iters = chosen_run["effective_max_iters"]
        iteration_history = chosen_run["iteration_history"]
        applied_corrections = chosen_run["applied_corrections"]
        unresolved_issues = chosen_run["unresolved_issues"]
        transparent_limit_reached = chosen_run["transparent_limit_reached"]
        stop_reason = chosen_run["stop_reason"]
        is_silent = chosen_run["is_silent"]

        if progress_cb:
            progress_cb("export", 92, "Finalizing and independently verifying master audio...")

        if out_path.is_file():
            fd_b, bak_name = tempfile.mkstemp(
                dir=str(out_path.parent),
                prefix=f".{out_path.stem}_prevbak_",
                suffix=out_path.suffix,
            )
            os.close(fd_b)
            backup_existing = Path(bak_name)
            shutil.copy2(str(out_path), str(backup_existing))

        os.replace(str(best.cand_path), str(out_path))
        temp_files = [p for p in temp_files if p != best.cand_path]

        reverified_loaded = load_audio(out_path)
        reverified_finite = bool(np.isfinite(reverified_loaded.data).all())
        reverified_spk_lin = float(np.max(np.abs(reverified_loaded.data))) if len(reverified_loaded.data) else 0.0
        reverified_spk_dbfs = round(float(_lin_to_db(reverified_spk_lin)), 2) if reverified_spk_lin > 1e-12 else FLOOR
        # `out_path` was promoted via atomic `os.replace` from already-verified `best.cand_path`: if sample count and
        # sample peak match identically, reuse verified True Peak; otherwise perform full 4x True-Peak rescan.
        if (
            reverified_finite
            and len(reverified_loaded.data) == int(round(best.export_ver.sample_rate_hz * fingerprint.duration_sec))
            and reverified_spk_dbfs == float(best.exported_loud["sample_peak_dbfs"])
        ):
            reverified_tp_dbtp = float(best.exported_loud["true_peak_dbtp"])
        else:
            reverified_tp_lin = true_peak_linear(reverified_loaded.data, 4)
            reverified_tp_dbtp = round(float(_lin_to_db(reverified_tp_lin)), 2)
        reverified_clipped = int(np.sum(np.abs(reverified_loaded.data) >= 0.9999))

        if (
            not reverified_finite
            or reverified_tp_dbtp > requested_ceiling_dbtp + 0.03
            or (best.effective_ceiling_dbtp <= -0.1 and reverified_clipped > 0)
        ):
            if backup_existing is not None and backup_existing.is_file():
                os.replace(str(backup_existing), str(out_path))
                backup_existing = None
            else:
                out_path.unlink(missing_ok=True)
            raise RuntimeError(
                f"Final post-promotion verification failed (TP={reverified_tp_dbtp:+.2f} dBTP, "
                f"ceiling={requested_ceiling_dbtp:+.2f} dBTP); rolled back output."
            )

        if backup_existing is not None:
            backup_existing.unlink(missing_ok=True)
            backup_existing = None
    except Exception:
        if backup_existing is not None and backup_existing.is_file():
            os.replace(str(backup_existing), str(out_path))
        raise
    finally:
        if backup_existing is not None:
            backup_existing.unlink(missing_ok=True)
        for tmp in temp_files:
            tmp.unlink(missing_ok=True)

    section_qc = evaluate_section_qc(
        orig_audio,
        sr,
        reverified_loaded.data,
        reverified_loaded.sample_rate,
        source_sections=source_sections,
        limiter_gr_db_series=best.limiter_gr_100hz,
        limiter_series_sr=100,
        source_track_lufs=float(source_loud["integrated_lufs"]),
        source_spec_rel=source_spec_dict,
    )

    limiter_mod = selected_recipe.chain[-1]
    eff_limiter_params = dump_model(limiter_mod.params)
    eff_limiter_params["ceiling_dbtp"] = round(best.effective_ceiling_dbtp, 3)
    stage_stats = list(upstream_stage_stats) + [
        {
            "module": "limiter",
            "engine": "Built-in",
            "params": eff_limiter_params,
            "before": pre_limiter_loud,
            "after": best.after_limiter_loud,
            "stats": best.limiter_stats,
        }
    ]

    effective_recipe_dict = copy.deepcopy(dump_model(selected_recipe))
    if effective_recipe_dict.get("chain"):
        effective_recipe_dict["chain"][-1]["params"]["ceiling_dbtp"] = round(best.effective_ceiling_dbtp, 3)

    best_lufs = float(best.exported_loud["integrated_lufs"])
    best_tp = reverified_tp_dbtp
    best_lufs_delta = round(best_lufs - target_lufs, 2)

    loudness_target_reached = bool(not is_silent and abs(best_lufs_delta) <= LOUDNESS_TOLERANCE_LU)

    codec_policy_mode = str(getattr(selected_recipe, "codec_policy", "advisory"))
    # Independently verify the selected final delivery file when codec simulation is enabled
    final_codec_check = best.codec_check
    if run_codec_sim:
        try:
            final_codec_check = codec_sim.run_codec_simulation(out_path)
        except Exception:
            pass

    codec_status_str: str = final_codec_check.status if final_codec_check is not None else "NOT_RUN"
    codec_verified = bool(codec_status_str == "PASS")
    if codec_policy_mode == "required":
        codec_safe = bool(codec_status_str == "PASS")
    else:
        codec_safe = bool(codec_status_str == "PASS") if codec_status_str in ("PASS", "WARN") else True

    tp_safe_final = bool(
        reverified_finite
        and best_tp <= requested_ceiling_dbtp + 0.02
        and best_tp <= best.effective_ceiling_dbtp + 0.02
    )

    converged_final = bool(
        optimize
        and not is_silent
        and tp_safe_final
        and loudness_target_reached
        and codec_status_str != "WARN"
        and (codec_status_str == "PASS" if codec_policy_mode == "required" else True)
    )
    if not stop_reason:
        stop_reason = (
            f"Selected iteration {best.iteration}/{len(iteration_history)} "
            f"(converged={converged_final}, codec={codec_status_str})."
        )

    qc_warnings: list[str] = []
    status = "PASS"

    if not reverified_finite or best_tp > requested_ceiling_dbtp + 0.15:
        status = "FAIL"
        qc_warnings.append(f"True Peak {best_tp} dBTP exceeded requested ceiling {requested_ceiling_dbtp} dBTP.")
    if not is_silent and abs(best_lufs_delta) > 1.2:
        status = "FAIL" if status == "FAIL" else "WARN"
        qc_warnings.append(f"Integrated LUFS {best_lufs} missed target {target_lufs} by {best_lufs_delta:+.2f} LU.")
    if final_codec_check is not None and final_codec_check.status == "WARN":
        status = "FAIL" if codec_policy_mode == "required" or status == "FAIL" else "WARN"
        qc_warnings.append(
            f"AAC/MP3 Codec Check WARN (AAC 256k: {final_codec_check.aac_256k_dbtp} dBTP, "
            f"MP3 320k: {final_codec_check.mp3_320k_dbtp} dBTP)."
        )
    elif codec_policy_mode == "required" and codec_status_str in ("SKIPPED", "NOT_RUN"):
        status = "FAIL"
        qc_warnings.append(
            f"Mandatory codec verification did not pass (status={codec_status_str}); cannot certify codec compliance."
        )
    for issue in unresolved_issues:
        if issue not in qc_warnings:
            qc_warnings.append(issue)
    qc_warnings.extend(render_warnings)
    if (render_warnings or unresolved_issues) and status == "PASS":
        status = "WARN"

    master_spec_dict = dump_model(best.exported_spec)
    dyn_report = _evaluate_dynamics_and_artifacts(
        source_loud=source_loud,
        source_spec_dict=source_spec_dict,
        source_diag_clipped=source_diag.hard_clipped_samples,
        source_transient_db=source_transient_db,
        pre_limiter_loud=pre_limiter_loud,
        master_loud=best.exported_loud,
        master_stereo=best.exported_stereo,
        master_spec_dict=master_spec_dict,
        master_diag_clipped=reverified_clipped,
        master_transient_db=best.exported_transient_db,
        limiter_stats=best.limiter_stats,
        max_gr_budget_db=max_gr_budget_db,
        effective_ceiling_dbtp=best.effective_ceiling_dbtp,
        all_finite=reverified_finite,
        target_lufs=target_lufs,
        loudness_target_reached=loudness_target_reached,
        transparent_limit_reached=transparent_limit_reached,
        codec_check=final_codec_check,
    )

    before_after = BeforeAfterComparison(
        source={
            "loudness": source_loud,
            "stereo": dump_model(source_stereo),
            "spectrum_db_rel_mean": source_spec_dict,
            "diagnostics": dump_model(source_diag),
        },
        pre_limiter={
            "loudness": pre_limiter_loud,
            "stereo": dump_model(pre_limiter_stereo),
        },
        master={
            "loudness": best.exported_loud,
            "stereo": dump_model(best.exported_stereo),
            "spectrum_db_rel_mean": master_spec_dict,
            "diagnostics": dump_model(best.exported_diag),
        },
        deltas={
            "integrated_lufs_lu": round(best_lufs - float(source_loud["integrated_lufs"]), 2),
            "true_peak_db": round(best_tp - float(source_loud["true_peak_dbtp"]), 2),
            "crest_factor_db": round(float(best.exported_loud["crest_factor_db"]) - float(source_loud["crest_factor_db"]), 2),
            "lra_lu": round(float(best.exported_loud["lra_lu"]) - float(source_loud["lra_lu"]), 2),
            "phase_correlation_avg": round(
                float(best.exported_stereo.phase_correlation_avg) - float(source_stereo.phase_correlation_avg), 3
            ),
            "mono_sum_loss_db": round(
                float(best.exported_stereo.mono_sum_loss_db) - float(source_stereo.mono_sum_loss_db), 2
            ),
        },
    )

    opt_summary = OptimizationSummary(
        enabled=bool(optimize),
        converged=converged_final,
        loudness_target_reached=loudness_target_reached,
        transparent_limit_reached=bool(transparent_limit_reached),
        true_peak_safe=tp_safe_final,
        codec_safe=codec_safe,
        codec_verified=codec_verified,
        codec_policy=codec_policy_mode,
        codec_status=codec_status_str,  # type: ignore[arg-type]
        iterations_run=len(iteration_history),
        max_iterations=effective_max_iters,
        selected_iteration=best.iteration,
        stop_reason=stop_reason,
        applied_gain_offset_db=round(best.gain_offset_db, 3),
        requested_ceiling_dbtp=requested_ceiling_dbtp,
        effective_ceiling_dbtp=round(best.effective_ceiling_dbtp, 3),
        iteration_history=iteration_history,
        applied_corrections=applied_corrections,
        correction_reasons=[c.reason for c in applied_corrections],
        unresolved_issues=unresolved_issues,
        perceptual_optimization=perceptual_opt_summary,
    )

    final_ver = FinalVerificationReport(
        verified=bool(tp_safe_final and not dyn_report.unexpected_clipping),
        independently_reverified=True,
        all_finite=reverified_finite,
        no_unexpected_clipping=not dyn_report.unexpected_clipping,
        requested_ceiling_dbtp=requested_ceiling_dbtp,
        effective_ceiling_dbtp=round(best.effective_ceiling_dbtp, 3),
        post_dsp_true_peak_dbtp=best.export_ver.post_dsp_true_peak_dbtp,
        post_src_true_peak_dbtp=best.export_ver.post_src_true_peak_dbtp,
        exported_true_peak_dbtp=best_tp,
        exported_sample_peak_dbfs=reverified_spk_dbfs,
        ceiling_headroom_db=round(best.effective_ceiling_dbtp - best_tp, 2),
        export_trim_applied_db=best.export_ver.export_trim_applied_db,
        sample_rate_hz=reverified_loaded.sample_rate,
        bit_depth=best.export_ver.bit_depth,
        codec_verification_status=codec_status_str,  # type: ignore[arg-type]
    )

    effective_params = {
        "target_lufs": target_lufs,
        "requested_ceiling_dbtp": requested_ceiling_dbtp,
        "effective_ceiling_dbtp": round(best.effective_ceiling_dbtp, 3),
        "limiter_gain_offset_db": round(best.gain_offset_db, 3),
        "limiter_input_gain_db": round(float(best.limiter_stats.get("input_gain_db", 0.0)), 3),
        "limiter_max_gr_budget_db": max_gr_budget_db,
        "export_trim_applied_db": best.export_ver.export_trim_applied_db,
        "sample_rate_hz": reverified_loaded.sample_rate,
        "bit_depth": best.export_ver.bit_depth,
        "dither": selected_recipe.export.dither,
        "active_chain": [
            {"module": e.module, "engine": e.effective_engine, "plugin": e.plugin_name}
            for e in processing_engines
            if not e.bypass
        ],
    }

    # Build Phase O Mastering Quality Passport (`passport.v1`)
    out_fp = compute_source_fingerprint(
        out_path, reverified_loaded.data, reverified_loaded.sample_rate, reverified_loaded.channels
    )
    mst_sr = reverified_loaded.sample_rate
    mst_loud_model = LoudnessMetrics(**best.exported_loud)
    mst_kw_arr = _k_weight(reverified_loaded.data, mst_sr)
    mst_kw_power = np.sum(mst_kw_arr * mst_kw_arr, axis=1)
    del mst_kw_arr
    mst_loud_dist = compute_loudness_distribution(
        reverified_loaded.data, mst_sr, best.exported_loud, precomputed_kw_power=mst_kw_power
    )
    del mst_kw_power
    mst_bc = compute_band_crest_factors(reverified_loaded.data, mst_sr)
    mst_trans_full = compute_transient_analysis(reverified_loaded.data, mst_sr, band_crests=mst_bc)
    mst_spec_intel = compute_spectral_intelligence(reverified_loaded.data, mst_sr, band_crests=mst_bc)
    from mastercli.metering.psychoacoustic import _stft_power_frames
    mst_stft = _stft_power_frames(reverified_loaded.data, mst_sr)
    mst_psycho = compute_psychoacoustic_analysis(
        reverified_loaded.data, mst_sr, integrated_lufs=best_lufs, precomputed_stft=mst_stft
    )
    mst_masking = compute_auditory_masking_intelligence(
        reverified_loaded.data,
        mst_sr,
        psycho=mst_psycho,
        spectrum_8=best.exported_spec,
        spectral=mst_spec_intel,
        sections=source_sections,
        precomputed_stft=mst_stft,
    )
    del mst_stft
    mst_pdyn = compute_perceptual_dynamics_intelligence(
        reverified_loaded.data,
        mst_sr,
        loudness=mst_loud_model,
        loud_dist=mst_loud_dist,
        transients=mst_trans_full,
        sections=source_sections,
    )
    mst_fatigue = compute_listening_fatigue_indicators(
        psycho=mst_psycho,
        perceptual_dyn=mst_pdyn,
        loudness=mst_loud_model,
        loud_dist=mst_loud_dist,
        transients=mst_trans_full,
        spectrum_8=best.exported_spec,
        spectral=mst_spec_intel,
        preflight=best.exported_diag,
        duration_sec=out_fp.duration_sec,
    )
    ba_pdyn = compare_perceptual_dynamics_before_after(
        orig_audio,
        sr,
        reverified_loaded.data,
        mst_sr,
        orig_loud=source_loud,
        master_loud=best.exported_loud,
        orig_sections=source_sections,
        precomputed_orig_pd=source_pdyn,
        precomputed_master_pd=mst_pdyn,
    )

    rec_input_mode = str(getattr(selected_recipe, "input_mode", "stereo_mix"))
    vi_mode = "isolated_vocal" if rec_input_mode == "isolated_vocal" else ("supplied_vocal_stem" if rec_input_mode == "supplied_vocal_stem" else "stereo_proxy")
    vocal_qc = compare_vocal_before_after(orig_audio, sr, reverified_loaded.data, mst_sr, input_mode=vi_mode)  # type: ignore[arg-type]

    passport = MasteringPassport(
        source_fingerprint=dump_model(fingerprint),
        output_fingerprint={
            **dump_model(out_fp),
            "format": out_path.suffix.lstrip(".").lower() or selected_recipe.export.format,
            "bit_depth": best.export_ver.bit_depth,
        },
        requested_recipe=requested_snapshot,
        effective_recipe=effective_recipe_dict,
        engine_versions={
            "ai_master_studio_version": MASTERCLI_VERSION,
            "analyzer_version": ANALYZER_VERSION,
            "psychoacoustic_version": PSYCHOACOUSTIC_VERSION,
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "dsp_algorithm_versions": dict(DSP_ALGORITHM_VERSIONS),
        },
        processing_engines=processing_engines,
        optimization_history=dump_model(opt_summary),
        physical_measurements=dump_model(before_after),
        perceptual_diagnostics={
            "source_psychoacoustic_summary": {
                "perceptual_centroid_hz": source_psycho.perceptual_centroid_hz,
                "perceptual_warmth_to_glare_db": source_psycho.perceptual_warmth_to_glare_db,
                "perceptual_spectral_contrast_db": source_psycho.perceptual_spectral_contrast_db,
                "bark_region_rel_db": source_psycho.bark_region_rel_db,
            },
            "master_psychoacoustic_summary": {
                "perceptual_centroid_hz": mst_psycho.perceptual_centroid_hz,
                "perceptual_warmth_to_glare_db": mst_psycho.perceptual_warmth_to_glare_db,
                "perceptual_spectral_contrast_db": mst_psycho.perceptual_spectral_contrast_db,
                "bark_region_rel_db": mst_psycho.bark_region_rel_db,
            },
            "master_masking_findings": [dump_model(f) for f in mst_masking.findings],
            "before_after_perceptual_dynamics": ba_pdyn,
            "experimental_listening_fatigue": dump_model(mst_fatigue),
            "source_loudness_invariant_punch_db": source_pdyn.loudness_invariant_punch_db,
            "master_loudness_invariant_punch_db": mst_pdyn.loudness_invariant_punch_db,
            "vocal_qc": vocal_qc,
        },
        section_comparisons=dump_model(section_qc),
        codec_verification=dump_model(final_codec_check) if final_codec_check is not None else {"status": "NOT_RUN"},
        delivery_format={
            "format": out_path.suffix.lstrip(".").lower() or selected_recipe.export.format,
            "sample_rate_hz": reverified_loaded.sample_rate,
            "bit_depth": best.export_ver.bit_depth,
            "dither": selected_recipe.export.dither,
            "fade_in_ms": selected_recipe.export.fade_in_ms,
            "fade_out_ms": selected_recipe.export.fade_out_ms,
        },
        unresolved_issues=list(unresolved_issues),
        measurement_limitations=[
            "Deterministic reproducibility applies on identical OS, CPU SIMD math library, Python/SciPy versions, and plugin binaries; bit-identical output across different platforms or external VST3 versions is not guaranteed.",
            "Psychoacoustic, masking, and experimental fatigue metrics use uncalibrated relative perceptual models without room/SPL calibration.",
        ],
    )

    qc = QcReport(
        status=status,
        target_lufs=target_lufs,
        actual_lufs=best_lufs,
        lufs_delta_lu=best_lufs_delta,
        ceiling_dbtp=requested_ceiling_dbtp,
        actual_true_peak_dbtp=best_tp,
        lra_lu=float(best.exported_loud["lra_lu"]),
        phase_correlation_avg=float(best.exported_stereo.phase_correlation_avg),
        mono_sum_loss_db=float(best.exported_stereo.mono_sum_loss_db),
        platform_offsets_db={
            "spotify_-14": round(-14.0 - best_lufs, 2),
            "apple_music_-16": round(-16.0 - best_lufs, 2),
            "youtube_-14": round(-14.0 - best_lufs, 2),
        },
        codec_check=final_codec_check,
        warnings=qc_warnings,
        output_file=str(out_path.resolve()),
        stage_measurements=stage_stats,
        source_measurements=source_loud,
        source_fingerprint=dump_model(fingerprint),
        requested_recipe=requested_snapshot,
        effective_recipe=effective_recipe_dict,
        effective_parameters=effective_params,
        before_after=before_after,
        optimization=opt_summary,
        dynamics_and_artifacts=dyn_report,
        final_verification=final_ver,
        processing_engines=processing_engines,
        section_qc=section_qc,
        vocal_qc=vocal_qc,
        unresolved_issues=unresolved_issues,
        quality_passport=passport,
    )

    out_path.with_suffix(".stages.json").write_text(json.dumps(stage_stats, indent=2), encoding="utf-8")
    return qc

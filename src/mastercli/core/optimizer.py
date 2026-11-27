from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass
from pathlib import Path
import tempfile
from typing import Any, Callable, Optional

import numpy as np
from scipy.ndimage import uniform_filter1d

from mastercli.dsp.core_upgrade import LimiterProcessor
from mastercli.guardrails.sanitizer import sanitize_recipe_text
from mastercli.io.exporter import ExportVerification, export_audio_with_report
from mastercli.io.loader import LoadedAudio, load_audio
from mastercli.metering.analyzer import _spectrum_and_diagnostics, _stereo_metrics
from mastercli.metering.precision import FLOOR, measure_lufs_and_true_peak
from mastercli.plugins.registry import build_processor_for_module
from mastercli.schemas.compat import dump_model
from mastercli.schemas.qc import (
    AppliedCorrection,
    BeforeAfterComparison,
    CodecCheckResult,
    DynamicsAndArtifactsReport,
    FinalVerificationReport,
    OptimizationIteration,
    OptimizationSummary,
    QcReport,
    StageEngineInfo,
    TechnicalIndicator,
)
from mastercli.schemas.recipe import MasteringRecipe
import mastercli.workflow.codec_sim as codec_sim

ProgressCallback = Callable[[str, int, str], None]

LOUDNESS_TOLERANCE_LU = 0.15
MIN_GAIN_OFFSET_DB = -12.0
MAX_GAIN_OFFSET_DB = 6.0
MIN_CEILING_DBTP = -3.0


def compute_transient_index_db(audio: np.ndarray, sr: int) -> float:
    """Compute a loudness-invariant transient crest index (95th-pct 5ms peak vs 100ms RMS in dB).

    Scaling `audio` by any constant linear gain `G > 0` leaves this index unchanged,
    while peak limiting or fast-attack clipping reduces it.
    """
    arr = np.asarray(audio, dtype=np.float64)
    if arr.ndim != 2 or len(arr) < 4 or not np.isfinite(arr).all():
        return 0.0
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

    active = slow_rms >= max(1e-5, 0.10 * max_rms)
    if not np.any(active):
        return 0.0

    crest_db = 20.0 * np.log10(np.maximum(fast_peak[active], 1e-12) / np.maximum(slow_rms[active], 1e-12))
    return round(float(max(0.0, np.percentile(crest_db, 95))), 2)


@dataclass
class _CandidateRecord:
    iteration: int
    cand_path: Path
    gain_offset_db: float
    effective_ceiling_dbtp: float
    limiter_stats: dict[str, Any]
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

    # 1. Limiter Gain Reduction indicator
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

    # 2. Crest-factor change indicator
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

    # 3. Loudness-range (LRA) change indicator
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

    # 4. Transient degradation indicator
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

    # 5. Stereo compatibility indicator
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

    # 6. Unexpected clipping indicator
    unexpected_clipping = bool(
        (effective_ceiling_dbtp <= -0.1 and master_diag_clipped > 0)
        or (float(master_loud["true_peak_dbtp"]) > effective_ceiling_dbtp + 0.08)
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

    # 7. Non-finite indicator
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

    # 8. Spectral balance deviation indicator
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

    # 9. Codec overshoot indicator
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
) -> QcReport:
    """Execute closed-loop mastering optimization: Analyze -> Render -> Measure -> Evaluate -> Correct -> Verify."""
    requested_snapshot = copy.deepcopy(dump_model(recipe))
    sanitized = sanitize_recipe_text(json.dumps(requested_snapshot))
    work_recipe = sanitized.recipe
    render_warnings: list[str] = list(sanitized.warnings)

    loaded: LoadedAudio = load_audio(input_wav)
    orig_audio = loaded.data.copy()
    sr = loaded.sample_rate

    # Step 1: Analyze original input mix
    source_loud = measure_lufs_and_true_peak(orig_audio, sr)
    source_stereo = _stereo_metrics(orig_audio, sr)
    source_spec, source_diag = _spectrum_and_diagnostics(orig_audio, sr)
    source_transient_db = compute_transient_index_db(orig_audio, sr)
    source_spec_dict = dump_model(source_spec)

    out_path = Path(output_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    active_modules = [m for m in work_recipe.chain if not m.bypass]
    total_active = max(1, len(active_modules))

    upstream_all = work_recipe.chain[:-1]
    limiter_mod = work_recipe.chain[-1]

    processing_engines: list[StageEngineInfo] = []
    upstream_stage_stats: list[dict[str, Any]] = []

    def _render_upstream_from_source() -> tuple[np.ndarray, list[dict[str, Any]], list[StageEngineInfo], list[str]]:
        buf = orig_audio.copy()
        local_stats: list[dict[str, Any]] = []
        local_engines: list[StageEngineInfo] = []
        local_warnings: list[str] = []
        active_idx = 0

        for mod in upstream_all:
            if mod.bypass:
                local_engines.append(
                    StageEngineInfo(
                        module=mod.module,
                        bypass=True,
                        requested_engine="Bypassed",
                        effective_engine="Bypassed",
                    )
                )
                continue

            active_idx += 1
            proc = build_processor_for_module(mod, prefer_vst3=prefer_vst3)
            if progress_cb:
                pct = int(((active_idx - 1) / total_active) * 65) + 5
                progress_cb(mod.module, pct, f"Step {active_idx}/{total_active}: {mod.module} ({proc.engine_label})")

            req_eng = str(getattr(proc, "requested_engine", proc.engine_label))
            plug_name = getattr(proc, "plugin_name", None)
            raw_plug_path = getattr(proc, "plugin_path", None)
            plug_path = str(raw_plug_path) if raw_plug_path is not None else None
            fb_used = bool(getattr(proc, "fallback_used", False))
            fb_reason = getattr(proc, "fallback_reason", None)
            if fb_used and fb_reason:
                local_warnings.append(f"{mod.module}: {fb_reason}")

            before = measure_lufs_and_true_peak(buf, sr)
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
            after = measure_lufs_and_true_peak(buf, sr)
            local_stats.append(
                {
                    "module": mod.module,
                    "engine": proc.engine_label,
                    "params": dump_model(mod.params),
                    "before": before,
                    "after": after,
                    "stats": getattr(proc, "stats", {}),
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
                    fallback_reason=fb_reason,
                )
            )
        return buf, local_stats, local_engines, local_warnings

    pre_limiter_audio, upstream_stage_stats, processing_engines, upstream_warnings = _render_upstream_from_source()
    render_warnings.extend(upstream_warnings)

    # Append final limiter engine info
    processing_engines.append(
        StageEngineInfo(
            module="limiter",
            bypass=False,
            requested_engine="Built-in",
            effective_engine="Built-in",
        )
    )

    pre_limiter_loud = measure_lufs_and_true_peak(pre_limiter_audio, sr)
    pre_limiter_stereo = _stereo_metrics(pre_limiter_audio, sr)

    target_lufs = float(limiter_mod.params.target_lufs)
    requested_ceiling_dbtp = float(limiter_mod.params.ceiling_dbtp)
    max_gr_budget_db = float(limiter_mod.params.max_gr_db)

    effective_max_iters = max(1, min(8, int(max_iterations))) if optimize else 1
    gain_offset_db = 0.0
    effective_ceiling_dbtp = requested_ceiling_dbtp

    iteration_history: list[OptimizationIteration] = []
    applied_corrections: list[AppliedCorrection] = []
    unresolved_issues: list[str] = []
    candidates: list[_CandidateRecord] = []
    temp_files: list[Path] = []

    converged = False
    loudness_target_reached = False
    transparent_limit_reached = False
    stop_reason = ""

    is_silent = bool(pre_limiter_loud["integrated_lufs"] <= -70.0)

    try:
        for it in range(1, effective_max_iters + 1):
            if progress_cb:
                pct = 72 + int((it / effective_max_iters) * 18)
                label = (
                    f"Step {total_active}/{total_active}: limiter (Built-in)"
                    if it == 1
                    else f"Optimizer pass {it}/{effective_max_iters}: verifying loudness/peaks..."
                )
                progress_cb("limiter", min(90, pct), label)

            stem_in = (
                pre_limiter_audio.copy()
                if reuse_upstream_cache
                else _render_upstream_from_source()[0]
            )

            lim_proc = LimiterProcessor(
                limiter_mod.params,
                gain_offset_db=gain_offset_db,
                ceiling_override_dbtp=effective_ceiling_dbtp,
            )
            limited = lim_proc.process(stem_in, sr)
            if limited.shape != stem_in.shape:
                raise RuntimeError("Module limiter changed audio length or channels")
            if not np.all(np.isfinite(limited)):
                raise RuntimeError("Module 'limiter' produced NaN/Inf audio.")
            if float(np.max(np.abs(limited))) > 8.0:
                raise RuntimeError("Module 'limiter' exceeded +18 dBFS runaway safety limit.")

            after_limiter_loud = measure_lufs_and_true_peak(limited, sr)

            fd, tmp_name = tempfile.mkstemp(
                dir=str(out_path.parent),
                prefix=f".{out_path.stem}_opt{it}_",
                suffix=out_path.suffix,
            )
            os.close(fd)
            cand_path = Path(tmp_name)
            temp_files.append(cand_path)

            _, export_ver = export_audio_with_report(
                limited,
                sr,
                cand_path,
                work_recipe.export,
                ceiling_dbtp=effective_ceiling_dbtp,
            )
            if export_ver.export_trim_applied_db < -0.05:
                applied_corrections.append(
                    AppliedCorrection(
                        iteration=it,
                        parameter="export.true_peak_trim_db",
                        previous_value=0.0,
                        new_value=round(export_ver.export_trim_applied_db, 3),
                        delta=round(export_ver.export_trim_applied_db, 3),
                        reason=(
                            f"Post-SRC/quantization peak protection trimmed {export_ver.export_trim_applied_db:+.3f} dB "
                            f"to honor {effective_ceiling_dbtp:+.2f} dBTP ceiling."
                        ),
                    )
                )

            cand_loaded = load_audio(cand_path)
            exp_sr = cand_loaded.sample_rate
            exp_loud = measure_lufs_and_true_peak(cand_loaded.data, exp_sr)
            exp_stereo = _stereo_metrics(cand_loaded.data, exp_sr)
            exp_spec, exp_diag = _spectrum_and_diagnostics(cand_loaded.data, exp_sr)
            exp_transient_db = compute_transient_index_db(cand_loaded.data, exp_sr)

            actual_lufs = float(exp_loud["integrated_lufs"])
            actual_tp = float(exp_loud["true_peak_dbtp"])
            lufs_delta = round(actual_lufs - target_lufs, 2)

            lim_stats = dict(lim_proc.stats)
            lim_max_gr = float(lim_stats.get("max_gain_reduction_db", 0.0))
            lim_p95_gr = float(lim_stats.get("p95_gain_reduction_db", 0.0))
            lim_active = float(lim_stats.get("active_limiting_ratio", 0.0))
            gain_capped = bool(lim_stats.get("gain_capped_by_max_gr", False))

            crest_delta_pre = float(exp_loud["crest_factor_db"]) - float(pre_limiter_loud["crest_factor_db"])
            trans_delta_src = exp_transient_db - source_transient_db
            lra_delta_src = float(exp_loud["lra_lu"]) - float(source_loud["lra_lu"])

            notes: list[str] = []

            # Evaluate whether positive loudness boost is blocked by dynamics/GR protection
            boost_blocked_reason: Optional[str] = None
            if not is_silent and lufs_delta < -LOUDNESS_TOLERANCE_LU:
                if gain_capped or lim_max_gr >= max_gr_budget_db - 0.05:
                    boost_blocked_reason = (
                        f"Target loudness {target_lufs:.2f} LUFS could not be reached transparently "
                        f"(achieved {actual_lufs:.2f} LUFS); capped by max_gr_db={max_gr_budget_db:.2f} dB peak protection."
                    )
                elif lim_p95_gr >= min(max_gr_budget_db, 4.5) and lim_active >= 0.30:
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
                elif gain_offset_db >= MAX_GAIN_OFFSET_DB - 1e-4:
                    boost_blocked_reason = (
                        f"Target loudness {target_lufs:.2f} LUFS could not be reached within bounded "
                        f"+{MAX_GAIN_OFFSET_DB:.1f} dB optimizer gain range (achieved {actual_lufs:.2f} LUFS)."
                    )

            # Decide whether to run FFmpeg codec check on this candidate
            pcm_settled = (
                not optimize
                or is_silent
                or abs(lufs_delta) <= LOUDNESS_TOLERANCE_LU
                or boost_blocked_reason is not None
                or it == effective_max_iters
                or effective_ceiling_dbtp < requested_ceiling_dbtp - 1e-4
            )

            codec_res: Optional[CodecCheckResult] = None
            codec_overshoot_db = 0.0
            worst_codec_tp: Optional[float] = None
            if run_codec_sim and pcm_settled:
                codec_res = codec_sim.run_codec_simulation(cand_path)
                if codec_res.status == "WARN":
                    measured_peaks = [
                        v for v in (codec_res.aac_256k_dbtp, codec_res.mp3_320k_dbtp) if v is not None
                    ]
                    if measured_peaks:
                        worst_codec_tp = max(measured_peaks)
                        codec_overshoot_db = max(0.0, worst_codec_tp - float(codec_res.threshold_dbtp))
                        if codec_overshoot_db > 0.0:
                            notes.append(
                                f"Post-codec True Peak {worst_codec_tp:+.2f} dBTP exceeded {codec_res.threshold_dbtp:+.1f} dBTP."
                            )

            tp_safe = bool(
                export_ver.all_finite
                and actual_tp <= requested_ceiling_dbtp + 0.03
                and actual_tp <= effective_ceiling_dbtp + 0.03
            )
            unexpected_clip = bool(effective_ceiling_dbtp <= -0.1 and exp_diag.hard_clipped_samples > 0)
            valid = bool(export_ver.all_finite and not unexpected_clip and actual_tp <= requested_ceiling_dbtp + 0.15)

            tp_excess = max(0.0, actual_tp - effective_ceiling_dbtp) + max(0.0, actual_tp - requested_ceiling_dbtp)
            dyn_excess = max(0.0, lim_max_gr - (max_gr_budget_db + 0.25)) + max(0.0, -4.5 - crest_delta_pre)
            lufs_err = 0.0 if is_silent else abs(actual_lufs - target_lufs)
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
            if abs(lufs_delta) <= LOUDNESS_TOLERANCE_LU and not is_silent:
                notes.append(f"Loudness within +/-{LOUDNESS_TOLERANCE_LU:.2f} LU target window.")

            iteration_history.append(
                OptimizationIteration(
                    iteration=it,
                    gain_offset_db=round(gain_offset_db, 3),
                    effective_ceiling_dbtp=round(effective_ceiling_dbtp, 3),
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

            candidates.append(
                _CandidateRecord(
                    iteration=it,
                    cand_path=cand_path,
                    gain_offset_db=gain_offset_db,
                    effective_ceiling_dbtp=effective_ceiling_dbtp,
                    limiter_stats=lim_stats,
                    after_limiter_loud=after_limiter_loud,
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

            # Stopping & Correction Decision Logic
            if not optimize:
                loudness_target_reached = bool(not is_silent and abs(lufs_delta) <= LOUDNESS_TOLERANCE_LU)
                converged = bool(tp_safe and codec_overshoot_db == 0.0 and (is_silent or loudness_target_reached))
                stop_reason = "Optimization disabled; single-pass render verified."
                break

            if is_silent:
                converged = True
                loudness_target_reached = False
                stop_reason = (
                    f"Source audio is below loudness gating floor ({FLOOR:.1f} / -70.0 LUFS); "
                    "skipped loudness boost to avoid amplifying silence."
                )
                break

            # 1. True-Peak overshoot correction
            if actual_tp > effective_ceiling_dbtp + 0.02:
                if it < effective_max_iters and effective_ceiling_dbtp > MIN_CEILING_DBTP + 1e-4:
                    step = max(0.10, round((actual_tp - effective_ceiling_dbtp) + 0.08, 2))
                    next_ceil = max(MIN_CEILING_DBTP, round(effective_ceiling_dbtp - step, 2))
                    applied_corrections.append(
                        AppliedCorrection(
                            iteration=it,
                            parameter="limiter.ceiling_dbtp",
                            previous_value=round(effective_ceiling_dbtp, 3),
                            new_value=next_ceil,
                            delta=round(next_ceil - effective_ceiling_dbtp, 3),
                            reason=(
                                f"Exported True Peak ({actual_tp:+.2f} dBTP) exceeded ceiling "
                                f"({effective_ceiling_dbtp:+.2f} dBTP); lowered ceiling."
                            ),
                        )
                    )
                    effective_ceiling_dbtp = next_ceil
                    continue

            # 2. Codec overshoot ceiling correction
            if codec_overshoot_db > 0.0 and worst_codec_tp is not None and codec_res is not None:
                if it < effective_max_iters and effective_ceiling_dbtp > MIN_CEILING_DBTP + 1e-4:
                    step = max(0.25, min(1.50, round(codec_overshoot_db + 0.20, 2)))
                    next_ceil = max(MIN_CEILING_DBTP, round(effective_ceiling_dbtp - step, 2))
                    if next_ceil < effective_ceiling_dbtp - 1e-4:
                        applied_corrections.append(
                            AppliedCorrection(
                                iteration=it,
                                parameter="limiter.ceiling_dbtp",
                                previous_value=round(effective_ceiling_dbtp, 3),
                                new_value=next_ceil,
                                delta=round(next_ceil - effective_ceiling_dbtp, 3),
                                reason=(
                                    f"Post-codec True Peak ({worst_codec_tp:+.2f} dBTP) exceeded "
                                    f"{codec_res.threshold_dbtp:+.1f} dBTP; lowered ceiling conservatively by {step:.2f} dB."
                                ),
                            )
                        )
                        effective_ceiling_dbtp = next_ceil
                        continue
                if effective_ceiling_dbtp <= MIN_CEILING_DBTP + 1e-4:
                    stop_reason = (
                        f"Minimum ceiling ({MIN_CEILING_DBTP:.1f} dBTP) reached while correcting "
                        f"post-codec True Peak ({worst_codec_tp:+.2f} dBTP)."
                    )
                    unresolved_issues.append(stop_reason)
                    break

            # 3. Full convergence check
            if abs(lufs_delta) <= LOUDNESS_TOLERANCE_LU and tp_safe and codec_overshoot_db == 0.0:
                # Ensure codec check actually ran if requested
                if run_codec_sim and codec_res is None:
                    codec_res = codec_sim.run_codec_simulation(cand_path)
                    candidates[-1].codec_check = codec_res
                    iteration_history[-1].codec_status = codec_res.status
                    iteration_history[-1].aac_256k_dbtp = codec_res.aac_256k_dbtp
                    iteration_history[-1].mp3_320k_dbtp = codec_res.mp3_320k_dbtp
                    if codec_res.status == "WARN":
                        measured_peaks = [
                            v for v in (codec_res.aac_256k_dbtp, codec_res.mp3_320k_dbtp) if v is not None
                        ]
                        if measured_peaks and max(measured_peaks) > float(codec_res.threshold_dbtp):
                            worst_codec_tp = max(measured_peaks)
                            codec_overshoot_db = worst_codec_tp - float(codec_res.threshold_dbtp)
                            if it < effective_max_iters and effective_ceiling_dbtp > MIN_CEILING_DBTP + 1e-4:
                                step = max(0.25, min(1.50, round(codec_overshoot_db + 0.20, 2)))
                                next_ceil = max(MIN_CEILING_DBTP, round(effective_ceiling_dbtp - step, 2))
                                applied_corrections.append(
                                    AppliedCorrection(
                                        iteration=it,
                                        parameter="limiter.ceiling_dbtp",
                                        previous_value=round(effective_ceiling_dbtp, 3),
                                        new_value=next_ceil,
                                        delta=round(next_ceil - effective_ceiling_dbtp, 3),
                                        reason=(
                                            f"Post-codec True Peak ({worst_codec_tp:+.2f} dBTP) exceeded "
                                            f"{codec_res.threshold_dbtp:+.1f} dBTP; lowered ceiling conservatively."
                                        ),
                                    )
                                )
                                effective_ceiling_dbtp = next_ceil
                                continue
                if codec_overshoot_db == 0.0:
                    converged = True
                    loudness_target_reached = True
                    stop_reason = (
                        f"Converged within +/-{LOUDNESS_TOLERANCE_LU:.2f} LU of target ({target_lufs:.2f} LUFS) "
                        f"with verified {effective_ceiling_dbtp:+.2f} dBTP ceiling."
                    )
                    break

            # 4. Loudness adjustment (bounded & dynamics-aware)
            if lufs_delta < -LOUDNESS_TOLERANCE_LU:
                if boost_blocked_reason is not None:
                    transparent_limit_reached = True
                    stop_reason = boost_blocked_reason
                    unresolved_issues.append(boost_blocked_reason)
                    break

                if len(candidates) >= 2:
                    prev = candidates[-2]
                    if (
                        gain_offset_db > prev.gain_offset_db + 0.05
                        and abs(effective_ceiling_dbtp - prev.effective_ceiling_dbtp) < 1e-4
                        and (actual_lufs - float(prev.exported_loud["integrated_lufs"])) < 0.03
                    ):
                        transparent_limit_reached = True
                        stop_reason = (
                            f"Target loudness {target_lufs:.2f} LUFS could not be reached transparently "
                            f"(achieved {actual_lufs:.2f} LUFS); additional limiter drive yielded < 0.03 LU gain."
                        )
                        unresolved_issues.append(stop_reason)
                        break

                # Respect remaining GR headroom before limit() clamps
                req_gain = float(lim_stats.get("requested_gain_db", 0.0))
                inp_gain = float(lim_stats.get("input_gain_db", 0.0))
                remaining_gr_headroom = max(0.0, max_gr_budget_db - lim_max_gr)
                comp_factor = 1.08 if (0.05 < lim_active < 0.30) else 1.0
                desired_step = min(3.0, -lufs_delta * comp_factor)
                if req_gain > inp_gain + 1e-6:
                    desired_step = 0.0
                elif remaining_gr_headroom < desired_step and lim_max_gr > 0.2:
                    desired_step = min(desired_step, remaining_gr_headroom + 0.15)

                next_offset = float(np.clip(round(gain_offset_db + desired_step, 3), MIN_GAIN_OFFSET_DB, MAX_GAIN_OFFSET_DB))
                if next_offset - gain_offset_db < 0.03:
                    transparent_limit_reached = True
                    stop_reason = (
                        f"Target loudness {target_lufs:.2f} LUFS could not be reached transparently "
                        f"(achieved {actual_lufs:.2f} LUFS); reached transparent gain/GR limit."
                    )
                    unresolved_issues.append(stop_reason)
                    break

                if it < effective_max_iters:
                    applied_corrections.append(
                        AppliedCorrection(
                            iteration=it,
                            parameter="limiter.gain_offset_db",
                            previous_value=round(gain_offset_db, 3),
                            new_value=next_offset,
                            delta=round(next_offset - gain_offset_db, 3),
                            reason=(
                                f"Rendered loudness ({actual_lufs:.2f} LUFS) missed target ({target_lufs:.2f} LUFS) "
                                f"by {lufs_delta:+.2f} LU; applied bounded limiter gain trim."
                            ),
                        )
                    )
                    gain_offset_db = next_offset
                    continue
            elif lufs_delta > LOUDNESS_TOLERANCE_LU:
                cut_step = min(6.0, 0.95 * lufs_delta)
                next_offset = float(np.clip(round(gain_offset_db - cut_step, 3), MIN_GAIN_OFFSET_DB, MAX_GAIN_OFFSET_DB))
                if abs(next_offset - gain_offset_db) < 0.03:
                    stop_reason = "Reached minimum gain trim step resolution."
                    break
                if it < effective_max_iters:
                    applied_corrections.append(
                        AppliedCorrection(
                            iteration=it,
                            parameter="limiter.gain_offset_db",
                            previous_value=round(gain_offset_db, 3),
                            new_value=next_offset,
                            delta=round(next_offset - gain_offset_db, 3),
                            reason=(
                                f"Rendered loudness ({actual_lufs:.2f} LUFS) exceeded target ({target_lufs:.2f} LUFS) "
                                f"by {lufs_delta:+.2f} LU; reduced limiter drive."
                            ),
                        )
                    )
                    gain_offset_db = next_offset
                    continue

            if it == effective_max_iters:
                stop_reason = f"Reached maximum optimization iterations ({effective_max_iters}); retained best valid candidate."
                if abs(lufs_delta) > LOUDNESS_TOLERANCE_LU:
                    unresolved_issues.append(
                        f"Loudness remained {lufs_delta:+.2f} LU from target ({actual_lufs:.2f} vs {target_lufs:.2f} LUFS) "
                        f"after {effective_max_iters} iterations."
                    )

        if not candidates:
            raise RuntimeError("Optimization failed to produce any candidate audio.")

        valid_cands = [c for c in candidates if c.valid]
        best = min(valid_cands if valid_cands else candidates, key=lambda c: c.score)

        # Ensure codec simulation has run on the selected best candidate when enabled
        if run_codec_sim and best.codec_check is None:
            best.codec_check = codec_sim.run_codec_simulation(best.cand_path)
            for hist in iteration_history:
                if hist.iteration == best.iteration:
                    hist.codec_status = best.codec_check.status
                    hist.aac_256k_dbtp = best.codec_check.aac_256k_dbtp
                    hist.mp3_320k_dbtp = best.codec_check.mp3_320k_dbtp

        if progress_cb:
            progress_cb("export", 92, "Finalizing verified master audio...")

        # Atomically promote best candidate to output_wav (preserving previous output if anything failed earlier)
        os.replace(str(best.cand_path), str(out_path))
        temp_files = [p for p in temp_files if p != best.cand_path]
    finally:
        for tmp in temp_files:
            tmp.unlink(missing_ok=True)

    # Build complete stage_measurements for the selected best candidate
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

    effective_recipe_dict = copy.deepcopy(dump_model(work_recipe))
    if effective_recipe_dict.get("chain"):
        effective_recipe_dict["chain"][-1]["params"]["ceiling_dbtp"] = round(best.effective_ceiling_dbtp, 3)

    best_lufs = float(best.exported_loud["integrated_lufs"])
    best_tp = float(best.exported_loud["true_peak_dbtp"])
    best_lufs_delta = round(best_lufs - target_lufs, 2)

    if not is_silent and abs(best_lufs_delta) <= LOUDNESS_TOLERANCE_LU:
        loudness_target_reached = True

    codec_safe = bool(
        best.codec_check is None
        or best.codec_check.status in ("PASS", "SKIPPED")
    )
    tp_safe_final = bool(
        best.export_ver.all_finite
        and best_tp <= requested_ceiling_dbtp + 0.05
        and best_tp <= best.effective_ceiling_dbtp + 0.05
    )

    # Assemble QC status & warnings
    qc_warnings: list[str] = []
    status = "PASS"

    if not best.export_ver.all_finite or best_tp > requested_ceiling_dbtp + 0.15:
        status = "FAIL"
        qc_warnings.append(
            f"True Peak {best_tp} dBTP exceeded requested ceiling {requested_ceiling_dbtp} dBTP."
        )
    if not is_silent and abs(best_lufs_delta) > 1.2:
        status = "FAIL" if status == "FAIL" else "WARN"
        qc_warnings.append(
            f"Integrated LUFS {best_lufs} missed target {target_lufs} by {best_lufs_delta:+.2f} LU."
        )
    if best.codec_check is not None and best.codec_check.status == "WARN":
        status = "FAIL" if status == "FAIL" else "WARN"
        qc_warnings.append(
            f"AAC/MP3 Codec Check WARN (AAC 256k: {best.codec_check.aac_256k_dbtp} dBTP, "
            f"MP3 320k: {best.codec_check.mp3_320k_dbtp} dBTP)."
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
        master_diag_clipped=best.exported_diag.hard_clipped_samples,
        master_transient_db=best.exported_transient_db,
        limiter_stats=best.limiter_stats,
        max_gr_budget_db=max_gr_budget_db,
        effective_ceiling_dbtp=best.effective_ceiling_dbtp,
        all_finite=best.export_ver.all_finite,
        target_lufs=target_lufs,
        loudness_target_reached=loudness_target_reached,
        transparent_limit_reached=transparent_limit_reached,
        codec_check=best.codec_check,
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
        converged=bool(converged),
        loudness_target_reached=bool(loudness_target_reached),
        transparent_limit_reached=bool(transparent_limit_reached),
        true_peak_safe=tp_safe_final,
        codec_safe=codec_safe,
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
    )

    final_ver = FinalVerificationReport(
        verified=bool(tp_safe_final and not dyn_report.unexpected_clipping),
        all_finite=best.export_ver.all_finite,
        no_unexpected_clipping=not dyn_report.unexpected_clipping,
        requested_ceiling_dbtp=requested_ceiling_dbtp,
        effective_ceiling_dbtp=round(best.effective_ceiling_dbtp, 3),
        post_dsp_true_peak_dbtp=best.export_ver.post_dsp_true_peak_dbtp,
        post_src_true_peak_dbtp=best.export_ver.post_src_true_peak_dbtp,
        exported_true_peak_dbtp=best_tp,
        exported_sample_peak_dbfs=best.export_ver.exported_sample_peak_dbfs,
        ceiling_headroom_db=round(best.effective_ceiling_dbtp - best_tp, 2),
        export_trim_applied_db=best.export_ver.export_trim_applied_db,
        sample_rate_hz=best.export_ver.sample_rate_hz,
        bit_depth=best.export_ver.bit_depth,
        codec_verification_status=best.codec_check.status if best.codec_check is not None else "SKIPPED",
    )

    effective_params = {
        "target_lufs": target_lufs,
        "requested_ceiling_dbtp": requested_ceiling_dbtp,
        "effective_ceiling_dbtp": round(best.effective_ceiling_dbtp, 3),
        "limiter_gain_offset_db": round(best.gain_offset_db, 3),
        "limiter_input_gain_db": round(float(best.limiter_stats.get("input_gain_db", 0.0)), 3),
        "limiter_max_gr_budget_db": max_gr_budget_db,
        "export_trim_applied_db": best.export_ver.export_trim_applied_db,
        "sample_rate_hz": best.export_ver.sample_rate_hz,
        "bit_depth": best.export_ver.bit_depth,
        "dither": work_recipe.export.dither,
        "active_chain": [
            {"module": e.module, "engine": e.effective_engine, "plugin": e.plugin_name}
            for e in processing_engines
            if not e.bypass
        ],
    }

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
        codec_check=best.codec_check,
        warnings=qc_warnings,
        output_file=str(out_path.resolve()),
        stage_measurements=stage_stats,
        source_measurements=source_loud,
        requested_recipe=requested_snapshot,
        effective_recipe=effective_recipe_dict,
        effective_parameters=effective_params,
        before_after=before_after,
        optimization=opt_summary,
        dynamics_and_artifacts=dyn_report,
        final_verification=final_ver,
        processing_engines=processing_engines,
        unresolved_issues=unresolved_issues,
    )

    out_path.with_suffix(".stages.json").write_text(json.dumps(stage_stats, indent=2), encoding="utf-8")
    return qc


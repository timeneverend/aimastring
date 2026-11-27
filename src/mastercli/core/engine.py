from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from mastercli.io.exporter import export_audio
from mastercli.io.loader import load_audio
from mastercli.metering.analyzer import build_qc_report
from mastercli.plugins.registry import build_processor_for_module
from mastercli.metering.precision import measure_lufs_and_true_peak
from mastercli.guardrails.sanitizer import sanitize_recipe_text
from mastercli.schemas.qc import QcReport
from mastercli.schemas.compat import dump_model
from mastercli.schemas.recipe import MasteringRecipe
from mastercli.schemas.compat import dump_model

ProgressCallback = Callable[[str, int, str], None]


def run_mastering_chain(
    input_wav: str | Path,
    recipe: MasteringRecipe,
    output_wav: str | Path,
    prefer_vst3: bool = True,
    progress_cb: Optional[ProgressCallback] = None,
    export_dry_ab: bool = False,
    export_plots: bool = False,
) -> QcReport:
    """Execute the validated serial DSP chain and write final mastered audio + QC report."""
    sanitized = sanitize_recipe_text(json.dumps(dump_model(recipe)))
    recipe = sanitized.recipe
    stage_stats = []
    render_warnings = list(sanitized.warnings)
    loaded = load_audio(input_wav)
    audio = loaded.data.copy()
    sr = loaded.sample_rate

    active_modules = [m for m in recipe.chain if not m.bypass]
    total = max(1, len(active_modules))

    for idx, mod in enumerate(active_modules, start=1):
        proc = build_processor_for_module(mod, prefer_vst3=prefer_vst3)
        if progress_cb:
            pct = int(((idx - 1) / total) * 85) + 5
            progress_cb(mod.module, pct, f"Step {idx}/{total}: {mod.module} ({proc.engine_label})")

        before = measure_lufs_and_true_peak(audio, sr)
        try:
            rendered = proc.process(audio.copy(), sr)
        except Exception as exc:
            if proc.engine_label != "VST3":
                raise
            render_warnings.append(f"{mod.module}: VST3 failed ({exc}); used built-in fallback")
            proc = build_processor_for_module(mod, prefer_vst3=False)
            rendered = proc.process(audio.copy(), sr)
        if rendered.shape != audio.shape:
            raise RuntimeError(f"Module {mod.module} changed audio length or channels")
        audio = rendered
        if not np.all(np.isfinite(audio)):
            raise RuntimeError(f"Module '{mod.module}' produced NaN/Inf audio.")
        peak = float(np.max(np.abs(audio)))
        if peak > 8.0:  # > +18 dBFS runaway safety
            raise RuntimeError(f"Module '{mod.module}' exceeded +18 dBFS runaway safety limit.")

        stage_stats.append({"module":mod.module,"engine":proc.engine_label,"params":dump_model(mod.params),"before":before,"after":measure_lufs_and_true_peak(audio,sr),"stats":getattr(proc,"stats",{})})

    if progress_cb:
        progress_cb("export", 92, "Exporting mastered WAV...")

    limiter = recipe.chain[-1].params
    out_path = export_audio(audio, sr, output_wav, recipe.export, ceiling_dbtp=limiter.ceiling_dbtp)

    limiter_mods = [m for m in recipe.chain if m.module == "limiter"]
    target_lufs = limiter_mods[-1].params.target_lufs if limiter_mods else -14.0
    ceiling_dbtp = limiter_mods[-1].params.ceiling_dbtp if limiter_mods else -1.0

    if export_dry_ab:
        from mastercli.workflow.ab_match import export_loudness_matched_dry

        if progress_cb:
            progress_cb("ab_match", 94, "Exporting loudness-matched dry A/B WAV...")
        export_loudness_matched_dry(
            input_wav,
            out_path,
            target_lufs=target_lufs,
            export_settings=recipe.export,
        )

    if export_plots:
        from mastercli.workflow.plots import export_qc_plots

        if progress_cb:
            progress_cb("plots", 95, "Exporting static QC plots...")
        export_qc_plots(
            input_wav,
            out_path,
            output_dir=out_path.parent,
            target_lufs=target_lufs,
        )

    if progress_cb:
        progress_cb("qc", 96, "Running post-master QC...")

    qc = build_qc_report(out_path, target_lufs=target_lufs, ceiling_dbtp=ceiling_dbtp)

    qc.stage_measurements = stage_stats
    qc.source_measurements = measure_lufs_and_true_peak(loaded.data, sr)
    qc.effective_recipe = dump_model(recipe)
    qc.warnings.extend(render_warnings)
    if render_warnings and qc.status == "PASS":
        qc.status = "WARN"
    out_path.with_suffix(".stages.json").write_text(json.dumps(stage_stats, indent=2), encoding="utf-8")

    # Save recipe + QC sidecars in the output folder
    qc_path = out_path.with_suffix(".qc.json")
    qc_path.write_text(json.dumps(dump_model(qc), indent=2), encoding="utf-8")
    recipe_copy = out_path.with_suffix(".recipe.json")
    recipe_copy.write_text(json.dumps(dump_model(recipe), indent=2), encoding="utf-8")

    if progress_cb:
        progress_cb("done", 100, f"Finished ({qc.status})")
    return qc


def default_session_output_path(input_wav: str | Path, base_output_dir: str | Path = "outputs") -> Path:
    stem = Path(input_wav).stem
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = Path(base_output_dir) / f"{stem}_{stamp}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{stem}_master.wav"

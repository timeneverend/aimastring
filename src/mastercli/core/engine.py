from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from mastercli.core.optimizer import run_closed_loop_mastering
from mastercli.schemas.compat import dump_model
from mastercli.schemas.qc import QcReport
from mastercli.schemas.recipe import MasteringRecipe

ProgressCallback = Callable[[str, int, str], None]


def run_mastering_chain(
    input_wav: str | Path,
    recipe: MasteringRecipe,
    output_wav: str | Path,
    prefer_vst3: bool = True,
    progress_cb: Optional[ProgressCallback] = None,
    export_dry_ab: bool = False,
    export_plots: bool = False,
    optimize: bool = True,
    max_opt_iterations: int = 5,
    run_codec_sim: bool = True,
    vst3_crash_recovered: bool = False,
) -> QcReport:
    """Execute the validated DSP chain with closed-loop optimization and write mastered audio + QC sidecars."""
    qc = run_closed_loop_mastering(
        input_wav,
        recipe,
        output_wav,
        prefer_vst3=prefer_vst3,
        progress_cb=progress_cb,
        optimize=optimize,
        max_iterations=max_opt_iterations,
        run_codec_sim=run_codec_sim,
        vst3_crash_recovered=vst3_crash_recovered,
    )

    out_path = Path(output_wav)
    target_lufs = qc.target_lufs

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
            progress_cb("plots", 96, "Exporting static QC plots...")
        export_qc_plots(
            input_wav,
            out_path,
            output_dir=out_path.parent,
            target_lufs=target_lufs,
        )

    # Save effective recipe, QC report, and Mastering Quality Passport sidecars in the output folder
    qc_path = out_path.with_suffix(".qc.json")
    qc_path.write_text(json.dumps(dump_model(qc), indent=2), encoding="utf-8")
    recipe_copy = out_path.with_suffix(".recipe.json")
    eff_recipe = qc.effective_recipe if qc.effective_recipe is not None else dump_model(recipe)
    recipe_copy.write_text(json.dumps(eff_recipe, indent=2), encoding="utf-8")
    if qc.quality_passport is not None:
        passport_path = out_path.with_suffix(".passport.json")
        passport_path.write_text(json.dumps(dump_model(qc.quality_passport), indent=2), encoding="utf-8")

    if progress_cb:
        progress_cb("done", 100, f"Finished ({qc.status})")
    return qc


def default_session_output_path(input_wav: str | Path, base_output_dir: str | Path = "outputs") -> Path:
    stem = Path(input_wav).stem
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = Path(base_output_dir) / f"{stem}_{stamp}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{stem}_master.wav"

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mastercli.core.engine import default_session_output_path, run_mastering_chain
from mastercli.guardrails.sanitizer import sanitize_recipe_text
from mastercli.schemas.compat import dump_model
from mastercli.metering.analyzer import analyze_audio, build_ai_prompt, build_qc_report
from mastercli.plugins.verifier import inspect_vst3, smoke_test_vst3


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mastercli", description="Offline AI-assisted song mastering CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_an = sub.add_parser("analyze", help="Analyze an input WAV and generate analysis.v1 JSON.")
    p_an.add_argument("input_wav")
    p_an.add_argument("--target-lufs", type=float, default=-14.0)
    p_an.add_argument("--ceiling-dbtp", type=float, default=-1.0)
    p_an.add_argument("--genre", default="general")
    p_an.add_argument("--ref", default="", help="Optional reference WAV for 8-band spectral delta.")
    p_an.add_argument("--out", default="analysis.v1.json")
    p_an.add_argument("--prompt-out", default="")

    p_ms = sub.add_parser("master", help="Validate recipe.v1 JSON and render mastered WAV.")
    p_ms.add_argument("input_wav")
    p_ms.add_argument("--recipe", required=True)
    p_ms.add_argument("--out", default="")
    p_ms.add_argument("--strict", action="store_true")
    p_ms.add_argument("--no-vst3", action="store_true")
    p_ms.add_argument("--export-dry-ab", action="store_true", help="Also export a loudness-matched dry WAV.")
    p_ms.add_argument("--plots", action="store_true", help="Export static dark-theme QC PNG charts into the output folder.")
    p_ms.add_argument("--no-optimize", action="store_true", help="Disable closed-loop loudness/peak/codec optimization.")
    p_ms.add_argument("--max-iterations", type=int, default=5, help="Maximum closed-loop optimization passes (1-8).")

    p_vf = sub.add_parser("verify", help="Run post-master QC checks on a rendered WAV.")
    p_vf.add_argument("master_wav")
    p_vf.add_argument("--target-lufs", type=float, default=-14.0)
    p_vf.add_argument("--ceiling-dbtp", type=float, default=-1.0)

    p_in = sub.add_parser("inspect-vst3", help="Print parameter names and ranges for a VST3/AU plugin.")
    p_in.add_argument("plugin_path")

    p_tp = sub.add_parser("test-plugins", help="Smoke-test a VST3 plugin with a 1-second test tone.")
    p_tp.add_argument("plugin_path")

    p_bt = sub.add_parser("batch", help="Batch/album master a folder using album.yaml manifest.")
    p_bt.add_argument("folder", help="Folder containing album.yaml (or direct path to album.yaml).")
    p_bt.add_argument("--out", default="", help="Optional output folder (defaults to <folder>/mastered_album).")
    p_bt.add_argument("--no-vst3", action="store_true")
    p_bt.add_argument("--export-dry-ab", action="store_true")
    p_bt.add_argument("--plots", action="store_true")

    p_bm = sub.add_parser("benchmark", help="Run reproducible DSP, oversampling, and metering benchmark suite.")
    p_bm.add_argument("--extended", action="store_true", help="Run multi-sample-rate extended validation.")
    p_bm.add_argument("--ffmpeg", action="store_true", help="Include FFmpeg ebur128 cross-check when available.")
    p_bm.add_argument("--out", default="", help="Optional JSON output file path.")

    p_lt = sub.add_parser("listening-test", help="Export loudness-matched blind ABX or multi-stimulus listening pack.")
    p_lt.add_argument("reference_wav", help="Reference or dry mix WAV.")
    p_lt.add_argument("master_wav", help="Primary master WAV candidate.")
    p_lt.add_argument("--extra", nargs="*", default=[], help="Optional additional candidate WAV paths.")
    p_lt.add_argument("--mode", choices=["impairment_preference", "abx"], default="impairment_preference")
    p_lt.add_argument("--seed", type=int, default=42)
    p_lt.add_argument("--duration", type=float, default=12.0)
    p_lt.add_argument("--out", default="", help="Output folder (defaults to <master_dir>/listening_test).")

    p_st = sub.add_parser("stems", help="Process aligned vocal + instrumental stems with optional sidechain ducking.")
    p_st.add_argument("vocal_wav", help="Aligned vocal stem WAV.")
    p_st.add_argument("inst_wav", help="Aligned instrumental stem WAV.")
    p_st.add_argument("--out", required=True, help="Output mastered WAV.")
    p_st.add_argument("--vocal-recipe", default="", help="Optional vocal stem recipe.v1 JSON.")
    p_st.add_argument("--inst-recipe", default="", help="Optional instrumental stem recipe.v1 JSON.")
    p_st.add_argument("--master-recipe", default="", help="Optional shared master recipe.v1 JSON.")
    p_st.add_argument("--sidechain-duck", action="store_true", help="Enable conservative vocal-triggered dynamic EQ.")
    p_st.add_argument("--sidechain-max-cut-db", type=float, default=1.5)
    p_st.add_argument("--no-optimize", action="store_true")

    p_va = sub.add_parser("vocal-analyze", help="Analyze an isolated vocal recording (restoration, pitch, phrases).")
    p_va.add_argument("input_wav", help="Isolated vocal WAV file.")
    p_va.add_argument("--key", default=None, help="Optional musical key (e.g. C, F#, A).")
    p_va.add_argument("--scale", choices=["chromatic", "major", "minor"], default="chromatic")
    p_va.add_argument("--out", required=True, help="Output vocal_analysis.v1 JSON.")
    p_va.add_argument("--prompt-out", default="", help="Optional vocal production AI prompt text file.")

    p_vp = sub.add_parser("vocal-produce", help="Process an isolated vocal using a strict vocal_recipe.v1 JSON.")
    p_vp.add_argument("input_wav", help="Isolated vocal WAV file.")
    p_vp.add_argument("--recipe", required=True, help="vocal_recipe.v1 JSON file.")
    p_vp.add_argument("--out", required=True, help="Output processed vocal stem WAV.")

    args = parser.parse_args(argv)

    if args.cmd == "analyze":
        report = analyze_audio(
            args.input_wav,
            target_lufs=args.target_lufs,
            ceiling_dbtp=args.ceiling_dbtp,
            genre=args.genre,
            ref_path=args.ref or None,
        )
        Path(args.out).write_text(json.dumps(dump_model(report), indent=2), encoding="utf-8")
        print(f"Saved analysis -> {args.out}")
        if args.prompt_out:
            Path(args.prompt_out).write_text(build_ai_prompt(report), encoding="utf-8")
            print(f"Saved AI prompt -> {args.prompt_out}")
        return 0

    if args.cmd == "master":
        raw = Path(args.recipe).read_text(encoding="utf-8")
        res = sanitize_recipe_text(raw, strict=args.strict)
        for w in res.warnings:
            print(f"[WARN] {w}")
        out_wav = Path(args.out) if args.out else default_session_output_path(args.input_wav)
        qc = run_mastering_chain(
            args.input_wav,
            res.recipe,
            out_wav,
            prefer_vst3=not args.no_vst3,
            export_dry_ab=args.export_dry_ab,
            export_plots=args.plots,
            optimize=not args.no_optimize,
            max_opt_iterations=args.max_iterations,
        )
        print(json.dumps(dump_model(qc), indent=2))
        return 0

    if args.cmd == "verify":
        qc = build_qc_report(args.master_wav, target_lufs=args.target_lufs, ceiling_dbtp=args.ceiling_dbtp)
        print(json.dumps(dump_model(qc), indent=2))
        return 0

    if args.cmd == "inspect-vst3":
        print(json.dumps(inspect_vst3(args.plugin_path), indent=2))
        return 0

    if args.cmd == "test-plugins":
        ok = smoke_test_vst3(args.plugin_path)
        print("PASS" if ok else "FAIL")
        return 0 if ok else 1

    if args.cmd == "batch":
        from mastercli.workflow.batch import run_batch_mastering

        res = run_batch_mastering(
            args.folder,
            output_dir=args.out or None,
            prefer_vst3=not args.no_vst3,
            export_dry_ab=args.export_dry_ab,
            export_plots=args.plots,
        )
        print(res.summary_path.read_text(encoding="utf-8"))
        return 0

    if args.cmd == "benchmark":
        from mastercli.benchmark.suite import run_dsp_benchmark_suite

        report = run_dsp_benchmark_suite(
            mode="extended" if args.extended else "quick",
            include_ffmpeg=bool(args.ffmpeg),
        )
        txt = json.dumps(report, indent=2)
        if args.out:
            Path(args.out).write_text(txt, encoding="utf-8")
            print(f"Saved benchmark report -> {args.out}")
        else:
            print(txt)
        return 0 if report["all_passed"] else 1

    if args.cmd == "listening-test":
        from mastercli.workflow.listening_test import export_listening_test_pack

        cands: dict[str, str | Path] = {"master": args.master_wav}
        for idx, extra_p in enumerate(args.extra, start=1):
            cands[f"alt_{idx}_{Path(extra_p).stem}"] = extra_p
        out_dir = Path(args.out) if args.out else (Path(args.master_wav).parent / "listening_test")
        pack = export_listening_test_pack(
            args.reference_wav,
            cands,
            out_dir,
            mode=args.mode,
            excerpt_duration_sec=args.duration,
            seed=args.seed,
        )
        print(json.dumps(pack, indent=2))
        return 0

    if args.cmd == "stems":
        from mastercli.workflow.stem_processing import process_aligned_stems

        v_rec = sanitize_recipe_text(Path(args.vocal_recipe).read_text(encoding="utf-8")).recipe if args.vocal_recipe else None
        i_rec = sanitize_recipe_text(Path(args.inst_recipe).read_text(encoding="utf-8")).recipe if args.inst_recipe else None
        m_rec = sanitize_recipe_text(Path(args.master_recipe).read_text(encoding="utf-8")).recipe if args.master_recipe else None
        rep = process_aligned_stems(
            args.vocal_wav,
            args.inst_wav,
            args.out,
            vocal_recipe=v_rec,
            inst_recipe=i_rec,
            master_recipe=m_rec,
            enable_vocal_sidechain_ducking=bool(args.sidechain_duck),
            sidechain_max_cut_db=float(args.sidechain_max_cut_db),
            optimize=not args.no_optimize,
        )
        print(json.dumps(rep["qc"], indent=2))
        return 0 if rep["qc"]["status"] != "FAIL" else 1

    if args.cmd == "vocal-analyze":
        from mastercli.workflow.vocal_production import analyze_isolated_vocal, build_vocal_production_prompt

        rep = analyze_isolated_vocal(args.input_wav, key=args.key, scale=args.scale)
        Path(args.out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"Saved vocal analysis -> {args.out}")
        if args.prompt_out:
            Path(args.prompt_out).write_text(build_vocal_production_prompt(rep), encoding="utf-8")
            print(f"Saved vocal prompt -> {args.prompt_out}")
        return 0

    if args.cmd == "vocal-produce":
        from mastercli.workflow.vocal_production import run_vocal_production, sanitize_vocal_recipe_text

        rec = sanitize_vocal_recipe_text(Path(args.recipe).read_text(encoding="utf-8"))
        qc = run_vocal_production(args.input_wav, rec, args.out)
        print(json.dumps(qc, indent=2))
        return 0 if qc["status"] == "PASS" else 1

    return 0


if __name__ == "__main__":
    sys.exit(main())

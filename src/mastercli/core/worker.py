from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mastercli.core.engine import default_session_output_path, run_mastering_chain
from mastercli.guardrails.sanitizer import sanitize_recipe_text
from mastercli.schemas.compat import dump_model
from mastercli.metering.analyzer import analyze_audio, build_ai_prompt


def _emit(payload: dict) -> None:
    print(json.dumps(payload), flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mastercli-worker")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_an = sub.add_parser("analyze")
    p_an.add_argument("input_wav")
    p_an.add_argument("--target-lufs", type=float, default=-14.0)
    p_an.add_argument("--ceiling-dbtp", type=float, default=-1.0)
    p_an.add_argument("--genre", default="general")
    p_an.add_argument("--ref", default="")
    p_an.add_argument("--out", required=True)

    p_ms = sub.add_parser("master")
    p_ms.add_argument("input_wav")
    p_ms.add_argument("--recipe", required=True)
    p_ms.add_argument("--out", default="")
    p_ms.add_argument("--no-vst3", action="store_true")
    p_ms.add_argument("--export-dry-ab", action="store_true")
    p_ms.add_argument("--plots", action="store_true")
    p_ms.add_argument("--no-optimize", action="store_true")
    p_ms.add_argument("--max-iterations", type=int, default=5)
    p_ms.add_argument("--vst3-crash-recovered", action="store_true")

    args = parser.parse_args(argv)

    try:
        if args.cmd == "analyze":
            _emit({"event": "progress", "stage": "analyze", "pct": 25, "message": "Analyzing audio..."})
            report = analyze_audio(
                args.input_wav,
                target_lufs=args.target_lufs,
                ceiling_dbtp=args.ceiling_dbtp,
                genre=args.genre,
                ref_path=args.ref or None,
            )
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(dump_model(report), indent=2), encoding="utf-8")
            prompt_path = out_path.with_suffix(".prompt.txt")
            prompt_path.write_text(build_ai_prompt(report), encoding="utf-8")
            _emit({
                "event": "result",
                "analysis_path": str(out_path.resolve()),
                "prompt_path": str(prompt_path.resolve()),
                "analysis": dump_model(report),
            })
            return 0

        if args.cmd == "master":
            raw = Path(args.recipe).read_text(encoding="utf-8")
            sanitized = sanitize_recipe_text(raw)
            out_wav = Path(args.out) if args.out else default_session_output_path(args.input_wav)

            def on_prog(stage: str, pct: int, message: str) -> None:
                _emit({"event": "progress", "stage": stage, "pct": pct, "message": message})

            qc = run_mastering_chain(
                args.input_wav,
                sanitized.recipe,
                out_wav,
                prefer_vst3=not args.no_vst3,
                progress_cb=on_prog,
                export_dry_ab=args.export_dry_ab,
                export_plots=args.plots,
                optimize=not args.no_optimize,
                max_opt_iterations=args.max_iterations,
                vst3_crash_recovered=args.vst3_crash_recovered,
            )
            result_payload = {
                "event": "result",
                "output_wav": str(out_wav.resolve()),
                "warnings": sanitized.warnings,
                "qc": dump_model(qc),
            }
            if args.export_dry_ab:
                from mastercli.workflow.ab_match import dry_matched_output_path

                result_payload["dry_matched_wav"] = str(dry_matched_output_path(out_wav).resolve())
            if args.plots:
                out_dir = out_wav.parent.resolve()
                result_payload["plots"] = {
                    "spectrum_compare": str(out_dir / "spectrum_compare.png"),
                    "lufs_timeline": str(out_dir / "lufs_timeline.png"),
                    "goniometer": str(out_dir / "goniometer.png"),
                }
            _emit(result_payload)
            return 0
    except Exception as exc:
        _emit({"event": "error", "message": str(exc)})
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

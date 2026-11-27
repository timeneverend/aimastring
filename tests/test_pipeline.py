from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from mastercli.core.engine import run_mastering_chain
from mastercli.guardrails.sanitizer import sanitize_recipe_text
from mastercli.schemas.compat import dump_model
from mastercli.metering.analyzer import analyze_audio, build_ai_prompt


def _make_test_wav(path: Path, sr: int = 48000, duration_sec: float = 4.0) -> None:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    left = 0.12 * np.sin(2.0 * np.pi * 110.0 * t) + 0.08 * np.sin(2.0 * np.pi * 440.0 * t)
    right = 0.12 * np.sin(2.0 * np.pi * 110.0 * t) + 0.08 * np.sin(2.0 * np.pi * 442.0 * t)
    stereo = np.column_stack([left, right]).astype(np.float32)
    wavfile.write(str(path), sr, stereo)


class TestMasterPipeline(unittest.TestCase):
    def test_sanitizer_strips_fences_clamps_and_enforces_limiter_last(self) -> None:
        raw = '''Here is your mastering recipe:
```json
{
  "schema_version": "recipe.v1",
  "chain": [
    {"module": "limiter", "bypass": true, "params": {"target_lufs": -2.0, "ceiling_dbtp": 0.5}},
    {"module": "eq", "bypass": false, "params": {"bands": [{"freq_hz": 250, "gain_db": 25.0, "q": 1.0}]}},
  ]
}
```'''
        res = sanitize_recipe_text(raw)
        self.assertEqual(res.recipe.chain[-1].module, "limiter")
        self.assertFalse(res.recipe.chain[-1].bypass)
        self.assertLessEqual(res.recipe.chain[-1].params.ceiling_dbtp, -0.1)
        self.assertEqual(res.recipe.chain[0].params.bands[0].gain_db, 12.0)
        self.assertGreaterEqual(len(res.warnings), 3)

    def test_end_to_end_analyze_and_master_builtin(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            in_wav = td_path / "mix.wav"
            out_wav = td_path / "master.wav"
            _make_test_wav(in_wav)

            report = analyze_audio(in_wav, target_lufs=-14.0)
            self.assertEqual(report.schema_version, "analysis.v1")
            prompt = build_ai_prompt(report)
            self.assertIn("analysis.v1", prompt)

            fixture = Path(__file__).parent / "fixtures" / "sample_recipe.json"
            sanitized = sanitize_recipe_text(fixture.read_text(encoding="utf-8"))
            qc = run_mastering_chain(in_wav, sanitized.recipe, out_wav, prefer_vst3=False)

            self.assertTrue(out_wav.exists())
            self.assertLessEqual(qc.actual_true_peak_dbtp, -0.85)
            self.assertLess(abs(qc.actual_lufs - (-14.0)), 1.5)

    def test_worker_subprocess_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            in_wav = td_path / "mix.wav"
            an_json = td_path / "analysis.json"
            _make_test_wav(in_wav)

            proc = subprocess.run(
                [sys.executable, "-m", "mastercli.core.worker", "analyze", str(in_wav), "--out", str(an_json)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue(an_json.exists())
            lines = [json.loads(l) for l in proc.stdout.splitlines() if l.strip().startswith("{")]
            self.assertTrue(any(l.get("event") == "result" for l in lines))

    def test_build_ai_prompt_includes_all_recipe_schema_keys_and_enums(self) -> None:
        from mastercli.schemas.recipe import (
            BusCompParams,
            EqBand,
            EqParams,
            ExportSettings,
            ImagerParams,
            LimiterParams,
            MasteringRecipe,
            PreStageParams,
            SaturationParams,
            TrackMetadata,
        )

        with tempfile.TemporaryDirectory() as td:
            in_wav = Path(td) / "mix.wav"
            _make_test_wav(in_wav, duration_sec=1.0)
            report = analyze_audio(in_wav, target_lufs=-14.0, ceiling_dbtp=-1.0)
            prompt = build_ai_prompt(report)

        # Every Pydantic field name across recipe.v1 models must appear in the prompt
        models = [
            MasteringRecipe,
            PreStageParams,
            EqParams,
            EqBand,
            BusCompParams,
            SaturationParams,
            ImagerParams,
            LimiterParams,
            ExportSettings,
            TrackMetadata,
        ]
        for model_cls in models:
            fields = getattr(model_cls, "model_fields", None) or getattr(model_cls, "__fields__", {})
            for field_name in fields:
                self.assertIn(f'"{field_name}"', prompt, f"Missing key {field_name!r} from {model_cls.__name__}")

        # Every valid enum value must appear in the prompt
        for enum_val in (
            "low_cut",
            "high_cut",
            "bell",
            "low_shelf",
            "high_shelf",
            "stereo",
            "mid",
            "side",
            "minimum",
            "linear",
            "tape",
            "tube",
            "soft_clip",
            "tpdf",
            "wav",
            "flac",
            "aiff",
            "mp3",
            "aac",
        ):
            self.assertIn(enum_val, prompt, f"Missing enum value {enum_val!r}")

        # The embedded skeleton JSON block itself must pass strict validation with zero warnings
        skeleton_section = prompt.split("RECIPE.V1 SKELETON")[1].split("INPUT ANALYSIS:")[0]
        res = sanitize_recipe_text(skeleton_section, strict=True)
        self.assertEqual(res.recipe.schema_version, "recipe.v1")
        self.assertEqual(res.warnings, [])


if __name__ == "__main__":
    unittest.main()

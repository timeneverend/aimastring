from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mastercli.core.engine import run_mastering_chain
from mastercli.guardrails.sanitizer import sanitize_recipe_text
from mastercli.io.loader import load_audio
from mastercli.plugins.registry import build_processor_for_module
from mastercli.plugins.vst3_adapter import VST3Adapter

FIXTURE_WAV = Path(__file__).parent / "fixtures" / "test_mix_5s.wav"
VST3_DIR = Path("C:/Program Files/Common Files/VST3")
HAS_FREEEQ8 = (VST3_DIR / "FreeEQ8.vst3").exists()
HAS_VERSATILE_COMP = (VST3_DIR / "Versatile Compressor.vst3").exists()


def _stereo_vst3_recipe() -> dict:
    return {
        "schema_version": "recipe.v1",
        "rationale": "VST3 integration test with stereo FreeEQ8 bands, Versatile Compressor, and -1.0 dBTP limiter.",
        "chain": [
            {
                "module": "pre_stage",
                "bypass": False,
                "params": {"gain_db": 0.0, "remove_dc": True, "hpf_hz": 25.0, "hpf_slope_db": 18},
            },
            {
                "module": "eq",
                "bypass": False,
                "params": {
                    "phase_mode": "minimum",
                    "bands": [
                        {"channel": "stereo", "type": "bell", "freq_hz": 240.0, "gain_db": -1.5, "q": 1.4},
                        {"channel": "stereo", "type": "high_shelf", "freq_hz": 8500.0, "gain_db": 1.2, "q": 0.7},
                    ],
                },
            },
            {
                "module": "bus_comp",
                "bypass": False,
                "params": {
                    "threshold_db": -18.0,
                    "ratio": 1.8,
                    "attack_ms": 30.0,
                    "release_ms": 150.0,
                    "makeup_db": 0.5,
                    "mix": 1.0,
                },
            },
            {
                "module": "saturation",
                "bypass": False,
                "params": {"mode": "tape", "drive_db": 1.2, "mix": 0.2, "oversample": 4},
            },
            {
                "module": "imager",
                "bypass": False,
                "params": {"mono_below_hz": 160.0, "mid_width": 1.0, "high_width": 1.05, "high_crossover_hz": 2000.0},
            },
            {
                "module": "limiter",
                "bypass": False,
                "params": {
                    "target_lufs": -14.0,
                    "ceiling_dbtp": -1.0,
                    "lookahead_ms": 2.0,
                    "release_ms": 80.0,
                    "oversample": 4,
                },
            },
        ],
        "export": {
            "format": "wav",
            "sample_rate_hz": 48000,
            "bit_depth": 24,
            "dither": "none",
            "fade_in_ms": 10.0,
            "fade_out_ms": 100.0,
        },
    }


class TestVST3Integration(unittest.TestCase):
    def test_5s_fixture_exists_and_valid(self) -> None:
        self.assertTrue(FIXTURE_WAV.exists(), f"Missing 5-second WAV fixture: {FIXTURE_WAV}")
        loaded = load_audio(FIXTURE_WAV)
        self.assertEqual(loaded.sample_rate, 48000)
        self.assertEqual(loaded.channels, 2)
        self.assertAlmostEqual(loaded.data.shape[0] / loaded.sample_rate, 5.0, places=2)

    @unittest.skipUnless(HAS_FREEEQ8 and HAS_VERSATILE_COMP, "Requires FreeEQ8.vst3 and Versatile Compressor.vst3")
    def test_vst3_end_to_end_chain_respects_ceiling(self) -> None:
        sanitized = sanitize_recipe_text(json.dumps(_stereo_vst3_recipe()))
        recipe = sanitized.recipe

        eq_mod = next(m for m in recipe.chain if m.module == "eq")
        comp_mod = next(m for m in recipe.chain if m.module == "bus_comp")
        eq_proc = build_processor_for_module(eq_mod, prefer_vst3=True)
        comp_proc = build_processor_for_module(comp_mod, prefer_vst3=True)

        self.assertIsInstance(eq_proc, VST3Adapter)
        self.assertEqual(eq_proc.plugin_path.name, "FreeEQ8.vst3")
        self.assertIsInstance(comp_proc, VST3Adapter)
        self.assertEqual(comp_proc.plugin_path.name, "Versatile Compressor.vst3")

        stage_logs: list[tuple[str, str]] = []

        def on_progress(stage: str, pct: int, message: str) -> None:
            stage_logs.append((stage, message))

        with tempfile.TemporaryDirectory() as td:
            out_wav = Path(td) / "vst3_master.wav"
            qc = run_mastering_chain(
                FIXTURE_WAV,
                recipe,
                out_wav,
                prefer_vst3=True,
                progress_cb=on_progress,
            )

            self.assertTrue(out_wav.exists())
            rendered = load_audio(out_wav)
            self.assertTrue(np.all(np.isfinite(rendered.data)))
            self.assertGreater(float(np.max(np.abs(rendered.data))), 1e-3)

            self.assertTrue(any(s == "eq" and "(VST3)" in m for s, m in stage_logs))
            self.assertTrue(any(s == "bus_comp" and "(VST3)" in m for s, m in stage_logs))

            self.assertLessEqual(qc.actual_true_peak_dbtp, -0.95)
            self.assertNotEqual(qc.status, "FAIL")


if __name__ == "__main__":
    unittest.main()

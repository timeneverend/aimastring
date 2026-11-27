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
from mastercli.io.loader import load_audio
from mastercli.metering.analyzer import measure_lufs_and_true_peak
from mastercli.workflow.ab_match import dry_matched_output_path, export_loudness_matched_dry


def _make_quiet_mix(path: Path, sr: int = 48000, duration_sec: float = 4.0) -> None:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    left = 0.05 * np.sin(2.0 * np.pi * 180.0 * t) + 0.03 * np.sin(2.0 * np.pi * 660.0 * t)
    right = 0.05 * np.sin(2.0 * np.pi * 180.0 * t) + 0.03 * np.sin(2.0 * np.pi * 663.0 * t)
    stereo = np.column_stack([left, right]).astype(np.float32)
    wavfile.write(str(path), sr, stereo)


class TestAbMatch(unittest.TestCase):
    def test_export_loudness_matched_dry_hits_minus_14_lufs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            in_wav = td_path / "mix.wav"
            master_wav = td_path / "mix_master.wav"
            _make_quiet_mix(in_wav)

            dry_out = export_loudness_matched_dry(in_wav, master_wav, target_lufs=-14.0)
            self.assertEqual(dry_out, dry_matched_output_path(master_wav))
            self.assertTrue(dry_out.exists())

            loaded = load_audio(dry_out)
            self.assertTrue(np.all(np.isfinite(loaded.data)))
            metrics = measure_lufs_and_true_peak(loaded.data, loaded.sample_rate)
            self.assertLess(abs(metrics["integrated_lufs"] - (-14.0)), 0.5)

    def test_run_mastering_chain_exports_companion_dry_ab(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            in_wav = td_path / "mix.wav"
            out_wav = td_path / "mix_master.wav"
            _make_quiet_mix(in_wav)

            fixture = Path(__file__).parent / "fixtures" / "sample_recipe.json"
            sanitized = sanitize_recipe_text(fixture.read_text(encoding="utf-8"))
            run_mastering_chain(
                in_wav,
                sanitized.recipe,
                out_wav,
                prefer_vst3=False,
                export_dry_ab=True,
            )

            expected_dry = dry_matched_output_path(out_wav)
            self.assertTrue(out_wav.exists())
            self.assertTrue(expected_dry.exists())
            loaded = load_audio(expected_dry)
            metrics = measure_lufs_and_true_peak(loaded.data, loaded.sample_rate)
            master = load_audio(out_wav)
            actual = measure_lufs_and_true_peak(master.data, master.sample_rate)["integrated_lufs"]
            self.assertLess(abs(metrics["integrated_lufs"] - actual), 0.6)

    def test_worker_cli_export_dry_ab_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            in_wav = td_path / "mix.wav"
            out_wav = td_path / "mix_master.wav"
            _make_quiet_mix(in_wav)
            fixture = Path(__file__).parent / "fixtures" / "sample_recipe.json"

            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "mastercli.core.worker",
                    "master",
                    str(in_wav),
                    "--recipe",
                    str(fixture),
                    "--out",
                    str(out_wav),
                    "--no-vst3",
                    "--export-dry-ab",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            results = [
                json.loads(line)
                for line in proc.stdout.splitlines()
                if line.strip().startswith("{") and json.loads(line).get("event") == "result"
            ]
            self.assertEqual(len(results), 1)
            dry_path = Path(results[0]["dry_matched_wav"])
            self.assertTrue(dry_path.exists())


if __name__ == "__main__":
    unittest.main()

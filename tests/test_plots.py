from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.io import wavfile

from mastercli.core.engine import run_mastering_chain
from mastercli.guardrails.sanitizer import sanitize_recipe_text
from mastercli.workflow.plots import export_qc_plots

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _make_stereo_wav(path: Path, sr: int = 48000, duration_sec: float = 3.5) -> None:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    rng = np.random.default_rng(7)
    noise = 0.015 * rng.standard_normal(len(t))
    left = noise + 0.14 * np.sin(2.0 * np.pi * 110.0 * t) + 0.07 * np.sin(2.0 * np.pi * 1000.0 * t)
    right = noise + 0.14 * np.sin(2.0 * np.pi * 110.0 * t) + 0.07 * np.sin(2.0 * np.pi * 1004.0 * t)
    stereo = np.column_stack([left, right]).astype(np.float32)
    wavfile.write(str(path), sr, stereo)


class TestStaticQcPlots(unittest.TestCase):
    def test_export_qc_plots_writes_three_valid_pngs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            dry_wav = td_path / "dry.wav"
            master_wav = td_path / "master.wav"
            out_dir = td_path / "plots_out"
            _make_stereo_wav(dry_wav)
            _make_stereo_wav(master_wav)

            paths = export_qc_plots(dry_wav, master_wav, output_dir=out_dir, target_lufs=-14.0)
            self.assertEqual(set(paths.keys()), {"spectrum_compare", "lufs_timeline", "goniometer"})

            for key, filename in (
                ("spectrum_compare", "spectrum_compare.png"),
                ("lufs_timeline", "lufs_timeline.png"),
                ("goniometer", "goniometer.png"),
            ):
                p = paths[key]
                self.assertEqual(p.name, filename)
                self.assertTrue(p.exists(), f"{filename} was not created")
                data = p.read_bytes()
                self.assertGreater(len(data), 1000, f"{filename} looks unexpectedly small")
                self.assertTrue(data.startswith(PNG_MAGIC), f"{filename} is not a valid PNG")

    def test_run_mastering_chain_and_worker_plots_flag(self) -> None:
        fixture = Path(__file__).parent / "fixtures" / "sample_recipe.json"
        sanitized = sanitize_recipe_text(fixture.read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            in_wav = td_path / "mix.wav"
            session_dir = td_path / "session_v1"
            out_wav = session_dir / "mix_master.wav"
            _make_stereo_wav(in_wav)

            run_mastering_chain(
                in_wav,
                sanitized.recipe,
                out_wav,
                prefer_vst3=False,
                export_plots=True,
            )
            for fname in ("spectrum_compare.png", "lufs_timeline.png", "goniometer.png"):
                self.assertTrue((session_dir / fname).exists(), f"Missing {fname} from engine run")

            worker_dir = td_path / "worker_session"
            worker_out = worker_dir / "mix_master.wav"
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
                    str(worker_out),
                    "--no-vst3",
                    "--plots",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            events = [json.loads(l) for l in proc.stdout.splitlines() if l.strip().startswith("{")]
            res_ev = next(ev for ev in events if ev.get("event") == "result")
            self.assertIn("plots", res_ev)
            for key in ("spectrum_compare", "lufs_timeline", "goniometer"):
                self.assertTrue(Path(res_ev["plots"][key]).exists())

    def test_missing_matplotlib_raises_helpful_import_error(self) -> None:
        with mock.patch.dict(sys.modules, {"matplotlib": None}):
            with self.assertRaises(ImportError) as ctx:
                export_qc_plots("dry.wav", "master.wav")
            self.assertIn(".[plots]", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

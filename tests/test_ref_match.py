from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from mastercli.cli import main as cli_main
from mastercli.metering.analyzer import analyze_audio, build_ai_prompt
from mastercli.workflow.ref_match import (
    BAND_DEFS,
    compute_reference_delta,
    compute_reference_delta_from_arrays,
)


def _write_tone_wav(
    path: Path,
    freqs_amps: list[tuple[float, float]],
    sr: int = 48000,
    duration_sec: float = 2.0,
) -> None:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    sig = np.zeros_like(t)
    for freq, amp in freqs_amps:
        sig += amp * np.sin(2.0 * np.pi * freq * t)
    stereo = np.column_stack([sig, sig]).astype(np.float32)
    wavfile.write(str(path), sr, stereo)


class TestReferenceSpectralMatch(unittest.TestCase):
    def test_identical_audio_has_zero_delta(self) -> None:
        sr = 48000
        t = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False)
        sig = 0.2 * np.sin(2.0 * np.pi * 100.0 * t) + 0.1 * np.sin(2.0 * np.pi * 1000.0 * t)
        audio = np.column_stack([sig, sig])

        delta = compute_reference_delta_from_arrays(audio, sr, audio, sr)
        self.assertEqual(set(delta.keys()), set(BAND_DEFS.keys()))
        for band, val in delta.items():
            self.assertEqual(val, 0.0, f"Expected 0.0 dB delta for {band}")

    def test_delta_is_loudness_invariant(self) -> None:
        sr = 48000
        t = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False)
        rng = np.random.default_rng(42)
        broadband = 0.02 * rng.standard_normal(len(t))
        sig = broadband + 0.25 * np.sin(2.0 * np.pi * 120.0 * t) + 0.15 * np.sin(2.0 * np.pi * 2500.0 * t)
        audio = np.column_stack([sig, sig])
        quieter_ref = audio * 0.5  # -6 dB overall gain shift

        delta = compute_reference_delta_from_arrays(audio, sr, quieter_ref, sr)
        for band, val in delta.items():
            self.assertAlmostEqual(val, 0.0, delta=0.05, msg=f"Loudness shift affected {band}")

    def test_tonal_difference_sign_convention(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            mix_wav = td_path / "mix.wav"
            ref_wav = td_path / "ref.wav"
            # Mix is bright (strong 4 kHz presence, weak 100 Hz bass)
            _write_tone_wav(mix_wav, [(100.0, 0.05), (1000.0, 0.10), (4000.0, 0.30)])
            # Ref is warm (strong 100 Hz bass, weak 4 kHz presence)
            _write_tone_wav(ref_wav, [(100.0, 0.30), (1000.0, 0.10), (4000.0, 0.05)])

            delta = compute_reference_delta(mix_wav, ref_wav)
            # ref - mix: positive in bass (boost mix bass), negative in presence (cut mix presence)
            self.assertGreater(delta["bass_60_150"], 10.0)
            self.assertLess(delta["presence_3k_6k"], -10.0)

            report = analyze_audio(mix_wav, ref_path=ref_wav)
            self.assertIsNotNone(report.target_context.reference_delta_db)
            self.assertEqual(report.target_context.reference_delta_db, delta)
            prompt = build_ai_prompt(report)
            self.assertIn("reference_delta_db", prompt)

    def test_cli_and_worker_analyze_with_ref_flag(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            mix_wav = td_path / "mix.wav"
            ref_wav = td_path / "ref.wav"
            cli_out = td_path / "cli_analysis.json"
            worker_out = td_path / "worker_analysis.json"
            _write_tone_wav(mix_wav, [(100.0, 0.05), (4000.0, 0.25)])
            _write_tone_wav(ref_wav, [(100.0, 0.25), (4000.0, 0.05)])

            rc = cli_main(["analyze", str(mix_wav), "--ref", str(ref_wav), "--out", str(cli_out)])
            self.assertEqual(rc, 0)
            cli_data = json.loads(cli_out.read_text(encoding="utf-8"))
            self.assertIsInstance(cli_data["target_context"]["reference_delta_db"], dict)
            self.assertEqual(set(cli_data["target_context"]["reference_delta_db"].keys()), set(BAND_DEFS.keys()))

            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "mastercli.core.worker",
                    "analyze",
                    str(mix_wav),
                    "--ref",
                    str(ref_wav),
                    "--out",
                    str(worker_out),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue(worker_out.exists())
            worker_data = json.loads(worker_out.read_text(encoding="utf-8"))
            self.assertEqual(
                worker_data["target_context"]["reference_delta_db"],
                cli_data["target_context"]["reference_delta_db"],
            )
            events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip().startswith("{")]
            self.assertTrue(any(ev.get("event") == "result" for ev in events))


if __name__ == "__main__":
    unittest.main()

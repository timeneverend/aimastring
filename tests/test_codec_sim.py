from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile

from mastercli.metering.analyzer import build_qc_report
from mastercli.schemas.qc import CodecCheckResult
from mastercli.workflow.codec_sim import format_codec_check_banner, run_codec_simulation


def _write_tone_wav(path: Path, amp: float = 0.25, sr: int = 48000, dur: float = 2.0) -> None:
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
    sig = amp * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.column_stack([sig, sig]).astype(np.float32)
    wavfile.write(str(path), sr, stereo)


class TestCodecSim(unittest.TestCase):
    def test_codec_sim_pass_when_post_codec_peaks_below_zero(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wav_path = Path(td) / "master.wav"
            _write_tone_wav(wav_path, amp=0.25)

            with (
                patch("mastercli.workflow.codec_sim.resolve_ffmpeg_path", return_value="ffmpeg"),
                patch("mastercli.workflow.codec_sim._transcode_and_measure_tp", side_effect=[-0.85, -0.72]),
            ):
                res = run_codec_simulation(wav_path)

            self.assertEqual(res.status, "PASS")
            self.assertEqual(res.aac_status, "PASS")
            self.assertEqual(res.mp3_status, "PASS")
            self.assertAlmostEqual(res.aac_256k_dbtp, -0.85, places=2)
            self.assertAlmostEqual(res.mp3_320k_dbtp, -0.72, places=2)

            banner, status = format_codec_check_banner(res)
            self.assertEqual(status, "PASS")
            self.assertIn("AAC/MP3 Codec Check: PASS", banner)

    def test_codec_sim_warn_when_post_codec_clips(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wav_path = Path(td) / "master.wav"
            _write_tone_wav(wav_path, amp=0.25)

            with (
                patch("mastercli.workflow.codec_sim.resolve_ffmpeg_path", return_value="ffmpeg"),
                patch("mastercli.workflow.codec_sim._transcode_and_measure_tp", side_effect=[0.34, -0.15]),
            ):
                res = run_codec_simulation(wav_path)

            self.assertEqual(res.status, "WARN")
            self.assertEqual(res.aac_status, "WARN")
            self.assertEqual(res.mp3_status, "PASS")

            banner, status = format_codec_check_banner(res)
            self.assertEqual(status, "WARN")
            self.assertIn("AAC/MP3 Codec Check: WARN", banner)

    def test_codec_sim_skips_gracefully_without_ffmpeg(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wav_path = Path(td) / "master.wav"
            _write_tone_wav(wav_path, amp=0.25)

            with patch("mastercli.workflow.codec_sim.resolve_ffmpeg_path", return_value=None):
                res = run_codec_simulation(wav_path)

            self.assertEqual(res.status, "SKIPPED")
            self.assertIsNone(res.aac_256k_dbtp)
            self.assertIsNone(res.mp3_320k_dbtp)

    def test_qc_report_escalates_to_warn_on_codec_clipping(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wav_path = Path(td) / "master.wav"
            _write_tone_wav(wav_path, amp=0.25)

            mock_warn = CodecCheckResult(
                status="WARN",
                threshold_dbtp=0.0,
                aac_256k_dbtp=0.25,
                mp3_320k_dbtp=0.12,
                aac_status="WARN",
                mp3_status="WARN",
                message="Post-codec True Peak exceeded +0.0 dBTP.",
            )
            with patch("mastercli.workflow.codec_sim.run_codec_simulation", return_value=mock_warn):
                qc = build_qc_report(wav_path, target_lufs=-14.0, ceiling_dbtp=-1.0, run_codec_sim=True)

            self.assertIsNotNone(qc.codec_check)
            self.assertEqual(qc.codec_check.status, "WARN")
            self.assertEqual(qc.status, "WARN")
            self.assertTrue(any("AAC/MP3 Codec Check WARN" in w for w in qc.warnings))


if __name__ == "__main__":
    unittest.main()

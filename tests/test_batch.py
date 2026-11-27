from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml
from mutagen.flac import FLAC
from mutagen.wave import WAVE
from scipy.io import wavfile

from mastercli.cli import main as cli_main
from mastercli.io.loader import load_audio
from mastercli.workflow.batch import format_cue_timestamp, load_album_manifest, run_batch_mastering


def _write_test_track(path: Path, freq_hz: float = 220.0, amp: float = 0.12, sr: int = 48000, dur: float = 3.0) -> None:
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
    left = amp * np.sin(2.0 * np.pi * freq_hz * t) + 0.04 * np.sin(2.0 * np.pi * (freq_hz * 2.0) * t)
    right = amp * np.sin(2.0 * np.pi * freq_hz * t) + 0.04 * np.sin(2.0 * np.pi * (freq_hz * 2.01) * t)
    stereo = np.column_stack([left, right]).astype(np.float32)
    wavfile.write(str(path), sr, stereo)


class TestBatchAlbumMastering(unittest.TestCase):
    def test_cue_timestamp_formatting(self) -> None:
        self.assertEqual(format_cue_timestamp(0.0), "00:00:00")
        self.assertEqual(format_cue_timestamp(2.0), "00:02:00")
        self.assertEqual(format_cue_timestamp(65.4), "01:05:30")

    def test_batch_wav_album_loudness_alignment_fades_metadata_and_cue(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            album_dir = Path(td) / "my_album"
            album_dir.mkdir()
            _write_test_track(album_dir / "track1.wav", freq_hz=180.0, amp=0.10)
            _write_test_track(album_dir / "track2.wav", freq_hz=320.0, amp=0.18)

            manifest_data = {
                "schema_version": "album.v1",
                "title": "Midnight Signals",
                "artist": "Test Artist",
                "genre": "Electronic",
                "date": "2026-11-26",
                "catalog": "1234567890123",
                "target_lufs": -14.0,
                "ceiling_dbtp": -1.0,
                "fade_in_ms": 20.0,
                "fade_out_ms": 80.0,
                "export_format": "wav",
                "sample_rate_hz": 48000,
                "bit_depth": 24,
                "tracks": [
                    {
                        "file": "track1.wav",
                        "title": "Opening Pulse",
                        "isrc": "USRC12600001",
                        "loudness_offset_lu": 0.0,
                    },
                    {
                        "file": "track2.wav",
                        "title": "Quiet Outro",
                        "isrc": "USRC12600002",
                        "loudness_offset_lu": -2.5,
                        "fade_out_ms": 150.0,
                        "pregap_sec": 2.0,
                    },
                ],
            }
            (album_dir / "album.yaml").write_text(yaml.safe_dump(manifest_data), encoding="utf-8")

            manifest, base = load_album_manifest(album_dir)
            self.assertEqual(manifest.title, "Midnight Signals")
            self.assertEqual(base, album_dir)

            result = run_batch_mastering(album_dir, prefer_vst3=False)
            self.assertEqual(len(result.tracks), 2)
            self.assertTrue(result.cue_path.exists())
            self.assertTrue(result.summary_path.exists())

            t1, t2 = result.tracks
            # Sequenced loudness alignment: Track 1 ~ -14 LUFS, Track 2 ~ -16.5 LUFS (quieter than Track 1)
            self.assertLess(abs(t1.qc.actual_lufs - (-14.0)), 1.5)
            self.assertLess(abs(t2.qc.actual_lufs - (-16.5)), 1.5)
            self.assertGreater(t1.qc.actual_lufs - t2.qc.actual_lufs, 1.5)
            self.assertLessEqual(t1.qc.actual_true_peak_dbtp, -0.85)
            self.assertLessEqual(t2.qc.actual_true_peak_dbtp, -0.85)

            # Verify head/tail fades attenuated edge samples to near-zero
            loaded_t2 = load_audio(t2.output_path)
            self.assertLess(float(np.max(np.abs(loaded_t2.data[:5]))), 0.01)
            self.assertLess(float(np.max(np.abs(loaded_t2.data[-5:]))), 0.01)

            # Verify WAV-BWF bext chunk + ID3v2 ISRC tags via mutagen
            raw_bytes = t1.output_path.read_bytes()
            self.assertIn(b"bext", raw_bytes)
            self.assertIn(b"USRC12600001", raw_bytes)
            wav_tags = WAVE(str(t1.output_path)).tags
            self.assertIsNotNone(wav_tags)
            self.assertEqual(str(wav_tags["TIT2"]), "Opening Pulse")
            self.assertEqual(str(wav_tags["TPE1"]), "Test Artist")
            self.assertEqual(str(wav_tags["TALB"]), "Midnight Signals")
            self.assertEqual(str(wav_tags["TSRC"]), "USRC12600001")
            self.assertEqual(str(wav_tags["TRCK"]), "1/2")

            # Verify CD-Text .cue sheet
            cue_text = result.cue_path.read_text(encoding="utf-8")
            self.assertIn('PERFORMER "Test Artist"', cue_text)
            self.assertIn('TITLE "Midnight Signals"', cue_text)
            self.assertIn("CATALOG 1234567890123", cue_text)
            self.assertIn("TRACK 01 AUDIO", cue_text)
            self.assertIn("ISRC USRC12600001", cue_text)
            self.assertIn("TRACK 02 AUDIO", cue_text)
            self.assertIn("ISRC USRC12600002", cue_text)
            self.assertIn("PREGAP 00:02:00", cue_text)
            self.assertIn("INDEX 01 00:00:00", cue_text)

            # Verify summary JSON
            summary = json.loads(result.summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["schema_version"], "album_qc.v1")
            self.assertEqual(len(summary["tracks"]), 2)

    def test_batch_flac_export_and_cli_entrypoint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            album_dir = Path(td) / "flac_ep"
            out_dir = Path(td) / "rendered_ep"
            album_dir.mkdir()
            _write_test_track(album_dir / "song.wav", freq_hz=260.0, amp=0.14)

            manifest_data = {
                "title": "Single EP",
                "artist": "Synth Lab",
                "export_format": "flac",
                "bit_depth": 24,
                "tracks": [
                    {"file": "song.wav", "title": "Neon Drive", "isrc": "GBABC2600099"},
                ],
            }
            (album_dir / "album.yaml").write_text(yaml.safe_dump(manifest_data), encoding="utf-8")

            rc = cli_main(["batch", str(album_dir), "--out", str(out_dir), "--no-vst3"])
            self.assertEqual(rc, 0)

            flac_file = out_dir / "01_Neon Drive.flac"
            self.assertTrue(flac_file.exists())
            fl = FLAC(str(flac_file))
            self.assertEqual(fl["TITLE"], ["Neon Drive"])
            self.assertEqual(fl["ARTIST"], ["Synth Lab"])
            self.assertEqual(fl["ALBUM"], ["Single EP"])
            self.assertEqual(fl["ISRC"], ["GBABC2600099"])
            self.assertTrue((out_dir / "Single EP.cue").exists())


if __name__ == "__main__":
    unittest.main()

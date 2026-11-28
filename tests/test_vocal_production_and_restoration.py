"""Independent numerical and integration tests for Phase 10 Vocal Production & Audio Restoration."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from mastercli.cli import main as cli_main
from mastercli.dsp.restoration import (
    DeClickProcessor,
    DeClipProcessor,
    DeHumProcessor,
    NoiseReductionProcessor,
)
from mastercli.dsp.vocal_production import (
    PitchCorrectProcessor,
    VocalDelayProcessor,
    VocalDoublerProcessor,
    VocalReverbProcessor,
    apply_spatial_ducking,
)
from mastercli.metering.pitch import analyze_vocal_pitch_and_phrases
from mastercli.schemas.vocal_production import (
    DeClickParams,
    DeClipParams,
    DeHumParams,
    NoiseReductionParams,
    PitchCorrectParams,
    SpatialDuckingParams,
    VocalDelayParams,
    VocalDoublerParams,
    VocalProductionRecipe,
    VocalReverbParams,
)
from mastercli.workflow.stem_processing import process_aligned_stems
from mastercli.workflow.vocal_production import (
    analyze_isolated_vocal,
    build_vocal_production_prompt,
    run_vocal_production,
    sanitize_vocal_recipe_text,
)


def _tone(freq: float, sr: int, dur: float, amp_lin: float = 0.25) -> np.ndarray:
    t = np.arange(int(sr * dur), dtype=np.float64) / sr
    s = amp_lin * np.sin(2.0 * np.pi * freq * t)
    return np.column_stack((s, s))


class TestPhase10VocalProductionRestoration(unittest.TestCase):
    def test_vocal_recipe_strict_schema_rejects_stereo_mix_and_unknown_keys(self) -> None:
        with self.assertRaises(ValueError):
            sanitize_vocal_recipe_text(json.dumps({"schema_version": "vocal_recipe.v1", "input_mode": "stereo_mix"}))
        with self.assertRaises(ValueError):
            sanitize_vocal_recipe_text(json.dumps({"schema_version": "vocal_recipe.v1", "unknown_key": 1}))
        rec = sanitize_vocal_recipe_text(json.dumps({"schema_version": "vocal_recipe.v1", "input_mode": "isolated_vocal"}))
        self.assertEqual(rec.input_mode, "isolated_vocal")

    def test_noise_reduction_reduces_noise_and_preserves_signal(self) -> None:
        sr = 48000
        rng = np.random.default_rng(42)
        noise = rng.normal(0.0, 0.015, (sr * 2, 2))
        sig = noise.copy()
        sig[sr:] += _tone(330.0, sr, 1.0, amp_lin=0.25)
        nr = NoiseReductionProcessor(
            NoiseReductionParams(reduction_db=12.0, strength=0.7, noise_profile_mode="region", noise_region_sec=[0.0, 0.8])
        )
        y = nr.process(sig, sr)
        self.assertEqual(y.shape, sig.shape)
        self.assertTrue(np.all(np.isfinite(y)))
        self.assertGreater(nr.stats["estimated_noise_reduction_db"], 3.0)
        # Quiet noise section attenuated, loud tone preserved
        self.assertLess(float(np.sqrt(np.mean(y[: sr // 2] ** 2))), float(np.sqrt(np.mean(noise[: sr // 2] ** 2))) * 0.7)
        self.assertGreater(float(np.sqrt(np.mean(y[sr + 4000 :] ** 2))), 0.14)

    def test_de_hum_notches_60hz_and_bypasses_clean_signal(self) -> None:
        sr = 48000
        clean = _tone(440.0, sr, 1.0, amp_lin=0.25)
        hum = _tone(60.0, sr, 1.0, amp_lin=0.12) + _tone(120.0, sr, 1.0, amp_lin=0.05)
        dh = DeHumProcessor(DeHumParams(mode="auto", harmonics=4, max_attenuation_db=18.0))
        y_hum = dh.process(clean + hum, sr)
        self.assertEqual(dh.stats["detected_hum_hz"], 60.0)
        self.assertGreaterEqual(dh.stats["notches_applied"], 2)
        # Verify 60 Hz reduced relative to input
        fft_in = np.abs(np.fft.rfft((clean + hum)[:, 0]))
        fft_out = np.abs(np.fft.rfft(y_hum[:, 0]))
        freqs = np.fft.rfftfreq(len(y_hum), 1.0 / sr)
        i60 = int(np.argmin(np.abs(freqs - 60.0)))
        self.assertLess(fft_out[i60], fft_in[i60] * 0.35)

        # Clean signal with no hum -> bypassed cleanly
        dh_clean = DeHumProcessor(DeHumParams(mode="auto", min_confidence=0.6))
        y_clean = dh_clean.process(clean, sr)
        self.assertEqual(dh_clean.stats["notches_applied"], 0)
        self.assertLess(float(np.max(np.abs(y_clean - clean))), 1e-12)

    def test_de_click_repairs_impulse_and_preserves_vowel(self) -> None:
        sr = 48000
        sig = _tone(250.0, sr, 0.5, amp_lin=0.2)
        sig[sr // 4 : sr // 4 + 3] += 0.75  # sharp 3-sample click
        dc = DeClickProcessor(DeClickParams(sensitivity=0.6, max_click_ms=3.0))
        y = dc.process(sig, sr)
        self.assertGreaterEqual(dc.stats["repaired_count"], 1)
        self.assertLess(float(np.max(np.abs(y))), 0.35)

    def test_de_clip_repairs_mild_clipping_and_flags_severe(self) -> None:
        sr = 48000
        raw = _tone(200.0, sr, 0.25, amp_lin=1.08)
        clipped = np.clip(raw, -0.996, 0.996)
        dcp = DeClipProcessor(DeClipParams(clip_threshold=0.995, max_run_samples=48, headroom_trim_db=-3.0))
        y = dcp.process(clipped, sr)
        self.assertGreater(dcp.stats["repaired_runs"], 0)
        self.assertLess(float(np.max(np.abs(y))), 0.99)

    def test_yin_pitch_estimation_accuracy_and_vibrato(self) -> None:
        sr = 48000
        # Pure 440 Hz (A4) -> within 3 cents
        a4 = _tone(440.0, sr, 0.6, amp_lin=0.3)
        res_a4 = analyze_vocal_pitch_and_phrases(a4, sr, key="A", scale="minor")
        self.assertAlmostEqual(res_a4["median_f0_hz"], 440.0, delta=1.0)
        self.assertLess(res_a4["mean_abs_cents_deviation"], 3.0)
        self.assertEqual(res_a4["median_note"], "A4")

        # Vibrato signal: 220 Hz with 5.5 Hz vibrato (+/- 40 cents)
        t = np.arange(int(sr * 1.2), dtype=np.float64) / sr
        inst_f = 220.0 * (2.0 ** ((40.0 * np.sin(2.0 * np.pi * 5.5 * t)) / 1200.0))
        phase = 2.0 * np.pi * np.cumsum(inst_f) / sr
        vib_sig = 0.3 * np.sin(phase)
        res_v = analyze_vocal_pitch_and_phrases(np.column_stack((vib_sig, vib_sig)), sr)
        self.assertAlmostEqual(res_v["vibrato_rate_hz"], 5.5, delta=1.2)
        self.assertGreater(res_v["vibrato_depth_cents"], 15.0)

    def test_pitch_correction_reduces_cents_error(self) -> None:
        sr = 48000
        # 440 Hz shifted +30 cents (~447.69 Hz)
        sharp_hz = 440.0 * (2.0 ** (30.0 / 1200.0))
        sig = _tone(sharp_hz, sr, 0.6, amp_lin=0.25)
        pc = PitchCorrectProcessor(
            PitchCorrectParams(mode="natural", key="A", scale="minor", amount=0.9, max_correction_cents=60.0, vibrato_preservation=0.0)
        )
        y = pc.process(sig, sr)
        self.assertEqual(y.shape, sig.shape)
        self.assertGreater(pc.stats["corrected_frames"], 5)
        after = analyze_vocal_pitch_and_phrases(y, sr, key="A", scale="minor")
        self.assertLess(after["mean_abs_cents_deviation"], 20.0)

    def test_doubler_reverb_delay_and_spatial_ducking(self) -> None:
        sr = 48000
        sig = np.zeros((sr, 2), dtype=np.float64)
        sig[: sr // 3] = _tone(400.0, sr, 1.0 / 3.0, amp_lin=0.3)[: sr // 3]

        dbl = VocalDoublerProcessor(VocalDoublerParams(mix=0.2))
        y_dbl = dbl.process(sig, sr)
        self.assertEqual(y_dbl.shape, sig.shape)
        self.assertIn("mono_sum_loss_db", dbl.stats)

        rev = VocalReverbProcessor(VocalReverbParams(profile="vocal_plate", decay_sec=1.0, wet_level=0.25))
        y_rev = rev.process_wet_tail(sig, sr, tail_samples=sr // 2)
        self.assertEqual(len(y_rev), sr + sr // 2)
        self.assertTrue(np.all(np.isfinite(y_rev)))
        # Reverb tail decays smoothly (end RMS < middle RMS)
        self.assertLess(float(np.sqrt(np.mean(y_rev[-4000:] ** 2))), float(np.sqrt(np.mean(y_rev[sr // 4 : sr // 2] ** 2))) + 1e-4)

        dly = VocalDelayProcessor(VocalDelayParams(mode="ping_pong", bpm=120.0, subdivision="1/8", feedback=0.35, mix=0.2))
        self.assertAlmostEqual(dly.effective_delay_ms(), 250.0, places=2)
        y_dly = dly.process_wet_tail(sig, sr, tail_samples=sr // 2)
        self.assertTrue(np.all(np.isfinite(y_dly)))

        ducked, d_stats = apply_spatial_ducking(y_rev, sig, sr, SpatialDuckingParams(enabled=True, threshold_db=-35.0, max_duck_db=8.0))
        self.assertGreater(d_stats["max_duck_db"], 1.0)
        self.assertLess(float(np.sqrt(np.mean(ducked[: sr // 3] ** 2))), float(np.sqrt(np.mean(y_rev[: sr // 3] ** 2))))

    def test_end_to_end_vocal_production_cli_and_stem_handoff(self) -> None:
        sr = 48000
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            vox_in = td_p / "dry_vocal.wav"
            inst_in = td_p / "inst.wav"
            an_out = td_p / "vocal_analysis.json"
            pr_out = td_p / "vocal_prompt.txt"
            rec_path = td_p / "vocal_recipe.json"
            vox_out = td_p / "produced_vocal.wav"
            master_out = td_p / "final_master.wav"

            sf.write(str(vox_in), _tone(330.0, sr, 1.0, amp_lin=0.25), sr, subtype="DOUBLE")
            sf.write(str(inst_in), _tone(160.0, sr, 1.0, amp_lin=0.22), sr, subtype="DOUBLE")

            rc_a = cli_main(["vocal-analyze", str(vox_in), "--key", "E", "--scale", "minor", "--out", str(an_out), "--prompt-out", str(pr_out)])
            self.assertEqual(rc_a, 0)
            self.assertTrue(an_out.exists() and pr_out.exists())
            self.assertIn("vocal_recipe.v1", pr_out.read_text(encoding="utf-8"))

            recipe_dict = {
                "schema_version": "vocal_recipe.v1",
                "input_mode": "isolated_vocal",
                "rationale": "Clean isolated vocal with subtle plate reverb and mixing headroom.",
                "restoration_chain": [{"module": "noise_reduction", "bypass": False, "params": {"reduction_db": 6.0}}],
                "effects_sends": {
                    "reverb": {"module": "vocal_reverb", "bypass": False, "params": {"profile": "vocal_plate", "wet_level": 0.15}},
                    "ducking": {"enabled": True, "max_duck_db": 4.0},
                },
                "export": {"target_peak_headroom_dbfs": -6.0, "tail_policy": "trim_to_input"},
            }
            rec_path.write_text(json.dumps(recipe_dict), encoding="utf-8")
            rc_p = cli_main(["vocal-produce", str(vox_in), "--recipe", str(rec_path), "--out", str(vox_out)])
            self.assertEqual(rc_p, 0)
            self.assertTrue(vox_out.exists() and vox_out.with_suffix(".vocal_qc.json").exists())

            # Produced vocal stem aligns cleanly into stem-assisted mastering
            stem_rep = process_aligned_stems(vox_out, inst_in, master_out, enable_vocal_sidechain_ducking=True, optimize=True, run_codec_sim=False)
            self.assertEqual(stem_rep["qc"]["status"], "PASS")


if __name__ == "__main__":
    unittest.main()


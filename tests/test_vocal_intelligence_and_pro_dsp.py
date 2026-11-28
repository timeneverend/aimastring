"""Independent numerical and integration validation for Phase 8 Vocal Intelligence & Pro DSP."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soundfile as sf

from mastercli.core.engine import run_mastering_chain
from mastercli.dsp.core_upgrade import BusCompProcessor, EqProcessor, SaturationProcessor
from mastercli.dsp.effects import Deesser, Exciter
from mastercli.dsp.pro import dynamic_eq_band
from mastercli.dsp.vocal import (
    BreathControlProcessor,
    ExpanderProcessor,
    PlosiveControlProcessor,
    VocalLevelerProcessor,
    VocalPresenceProcessor,
)
from mastercli.guardrails.sanitizer import sanitize_recipe_text
from mastercli.metering.analyzer import analyze_audio, build_ai_prompt, build_pass2_qc_prompt
from mastercli.metering.spectral import compute_unified_spectrum
from mastercli.metering.vocal_intelligence import (
    VOCAL_PROCESSING_PROFILES,
    compare_vocal_before_after,
    compute_stem_vocal_masking,
    compute_vocal_intelligence,
)
from mastercli.schemas.effects import DeesserParams, ExciterParams
from mastercli.schemas.qc import CodecCheckResult
from mastercli.schemas.recipe import BusCompParams, EqBand, EqParams, SaturationParams
from mastercli.schemas.vocal import (
    BreathControlParams,
    ExpanderParams,
    PlosiveControlParams,
    VocalLevelerParams,
    VocalPresenceParams,
)
from mastercli.workflow.stem_processing import process_aligned_stems, validate_aligned_stems


def _sine_stereo(freq: float, sr: int, dur: float, amp_lin: float = 0.25, antiphase: bool = False) -> np.ndarray:
    t = np.arange(int(sr * dur), dtype=np.float64) / sr
    s = amp_lin * np.sin(2.0 * np.pi * freq * t)
    return np.column_stack((s, -s if antiphase else s))


class TestPhase8VocalAndProDSP(unittest.TestCase):
    def test_unified_spectrum_antiphase_and_sr_availability(self) -> None:
        sr = 48000
        anti = _sine_stereo(1000.0, sr, 1.0, amp_lin=0.5, antiphase=True)
        uni = compute_unified_spectrum(anti, sr)
        # Physical stereo channel-power must preserve anti-phase 1 kHz energy, while mono-downmix shows cancellation
        self.assertGreater(uni.eight_band_stereo_dbfs["upper_mid_1k_3k"], -20.0)
        self.assertLess(uni.eight_band_mono_dbfs["upper_mid_1k_3k"], -90.0)

        # At 22050 Hz SR, 12-20 kHz band is unavailable (Nyquist = 11025 Hz)
        low_sr = _sine_stereo(1000.0, 22050, 1.0, amp_lin=0.25)
        uni_low = compute_unified_spectrum(low_sr, 22050)
        self.assertFalse(uni_low.eight_band_available["air_12k_20k"])
        self.assertTrue(uni_low.eight_band_available["mid_400_1k"])

    def test_dynamic_eq_bell_shelf_and_external_sidechain(self) -> None:
        sr = 48000
        sig = _sine_stereo(2000.0, sr, 0.5, amp_lin=0.5) + _sine_stereo(200.0, sr, 0.5, amp_lin=0.1)
        band = EqBand(
            type="bell",
            freq_hz=2000.0,
            q=2.0,
            dynamic_db=-6.0,
            dynamic_threshold_db=-24.0,
            dynamic_ratio=4.0,
            dynamic_attack_ms=5.0,
            dynamic_release_ms=50.0,
        )
        y, stats = dynamic_eq_band(sig, sr, band)
        self.assertEqual(y.shape, sig.shape)
        self.assertTrue(np.all(np.isfinite(y)))
        self.assertGreater(stats["max_gr_db"], 1.5)

        # Dynamic shelf support + external sidechain
        shelf = EqBand(
            type="high_shelf",
            freq_hz=4000.0,
            q=0.7,
            dynamic_db=-4.0,
            dynamic_threshold_db=-20.0,
            dynamic_sidechain="external",
        )
        quiet_inst = _sine_stereo(6000.0, sr, 0.5, amp_lin=0.02)
        loud_sc = _sine_stereo(6000.0, sr, 0.5, amp_lin=0.6)
        y_sc, st_sc = dynamic_eq_band(quiet_inst, sr, shelf, sidechain=loud_sc)
        self.assertGreater(st_sc["max_gr_db"], 1.0)
        self.assertLess(np.sqrt(np.mean(y_sc ** 2)), np.sqrt(np.mean(quiet_inst ** 2)))

    def test_deesser_pro_split_band_reconstruction_and_sibilance_selectivity(self) -> None:
        sr = 48000
        mix_sig = _sine_stereo(300.0, sr, 1.0, amp_lin=0.3) + _sine_stereo(7000.0, sr, 1.0, amp_lin=0.05)
        # Zero max_cut_db -> exact split-band reconstruction
        ds_zero = Deesser(DeesserParams(mode="split_band", max_cut_db=0.0))
        y_zero = ds_zero.process(mix_sig, sr)
        self.assertLess(float(np.max(np.abs(y_zero - mix_sig))), 1e-12)

        # Burst of 7 kHz sibilance triggers de-essing and telemetry
        sib = _sine_stereo(300.0, sr, 1.0, amp_lin=0.2)
        sib[sr // 4 : sr // 4 + int(0.12 * sr)] += _sine_stereo(7000.0, sr, 0.12, amp_lin=0.45)
        ds = Deesser(DeesserParams(mode="split_band", freq_hz=7000.0, max_cut_db=6.0, threshold_db=-32.0))
        y_ds = ds.process(sib, sr)
        self.assertGreater(ds.stats["max_gain_reduction_db"], 1.0)
        self.assertGreaterEqual(ds.stats["detected_event_count"], 1)
        self.assertEqual(len(ds.stats["affected_freq_range_hz"]), 2)
        self.assertLess(float(np.max(np.abs(y_ds[sr // 4 : sr // 4 + int(0.12 * sr)]))), float(np.max(np.abs(sib[sr // 4 : sr // 4 + int(0.12 * sr)]))))

    def test_compressor_upgrade_and_telemetry(self) -> None:
        sr = 48000
        sig = _sine_stereo(1000.0, sr, 0.5, amp_lin=0.5)
        comp = BusCompProcessor(
            BusCompParams(
                threshold_db=-20.0,
                ratio=4.0,
                detector="rms",
                rms_window_ms=15.0,
                dual_stage_release=True,
                stereo_link=0.5,
            )
        )
        y = comp.process(sig, sr)
        self.assertEqual(y.shape, sig.shape)
        self.assertGreater(comp.stats["max_gain_reduction_db"], 2.0)
        self.assertIn("p95_gain_reduction_db", comp.stats)
        self.assertIn("detector_config", comp.stats)

    def test_vocal_leveler_noise_protection_and_limits(self) -> None:
        sr = 48000
        # Silence/noise floor + quiet phrase + loud phrase
        rng = np.random.default_rng(7)
        noise = rng.normal(0.0, 1e-4, (sr, 2))  # ~ -80 dBFS noise
        quiet = _sine_stereo(440.0, sr, 0.5, amp_lin=0.03)
        loud = _sine_stereo(440.0, sr, 0.5, amp_lin=0.5)
        sig = np.vstack([noise, quiet, loud])
        lvl = VocalLevelerProcessor(
            VocalLevelerParams(target_level_db=-18.0, max_boost_db=4.0, max_cut_db=4.0, noise_floor_db=-55.0)
        )
        y = lvl.process(sig, sr)
        self.assertEqual(y.shape, sig.shape)
        self.assertLessEqual(lvl.stats["max_boost_db"], 4.05)
        self.assertLessEqual(lvl.stats["max_cut_db"], 4.05)
        # Noise floor section must NOT be amplified
        self.assertLess(float(np.sqrt(np.mean(y[:sr] ** 2))), 5e-4)

    def test_expander_transparent_noise_control(self) -> None:
        sr = 48000
        rng = np.random.default_rng(11)
        noise = rng.normal(0.0, 0.002, (sr // 2, 2))  # ~ -54 dBFS
        speech = _sine_stereo(350.0, sr, 0.5, amp_lin=0.3)
        sig = np.vstack([noise, speech])
        exp = ExpanderProcessor(ExpanderParams(threshold_db=-38.0, ratio=2.0, max_attenuation_db=10.0))
        y = exp.process(sig, sr)
        self.assertEqual(y.shape, sig.shape)
        # Noise attenuated, loud speech preserved
        self.assertLess(float(np.sqrt(np.mean(y[: sr // 4] ** 2))), float(np.sqrt(np.mean(noise[: sr // 4] ** 2))))
        self.assertAlmostEqual(float(np.sqrt(np.mean(y[sr // 2 + 4000 :] ** 2))), float(np.sqrt(np.mean(speech[4000:] ** 2))), places=2)

    def test_harmonic_enhancement_even_odd_and_exciter_fundamental(self) -> None:
        sr = 48000
        sig = _sine_stereo(5000.0, sr, 0.5, amp_lin=0.35)
        exc = Exciter(ExciterParams(crossover_hz=3000.0, drive_db=4.0, mix=0.3, mode="mixed", preserve_fundamental=True))
        y_exc = exc.process(sig, sr)
        # Fundamental 5 kHz should NOT be attenuated when preserve_fundamental=True
        rms_in = float(np.sqrt(np.mean(sig ** 2)))
        rms_out = float(np.sqrt(np.mean(y_exc ** 2)))
        self.assertGreaterEqual(rms_out, rms_in * 0.98)

        sat_even = SaturationProcessor(SaturationParams(mode="even", drive_db=4.0, mix=0.5, oversample=4))
        y_even = sat_even.process(sig, sr)
        self.assertLess(abs(float(np.mean(y_even))), 1e-4)  # DC offset blocked

    def test_vocal_presence_composable_engine(self) -> None:
        sr = 48000
        sig = _sine_stereo(300.0, sr, 0.5, amp_lin=0.2) + _sine_stereo(2500.0, sr, 0.5, amp_lin=0.1)
        vp = VocalPresenceProcessor(VocalPresenceParams(input_mode="stereo_mix", clarity_strength=0.4, maximum_tonal_change_db=2.0))
        y = vp.process(sig, sr)
        self.assertEqual(y.shape, sig.shape)
        self.assertTrue(len(vp.stats["resolved_effective_stages"]) >= 2)

    def test_vocal_intelligence_and_vocal_qc(self) -> None:
        sr = 48000
        src = _sine_stereo(350.0, sr, 1.0, amp_lin=0.2) + _sine_stereo(7500.0, sr, 1.0, amp_lin=0.08)
        vi_proxy = compute_vocal_intelligence(src, sr, input_mode="stereo_proxy")
        self.assertEqual(vi_proxy.input_mode, "stereo_proxy")
        self.assertEqual(len(vi_proxy.region_metrics), 8)
        self.assertGreater(len(VOCAL_PROCESSING_PROFILES), 8)

        mst = _sine_stereo(350.0, sr, 1.0, amp_lin=0.2) + _sine_stereo(2500.0, sr, 1.0, amp_lin=0.15)
        vqc = compare_vocal_before_after(src, sr, mst, sr, input_mode="stereo_proxy")
        self.assertIn("loudness_matched_region_deltas_rel_db", vqc)
        self.assertIn("intelligibility_delta_db", vqc)

    def test_codec_policy_required_rejects_skipped_and_warn(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            in_wav = td_path / "mix.wav"
            out_wav = td_path / "out.wav"
            sig = _sine_stereo(440.0, 48000, 1.0, amp_lin=0.2)
            sf.write(str(in_wav), sig, 48000, subtype="DOUBLE")

            recipe_txt = json.dumps(
                {
                    "schema_version": "recipe.v1",
                    "codec_policy": "required",
                    "chain": [{"module": "limiter", "bypass": False, "params": {"target_lufs": -14.0, "ceiling_dbtp": -1.0}}],
                }
            )
            recipe = sanitize_recipe_text(recipe_txt).recipe

            # 1) Mandatory codec verification SKIPPED -> rejects candidates and preserves any prior valid output
            out_wav.write_bytes(b"PRIOR_VALID_AUDIO")
            with patch(
                "mastercli.workflow.codec_sim.run_codec_simulation",
                return_value=CodecCheckResult(status="SKIPPED", message="No ffmpeg"),
            ):
                with self.assertRaises(RuntimeError):
                    run_mastering_chain(in_wav, recipe, out_wav, prefer_vst3=False, optimize=True, run_codec_sim=True)
                self.assertEqual(out_wav.read_bytes(), b"PRIOR_VALID_AUDIO")

            # 2) Mandatory codec verification PASS -> succeeds with codec_verified=True
            out_wav.unlink()
            with patch(
                "mastercli.workflow.codec_sim.run_codec_simulation",
                return_value=CodecCheckResult(status="PASS", aac_256k_dbtp=-0.5, mp3_320k_dbtp=-0.4),
            ):
                qc = run_mastering_chain(in_wav, recipe, out_wav, prefer_vst3=False, optimize=True, run_codec_sim=True)
                self.assertEqual(qc.status, "PASS")
                self.assertTrue(qc.optimization.codec_verified)
                self.assertTrue(qc.optimization.codec_safe)

    def test_sanitizer_auto_bypasses_vocal_leveler_on_stereo_mix(self) -> None:
        raw = json.dumps(
            {
                "schema_version": "recipe.v1",
                "input_mode": "stereo_mix",
                "chain": [
                    {"module": "vocal_leveler", "bypass": False, "params": {}},
                    {"module": "limiter", "bypass": False, "params": {"target_lufs": -14.0, "ceiling_dbtp": -1.0}},
                ],
            }
        )
        res = sanitize_recipe_text(raw)
        self.assertTrue(res.recipe.chain[0].bypass)
        self.assertTrue(any("isolated_vocal" in w for w in res.warnings))

    def test_stem_alignment_masking_and_bypass_reconstruction(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            sr = 48000
            vocal = _sine_stereo(1800.0, sr, 1.0, amp_lin=0.2)
            inst = _sine_stereo(300.0, sr, 1.0, amp_lin=0.25)
            v_wav = td_path / "vocal.wav"
            i_wav = td_path / "inst.wav"
            out_wav = td_path / "stem_master.wav"
            sf.write(str(v_wav), vocal, sr, subtype="DOUBLE")
            sf.write(str(i_wav), inst, sr, subtype="DOUBLE")

            mask_info = compute_stem_vocal_masking(vocal, inst, sr)
            self.assertIn("overall_vocal_to_inst_db", mask_info)

            rep = process_aligned_stems(
                v_wav,
                i_wav,
                out_wav,
                enable_vocal_sidechain_ducking=True,
                sidechain_max_cut_db=1.5,
                optimize=True,
                run_codec_sim=False,
            )
            self.assertTrue(out_wav.exists())
            self.assertTrue(out_wav.with_suffix(".stem_qc.json").exists())
            self.assertEqual(rep["qc"]["status"], "PASS")

            # Mismatched stem length raises ValueError
            bad_inst = td_path / "bad_inst.wav"
            sf.write(str(bad_inst), inst[: sr // 2], sr, subtype="DOUBLE")
            with self.assertRaises(ValueError):
                process_aligned_stems(v_wav, bad_inst, out_wav, optimize=False)

    def test_pass1_and_pass2_prompts_include_vocal_context(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wav = Path(td) / "mix.wav"
            sf.write(str(wav), _sine_stereo(440.0, 48000, 1.0, amp_lin=0.2), 48000, subtype="DOUBLE")
            rep = analyze_audio(wav, use_cache=False, input_mode="stereo_proxy")
            prompt = build_ai_prompt(rep)
            self.assertIn("Vocal Intelligence", prompt)
            self.assertIn("vocal_presence", prompt)
            p2 = build_pass2_qc_prompt({"status": "PASS", "target_lufs": -14.0, "actual_lufs": -14.0, "ceiling_dbtp": -1.0, "actual_true_peak_dbtp": -1.0, "vocal_qc": {"input_mode": "stereo_proxy", "presence_delta_db": 0.5}})
            self.assertIn("Vocal QC", p2)


if __name__ == "__main__":
    unittest.main()

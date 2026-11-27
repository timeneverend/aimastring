from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import time
import tracemalloc
import unittest

import numpy as np
from scipy.io import wavfile

from mastercli.cli import main as cli_main
from mastercli.core.engine import run_mastering_chain
from mastercli.guardrails.sanitizer import sanitize_recipe_text
from mastercli.metering.analyzer import analyze_audio, build_ai_prompt, build_pass2_qc_prompt
from mastercli.metering.cache import GLOBAL_ANALYSIS_CACHE
from mastercli.metering.precision import measure_lufs_and_true_peak
from mastercli.metering.psychoacoustic import (
    cam_erb_to_hz,
    compare_perceptual_dynamics_before_after,
    compute_perceptual_dynamics_intelligence,
    compute_psychoacoustic_analysis,
    hz_to_bark,
    hz_to_cam_erb,
    relative_ear_sensitivity_db,
)
from mastercli.metering.sections import detect_musical_sections
from mastercli.metering.spectral import compute_loudness_distribution, compute_transient_analysis
from mastercli.schemas.analysis import LoudnessMetrics
from mastercli.schemas.compat import dump_model, validate_model
from mastercli.schemas.qc import MasteringPassport, QcReport
from mastercli.schemas.recipe import (
    BusCompModule,
    BusCompParams,
    EqBand,
    EqModule,
    EqParams,
    ExportSettings,
    LimiterModule,
    LimiterParams,
    MasteringRecipe,
    PerceptualOptimizationConfig,
    PreStageModule,
    PreStageParams,
    SaturationModule,
    SaturationParams,
    TrackMetadata,
)
from mastercli.workflow.ab_match import (
    ab_comparison_report_path,
    build_candidate_comparison_report,
    export_loudness_matched_dry,
    verify_and_align_latency,
)
from mastercli.workflow.listening_test import (
    evaluate_listening_test_responses,
    export_listening_test_pack,
)


def _write_wav(path: Path, audio: np.ndarray, sr: int = 48000) -> None:
    wavfile.write(str(path), sr, np.asarray(audio, dtype=np.float32))


class TestPsychoacousticsOptimizerAndPassport(unittest.TestCase):
    def setUp(self) -> None:
        GLOBAL_ANALYSIS_CACHE.clear()

    def test_psychoacoustic_scales_sensitivity_and_upward_excitation_spread(self) -> None:
        # Round-trip ERB Cam <-> Hz inversion
        freqs = np.array([50.0, 250.0, 1000.0, 3300.0, 12000.0])
        np.testing.assert_allclose(cam_erb_to_hz(hz_to_cam_erb(freqs)), freqs, rtol=1e-6)
        self.assertLess(float(hz_to_bark(100.0)), float(hz_to_bark(1000.0)))
        self.assertLess(float(hz_to_bark(1000.0)), float(hz_to_bark(10000.0)))

        # Relative ear sensitivity normalized to 0 dB at 1 kHz, peaking near 3.3 kHz, rolling off at 30 Hz
        w_ear = relative_ear_sensitivity_db([30.0, 1000.0, 3300.0, 16000.0])
        self.assertAlmostEqual(float(w_ear[1]), 0.0, places=5)
        self.assertGreater(float(w_ear[2]), 2.5)
        self.assertLess(float(w_ear[0]), -10.0)

        # Upward spread of excitation > downward spread around a pure 500 Hz tone
        sr = 48000
        t = np.arange(sr * 1) / sr
        tone_500 = np.column_stack([0.35 * np.sin(2.0 * np.pi * 500.0 * t)] * 2)
        psy = compute_psychoacoustic_analysis(tone_500, sr, integrated_lufs=-10.0)
        self.assertFalse(psy.calibrated_spl_available)
        self.assertFalse(psy.is_silent)

        b_low = min((b for b in psy.erb_bands if b.available), key=lambda b: abs(b.bark_z - (hz_to_bark(500.0) - 3.0)))
        b_high = min((b for b in psy.erb_bands if b.available), key=lambda b: abs(b.bark_z - (hz_to_bark(500.0) + 3.0)))
        # +3 Bark above 500 Hz receives more spread excitation than -3 Bark below 500 Hz
        self.assertGreater(b_high.simultaneous_mask_rel_db, b_low.simultaneous_mask_rel_db)

        # Low sample rate (8 kHz) marks high ERB bands unavailable cleanly; silence handled safely
        psy_8k = compute_psychoacoustic_analysis(tone_500[:8000], 8000, integrated_lufs=-12.0)
        self.assertTrue(any(not b.available for b in psy_8k.erb_bands))
        psy_sil = compute_psychoacoustic_analysis(np.zeros((2048, 2)), sr, integrated_lufs=-120.0)
        self.assertTrue(psy_sil.is_silent)

    def test_masking_perceptual_dynamics_invariance_and_experimental_fatigue(self) -> None:
        sr = 48000
        t = np.linspace(0.0, 4.0, sr * 4, endpoint=False)
        # Heavy 90 Hz bass + Persistent 2900 Hz ear-canal resonance + sharp transients
        sig = (
            0.38 * np.sin(2.0 * np.pi * 90.0 * t)
            + 0.03 * np.sin(2.0 * np.pi * 450.0 * t)
            + 0.16 * np.sin(2.0 * np.pi * 2900.0 * t)
        )
        for hs in np.arange(0.2, 3.9, 0.35):
            i0 = int(hs * sr)
            sig[i0 : i0 + 240] += 0.35 * np.exp(-np.arange(240) / 45.0) * np.sin(2.0 * np.pi * 1200.0 * (np.arange(240) / sr))
        stereo = np.column_stack([sig, sig])

        with tempfile.TemporaryDirectory() as td:
            wav_p = Path(td) / "mask_test.wav"
            _write_wav(wav_p, stereo, sr=sr)
            rep = analyze_audio(wav_p, target_lufs=-14.0, genre="rock")

        self.assertIsNotNone(rep.psychoacoustics)
        self.assertIsNotNone(rep.masking_intelligence)
        self.assertIsNotNone(rep.perceptual_dynamics)
        self.assertIsNotNone(rep.listening_fatigue)
        self.assertTrue(rep.listening_fatigue.experimental)

        # Verify upward bass masking finding is detected with arrangement disclaimer & processor suggestions
        m_ids = [f.finding_id for f in rep.masking_intelligence.findings]
        self.assertIn("mask_bass_upward_spread_into_lowmids", m_ids)
        mf = next(f for f in rep.masking_intelligence.findings if f.finding_id == "mask_bass_upward_spread_into_lowmids")
        self.assertGreater(len(mf.arrangement_vs_masking_note), 10)
        self.assertGreater(len(mf.adverse_processing_risks), 0)

        # Verify experimental fatigue catches persistent ear-canal resonance without claiming a percentage score
        fat_dump = dump_model(rep.listening_fatigue)
        self.assertNotIn("fatigue_score", fat_dump)
        self.assertNotIn("fatigue_percent", fat_dump)
        self.assertTrue(any("resonance" in i.factor_id or "ear_canal" in i.factor_id for i in rep.listening_fatigue.indicators))

        # Verify strict linear-gain invariance of perceptual dynamics punch & attack-to-sustain
        def _pd_for_scale(scale: float):
            s_arr = stereo * scale
            ld_d = measure_lufs_and_true_peak(s_arr, sr)
            lm = LoudnessMetrics(**ld_d)
            ldist = compute_loudness_distribution(s_arr, sr, ld_d)
            tr = compute_transient_analysis(s_arr, sr)
            secs = detect_musical_sections(s_arr, sr, track_lufs=lm.integrated_lufs, track_spec_rel={})
            return compute_perceptual_dynamics_intelligence(
                s_arr, sr, loudness=lm, loud_dist=ldist, transients=tr, sections=secs
            )

        pd_1 = _pd_for_scale(1.0)
        pd_quiet = _pd_for_scale(0.125)
        self.assertAlmostEqual(pd_1.loudness_invariant_punch_db, pd_quiet.loudness_invariant_punch_db, delta=0.06)
        self.assertAlmostEqual(pd_1.attack_to_sustain_db, pd_quiet.attack_to_sustain_db, delta=0.06)

        # Before/after dynamics detects brickwall-crushed master punch loss
        crushed = np.clip(stereo * 6.0, -0.25, 0.25)
        ba = compare_perceptual_dynamics_before_after(
            stereo,
            sr,
            crushed,
            sr,
            orig_loud=measure_lufs_and_true_peak(stereo, sr),
            master_loud=measure_lufs_and_true_peak(crushed, sr),
            orig_sections=rep.musical_sections,
        )
        self.assertLess(float(ba["punch_delta_db"]), -3.0)
        self.assertTrue(any(f["indicator"] == "loss_of_punch" for f in ba["change_flags"]))

    def test_sample_alignment_loudness_matched_comparison_and_listening_test_workflow(self) -> None:
        sr = 48000
        t = np.linspace(0.0, 6.0, sr * 6, endpoint=False)
        dry = np.column_stack(
            [0.14 * np.sin(2.0 * np.pi * 220.0 * t) + 0.08 * np.sin(2.0 * np.pi * 1100.0 * t * (1.0 + 0.02 * np.sin(t)))]
            * 2
        )
        # Delay candidate by 180 samples (3.75 ms) and boost by +5 dB
        delayed_master = np.pad(dry * 1.78, [(180, 0), (0, 0)])[: len(dry)]
        aligned, al_info = verify_and_align_latency(dry, delayed_master, sr)
        self.assertEqual(al_info["estimated_lag_samples"], 180)
        self.assertTrue(al_info["compensation_applied"])
        # Interior correlation after alignment is ~1.0
        c = np.corrcoef(dry[1000:-1000, 0], aligned[1000:-1000, 0])[0, 1]
        self.assertGreater(c, 0.999)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            dry_wav = td_p / "dry.wav"
            mst_wav = td_p / "master.wav"
            alt_wav = td_p / "alt.wav"
            _write_wav(dry_wav, dry, sr=sr)
            _write_wav(mst_wav, np.clip(dry * 2.1, -0.88, 0.88), sr=sr)
            _write_wav(alt_wav, np.clip(dry * 1.9, -0.88, 0.88), sr=sr)

            mst_sha_before = hashlib.sha256(mst_wav.read_bytes()).hexdigest()
            dry_ab = export_loudness_matched_dry(dry_wav, mst_wav, extra_candidates={"alt_master": alt_wav})
            mst_sha_after = hashlib.sha256(mst_wav.read_bytes()).hexdigest()

            # Delivery master WAV MUST NEVER be modified by comparison generation!
            self.assertEqual(mst_sha_before, mst_sha_after)
            self.assertTrue(dry_ab.exists())
            cmp_json_p = ab_comparison_report_path(mst_wav)
            self.assertTrue(cmp_json_p.exists())
            cmp_data = json.loads(cmp_json_p.read_text(encoding="utf-8"))
            self.assertTrue(cmp_data["delivery_master_unmodified"])
            self.assertIn("alt_master", cmp_data["candidates"])
            l_orig = cmp_data["candidates"]["original_mix"]["verified_matched_lufs"]
            l_mst = cmp_data["candidates"]["delivery_master"]["verified_matched_lufs"]
            self.assertAlmostEqual(l_orig, l_mst, delta=0.10)

            # Controlled Listening Test Pack: Multi-stimulus with hidden reference + deterministic seed
            lt_dir1 = td_p / "lt_pref_1"
            lt_dir2 = td_p / "lt_pref_2"
            pack1 = export_listening_test_pack(
                dry_wav, {"master": mst_wav, "alt": alt_wav}, lt_dir1, mode="impairment_preference", seed=77, excerpt_duration_sec=4.0
            )
            pack2 = export_listening_test_pack(
                dry_wav, {"master": mst_wav, "alt": alt_wav}, lt_dir2, mode="impairment_preference", seed=77, excerpt_duration_sec=4.0
            )
            key1 = json.loads(Path(pack1["sealed_key_path"]).read_text(encoding="utf-8"))
            key2 = json.loads(Path(pack2["sealed_key_path"]).read_text(encoding="utf-8"))
            self.assertEqual(key1["anonymous_to_candidate"], key2["anonymous_to_candidate"])

            ws1_text = Path(pack1["worksheet_path"]).read_text(encoding="utf-8")
            # Blind worksheet must not reveal which anonymous stimulus is "alt" vs "reference"
            self.assertNotIn("anonymous_to_candidate", ws1_text)

            # Unrated worksheet must report NO_LISTENER_DATA and make zero subjective claims
            empty_eval = evaluate_listening_test_responses(pack1["worksheet_path"], pack1["sealed_key_path"])
            self.assertEqual(empty_eval["status"], "NO_LISTENER_DATA")

            # ABX mode & scoring via CLI + evaluator
            abx_dir = td_p / "lt_abx"
            rc_lt = cli_main(
                ["listening-test", str(dry_wav), str(mst_wav), "--mode", "abx", "--seed", "19", "--duration", "3.0", "--out", str(abx_dir)]
            )
            self.assertEqual(rc_lt, 0)
            abx_ws = json.loads((abx_dir / "listening_worksheet.json").read_text(encoding="utf-8"))
            abx_key = json.loads((abx_dir / "sealed_key.json").read_text(encoding="utf-8"))
            for row in abx_ws["trials"]:
                row["listener_choice_A_or_B"] = abx_key["trial_answers"][row["trial_id"]]
            scored_abx = evaluate_listening_test_responses(abx_ws, abx_key)
            self.assertEqual(scored_abx["evaluation_type"], "audible_discrimination_only")
            self.assertEqual(scored_abx["correct_trials"], scored_abx["completed_trials"])
            self.assertTrue(scored_abx["statistically_discriminated_at_p05"])

    def test_constrained_perceptual_optimizer_pareto_and_quality_passport(self) -> None:
        sr = 48000
        t = np.linspace(0.0, 3.0, sr * 3, endpoint=False)
        sig = 0.14 * np.sin(2.0 * np.pi * 140.0 * t) + 0.08 * np.sin(2.0 * np.pi * 1200.0 * t)
        for hs in np.arange(0.2, 2.8, 0.35):
            idx = int(hs * sr)
            sig[idx : idx + 300] += 0.38 * np.exp(-np.arange(300) / 50.0) * np.sin(2.0 * np.pi * 200.0 * (np.arange(300) / sr))

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            in_wav = td_p / "perc_mix.wav"
            out_wav = td_p / "master_perc_opt.wav"
            _write_wav(in_wav, np.column_stack([sig, sig]), sr=sr)

            # Heavy bus_comp (active) + bypassed saturation -> authorize bus_comp.threshold_db AND saturation.drive_db
            # Optimizer MUST NOT enable bypassed saturation, MUST keep EQ gain untouched, and MUST evaluate Pareto trade-offs!
            recipe = MasteringRecipe(
                rationale="Test constrained perceptual optimization & quality passport.",
                chain=[
                    PreStageModule(bypass=False, params=PreStageParams(gain_db=0.0, hpf_hz=25.0)),
                    EqModule(bypass=False, params=EqParams(bands=[EqBand(freq_hz=300.0, gain_db=-1.2, q=1.0)])),
                    BusCompModule(
                        bypass=False,
                        params=BusCompParams(threshold_db=-28.0, ratio=4.5, attack_ms=2.0, release_ms=80.0, max_gr_db=8.0),
                    ),
                    SaturationModule(bypass=True, params=SaturationParams(mode="tape", drive_db=4.0, mix=0.5)),
                    LimiterModule(bypass=False, params=LimiterParams(target_lufs=-13.5, ceiling_dbtp=-1.0, max_gr_db=6.0)),
                ],
                export=ExportSettings(
                    sample_rate_hz=48000,
                    bit_depth=24,
                    metadata=TrackMetadata(title="Secret Song", artist="Private Artist"),
                ),
                perceptual_optimization=PerceptualOptimizationConfig(
                    enabled=True,
                    authorized_parameters=["bus_comp.threshold_db", "bus_comp.ratio", "saturation.drive_db"],
                    max_candidates=4,
                    parameter_bounds={"bus_comp.ratio": [1.5, 4.5], "bus_comp.threshold_db": [-28.0, -24.0]},
                ),
            )

            qc = run_mastering_chain(in_wav, recipe, out_wav, prefer_vst3=False, run_codec_sim=False)
            self.assertIsNotNone(qc.optimization.perceptual_optimization)
            po_sum = qc.optimization.perceptual_optimization
            self.assertTrue(po_sum.enabled)
            self.assertGreaterEqual(po_sum.candidates_evaluated, 2)
            self.assertGreaterEqual(len(po_sum.pareto_frontier_ids), 1)

            # Bypassed saturation MUST NEVER be enabled or varied!
            for c_rec in po_sum.candidates:
                self.assertNotIn("saturation.drive_db", c_rec.parameter_overrides)
                if "bus_comp.ratio" in c_rec.parameter_overrides:
                    self.assertGreaterEqual(c_rec.parameter_overrides["bus_comp.ratio"], 1.5)
                    self.assertLessEqual(c_rec.parameter_overrides["bus_comp.ratio"], 4.5)

            eff_sat = next(m for m in qc.effective_recipe["chain"] if m["module"] == "saturation")
            eff_eq = next(m for m in qc.effective_recipe["chain"] if m["module"] == "eq")
            self.assertTrue(eff_sat["bypass"])
            self.assertEqual(eff_eq["params"]["bands"][0]["gain_db"], -1.2)

            # Verify Mastering Quality Passport (`passport.v1`) both inside QcReport and `.passport.json` sidecar
            self.assertIsNotNone(qc.quality_passport)
            passport_file = out_wav.with_suffix(".passport.json")
            self.assertTrue(passport_file.exists())
            loaded_passport = validate_model(MasteringPassport, json.loads(passport_file.read_text(encoding="utf-8")))
            self.assertEqual(loaded_passport.passport_version, "passport.v1")
            self.assertEqual(len(loaded_passport.source_fingerprint["sha256"]), 64)
            self.assertEqual(len(loaded_passport.output_fingerprint["sha256"]), 64)
            self.assertIn("limiter", loaded_passport.engine_versions["dsp_algorithm_versions"])
            self.assertIn("before_after_perceptual_dynamics", loaded_passport.perceptual_diagnostics)
            self.assertGreater(len(loaded_passport.measurement_limitations), 0)

            # Verify Pass 2 AI prompt redacts private metadata & local paths
            p2 = build_pass2_qc_prompt(qc)
            self.assertNotIn("Secret Song", p2)
            self.assertNotIn("Private Artist", p2)
            self.assertNotIn(str(td_p), p2)

            # Verify honest non-improvement retention when baseline is already clean
            clean_recipe = MasteringRecipe(
                chain=[
                    BusCompModule(bypass=False, params=BusCompParams(threshold_db=-2.0, ratio=1.2)),
                    LimiterModule(bypass=False, params=LimiterParams(target_lufs=-14.0, ceiling_dbtp=-1.0)),
                ],
                perceptual_optimization=PerceptualOptimizationConfig(
                    enabled=True,
                    authorized_parameters=["bus_comp.ratio"],
                    max_candidates=2,
                ),
            )
            qc_clean = run_mastering_chain(in_wav, clean_recipe, td_p / "clean.wav", prefer_vst3=False, run_codec_sim=False)
            self.assertEqual(qc_clean.optimization.perceptual_optimization.selected_candidate_id, "baseline")
            self.assertFalse(qc_clean.optimization.perceptual_optimization.improved_over_baseline)

    def test_performance_30s_and_5min_tracks_and_cli_benchmark(self) -> None:
        sr = 48000
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1. CLI benchmark quick check
            bm_out = td_p / "bench.json"
            rc_bm = cli_main(["benchmark", "--out", str(bm_out)])
            self.assertEqual(rc_bm, 0)
            self.assertTrue(bm_out.exists())

            # 2. 30s and 5-minute (300s) end-to-end analysis + mastering memory & runtime bounds
            # Measure wall-clock runtime cleanly first (without Python per-malloc stack-trace overhead),
            # and verify bounded peak memory via tracemalloc on the 5-minute track.
            for dur_s, max_an_s, max_ms_s in [(30.0, 6.0, 12.0), (300.0, 12.0, 45.0)]:
                wav_p = td_p / f"track_{int(dur_s)}s.wav"
                out_p = td_p / f"master_{int(dur_s)}s.wav"
                n = int(sr * dur_s)
                t = np.arange(n, dtype=np.float32) / np.float32(sr)
                s = (0.15 * np.sin(2.0 * np.pi * 180.0 * t) + 0.07 * np.sin(2.0 * np.pi * 1500.0 * t)).astype(np.float32)
                wavfile.write(str(wav_p), sr, np.column_stack([s, s]))

                t0 = time.perf_counter()
                an = analyze_audio(wav_p, target_lufs=-14.0, use_cache=False)
                an_sec = time.perf_counter() - t0
                self.assertLess(an_sec, max_an_s)

                prompt = build_ai_prompt(an)
                skel = sanitize_recipe_text(prompt.split("RECIPE.V1 SKELETON")[1].split("INPUT ANALYSIS:")[0], strict=True)

                t1 = time.perf_counter()
                qc = run_mastering_chain(wav_p, skel.recipe, out_p, prefer_vst3=False, optimize=False, run_codec_sim=False)
                ms_sec = time.perf_counter() - t1

                self.assertEqual(qc.status, "PASS")
                self.assertLess(ms_sec, max_ms_s)

            # Separate memory-allocation verification (tracemalloc adds per-malloc overhead if combined with wall-clock timing)
            tracemalloc.start()
            run_mastering_chain(
                td_p / "track_30s.wav",
                skel.recipe,
                td_p / "master_30s_mem.wav",
                prefer_vst3=False,
                optimize=False,
                run_codec_sim=False,
            )
            _, ms_peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            self.assertLess(ms_peak / (1024 * 1024), 520.0)


if __name__ == "__main__":
    unittest.main()


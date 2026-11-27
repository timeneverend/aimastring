from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile
import yaml

from mastercli.core.engine import run_mastering_chain
from mastercli.guardrails.sanitizer import sanitize_recipe_text
from mastercli.io.exporter import ExportVerification
from mastercli.metering.analyzer import analyze_audio, build_ai_prompt, build_pass2_qc_prompt
from mastercli.metering.cache import GLOBAL_ANALYSIS_CACHE
from mastercli.metering.diagnostics import ALL_SUPPORTED_MODULES, estimate_mastering_feasibility
from mastercli.metering.sections import detect_musical_sections, evaluate_section_qc
from mastercli.metering.spectral import compute_spectral_intelligence, compute_transient_analysis
from mastercli.plugins.registry import classify_process_crash_code
from mastercli.schemas.analysis import AnalysisReport, LoudnessMetrics, SpectrumBands
from mastercli.schemas.compat import dump_model, validate_model
from mastercli.schemas.intelligence import LoudnessDistribution, TransientAnalysis
from mastercli.schemas.qc import QcReport
from mastercli.schemas.recipe import (
    EqBand,
    EqModule,
    EqParams,
    ExportSettings,
    LimiterModule,
    LimiterParams,
    MasteringRecipe,
    PreStageModule,
    PreStageParams,
)
from mastercli.workflow.batch import run_batch_mastering


def _write_wav(path: Path, audio: np.ndarray, sr: int = 48000) -> None:
    wavfile.write(str(path), sr, np.asarray(audio, dtype=np.float32))


class TestMusicalIntelligenceAndAlbumCohesion(unittest.TestCase):
    def setUp(self) -> None:
        GLOBAL_ANALYSIS_CACHE.clear()

    def test_spectral_sine_and_multitone_accuracy(self) -> None:
        sr = 48000
        t = np.arange(sr * 2) / sr
        # 1 kHz sine with amplitude 0.5 -> RMS = 0.5 / sqrt(2) -> -9.03 dBFS
        sine_1k = 0.5 * np.sin(2.0 * np.pi * 1000.0 * t)
        stereo_1k = np.column_stack([sine_1k, sine_1k])

        spec = compute_spectral_intelligence(stereo_1k, sr)
        self.assertEqual(len(spec.third_octave_31_bands), 31)
        self.assertEqual(spec.unavailable_bands_hz, [])

        b_1k = next(b for b in spec.third_octave_31_bands if b.freq_hz == 1000.0)
        self.assertTrue(b_1k.available)
        self.assertAlmostEqual(b_1k.abs_dbfs, -9.03, delta=0.30)
        self.assertAlmostEqual(spec.spectral_centroid_hz, 1000.0, delta=15.0)

        # Verify 1000 Hz is the clear maximum band across all 31 bands
        avail = [b for b in spec.third_octave_31_bands if b.available and b.abs_dbfs is not None]
        peak_band = max(avail, key=lambda b: b.abs_dbfs)
        self.assertEqual(peak_band.freq_hz, 1000.0)

        # Multitone: equal-amplitude 100 Hz, 1000 Hz, 8000 Hz
        multi = (
            0.2 * np.sin(2.0 * np.pi * 100.0 * t)
            + 0.2 * np.sin(2.0 * np.pi * 1000.0 * t)
            + 0.2 * np.sin(2.0 * np.pi * 8000.0 * t)
        )
        spec_m = compute_spectral_intelligence(np.column_stack([multi, multi]), sr)
        by_fc = {b.freq_hz: b for b in spec_m.third_octave_31_bands}
        for fc in (100.0, 1000.0, 8000.0):
            self.assertAlmostEqual(by_fc[fc].abs_dbfs, -16.99, delta=0.35)
        self.assertLess(by_fc[400.0].abs_dbfs, -60.0)

    def test_frequency_dependent_stereo_correlation_and_antiphase(self) -> None:
        sr = 48000
        t = np.arange(sr * 2) / sr
        # Mono 60 Hz sub-bass (L == R) + Anti-phase 4000 Hz presence (L == -R)
        sub = 0.3 * np.sin(2.0 * np.pi * 60.0 * t)
        pres = 0.3 * np.sin(2.0 * np.pi * 4000.0 * t)
        stereo = np.column_stack([sub + pres, sub - pres])

        spec = compute_spectral_intelligence(stereo, sr)
        by_band = {b.band: b for b in spec.band_stereo}

        self.assertGreater(by_band["sub_20_90"].correlation, 0.98)
        self.assertAlmostEqual(by_band["sub_20_90"].mono_loss_db, 0.0, delta=0.05)

        self.assertLess(by_band["presence_2k_8k"].correlation, -0.98)
        self.assertLess(by_band["presence_2k_8k"].mono_loss_db, -60.0)

        # Pure mono signal
        mono_spec = compute_spectral_intelligence(np.column_stack([sub + pres, sub + pres]), sr)
        for b in mono_spec.band_stereo:
            if b.available and b.correlation is not None:
                self.assertGreaterEqual(b.correlation, 0.99)

    def test_sample_rate_unavailable_bands_silence_and_short_clips(self) -> None:
        # 8000 Hz sample rate -> Nyquist 4000 Hz -> bands >= 4000 Hz must be unavailable (None), not fake dB
        sr_low = 8000
        t = np.arange(sr_low * 2) / sr_low
        sig = 0.25 * np.sin(2.0 * np.pi * 500.0 * t)
        spec_8k = compute_spectral_intelligence(np.column_stack([sig, sig]), sr_low)
        self.assertIn(4000.0, spec_8k.unavailable_bands_hz)
        self.assertIn(20000.0, spec_8k.unavailable_bands_hz)
        b_20k = next(b for b in spec_8k.third_octave_31_bands if b.freq_hz == 20000.0)
        self.assertFalse(b_20k.available)
        self.assertIsNone(b_20k.rel_db)
        b_500 = next(b for b in spec_8k.third_octave_31_bands if b.freq_hz == 500.0)
        self.assertTrue(b_500.available)
        self.assertIsNotNone(b_500.rel_db)

        # 96 kHz sample rate -> all 31 bands available on 2s signal
        sr_hi = 96000
        t_hi = np.arange(sr_hi * 2) / sr_hi
        sig_hi = 0.2 * np.sin(2.0 * np.pi * 16000.0 * t_hi)
        spec_96k = compute_spectral_intelligence(np.column_stack([sig_hi, sig_hi]), sr_hi)
        self.assertEqual(spec_96k.unavailable_bands_hz, [])

        # Silence and 35 ms short audio via full analyze_audio
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            sil_wav = td_path / "silence.wav"
            short_wav = td_path / "short.wav"
            _write_wav(sil_wav, np.zeros((24000, 2)), sr=48000)
            _write_wav(short_wav, np.column_stack([sig[:1680], sig[:1680]]), sr=48000)

            rep_sil = analyze_audio(sil_wav)
            self.assertEqual(rep_sil.feasibility.classification, "not_applicable_silent")
            self.assertEqual(len(rep_sil.musical_sections), 1)
            self.assertTrue(rep_sil.musical_sections[0].is_silent)

            rep_short = analyze_audio(short_wav)
            self.assertEqual(len(rep_short.musical_sections), 1)
            self.assertEqual(rep_short.musical_sections[0].section_id, "Section A")

    def test_loudness_invariant_transients_and_persistent_resonance_detection(self) -> None:
        sr = 48000
        dur = 3.0
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False)
        rng = np.random.default_rng(123)

        # Percussive burst train over broadband bed
        bed = 0.03 * rng.standard_normal(len(t))
        sig = bed.copy()
        for hit_t in np.arange(0.2, 2.9, 0.25):
            idx = int(hit_t * sr)
            w = np.exp(-np.arange(480) / 80.0) * np.sin(2.0 * np.pi * 220.0 * (np.arange(480) / sr))
            sig[idx : idx + 480] += 0.45 * w
        stereo = np.column_stack([sig, sig])

        tr_base = compute_transient_analysis(stereo, sr)
        tr_quiet = compute_transient_analysis(stereo * 0.1, sr)  # -20 dB
        tr_loud = compute_transient_analysis(stereo * 2.0, sr)   # +6 dB
        self.assertGreater(tr_base.transient_density_per_sec, 2.5)
        self.assertAlmostEqual(tr_base.transient_punch_db, tr_quiet.transient_punch_db, delta=0.05)
        self.assertAlmostEqual(tr_base.transient_punch_db, tr_loud.transient_punch_db, delta=0.05)
        self.assertAlmostEqual(tr_base.transient_density_per_sec, tr_quiet.transient_density_per_sec, delta=0.05)

        # Persistent narrowband resonance at 1850 Hz over broadband noise
        res_sig = 0.04 * rng.standard_normal(len(t)) + 0.14 * np.sin(2.0 * np.pi * 1850.0 * t)
        with tempfile.TemporaryDirectory() as td:
            res_wav = Path(td) / "res_mix.wav"
            _write_wav(res_wav, np.column_stack([res_sig, res_sig]), sr=sr)
            rep = analyze_audio(res_wav, target_lufs=-14.0)

        self.assertGreaterEqual(len(rep.spectral_intelligence.resonances), 1)
        top_res = rep.spectral_intelligence.resonances[0]
        self.assertAlmostEqual(top_res.freq_hz, 1850.0, delta=15.0)
        self.assertGreaterEqual(top_res.estimated_q, 3.5)
        self.assertGreaterEqual(top_res.persistence_ratio, 0.8)
        self.assertGreaterEqual(top_res.confidence, 0.6)
        self.assertTrue(any(d.finding_id == "mid_persistent_narrowband_resonance" for d in rep.mastering_diagnostics))

        # Verify all 16 supported recipe.v1 modules receive explicit processor guidance
        guided_modules = {g.module for g in rep.processor_guidance}
        self.assertEqual(guided_modules, set(ALL_SUPPORTED_MODULES))

    def test_musical_section_transitions_and_constant_energy_track(self) -> None:
        sr = 48000
        # 1. Constant-energy 14-second track -> must NOT fragment into multiple sections
        t_const = np.linspace(0.0, 14.0, sr * 14, endpoint=False)
        s_const = 0.18 * np.sin(2.0 * np.pi * 220.0 * t_const) + 0.10 * np.sin(2.0 * np.pi * 880.0 * t_const)
        secs_const = detect_musical_sections(
            np.column_stack([s_const, s_const]),
            sr,
            track_lufs=-16.0,
            track_spec_rel={k: 0.0 for k in SpectrumBands.model_fields},
        )
        self.assertEqual(len(secs_const), 1)
        self.assertEqual(secs_const[0].probable_role, "sustained_program")

        # 2. 30-second 3-part arrangement: Quiet warm intro (0-10s) -> Loud wide bright chorus (10-20s) -> Quiet outro (20-30s)
        t10 = np.linspace(0.0, 10.0, sr * 10, endpoint=False)
        intro_m = 0.05 * np.sin(2.0 * np.pi * 140.0 * t10)
        intro = np.column_stack([intro_m, intro_m])

        chorus_m = 0.32 * np.sin(2.0 * np.pi * 140.0 * t10) + 0.22 * np.sin(2.0 * np.pi * 3200.0 * t10)
        chorus_s = 0.18 * np.sin(2.0 * np.pi * 1200.0 * t10)
        chorus = np.column_stack([chorus_m + chorus_s, chorus_m - chorus_s])

        outro = intro.copy()
        song = np.concatenate([intro, chorus, outro], axis=0)

        secs = detect_musical_sections(
            song,
            sr,
            track_lufs=-14.0,
            track_spec_rel={k: 0.0 for k in SpectrumBands.model_fields},
        )
        self.assertGreaterEqual(len(secs), 3)
        self.assertLessEqual(len(secs), 4)
        # First boundary near 10s, last boundary near 20s
        self.assertAlmostEqual(secs[0].end_sec, 10.0, delta=1.5)
        self.assertAlmostEqual(secs[-1].start_sec, 20.0, delta=1.5)
        loudest_sec = max(secs, key=lambda s: s.loudness_lufs)
        self.assertGreater(loudest_sec.loudness_lufs - secs[0].loudness_lufs, 8.0)
        self.assertGreater(loudest_sec.stereo_width_ratio, secs[0].stereo_width_ratio + 0.25)

    def test_feasibility_and_advanced_reference_intelligence(self) -> None:
        # Test feasibility classifications directly
        loud = LoudnessMetrics(
            integrated_lufs=-20.0,
            short_term_max_lufs=-18.0,
            momentary_max_lufs=-16.0,
            lra_lu=5.0,
            sample_peak_dbfs=-0.5,
            true_peak_dbtp=-0.4,
            crest_factor_db=18.5,
        )
        ld = LoudnessDistribution(
            plr_db=19.6,
            psr_db=17.6,
            short_term_p10_lufs=-23.0,
            short_term_p25_lufs=-21.5,
            short_term_p50_lufs=-20.0,
            short_term_p75_lufs=-19.0,
            short_term_p90_lufs=-18.2,
            short_term_p95_lufs=-18.0,
            momentary_p50_lufs=-20.0,
            momentary_p95_lufs=-16.5,
            crest_p10_db=15.0,
            crest_p50_db=18.0,
            crest_p90_db=20.0,
            active_frame_ratio=1.0,
        )
        tr = TransientAnalysis(
            transient_punch_db=14.0,
            transient_crest_p50_db=10.0,
            transient_density_per_sec=4.0,
            percussive_activity_ratio=0.4,
            low_band_crest_db=14.0,
            mid_band_crest_db=15.0,
            high_band_crest_db=16.0,
        )
        spec8 = SpectrumBands(
            sub_20_60=2.0,
            bass_60_150=4.0,
            low_mid_150_400=3.0,
            mid_400_1k=1.0,
            upper_mid_1k_3k=0.0,
            presence_3k_6k=-2.0,
            brilliance_6k_12k=-3.0,
            air_12k_20k=-5.0,
        )
        feas_easy = estimate_mastering_feasibility(
            loudness=loud, loud_dist=ld, transients=tr, spectrum_8=spec8, target_lufs=-19.5, ceiling_dbtp=-1.0
        )
        self.assertEqual(feas_easy.classification, "transparent")

        feas_hard = estimate_mastering_feasibility(
            loudness=loud, loud_dist=ld, transients=tr, spectrum_8=spec8, target_lufs=-8.0, ceiling_dbtp=-1.0
        )
        self.assertEqual(feas_hard.classification, "unlikely_transparent")
        self.assertIsNotNone(feas_hard.conservative_alternative_target_lufs)
        self.assertGreater(len(feas_hard.limitations), 0)

        # Reference intelligence across multi-section tracks
        sr = 48000
        t = np.linspace(0.0, 16.0, sr * 16, endpoint=False)
        mix_sig = np.where(t < 8.0, 0.06, 0.22) * np.sin(2.0 * np.pi * 120.0 * t) + 0.04 * np.sin(2.0 * np.pi * 3500.0 * t)
        ref_sig = np.where(t < 8.0, 0.04, 0.16) * (
            0.3 * np.sin(2.0 * np.pi * 120.0 * t) + 1.2 * np.sin(2.0 * np.pi * 3500.0 * t)
        )
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mix_wav = td_p / "mix.wav"
            ref_wav = td_p / "ref.wav"
            _write_wav(mix_wav, np.column_stack([mix_sig, mix_sig]), sr=sr)
            _write_wav(ref_wav, np.column_stack([ref_sig, ref_sig]), sr=sr)

            rep = analyze_audio(mix_wav, ref_path=ref_wav)
            self.assertIsNotNone(rep.reference_intelligence)
            ri = rep.reference_intelligence
            self.assertGreater(ri.broad_8band_delta_db["presence_3k_6k"], 5.0)
            self.assertIsNotNone(ri.high_energy_region_comparison)
            self.assertIsNotNone(ri.low_energy_region_comparison)

    def test_optimizer_safety_audit_hard_gate_codec_states_and_crash_classification(self) -> None:
        # 1. Native crash exit code classifier
        self.assertTrue(classify_process_crash_code(-11))           # SIGSEGV
        self.assertTrue(classify_process_crash_code(0xC0000005))    # Windows Access Violation
        self.assertFalse(classify_process_crash_code(0))
        self.assertFalse(classify_process_crash_code(1))            # Normal Python CLI error return

        sr = 48000
        t = np.linspace(0.0, 2.5, int(sr * 2.5), endpoint=False)
        sig = 0.18 * np.sin(2.0 * np.pi * 220.0 * t)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            in_wav = td_p / "mix.wav"
            out_wav = td_p / "master.wav"
            _write_wav(in_wav, np.column_stack([sig, sig]), sr=sr)

            recipe = MasteringRecipe(
                chain=[
                    PreStageModule(bypass=False, params=PreStageParams()),
                    EqModule(bypass=False, params=EqParams(bands=[EqBand(freq_hz=300.0, gain_db=-1.0)])),
                    LimiterModule(bypass=False, params=LimiterParams(target_lufs=-14.0, ceiling_dbtp=-1.0)),
                ]
            )

            # Verify codec NOT_RUN vs SKIPPED distinction & independent reverification
            qc_not_run = run_mastering_chain(in_wav, recipe, out_wav, prefer_vst3=False, run_codec_sim=False)
            self.assertEqual(qc_not_run.optimization.codec_status, "NOT_RUN")
            self.assertFalse(qc_not_run.optimization.codec_verified)
            self.assertTrue(qc_not_run.final_verification.independently_reverified)
            saved_bytes = out_wav.read_bytes()

            with patch("mastercli.workflow.codec_sim.resolve_ffmpeg_path", return_value=None):
                qc_skipped = run_mastering_chain(in_wav, recipe, td_p / "skip.wav", prefer_vst3=False, run_codec_sim=True)
            self.assertEqual(qc_skipped.optimization.codec_status, "SKIPPED")
            self.assertFalse(qc_skipped.optimization.codec_verified)

            # Native VST3 crash recovery telemetry (`fallback_type == "native_crash"`)
            qc_crash_rec = run_mastering_chain(
                in_wav,
                recipe,
                td_p / "rec.wav",
                prefer_vst3=False,
                run_codec_sim=False,
                vst3_crash_recovered=True,
            )
            eq_eng = next(e for e in qc_crash_rec.processing_engines if e.module == "eq")
            self.assertTrue(eq_eng.fallback_used)
            self.assertEqual(eq_eng.fallback_type, "native_crash")

            # Hard safety gate: if every candidate violates True-Peak ceiling, optimizer MUST raise & preserve existing output
            def unsafe_export(audio, src_sr, cand_out, settings, **kwargs):
                # Write a full-scale clipping file (+0.0 dBFS > -1.0 dBTP ceiling)
                bad = np.ones((len(audio), 2), dtype=np.float32) * 0.99999
                wavfile.write(str(cand_out), settings.sample_rate_hz, bad)
                return Path(cand_out), ExportVerification(
                    output_path=Path(cand_out),
                    post_dsp_true_peak_dbtp=0.0,
                    post_src_true_peak_dbtp=0.0,
                    exported_true_peak_dbtp=0.0,
                    exported_sample_peak_dbfs=0.0,
                    exported_integrated_lufs=-14.0,
                    export_trim_applied_db=0.0,
                    sample_rate_hz=settings.sample_rate_hz,
                    bit_depth=settings.bit_depth,
                    hard_clipped_samples=len(audio) * 2,
                    all_finite=True,
                )

            with patch("mastercli.core.optimizer.export_audio_with_report", side_effect=unsafe_export):
                with self.assertRaises(RuntimeError):
                    run_mastering_chain(in_wav, recipe, out_wav, prefer_vst3=False, max_opt_iterations=2, run_codec_sim=False)

            self.assertEqual(out_wav.read_bytes(), saved_bytes)

    def test_source_aligned_section_qc_and_contrast_flagging(self) -> None:
        sr = 48000
        t8 = np.linspace(0.0, 8.0, sr * 8, endpoint=False)
        quiet = np.column_stack([0.05 * np.sin(2.0 * np.pi * 180.0 * t8)] * 2)
        loud = np.column_stack([0.30 * np.sin(2.0 * np.pi * 180.0 * t8)] * 2)
        orig = np.concatenate([quiet, loud], axis=0)

        # Simulate an over-flattened master where both sections have identical amplitude (contrast wiped out)
        flat_master = np.concatenate([loud * 0.5, loud * 0.5], axis=0)
        sec_qc = evaluate_section_qc(orig, sr, flat_master, sr)
        self.assertGreaterEqual(sec_qc.section_count, 2)
        self.assertGreater(sec_qc.source_contrast_lu, 10.0)
        self.assertLess(sec_qc.master_contrast_lu, 1.0)
        self.assertTrue(any("contrast shrank" in issue for issue in sec_qc.flagged_issues))

        # End-to-end across SRC (48 kHz -> 44.1 kHz) populates qc.section_qc with aligned timestamps
        with tempfile.TemporaryDirectory() as td:
            in_wav = Path(td) / "song.wav"
            out_wav = Path(td) / "master_44k.wav"
            _write_wav(in_wav, orig, sr=48000)
            recipe = MasteringRecipe(
                chain=[LimiterModule(bypass=False, params=LimiterParams(target_lufs=-14.0, ceiling_dbtp=-1.0))],
                export=ExportSettings(sample_rate_hz=44100, bit_depth=24),
            )
            qc = run_mastering_chain(in_wav, recipe, out_wav, prefer_vst3=False, run_codec_sim=False)
            self.assertIsNotNone(qc.section_qc)
            self.assertEqual(qc.section_qc.sections[-1].end_sec, 16.0)

    def test_album_cohesion_outliers_and_intentional_loudness_offsets(self) -> None:
        sr = 48000
        t = np.linspace(0.0, 3.0, sr * 3, endpoint=False)
        balanced_1 = 0.14 * np.sin(2.0 * np.pi * 220.0 * t) + 0.08 * np.sin(2.0 * np.pi * 1500.0 * t)
        balanced_2 = 0.14 * np.sin(2.0 * np.pi * 240.0 * t) + 0.08 * np.sin(2.0 * np.pi * 1600.0 * t)
        balanced_3 = 0.12 * np.sin(2.0 * np.pi * 200.0 * t) + 0.07 * np.sin(2.0 * np.pi * 1400.0 * t)
        # Track 4: extreme sub/bass-heavy dark outlier (almost zero mids/highs)
        bass_outlier = 0.25 * np.sin(2.0 * np.pi * 55.0 * t) + 0.002 * np.sin(2.0 * np.pi * 1500.0 * t)

        with tempfile.TemporaryDirectory() as td:
            album_dir = Path(td) / "album"
            album_dir.mkdir()
            _write_wav(album_dir / "t1.wav", np.column_stack([balanced_1, balanced_1]), sr=sr)
            _write_wav(album_dir / "t2.wav", np.column_stack([balanced_2, balanced_2]), sr=sr)
            _write_wav(album_dir / "t3_interlude.wav", np.column_stack([balanced_3, balanced_3]), sr=sr)
            _write_wav(album_dir / "t4_bass_heavy.wav", np.column_stack([bass_outlier, bass_outlier]), sr=sr)

            manifest = {
                "schema_version": "album.v1",
                "title": "Cohesion Test",
                "artist": "Test Lab",
                "target_lufs": -14.0,
                "ceiling_dbtp": -1.0,
                "tracks": [
                    {"file": "t1.wav", "title": "Opener", "loudness_offset_lu": 0.0},
                    {"file": "t2.wav", "title": "Main Groove", "loudness_offset_lu": 0.0},
                    {"file": "t3_interlude.wav", "title": "Quiet Interlude", "loudness_offset_lu": -3.5},
                    {"file": "t4_bass_heavy.wav", "title": "Sub Outlier", "loudness_offset_lu": 0.0},
                ],
            }
            (album_dir / "album.yaml").write_text(yaml.safe_dump(manifest), encoding="utf-8")

            with patch("mastercli.workflow.codec_sim.resolve_ffmpeg_path", return_value=None):
                res = run_batch_mastering(album_dir, prefer_vst3=False)

            summary = json.loads(res.summary_path.read_text(encoding="utf-8"))
            cohesion = summary["cohesion"]
            per_tr = {r["track_number"]: r for r in cohesion["per_track_cohesion"]}

            # Track 3 (-3.5 LU intentional offset -> ~ -17.5 LUFS) must NOT be flagged for loudness deviation!
            self.assertLessEqual(abs(per_tr[3]["residual_loudness_deviation_lu"]), 0.35)
            self.assertNotIn("unintentional_loudness_deviation", per_tr[3]["outlier_flags"])

            # Track 4 (extreme bass-heavy outlier) MUST be flagged as a tonal outlier
            self.assertTrue(
                "low_end_tonal_outlier" in per_tr[4]["outlier_flags"]
                or "brightness_tilt_outlier" in per_tr[4]["outlier_flags"]
            )
            self.assertIn(4, cohesion["outlier_track_numbers"])

    def test_cache_invalidation_privacy_redaction_and_performance_benchmark(self) -> None:
        sr = 48000
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            secret_wav = td_p / "PrivateClient_SecretSong_v3.wav"
            t = np.linspace(0.0, 3.0, sr * 3, endpoint=False)
            sig = 0.16 * np.sin(2.0 * np.pi * 220.0 * t) + 0.08 * np.sin(2.0 * np.pi * 1200.0 * t)
            _write_wav(secret_wav, np.column_stack([sig, sig]), sr=sr)

            t0 = time.perf_counter()
            rep1 = analyze_audio(secret_wav, target_lufs=-14.0)
            cold_3s = time.perf_counter() - t0

            t1 = time.perf_counter()
            rep2 = analyze_audio(secret_wav, target_lufs=-14.0)
            cached_3s = time.perf_counter() - t1

            self.assertEqual(rep1.source_fingerprint.sha256, rep2.source_fingerprint.sha256)
            self.assertLess(cached_3s, cold_3s * 0.25)

            # Changing target_lufs must invalidate cache key and recompute feasibility
            rep_club = analyze_audio(secret_wav, target_lufs=-9.0)
            self.assertEqual(rep_club.feasibility.requested_target_lufs, -9.0)
            self.assertNotEqual(rep_club.feasibility.required_loudness_gain_db, rep1.feasibility.required_loudness_gain_db)

            # Modifying file bytes must change source_fingerprint and invalidate cache
            _write_wav(secret_wav, np.column_stack([sig * 0.5, sig * 0.5]), sr=sr)
            rep_mod = analyze_audio(secret_wav, target_lufs=-14.0)
            self.assertNotEqual(rep_mod.source_fingerprint.sha256, rep1.source_fingerprint.sha256)

            # Privacy check on Pass 1 & Pass 2 AI prompts: no private filename or local directory path leaked
            prompt1 = build_ai_prompt(rep1)
            self.assertNotIn("PrivateClient_SecretSong_v3", prompt1)
            self.assertNotIn(str(td_p), prompt1)
            self.assertIn("source_mix.wav", prompt1)
            skeleton_block = prompt1.split("RECIPE.V1 SKELETON")[1].split("INPUT ANALYSIS:")[0]
            sanitized = sanitize_recipe_text(skeleton_block, strict=True)

            out_master = td_p / "PrivateClient_Master.wav"
            qc = run_mastering_chain(secret_wav, sanitized.recipe, out_master, prefer_vst3=False, run_codec_sim=False)
            prompt2 = build_pass2_qc_prompt(qc)
            self.assertNotIn("PrivateClient_Master", prompt2)
            self.assertNotIn(str(td_p), prompt2)
            self.assertIn("master_output.wav", prompt2)
            self.assertIn("FULL RECIPE SCHEMA:", prompt2)

            # Legacy minimal AnalysisReport backward-compatibility check
            legacy_an = validate_model(
                AnalysisReport,
                {
                    "schema_version": "analysis.v1",
                    "file": {"name": "a.wav", "duration_sec": 3.0, "sample_rate_hz": 48000, "bit_depth": 24, "channels": 2},
                    "loudness": {
                        "integrated_lufs": -18.0,
                        "short_term_max_lufs": -16.0,
                        "momentary_max_lufs": -15.0,
                        "lra_lu": 3.0,
                        "sample_peak_dbfs": -3.0,
                        "true_peak_dbtp": -2.9,
                        "crest_factor_db": 12.0,
                    },
                    "stereo": {
                        "phase_correlation_avg": 0.9,
                        "phase_correlation_min": 0.7,
                        "low_end_below_180hz_corr": 0.95,
                        "mono_sum_loss_db": -0.2,
                        "lr_balance_db": 0.0,
                    },
                    "spectrum_db_rel_mean": {
                        "sub_20_60": 0.0,
                        "bass_60_150": 1.0,
                        "low_mid_150_400": 1.0,
                        "mid_400_1k": 0.0,
                        "upper_mid_1k_3k": 0.0,
                        "presence_3k_6k": -1.0,
                        "brilliance_6k_12k": -1.0,
                        "air_12k_20k": 0.0,
                    },
                    "diagnostics": {
                        "hard_clipped_samples": 0,
                        "dc_offset": 0.0,
                        "mains_hum_detected_hz": None,
                        "suspected_lossy_source": False,
                        "hf_cutoff_hz": 20000.0,
                    },
                },
            )
            self.assertEqual(legacy_an.schema_version, "analysis.v1")

            # Long-track performance check (120 seconds stereo @ 48 kHz = 5.76M frames)
            long_wav = td_p / "long_2min.wav"
            t_long = np.linspace(0.0, 120.0, sr * 120, endpoint=False)
            s_long = (0.15 * np.sin(2.0 * np.pi * 180.0 * t_long) + 0.07 * np.sin(2.0 * np.pi * 1200.0 * t_long)).astype(
                np.float32
            )
            wavfile.write(str(long_wav), sr, np.column_stack([s_long, s_long]))
            t_start = time.perf_counter()
            rep_long = analyze_audio(long_wav, target_lufs=-14.0, use_cache=False)
            long_sec = time.perf_counter() - t_start
            self.assertEqual(rep_long.file.duration_sec, 120.0)
            self.assertLess(long_sec, 8.0, f"120s analysis took too long: {long_sec:.2f}s")


if __name__ == "__main__":
    unittest.main()


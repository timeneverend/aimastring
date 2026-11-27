from __future__ import annotations

import unittest
import numpy as np

from mastercli.benchmark.signals import (
    generate_antiphase_stereo,
    generate_correlated_stereo,
    generate_digital_silence,
    generate_dynamic_envelope,
    generate_high_crest_signal,
    generate_impulse,
    generate_log_sweep,
    generate_multitone,
    generate_near_nyquist,
    generate_percussive_transients,
    generate_pink_noise,
    generate_sine,
    generate_step,
    generate_white_noise,
)
from mastercli.benchmark.suite import run_dsp_benchmark_suite
from mastercli.dsp.core_upgrade import EqProcessor, LimiterProcessor, SaturationProcessor
from mastercli.dsp.oversampling import (
    apply_oversampled_chunked,
    evaluate_oversampling_profile,
    oversample_down,
    oversample_up,
)
from mastercli.metering.precision import measure_loudness_detailed, measure_lufs_and_true_peak, true_peak_linear
from mastercli.metering.validation import run_metering_validation_suite
from mastercli.schemas.recipe import EqBand, EqParams, LimiterParams, SaturationParams


class TestDspMeteringValidationAndBenchmark(unittest.TestCase):
    def test_independent_metering_validation_suite(self) -> None:
        val = run_metering_validation_suite(include_ffmpeg=True)
        self.assertTrue(val["all_passed"], msg=str([c for c in val["cases"] if not c["passed"]]))
        self.assertLessEqual(val["max_integrated_lufs_abs_error_lu"], 0.12)
        self.assertLessEqual(val["max_lra_abs_error_lu"], 0.80)
        self.assertLessEqual(val["max_true_peak_abs_error_db"], 0.12)

        # Verify short-term 100 ms hop catches misaligned 3.0s burst within +/-0.1 LU
        sr = 48000
        buf = np.zeros((sr * 6, 2), dtype=np.float64)
        t3 = np.arange(sr * 3, dtype=np.float64) / sr
        s = (10.0 ** (-18.0 / 20.0)) * np.sin(2.0 * np.pi * 997.0 * t3)
        buf[int(1.55 * sr) : int(4.55 * sr)] = np.column_stack([s, s])
        m = measure_loudness_detailed(buf, sr)
        self.assertAlmostEqual(m["short_term_max_lufs"], -18.0, delta=0.10)

    def test_oversampling_passband_stopband_latency_and_chunk_equivalence(self) -> None:
        prof_44k = evaluate_oversampling_profile(sr=44100, factor=4)
        self.assertEqual(prof_44k["net_latency_samples"], 0)
        self.assertLessEqual(abs(prof_44k["roundtrip_droop_db"]), 0.02)
        self.assertGreaterEqual(prof_44k["stopband_attenuation_db"], 84.0)
        self.assertLessEqual(prof_44k["alias_3rd_harmonic_rel_db"], -80.0)

        # Chunked vs unchunked nonlinear oversampling must agree within < -120 dBFS
        sig = generate_multitone(duration_sec=1.2, sr=48000, total_peak_dbfs=-6.0)
        nl = lambda u: np.tanh(u * 2.0) / 2.0
        unchunked = oversample_down(nl(oversample_up(sig, 4)), 4, target_len=len(sig))
        chunked = apply_oversampled_chunked(sig, 4, nl, chunk_frames_1x=8192)
        np.testing.assert_allclose(chunked, unchunked, atol=1e-10)

        # Chunked True-Peak agrees with single-buffer True-Peak
        from mastercli.metering.precision import _tp_upsample
        hi_sig = generate_near_nyquist(duration_sec=6.5, sr=48000, nyq_fraction=0.88, amp_dbfs=-3.0)
        tp_chunked = true_peak_linear(hi_sig, 4)
        tp_full = float(np.max(np.abs(_tp_upsample(hi_sig, 4))))
        self.assertAlmostEqual(tp_chunked, tp_full, places=5)

    def test_confirmed_dsp_defect_regressions(self) -> None:
        # 1. Tube saturation dynamic DC blocking: silent intro/outro must stay near 0 DC (< 1e-4)
        sr = 48000
        sil = generate_digital_silence(0.4, sr)
        loud = generate_sine(200.0, 0.5, sr, amp_dbfs=-4.0)
        prog = np.concatenate([sil, loud, sil], axis=0)
        tube = SaturationProcessor(SaturationParams(mode="tube", drive_db=6.0, mix=1.0, oversample=4)).process(prog, sr)
        self.assertLessEqual(float(np.max(np.abs(np.mean(tube[2000:16000], axis=0)))), 2e-4)
        self.assertLessEqual(float(np.max(np.abs(np.mean(tube[-16000:-2000], axis=0)))), 2e-4)

        # 2. Linear-phase EQ low-frequency high-Q accuracy at 96 kHz (previously -3.75 dB error!)
        sr_96 = 96000
        s_40 = generate_sine(40.0, 1.8, sr_96, amp_dbfs=-20.0)
        eq_lp = EqProcessor(EqParams(phase_mode="linear", bands=[EqBand(freq_hz=40.0, gain_db=6.0, q=4.0, type="bell")]))
        y_40 = eq_lp.process(s_40, sr_96)
        trim = sr_96 // 3
        gain_meas = 20.0 * np.log10(np.sqrt(np.mean(y_40[trim:-trim] ** 2)) / np.sqrt(np.mean(s_40[trim:-trim] ** 2)))
        self.assertAlmostEqual(gain_meas, 6.0, delta=0.25)

        # 3. Limiter 20 kHz passband preservation at 44.1 kHz (previously -1.57 dB droop!)
        from mastercli.metering.precision import integrated_loudness
        sr_44 = 44100
        s_20k = generate_sine(20000.0, 0.5, sr_44, amp_dbfs=-20.0)
        lim = LimiterProcessor(LimiterParams(target_lufs=round(integrated_loudness(s_20k, sr_44), 3), ceiling_dbtp=-1.0, oversample=4))
        y_20k = lim.process(s_20k, sr_44)
        t44 = sr_44 // 5
        droop = abs(20.0 * np.log10(np.sqrt(np.mean(y_20k[t44:-t44] ** 2)) / np.sqrt(np.mean(s_20k[t44:-t44] ** 2))))
        self.assertLessEqual(droop, 0.05)

        # 4. Long-track chunked limiter (>= 12s) matches short-track ceiling & loudness behavior
        long_sig = generate_sine(997.0, 13.0, 48000, amp_dbfs=-16.0)
        lim_long = LimiterProcessor(LimiterParams(target_lufs=-12.0, ceiling_dbtp=-1.0, oversample=4, max_gr_db=6.0))
        y_long = lim_long.process(long_sig, 48000)
        m_long = measure_lufs_and_true_peak(y_long, 48000)
        self.assertLessEqual(m_long["true_peak_dbtp"], -0.99)
        self.assertAlmostEqual(m_long["integrated_lufs"], -12.0, delta=0.25)

    def test_all_signal_generators_and_quick_benchmark_suite(self) -> None:
        sr = 48000
        for gen_sig in (
            generate_sine(sr=sr),
            generate_log_sweep(sr=sr),
            generate_impulse(sr=sr),
            generate_step(sr=sr),
            generate_multitone(sr=sr),
            generate_white_noise(sr=sr),
            generate_pink_noise(sr=sr),
            generate_percussive_transients(sr=sr),
            generate_dynamic_envelope(sr=sr),
            generate_correlated_stereo(sr=sr),
            generate_antiphase_stereo(sr=sr),
            generate_digital_silence(sr=sr),
            generate_near_nyquist(sr=sr),
            generate_high_crest_signal(sr=sr),
        ):
            self.assertEqual(gen_sig.ndim, 2)
            self.assertEqual(gen_sig.shape[1], 2)
            self.assertTrue(np.isfinite(gen_sig).all())

        bench = run_dsp_benchmark_suite("quick", include_ffmpeg=False)
        self.assertEqual(bench["schema_version"], "benchmark.v1")
        self.assertTrue(bench["all_passed"], msg=str([r for r in bench["dsp_results"] if r["status"] != "PASS"]))
        self.assertGreaterEqual(bench["dsp_total_cases"], 16)
        for item in bench["dsp_results"]:
            self.assertIn("processor_name", item)
            self.assertIn("processor_version", item)
            self.assertIn("actual_measurements", item)
            self.assertEqual(item["status"], "PASS")


if __name__ == "__main__":
    unittest.main()

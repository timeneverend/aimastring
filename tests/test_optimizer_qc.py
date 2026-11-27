from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.io import wavfile

from mastercli.cli import main as cli_main
from mastercli.core.engine import run_mastering_chain
from mastercli.core.optimizer import compute_transient_index_db, run_closed_loop_mastering
from mastercli.guardrails.sanitizer import sanitize_recipe_text
from mastercli.io.exporter import export_audio, export_audio_with_report
from mastercli.io.loader import load_audio
from mastercli.metering.analyzer import analyze_audio, build_ai_prompt, build_pass2_qc_prompt
from mastercli.metering.precision import measure_lufs_and_true_peak
from mastercli.schemas.compat import dump_model, validate_model
from mastercli.schemas.qc import CodecCheckResult, QcReport
from mastercli.schemas.recipe import (
    EqBand,
    EqModule,
    EqParams,
    ExportSettings,
    ImagerModule,
    ImagerParams,
    LimiterModule,
    LimiterParams,
    MasteringRecipe,
    PreStageModule,
    PreStageParams,
)


def _write_stereo_wav(path: Path, audio: np.ndarray, sr: int = 48000) -> None:
    wavfile.write(str(path), sr, np.asarray(audio, dtype=np.float32))


def _make_musical_mix(sr: int = 48000, duration_sec: float = 4.0, amp: float = 0.14) -> np.ndarray:
    t = np.linspace(0.0, duration_sec, int(sr * duration_sec), endpoint=False)
    env = 0.75 + 0.25 * np.sin(2.0 * np.pi * 1.5 * t)
    left = amp * env * (
        0.65 * np.sin(2.0 * np.pi * 110.0 * t)
        + 0.45 * np.sin(2.0 * np.pi * 330.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 1760.0 * t)
    )
    right = amp * env * (
        0.65 * np.sin(2.0 * np.pi * 110.0 * t)
        + 0.45 * np.sin(2.0 * np.pi * 332.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 1764.0 * t)
    )
    # Add periodic moderate drum transients so limiter peak reduction is exercised realistically
    for hit_sec in np.arange(0.25, duration_sec - 0.1, 0.5):
        idx = int(hit_sec * sr)
        span = min(int(0.012 * sr), len(t) - idx)
        burst_t = np.arange(span) / sr
        burst = (amp * 2.1) * np.exp(-burst_t / 0.003) * np.sin(2.0 * np.pi * 190.0 * burst_t)
        left[idx : idx + span] += burst
        right[idx : idx + span] += burst
    return np.column_stack([left, right])


class TestClosedLoopOptimizerAndQC(unittest.TestCase):
    def test_loudness_convergence_boost_and_attenuation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            in_wav = td_path / "mix.wav"
            out_single = td_path / "single.wav"
            out_opt = td_path / "opt.wav"
            out_quiet_target = td_path / "quiet_target.wav"
            _write_stereo_wav(in_wav, _make_musical_mix(amp=0.14))

            recipe = MasteringRecipe(
                rationale="Test loudness convergence while preserving artistic EQ and bypasses.",
                chain=[
                    PreStageModule(bypass=False, params=PreStageParams(gain_db=-1.5, hpf_hz=25.0)),
                    EqModule(
                        bypass=False,
                        params=EqParams(bands=[EqBand(freq_hz=250.0, gain_db=-1.5, q=1.2)]),
                    ),
                    ImagerModule(bypass=True, params=ImagerParams(high_width=1.2)),
                    LimiterModule(
                        bypass=False,
                        params=LimiterParams(target_lufs=-13.0, ceiling_dbtp=-1.0, max_gr_db=6.0),
                    ),
                ],
                export=ExportSettings(sample_rate_hz=48000, bit_depth=24, fade_in_ms=20.0, fade_out_ms=150.0),
            )

            qc_single = run_mastering_chain(
                in_wav, recipe, out_single, prefer_vst3=False, optimize=False, run_codec_sim=False
            )
            qc_opt = run_mastering_chain(
                in_wav, recipe, out_opt, prefer_vst3=False, optimize=True, run_codec_sim=False
            )

            self.assertIsNotNone(qc_opt.optimization)
            self.assertTrue(qc_opt.optimization.converged)
            self.assertTrue(qc_opt.optimization.loudness_target_reached)
            self.assertLessEqual(abs(qc_opt.actual_lufs - (-13.0)), 0.15)
            self.assertLessEqual(abs(qc_opt.lufs_delta_lu), abs(qc_single.lufs_delta_lu))
            self.assertLessEqual(qc_opt.actual_true_peak_dbtp, -0.98)

            # Verify artistic EQ and user bypass settings were NOT altered by optimizer
            eff = qc_opt.effective_recipe
            self.assertIsNotNone(eff)
            eq_entry = next(m for m in eff["chain"] if m["module"] == "eq")
            img_entry = next(m for m in eff["chain"] if m["module"] == "imager")
            self.assertEqual(eq_entry["params"]["bands"][0]["gain_db"], -1.5)
            self.assertTrue(img_entry["bypass"])

            # Also verify downward convergence when mix/gain starts hotter than a quiet target (-18 LUFS)
            hot_recipe = MasteringRecipe(
                chain=[
                    PreStageModule(bypass=False, params=PreStageParams(gain_db=6.0, hpf_hz=20.0)),
                    LimiterModule(
                        bypass=False,
                        params=LimiterParams(target_lufs=-18.0, ceiling_dbtp=-1.0, max_gr_db=6.0),
                    ),
                ],
                export=ExportSettings(sample_rate_hz=48000, bit_depth=24, fade_in_ms=50.0, fade_out_ms=300.0),
            )
            qc_down = run_mastering_chain(
                in_wav, hot_recipe, out_quiet_target, prefer_vst3=False, optimize=True, run_codec_sim=False
            )
            self.assertLessEqual(abs(qc_down.actual_lufs - (-18.0)), 0.15)
            self.assertLessEqual(qc_down.actual_true_peak_dbtp, -0.98)

    def test_upstream_cache_matches_full_re_render_from_original_mix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            in_wav = td_path / "mix.wav"
            out_cached = td_path / "cached.wav"
            out_uncached = td_path / "uncached.wav"
            _write_stereo_wav(in_wav, _make_musical_mix(duration_sec=2.5, amp=0.14))

            recipe = MasteringRecipe(
                chain=[
                    PreStageModule(bypass=False, params=PreStageParams(gain_db=-1.0, hpf_hz=25.0)),
                    EqModule(bypass=False, params=EqParams(bands=[EqBand(freq_hz=300.0, gain_db=-2.0, q=1.0)])),
                    LimiterModule(bypass=False, params=LimiterParams(target_lufs=-13.0, ceiling_dbtp=-1.0)),
                ]
            )

            qc1 = run_closed_loop_mastering(
                in_wav, recipe, out_cached, prefer_vst3=False, run_codec_sim=False, reuse_upstream_cache=True
            )
            qc2 = run_closed_loop_mastering(
                in_wav, recipe, out_uncached, prefer_vst3=False, run_codec_sim=False, reuse_upstream_cache=False
            )

            self.assertEqual(qc1.actual_lufs, qc2.actual_lufs)
            self.assertEqual(qc1.actual_true_peak_dbtp, qc2.actual_true_peak_dbtp)
            np.testing.assert_array_equal(load_audio(out_cached).data, load_audio(out_uncached).data)

    def test_true_peak_protection_across_dsp_src_and_16bit_dither_export(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            in_wav = td_path / "mix_48k.wav"
            out_wav = td_path / "master_44k_16bit.wav"

            # High-frequency content near Nyquist prone to inter-sample & SRC overshoot
            sr = 48000
            t = np.linspace(0.0, 2.5, int(sr * 2.5), endpoint=False)
            sig = 0.45 * np.sin(2.0 * np.pi * 11025.0 * t + 0.25 * np.pi) + 0.35 * np.sin(2.0 * np.pi * 997.0 * t)
            _write_stereo_wav(in_wav, np.column_stack([sig, sig]), sr=sr)

            recipe = MasteringRecipe(
                chain=[
                    LimiterModule(
                        bypass=False,
                        params=LimiterParams(target_lufs=-10.0, ceiling_dbtp=-1.0, max_gr_db=8.0, oversample=4),
                    )
                ],
                export=ExportSettings(
                    format="wav",
                    sample_rate_hz=44100,
                    bit_depth=16,
                    dither="tpdf",
                    fade_in_ms=5.0,
                    fade_out_ms=20.0,
                ),
            )

            qc = run_mastering_chain(in_wav, recipe, out_wav, prefer_vst3=False, run_codec_sim=False)
            self.assertIsNotNone(qc.final_verification)
            fv = qc.final_verification
            self.assertTrue(fv.verified)
            self.assertTrue(fv.all_finite)
            self.assertTrue(fv.no_unexpected_clipping)
            self.assertEqual(fv.sample_rate_hz, 44100)
            self.assertEqual(fv.bit_depth, 16)
            self.assertLessEqual(fv.post_dsp_true_peak_dbtp, -0.98)
            self.assertLessEqual(fv.exported_true_peak_dbtp, -0.98)
            self.assertEqual(qc.dynamics_and_artifacts.master_hard_clipped_samples, 0)

    def test_codec_overshoot_auto_ceiling_correction_and_missing_ffmpeg(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            in_wav = td_path / "mix.wav"
            out_wav = td_path / "master_codec.wav"
            out_no_ffmpeg = td_path / "master_no_ffmpeg.wav"
            _write_stereo_wav(in_wav, _make_musical_mix(duration_sec=2.5, amp=0.16))

            recipe = MasteringRecipe(
                chain=[
                    LimiterModule(
                        bypass=False,
                        params=LimiterParams(target_lufs=-8.0, ceiling_dbtp=-0.3, max_gr_db=8.0),
                    )
                ]
            )

            call_ceilings: list[float] = []

            def fake_codec_sim(master_path: str | Path, **_kwargs) -> CodecCheckResult:
                loaded = load_audio(master_path)
                tp = measure_lufs_and_true_peak(loaded.data, loaded.sample_rate)["true_peak_dbtp"]
                call_ceilings.append(tp)
                # Simulate +0.60 dB codec overshoot above master true peak
                aac_tp = round(tp + 0.60, 2)
                mp3_tp = round(tp + 0.50, 2)
                status = "WARN" if max(aac_tp, mp3_tp) > 0.0 else "PASS"
                return CodecCheckResult(
                    status=status,
                    threshold_dbtp=0.0,
                    aac_256k_dbtp=aac_tp,
                    mp3_320k_dbtp=mp3_tp,
                    aac_status="WARN" if aac_tp > 0.0 else "PASS",
                    mp3_status="WARN" if mp3_tp > 0.0 else "PASS",
                    message="Simulated codec check",
                )

            with patch("mastercli.workflow.codec_sim.run_codec_simulation", side_effect=fake_codec_sim):
                qc = run_mastering_chain(in_wav, recipe, out_wav, prefer_vst3=False, run_codec_sim=True)

            self.assertGreaterEqual(len(call_ceilings), 2)
            self.assertEqual(qc.codec_check.status, "PASS")
            self.assertEqual(qc.status, "PASS")
            self.assertLess(qc.optimization.effective_ceiling_dbtp, -0.60)
            self.assertTrue(
                any(c.parameter == "limiter.ceiling_dbtp" for c in qc.optimization.applied_corrections)
            )

            # Verify missing FFmpeg degrades gracefully to SKIPPED with zero errors
            with patch("mastercli.workflow.codec_sim.resolve_ffmpeg_path", return_value=None):
                qc_skip = run_mastering_chain(in_wav, recipe, out_no_ffmpeg, prefer_vst3=False, run_codec_sim=True)
            self.assertEqual(qc_skip.codec_check.status, "SKIPPED")
            self.assertEqual(qc_skip.status, "PASS")

    def test_max_iteration_limit_respected_and_retains_best_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            in_wav = td_path / "mix.wav"
            out_wav = td_path / "master_bounded.wav"
            _write_stereo_wav(in_wav, _make_musical_mix(duration_sec=2.0, amp=0.15))

            recipe = MasteringRecipe(
                chain=[
                    LimiterModule(
                        bypass=False,
                        params=LimiterParams(target_lufs=-14.0, ceiling_dbtp=-0.2, max_gr_db=6.0),
                    )
                ]
            )

            always_warn = CodecCheckResult(
                status="WARN",
                threshold_dbtp=0.0,
                aac_256k_dbtp=0.45,
                mp3_320k_dbtp=0.35,
                aac_status="WARN",
                mp3_status="WARN",
                message="Persistent overshoot",
            )
            with patch("mastercli.workflow.codec_sim.run_codec_simulation", return_value=always_warn):
                qc = run_mastering_chain(
                    in_wav,
                    recipe,
                    out_wav,
                    prefer_vst3=False,
                    optimize=True,
                    max_opt_iterations=2,
                    run_codec_sim=True,
                )

            self.assertEqual(qc.optimization.max_iterations, 2)
            self.assertLessEqual(qc.optimization.iterations_run, 2)
            self.assertTrue(out_wav.exists())
            self.assertEqual(qc.status, "WARN")

    def test_dynamics_preservation_and_honest_unreachable_target_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            in_wav = td_path / "percussive.wav"
            out_wav = td_path / "master_perc.wav"

            # Quiet body (-24 LUFS) with full-scale 0.95 sharp percussive transients (very high crest factor)
            sr = 48000
            t = np.linspace(0.0, 3.5, int(sr * 3.5), endpoint=False)
            body = 0.04 * np.sin(2.0 * np.pi * 160.0 * t)
            sig = body.copy()
            for sec in np.arange(0.3, 3.3, 0.5):
                idx = int(sec * sr)
                sig[idx : idx + 120] += 0.90 * np.hanning(120)
            _write_stereo_wav(in_wav, np.column_stack([sig, sig]), sr=sr)

            # Request very loud -8.0 LUFS while limiting max_gr_db to 3.0 dB
            recipe = MasteringRecipe(
                chain=[
                    LimiterModule(
                        bypass=False,
                        params=LimiterParams(target_lufs=-8.0, ceiling_dbtp=-1.0, max_gr_db=3.0),
                    )
                ]
            )

            qc = run_mastering_chain(in_wav, recipe, out_wav, prefer_vst3=False, run_codec_sim=False)
            self.assertFalse(qc.optimization.loudness_target_reached)
            self.assertTrue(qc.optimization.transparent_limit_reached)
            self.assertLessEqual(qc.dynamics_and_artifacts.limiter_max_gr_db, 3.25)
            self.assertGreater(len(qc.unresolved_issues), 0)
            self.assertEqual(qc.status, "WARN")
            self.assertTrue(any("transparently" in w for w in qc.warnings))

            # Check loudness-invariance of transient punch metric
            base_audio = np.column_stack([sig, sig])
            self.assertAlmostEqual(
                compute_transient_index_db(base_audio, sr),
                compute_transient_index_db(base_audio * 0.25, sr),
                places=2,
            )

    def test_silence_and_very_short_audio_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            silent_wav = td_path / "silence.wav"
            short_wav = td_path / "short.wav"
            out_silent = td_path / "silence_master.wav"
            out_short = td_path / "short_master.wav"

            _write_stereo_wav(silent_wav, np.zeros((48000, 2)), sr=48000)
            short_t = np.linspace(0.0, 0.06, int(48000 * 0.06), endpoint=False)
            short_sig = 0.2 * np.sin(2.0 * np.pi * 440.0 * short_t)
            _write_stereo_wav(short_wav, np.column_stack([short_sig, short_sig]), sr=48000)

            recipe = MasteringRecipe(
                chain=[
                    PreStageModule(bypass=False, params=PreStageParams(hpf_hz=25.0)),
                    LimiterModule(bypass=False, params=LimiterParams(target_lufs=-14.0, ceiling_dbtp=-1.0)),
                ]
            )

            qc_sil = run_mastering_chain(silent_wav, recipe, out_silent, prefer_vst3=False, run_codec_sim=False)
            self.assertTrue(out_silent.exists())
            self.assertEqual(qc_sil.optimization.iterations_run, 1)
            self.assertLessEqual(float(np.max(np.abs(load_audio(out_silent).data))), 1e-6)

            qc_short = run_mastering_chain(short_wav, recipe, out_short, prefer_vst3=False, run_codec_sim=False)
            self.assertTrue(out_short.exists())
            self.assertTrue(qc_short.final_verification.all_finite)
            self.assertLessEqual(qc_short.actual_true_peak_dbtp, -0.95)

    def test_invalid_nonfinite_input_and_atomic_preservation_of_previous_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            bad_wav = td_path / "nan_mix.wav"
            good_wav = td_path / "good_mix.wav"
            out_wav = td_path / "master.wav"

            bad_data = np.zeros((4800, 2), dtype=np.float32)
            bad_data[100, 0] = np.nan
            wavfile.write(str(bad_wav), 48000, bad_data)
            _write_stereo_wav(good_wav, _make_musical_mix(duration_sec=1.5))

            recipe = MasteringRecipe(
                chain=[LimiterModule(bypass=False, params=LimiterParams(target_lufs=-14.0, ceiling_dbtp=-1.0))]
            )

            with self.assertRaises(ValueError):
                run_mastering_chain(bad_wav, recipe, out_wav, prefer_vst3=False, run_codec_sim=False)

            # Produce a valid output first, then verify a failed subsequent render preserves it intact
            run_mastering_chain(good_wav, recipe, out_wav, prefer_vst3=False, run_codec_sim=False)
            original_bytes = out_wav.read_bytes()

            class BrokenBuiltinProcessor:
                name = "eq"
                engine_label = "Built-in"

                def process(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
                    out = audio.copy()
                    out[0, 0] = np.inf
                    return out

            fail_recipe = MasteringRecipe(
                chain=[
                    EqModule(bypass=False, params=EqParams(bands=[EqBand(freq_hz=1000.0, gain_db=1.0)])),
                    LimiterModule(bypass=False, params=LimiterParams(target_lufs=-14.0, ceiling_dbtp=-1.0)),
                ]
            )
            with patch("mastercli.core.optimizer.build_processor_for_module", side_effect=[BrokenBuiltinProcessor()]):
                with self.assertRaises(RuntimeError):
                    run_mastering_chain(good_wav, fail_recipe, out_wav, prefer_vst3=False, run_codec_sim=False)

            # Existing output_wav must be completely intact and no temp files left behind
            self.assertEqual(out_wav.read_bytes(), original_bytes)
            leftovers = [p.name for p in td_path.iterdir() if "_opt" in p.name or "_tmp_" in p.name]
            self.assertEqual(leftovers, [])

    def test_vst3_plugin_failure_falls_back_cleanly_to_builtin(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            in_wav = td_path / "mix.wav"
            out_wav = td_path / "master.wav"
            _write_stereo_wav(in_wav, _make_musical_mix(duration_sec=1.5))

            recipe = MasteringRecipe(
                chain=[
                    EqModule(bypass=False, params=EqParams(bands=[EqBand(freq_hz=500.0, gain_db=-1.5, q=1.0)])),
                    LimiterModule(bypass=False, params=LimiterParams(target_lufs=-14.0, ceiling_dbtp=-1.0)),
                ]
            )

            class CrashingVST3:
                name = "eq"
                engine_label = "VST3"
                requested_engine = "VST3"
                plugin_name = "MockBrokenEQ.vst3"
                plugin_path = "C:/Mock/MockBrokenEQ.vst3"
                fallback_used = False
                fallback_reason = None

                def process(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
                    raise RuntimeError("Simulated VST3 crash")

            real_builder = __import__("mastercli.plugins.registry", fromlist=["build_processor_for_module"]).build_processor_for_module

            def fake_builder(mod, prefer_vst3=True, **kwargs):
                if mod.module == "eq" and prefer_vst3:
                    return CrashingVST3()
                return real_builder(mod, prefer_vst3=False, **kwargs)

            with patch("mastercli.core.optimizer.build_processor_for_module", side_effect=fake_builder):
                qc = run_mastering_chain(in_wav, recipe, out_wav, prefer_vst3=True, run_codec_sim=False)

            self.assertTrue(out_wav.exists())
            self.assertEqual(qc.status, "WARN")
            self.assertTrue(any("VST3 failed" in w for w in qc.warnings))
            eq_eng = next(e for e in qc.processing_engines if e.module == "eq")
            self.assertTrue(eq_eng.fallback_used)
            self.assertEqual(eq_eng.effective_engine, "Built-in")

    def test_backward_compatibility_pass2_prompt_cli_worker_and_ui_isolation(self) -> None:
        # 1. Minimal legacy QcReport still validates strictly
        minimal_qc = validate_model(
            QcReport,
            {
                "schema_version": "qc_delta.v1",
                "status": "PASS",
                "target_lufs": -14.0,
                "actual_lufs": -14.05,
                "lufs_delta_lu": -0.05,
                "ceiling_dbtp": -1.0,
                "actual_true_peak_dbtp": -1.02,
                "lra_lu": 4.2,
                "phase_correlation_avg": 0.85,
                "mono_sum_loss_db": -0.4,
            },
        )
        self.assertEqual(minimal_qc.status, "PASS")

        # 2. End-to-end analyze -> AI prompt -> master -> Pass 2 prompt + CLI/worker flags
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            in_wav = td_path / "mix.wav"
            recipe_path = td_path / "recipe.json"
            cli_out = td_path / "cli_master.wav"
            worker_out = td_path / "worker_master.wav"
            _write_stereo_wav(in_wav, _make_musical_mix(duration_sec=2.0))

            analysis = analyze_audio(in_wav, target_lufs=-14.0, ceiling_dbtp=-1.0)
            prompt1 = build_ai_prompt(analysis)
            skeleton = prompt1.split("RECIPE.V1 SKELETON")[1].split("INPUT ANALYSIS:")[0]
            sanitized = sanitize_recipe_text(skeleton)
            recipe_path.write_text(json.dumps(dump_model(sanitized.recipe), indent=2), encoding="utf-8")

            rc = cli_main(
                ["master", str(in_wav), "--recipe", str(recipe_path), "--out", str(cli_out), "--no-vst3", "--max-iterations", "4"]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(cli_out.exists())
            qc_sidecar = json.loads(cli_out.with_suffix(".qc.json").read_text(encoding="utf-8"))
            validated_qc = validate_model(QcReport, qc_sidecar)
            self.assertIsNotNone(validated_qc.optimization)
            self.assertIsNotNone(validated_qc.before_after)
            self.assertIsNotNone(validated_qc.dynamics_and_artifacts)
            self.assertIsNotNone(validated_qc.final_verification)

            pass2_prompt = build_pass2_qc_prompt(validated_qc, previous_recipe=dump_model(sanitized.recipe))
            self.assertIn("PASS 1 ENGINEERING SUMMARY:", pass2_prompt)
            self.assertIn("PREVIOUS RECIPE.V1:", pass2_prompt)
            self.assertIn('"schema_version": "qc_delta.v1"', pass2_prompt)

            # Worker subprocess with --max-iterations
            env = dict(**__import__("os").environ)
            src_dir = str(Path(__file__).resolve().parents[1] / "src")
            env["PYTHONPATH"] = f"{src_dir}{__import__('os').pathsep}{env.get('PYTHONPATH', '')}"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "mastercli.core.worker",
                    "master",
                    str(in_wav),
                    "--recipe",
                    str(recipe_path),
                    "--out",
                    str(worker_out),
                    "--no-vst3",
                    "--max-iterations",
                    "3",
                ],
                capture_output=True,
                text=True,
                env=env,
                check=True,
            )
            events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip().startswith("{")]
            res_event = next(ev for ev in events if ev.get("event") == "result")
            self.assertIn("optimization", res_event["qc"])

            # Verify legacy export_audio returns Path directly
            direct_path = export_audio(np.zeros((1000, 2)), 48000, td_path / "legacy_exp.wav", ExportSettings())
            self.assertIsInstance(direct_path, Path)

        # 3. Verify UI process isolation: UI module tree never imports pedalboard or vst3_adapter
        import ast

        ui_dir = Path(__file__).resolve().parents[1] / "src" / "mastercli" / "ui"
        for py_file in ui_dir.glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertNotIn("pedalboard", alias.name)
                        self.assertNotIn("vst3_adapter", alias.name)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertNotIn("pedalboard", node.module)
                    self.assertNotIn("vst3_adapter", node.module)

        ui_env = dict(**__import__("os").environ)
        ui_env["QT_QPA_PLATFORM"] = "offscreen"
        ui_env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
        iso_check = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys, types; "
                "sys.modules.setdefault('PySide6', types.ModuleType('PySide6')); "
                "import mastercli.guardrails.sanitizer, mastercli.metering.analyzer, mastercli.workflow.codec_sim; "
                "assert 'pedalboard' not in sys.modules, 'UI dependencies imported pedalboard!'",
            ],
            capture_output=True,
            text=True,
            env=ui_env,
        )
        self.assertEqual(iso_check.returncode, 0, msg=iso_check.stderr)


if __name__ == "__main__":
    unittest.main()

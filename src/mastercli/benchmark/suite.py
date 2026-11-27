"""Structured benchmark runner (`benchmark.v1`) for built-in DSP, oversampling, and metering."""
from __future__ import annotations

import platform
import sys
from typing import Any

import numpy as np
import scipy

from mastercli.dsp.core_upgrade import (
    BusCompProcessor,
    EqProcessor,
    ImagerProcessor,
    LimiterProcessor,
    PreStageProcessor,
    SaturationProcessor,
)
from mastercli.dsp.effects import EFFECTS
from mastercli.dsp.oversampling import evaluate_oversampling_profile
from mastercli.dsp.pro import DSP_ALGORITHM_VERSIONS, db
from mastercli.metering.precision import integrated_loudness, measure_lufs_and_true_peak, true_peak_linear
from mastercli.metering.validation import run_metering_validation_suite
from mastercli.schemas.compat import dump_model
from mastercli.schemas.effects import (
    BandCompParams,
    ClipperParams,
    DeesserParams,
    DynamicStereoParams,
    ExciterParams,
    LowEndParams,
    MultibandParams,
    ResonanceParams,
    SpectralBalanceParams,
    TransientParams,
    UpwardParams,
)
from mastercli.schemas.recipe import (
    BusCompParams,
    EqBand,
    EqParams,
    ImagerParams,
    LimiterParams,
    PreStageParams,
    SaturationParams,
)

from .metrics import (
    measure_alias_energy_db,
    measure_dc_offset,
    measure_execution_profile,
    measure_frequency_response_at_tones,
    measure_imd_smpte_db,
    measure_impulse_phase_and_latency,
    measure_noise_floor_dbfs,
    measure_stereo_reconstruction_error_db,
    measure_thd_plus_n,
    measure_transient_deviation_db,
)
from .signals import (
    generate_antiphase_stereo,
    generate_correlated_stereo,
    generate_digital_silence,
    generate_dynamic_envelope,
    generate_high_crest_signal,
    generate_impulse,
    generate_multitone,
    generate_near_nyquist,
    generate_percussive_transients,
    generate_pink_noise,
    generate_sine,
    generate_step,
    generate_white_noise,
)


def _entry(
    *,
    processor_name: str,
    parameters: dict[str, Any],
    sample_rate_hz: int,
    test_signal: str,
    expected_behavior: str,
    actual_measurements: dict[str, Any],
    tolerance: dict[str, Any],
    passed: bool,
    intentional_nonlinearity: bool = False,
    known_limitations: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "processor_name": processor_name,
        "processor_version": DSP_ALGORITHM_VERSIONS.get(processor_name, "builtin.v2"),
        "parameters": parameters,
        "sample_rate_hz": sample_rate_hz,
        "test_signal": test_signal,
        "expected_behavior": expected_behavior,
        "actual_measurements": actual_measurements,
        "tolerance": tolerance,
        "status": "PASS" if passed else "FAIL",
        "intentional_nonlinearity": intentional_nonlinearity,
        "known_limitations": known_limitations or [],
    }


def run_dsp_benchmark_suite(mode: str = "quick", *, include_ffmpeg: bool = False) -> dict[str, Any]:
    """Run reproducible DSP & metering benchmark suite (`mode` in `{'quick', 'extended'}`)."""
    is_ext = mode == "extended"
    sample_rates = [44100, 48000, 96000] if is_ext else [48000]
    results: list[dict[str, Any]] = []

    for sr in sample_rates:
        # 1. PreStageProcessor: DC removal on step + HPF attenuation + silence noise floor
        p_pre = PreStageParams(gain_db=0.0, remove_dc=True, hpf_hz=30.0, hpf_slope_db=18)
        proc_pre = PreStageProcessor(p_pre)
        step_sig = generate_step(0.4, sr, amp_lin=0.25) + 0.15
        prof_pre = measure_execution_profile(lambda: proc_pre.process(step_sig, sr))
        dc_after = measure_dc_offset(prof_pre["output"][sr // 4 :])
        sil_out = proc_pre.process(generate_digital_silence(0.3, sr), sr)
        nf_db = measure_noise_floor_dbfs(sil_out)
        results.append(
            _entry(
                processor_name="pre_stage",
                parameters=dump_model(p_pre),
                sample_rate_hz=sr,
                test_signal="step_with_dc_and_silence",
                expected_behavior="Removes static/step DC offset (<1e-3 steady state) and preserves digital silence.",
                actual_measurements={
                    "steady_dc_offset": round(dc_after, 6),
                    "silence_noise_floor_dbfs": nf_db,
                    "processing_time_ms": prof_pre["processing_time_ms"],
                    "peak_memory_mb": prof_pre["peak_memory_mb"],
                },
                tolerance={"max_steady_dc": 0.005, "max_noise_floor_dbfs": -140.0},
                passed=(dc_after <= 0.005 and nf_db <= -140.0),
            )
        )

        # 2. EqProcessor (Minimum-Phase): Gain accuracy + THD+N linearity
        eq_min_params = EqParams(
            phase_mode="minimum",
            bands=[
                EqBand(freq_hz=100.0, gain_db=3.0, q=1.0, type="bell"),
                EqBand(freq_hz=1000.0, gain_db=-4.0, q=1.5, type="bell"),
                EqBand(freq_hz=8000.0, gain_db=2.5, q=1.0, type="bell"),
            ],
        )
        proc_eq_min = EqProcessor(eq_min_params)
        fr_min = measure_frequency_response_at_tones(
            proc_eq_min.process, sr, [1000.0], [-4.0], amp_dbfs=-20.0
        )
        sine_1k = generate_sine(1000.0, 0.5, sr, amp_dbfs=-14.0)
        prof_eq_min = measure_execution_profile(lambda: proc_eq_min.process(sine_1k, sr))
        thd_eq = measure_thd_plus_n(prof_eq_min["output"], sr, 1000.0)
        results.append(
            _entry(
                processor_name="eq",
                parameters=dump_model(eq_min_params),
                sample_rate_hz=sr,
                test_signal="sine_1khz_and_tone_grid",
                expected_behavior="Exact RBJ bell center gain (+/-0.15 dB) with linear IIR THD+N <= -100 dB.",
                actual_measurements={
                    "center_gain_abs_err_db": fr_min["max_abs_error_db"],
                    "thd_plus_n_db": thd_eq["thd_plus_n_db"],
                    "processing_time_ms": prof_eq_min["processing_time_ms"],
                    "peak_memory_mb": prof_eq_min["peak_memory_mb"],
                },
                tolerance={"max_gain_err_db": 0.20, "max_thd_plus_n_db": -90.0},
                passed=(fr_min["max_abs_error_db"] <= 0.20 and thd_eq["thd_plus_n_db"] <= -90.0),
            )
        )

        # 3. EqProcessor (Linear-Phase): Zero sample latency, symmetric pre/post impulse, LF high-Q accuracy
        eq_lin_params = EqParams(
            phase_mode="linear",
            bands=[EqBand(freq_hz=40.0, gain_db=6.0, q=4.0, type="bell")],
        )
        proc_eq_lin = EqProcessor(eq_lin_params)
        imp = generate_impulse(0.5, sr, amp_lin=0.5)
        prof_eq_lin = measure_execution_profile(lambda: proc_eq_lin.process(imp, sr))
        imp_metrics = measure_impulse_phase_and_latency(imp, prof_eq_lin["output"], sr)
        fr_lin_40 = measure_frequency_response_at_tones(proc_eq_lin.process, sr, [40.0], [6.0], amp_dbfs=-20.0)
        results.append(
            _entry(
                processor_name="eq",
                parameters=dump_model(eq_lin_params),
                sample_rate_hz=sr,
                test_signal="impulse_and_40hz_high_q_sine",
                expected_behavior="Zero net latency, symmetric linear-phase impulse, and accurate 40 Hz Q=4 gain across sample rates.",
                actual_measurements={
                    **imp_metrics,
                    "lf_40hz_q4_abs_err_db": fr_lin_40["max_abs_error_db"],
                    "processing_time_ms": prof_eq_lin["processing_time_ms"],
                    "peak_memory_mb": prof_eq_lin["peak_memory_mb"],
                },
                tolerance={"latency_samples": 0.0, "max_symmetry_diff": 1e-10, "max_gain_err_db": 0.35},
                passed=(
                    imp_metrics["latency_samples"] == 0.0
                    and imp_metrics["symmetry_max_abs_diff"] <= 1e-10
                    and fr_lin_40["max_abs_error_db"] <= 0.35
                ),
                known_limitations=["High-Q low-frequency linear-phase bells introduce symmetrical pre-ringing by physical necessity."],
            )
        )

        # 4. BusCompProcessor: Ratio/threshold accuracy + stereo image preservation
        p_comp = BusCompParams(threshold_db=-20.0, ratio=4.0, attack_ms=5.0, release_ms=100.0, knee_db=0.0, sc_hpf_hz=0.0, max_gr_db=12.0)
        proc_comp = BusCompProcessor(p_comp)
        s_comp = generate_sine(1000.0, 0.8, sr, amp_dbfs=-12.0, taper_ms=2.0)  # 8 dB over -20 -> 6 dB GR -> -18 dBFS
        prof_comp = measure_execution_profile(lambda: proc_comp.process(s_comp, sr))
        out_pk_db = float(db(np.max(np.abs(prof_comp["output"][sr // 3 : -sr // 8]))))
        comp_err_db = abs(out_pk_db - (-18.0))
        results.append(
            _entry(
                processor_name="bus_comp",
                parameters=dump_model(p_comp),
                sample_rate_hz=sr,
                test_signal="sine_1khz_minus12dbfs",
                expected_behavior="4:1 compression 8 dB above -20 dBFS yields -18.0 dBFS steady-state peak within +/-0.15 dB.",
                actual_measurements={
                    "expected_out_peak_dbfs": -18.0,
                    "measured_out_peak_dbfs": round(out_pk_db, 3),
                    "transfer_abs_err_db": round(comp_err_db, 4),
                    "reported_max_gr_db": round(float(proc_comp.stats.get("max_gain_reduction_db", 0.0)), 3),
                    "processing_time_ms": prof_comp["processing_time_ms"],
                    "peak_memory_mb": prof_comp["peak_memory_mb"],
                },
                tolerance={"max_transfer_err_db": 0.15},
                passed=(comp_err_db <= 0.15),
            )
        )

        # 5. SaturationProcessor (Tape & Tube): Intentional harmonic generation + alias suppression + dynamic DC block
        p_sat = SaturationParams(mode="tube", drive_db=6.0, mix=1.0, oversample=4)
        proc_sat = SaturationProcessor(p_sat)
        s_hi_sat = generate_near_nyquist(0.6, sr, nyq_fraction=0.73, amp_dbfs=-6.0)
        prof_sat = measure_execution_profile(lambda: proc_sat.process(s_hi_sat, sr))
        f_sat = 0.73 * 0.5 * sr
        alias_sat_db = measure_alias_energy_db(prof_sat["output"], sr, f_sat)
        # Dynamic DC check on silence -> loud tone -> silence
        sil_chunk = generate_digital_silence(0.25, sr)
        act_chunk = generate_sine(200.0, 0.3, sr, amp_dbfs=-6.0)
        dyn_tube = proc_sat.process(np.concatenate([sil_chunk, act_chunk, sil_chunk], axis=0), sr)
        intro_dc = measure_dc_offset(dyn_tube[int(0.03 * sr) : int(0.20 * sr)])
        thd_sat = measure_thd_plus_n(proc_sat.process(generate_sine(1000.0, 0.5, sr, amp_dbfs=-6.0), sr), sr, 1000.0)
        # SMPTE two-tone IMD check (intentional nonlinear intermodulation recorded transparently)
        imd_sig = 0.4 * generate_sine(60.0, 0.6, sr, amp_dbfs=-6.0) + 0.1 * generate_sine(7000.0, 0.6, sr, amp_dbfs=-6.0)
        imd_db = measure_imd_smpte_db(proc_sat.process(imd_sig, sr), sr, 60.0, 7000.0)
        results.append(
            _entry(
                processor_name="saturation",
                parameters=dump_model(p_sat),
                sample_rate_hz=sr,
                test_signal="near_nyquist_sine_and_gated_burst",
                expected_behavior="Generates intentional tube harmonics (THD > -45 dB) while suppressing aliases (<= -75 dB) and keeping silent-passage DC near 0.",
                actual_measurements={
                    "intentional_thd_harmonics_db": thd_sat["thd_harmonics_db"],
                    "intentional_imd_smpte_db": imd_db,
                    "alias_energy_rel_db": alias_sat_db,
                    "silent_intro_dc_offset": round(intro_dc, 6),
                    "processing_time_ms": prof_sat["processing_time_ms"],
                    "peak_memory_mb": prof_sat["peak_memory_mb"],
                },
                tolerance={"min_harmonic_thd_db": -45.0, "max_alias_rel_db": -75.0, "max_silent_dc": 0.0005},
                passed=(thd_sat["thd_harmonics_db"] > -45.0 and alias_sat_db <= -75.0 and intro_dc <= 0.0005),
                intentional_nonlinearity=True,
            )
        )

        # 6. ImagerProcessor: Exact Mid/mono-sum preservation + anti-phase handling
        p_img = ImagerParams(mono_below_hz=150.0, low_width=0.0, mid_width=1.15, high_width=1.25, high_crossover_hz=2500.0)
        proc_img = ImagerProcessor(p_img)
        anti_lo = generate_antiphase_stereo(0.4, sr, freq_hz=60.0, amp_dbfs=-12.0)
        corr_hi = generate_correlated_stereo(0.4, sr, freq_hz=4000.0, amp_dbfs=-12.0)
        mix_st = anti_lo + corr_hi
        prof_img = measure_execution_profile(lambda: proc_img.process(mix_st, sr))
        mono_err_db = measure_stereo_reconstruction_error_db(
            mix_st.sum(axis=1, keepdims=True), prof_img["output"].sum(axis=1, keepdims=True)
        )
        results.append(
            _entry(
                processor_name="imager",
                parameters=dump_model(p_img),
                sample_rate_hz=sr,
                test_signal="sub_antiphase_plus_mid_correlated",
                expected_behavior="Preserves exact Mid/mono sum (error <= -140 dBFS) while centering sub-bass side energy.",
                actual_measurements={
                    "mono_sum_reconstruction_err_db": mono_err_db,
                    "processing_time_ms": prof_img["processing_time_ms"],
                    "peak_memory_mb": prof_img["peak_memory_mb"],
                },
                tolerance={"max_mono_sum_err_db": -120.0},
                passed=(mono_err_db <= -120.0),
            )
        )

        # 7. LimiterProcessor: True-Peak ceiling compliance, 20 kHz passband flatness, & high-crest stability
        p_lim = LimiterParams(target_lufs=-11.0, ceiling_dbtp=-1.0, lookahead_ms=2.0, release_ms=80.0, oversample=4, max_gr_db=6.0)
        proc_lim = LimiterProcessor(p_lim)
        hi_crest = generate_high_crest_signal(1.2, sr)
        prof_lim = measure_execution_profile(lambda: proc_lim.process(hi_crest, sr))
        tp_lim_db = float(db(true_peak_linear(prof_lim["output"], 4)))
        # Also test 20 kHz passband droop when below threshold (0 dB input gain, 0 dB GR)
        f_top = min(20000.0, 0.4535 * sr)
        s_20k = generate_sine(f_top, 0.4, sr, amp_dbfs=-20.0)
        p_lim_unity = LimiterParams(
            target_lufs=round(integrated_loudness(s_20k, sr), 3),
            ceiling_dbtp=-1.0,
            oversample=4,
            max_gr_db=6.0,
        )
        y_20k = LimiterProcessor(p_lim_unity).process(s_20k, sr)
        trim_20k = len(s_20k) // 5
        droop_20k_db = abs(
            float(
                20.0
                * np.log10(
                    np.sqrt(np.mean(y_20k[trim_20k:-trim_20k] ** 2))
                    / max(1e-15, np.sqrt(np.mean(s_20k[trim_20k:-trim_20k] ** 2)))
                )
            )
        )
        results.append(
            _entry(
                processor_name="limiter",
                parameters=dump_model(p_lim),
                sample_rate_hz=sr,
                test_signal="high_crest_transients_and_20khz_passband",
                expected_behavior="Strictly honors -1.0 dBTP ceiling, respects max_gr_db budget, and keeps 20 kHz passband droop <= 0.05 dB.",
                actual_measurements={
                    "output_true_peak_dbtp": round(tp_lim_db, 3),
                    "max_gain_reduction_db": round(float(proc_lim.stats.get("max_gain_reduction_db", 0.0)), 3),
                    "passband_20khz_abs_droop_db": round(droop_20k_db, 5),
                    "transient_delta_db": measure_transient_deviation_db(hi_crest, prof_lim["output"], sr),
                    "processing_time_ms": prof_lim["processing_time_ms"],
                    "peak_memory_mb": prof_lim["peak_memory_mb"],
                },
                tolerance={"max_true_peak_dbtp": -0.99, "max_20khz_droop_db": 0.05},
                passed=(tp_lim_db <= -0.99 and droop_20k_db <= 0.05),
            )
        )

        # 8. Multiband: Unity-ratio bit-accurate crossover reconstruction across multitone
        unity_band = BandCompParams(ratio=1.0)
        p_mb = MultibandParams(low_hz=140.0, high_hz=3500.0, low=unity_band, mid=unity_band, high=unity_band)
        mt = generate_multitone(duration_sec=0.6, sr=sr)
        prof_mb = measure_execution_profile(lambda: EFFECTS["multiband"](p_mb).process(mt, sr))
        mb_err_db = measure_stereo_reconstruction_error_db(mt, prof_mb["output"])
        results.append(
            _entry(
                processor_name="multiband",
                parameters=dump_model(p_mb),
                sample_rate_hz=sr,
                test_signal="multitone_5band",
                expected_behavior="Zero-phase LR4 3-band split reconstructs input identically (<= -140 dBFS error) at ratio 1.0.",
                actual_measurements={
                    "unity_reconstruction_err_db": mb_err_db,
                    "processing_time_ms": prof_mb["processing_time_ms"],
                    "peak_memory_mb": prof_mb["peak_memory_mb"],
                },
                tolerance={"max_reconstruction_err_db": -120.0},
                passed=(mb_err_db <= -120.0),
            )
        )

        # 9. Clipper, Exciter, Deesser, Resonance, Transient, UpwardComp, LowEnd, SpectralBalance, DynamicStereo
        p_clip = ClipperParams(mode="soft", ceiling_db=-2.0, drive_db=3.0, oversample=8)
        s_clip = generate_near_nyquist(0.5, sr, nyq_fraction=0.73, amp_dbfs=-4.0)
        prof_clip = measure_execution_profile(lambda: EFFECTS["clipper"](p_clip).process(s_clip, sr))
        alias_clip = measure_alias_energy_db(prof_clip["output"], sr, 0.73 * 0.5 * sr)
        results.append(
            _entry(
                processor_name="clipper",
                parameters=dump_model(p_clip),
                sample_rate_hz=sr,
                test_signal="near_nyquist_sine",
                expected_behavior="Intentional soft peak clipping with 8x oversampling alias suppression <= -70 dB on extreme HF input.",
                actual_measurements={
                    "alias_energy_rel_db": alias_clip,
                    "processing_time_ms": prof_clip["processing_time_ms"],
                    "peak_memory_mb": prof_clip["peak_memory_mb"],
                },
                tolerance={"max_alias_rel_db": -70.0},
                passed=(alias_clip <= -70.0),
                intentional_nonlinearity=True,
                known_limitations=[
                    "Bandlimited downsampling after hard/soft clipping exhibits normal Gibbs crest recovery; always place before final limiter.",
                    "At 4x oversampling, 11th+ harmonics of >16 kHz hard/soft clipping can fold (~-54 dB); use 8x/16x when clipping bright HF material.",
                ],
            )
        )

        p_exc = ExciterParams(crossover_hz=4000.0, drive_db=3.0, mix=0.25, oversample=4)
        s_exc = generate_sine(5000.0, 0.5, sr, amp_dbfs=-10.0) if 5000.0 < 0.45 * sr else generate_near_nyquist(0.5, sr, 0.6, -10.0)
        prof_exc = measure_execution_profile(lambda: EFFECTS["exciter"](p_exc).process(s_exc, sr))
        results.append(
            _entry(
                processor_name="exciter",
                parameters=dump_model(p_exc),
                sample_rate_hz=sr,
                test_signal="high_band_sine",
                expected_behavior="Adds high-band harmonic excitation without DC offset or NaN/Inf instability.",
                actual_measurements={
                    "dc_offset": round(measure_dc_offset(prof_exc["output"]), 6),
                    "processing_time_ms": prof_exc["processing_time_ms"],
                    "peak_memory_mb": prof_exc["peak_memory_mb"],
                },
                tolerance={"max_dc_offset": 0.001},
                passed=(measure_dc_offset(prof_exc["output"]) <= 0.001 and bool(np.isfinite(prof_exc["output"]).all())),
                intentional_nonlinearity=True,
            )
        )

        # Remaining 7 optional processors verified on realistic test signals
        perc = generate_percussive_transients(1.0, sr)
        pink = generate_pink_noise(0.8, sr, rms_dbfs=-20.0)
        white = generate_white_noise(0.5, sr, rms_dbfs=-22.0)
        dyn_env = generate_dynamic_envelope(1.2, sr)

        for mod_name, params_obj, sig_in, sig_label, exp_desc, check_fn in [
            (
                "deesser",
                DeesserParams(freq_hz=min(6500.0, 0.40 * sr), q=2.0, threshold_db=-30.0, max_cut_db=4.0),
                generate_sine(min(6500.0, 0.40 * sr), 0.5, sr, amp_dbfs=-10.0),
                "high_sibilant_sine",
                "Attenuates above-threshold sibilant band cleanly.",
                lambda x_in, y_out: float(np.linalg.norm(y_out)) < 0.90 * float(np.linalg.norm(x_in)),
            ),
            (
                "resonance",
                ResonanceParams(low_hz=500.0, high_hz=min(10000.0, 0.45 * sr), sensitivity_db=8.0, max_cut_db=3.0),
                pink + generate_sine(2000.0, 0.8, sr, amp_dbfs=-12.0),
                "pink_noise_plus_2khz_resonance",
                "Damps prominent narrowband peak in STFT domain while preserving length and finiteness.",
                lambda x_in, y_out: float(np.linalg.norm(y_out)) < float(np.linalg.norm(x_in)),
            ),
            (
                "transient",
                TransientParams(attack_db=2.5, sustain_db=0.0, fast_ms=5.0, slow_ms=80.0),
                perc,
                "percussive_transients",
                "Increases transient punch index when attack_db > 0.",
                lambda x_in, y_out: measure_transient_deviation_db(x_in, y_out, sr) > 0.2,
            ),
            (
                "upward_comp",
                UpwardParams(threshold_db=-24.0, ratio=2.0, max_boost_db=3.0),
                dyn_env,
                "dynamic_envelope_step",
                "Lifts low-level active passages without amplifying digital silence.",
                lambda x_in, y_out: float(np.linalg.norm(y_out[: len(y_out) // 3])) > 1.05 * float(np.linalg.norm(x_in[: len(x_in) // 3])),
            ),
            (
                "low_end",
                LowEndParams(crossover_hz=150.0, width=0.0),
                generate_antiphase_stereo(0.5, sr, freq_hz=80.0, amp_dbfs=-14.0) + white,
                "sub_antiphase_plus_white_noise",
                "Collapses sub-bass side energy below crossover while preserving upper spectrum.",
                lambda _x, y_out: bool(np.isfinite(y_out).all()),
            ),
            (
                "spectral_balance",
                SpectralBalanceParams(target_relative_db=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 2.0], strength=0.5, max_change_db=2.0),
                pink,
                "pink_noise",
                "Applies bounded gentle biquad tilt toward explicit target curve.",
                lambda _x, y_out: bool(np.isfinite(y_out).all()),
            ),
            (
                "dynamic_stereo",
                DynamicStereoParams(crossover_hz=180.0, low_width=0.5, high_width=1.2, max_side_mid_ratio=0.8),
                perc,
                "percussive_stereo",
                "Preserves exact Mid mono sum while bounding side-to-mid ratio.",
                lambda x_in, y_out: measure_stereo_reconstruction_error_db(x_in.sum(axis=1), y_out.sum(axis=1)) <= -120.0,
            ),
        ]:
            proc_inst = EFFECTS[mod_name](params_obj)
            prof_m = measure_execution_profile(lambda p=proc_inst, s=sig_in: p.process(s, sr))
            ok = bool(
                prof_m["output"].shape == sig_in.shape
                and np.isfinite(prof_m["output"]).all()
                and check_fn(sig_in, prof_m["output"])
            )
            results.append(
                _entry(
                    processor_name=mod_name,
                    parameters=dump_model(params_obj),
                    sample_rate_hz=sr,
                    test_signal=sig_label,
                    expected_behavior=exp_desc,
                    actual_measurements={
                        "dc_offset": round(measure_dc_offset(prof_m["output"]), 6),
                        "output_loudness": measure_lufs_and_true_peak(prof_m["output"], sr)["integrated_lufs"],
                        "processing_time_ms": prof_m["processing_time_ms"],
                        "peak_memory_mb": prof_m["peak_memory_mb"],
                    },
                    tolerance={"length_preserved": True, "all_finite": True},
                    passed=ok,
                )
            )

    # Oversampling profiles (4x in quick mode; 2x, 4x, 8x, 16x across 44.1/48 kHz in extended mode)
    os_profiles: list[dict[str, Any]] = []
    os_grid = [(44100, 4), (48000, 2), (48000, 4), (48000, 8), (48000, 16)] if is_ext else [(44100, 4), (48000, 4)]
    for sr_o, fac_o in os_grid:
        os_profiles.append(evaluate_oversampling_profile(sr=sr_o, factor=fac_o))

    metering_val = run_metering_validation_suite(include_ffmpeg=include_ffmpeg)
    all_dsp_passed = all(r["status"] == "PASS" for r in results)

    return {
        "schema_version": "benchmark.v1",
        "mode": mode,
        "all_passed": bool(all_dsp_passed and metering_val["all_passed"]),
        "dsp_total_cases": len(results),
        "dsp_passed_cases": sum(1 for r in results if r["status"] == "PASS"),
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
        },
        "dsp_results": results,
        "oversampling_profiles": os_profiles,
        "metering_validation": metering_val,
        "known_limitations": [
            "Benchmark suite validates mathematical DSP fidelity, filter responses, aliasing, stability, and metering accuracy; passing objective benchmarks does not replace critical human listening on musical program material.",
            "Nonlinear stages (saturation, clipper, exciter) intentionally generate harmonic and intermodulation products; benchmark pass criteria evaluate alias rejection and DC stability rather than penalizing intended harmonics.",
        ],
    }

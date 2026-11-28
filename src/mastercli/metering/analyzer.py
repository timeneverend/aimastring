from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, sosfilt

from mastercli.io.loader import LoadedAudio, load_audio
from mastercli.metering.cache import (
    GLOBAL_ANALYSIS_CACHE,
    compute_file_sha256_fast,
    compute_source_fingerprint,
)
from mastercli.metering.diagnostics import (
    build_mastering_diagnostics,
    build_processor_guidance,
    estimate_mastering_feasibility,
)
from mastercli.metering.precision import k_weight as _k_weight, measure_lufs_and_true_peak
from mastercli.metering.psychoacoustic import (
    compute_auditory_masking_intelligence,
    compute_listening_fatigue_indicators,
    compute_perceptual_dynamics_intelligence,
    compute_psychoacoustic_analysis,
)
from mastercli.metering.sections import detect_musical_sections
from mastercli.metering.vocal_intelligence import VOCAL_PROCESSING_PROFILES, compute_vocal_intelligence
from mastercli.metering.spectral import (
    UnifiedSpectrum,
    compute_band_crest_factors,
    compute_loudness_distribution,
    compute_spectral_intelligence,
    compute_transient_analysis,
    compute_unified_spectrum,
)
from mastercli.schemas.analysis import (
    AnalysisReport,
    DiagnosticsInfo,
    FileInfo,
    LoudnessMetrics,
    SpectrumBands,
    StereoMetrics,
    TargetContext,
)
from mastercli.schemas.compat import dump_model
from mastercli.schemas.qc import QcReport


def _stereo_metrics(audio: np.ndarray, sr: int) -> StereoMetrics:
    eps = 1e-12
    L, R = audio[:, 0], audio[:, 1]
    nl = float(np.linalg.norm(L))
    nr = float(np.linalg.norm(R))
    corr_avg = float(np.dot(L, R) / (nl * nr + eps)) if (nl > 1e-9 and nr > 1e-9) else 1.0

    # Min correlation across 500ms windows (vectorized)
    win = max(1, int(0.5 * sr))
    n_w = len(L) // win
    if n_w >= 1:
        lw = L[: n_w * win].reshape(n_w, win)
        rw = R[: n_w * win].reshape(n_w, win)
        nls = np.linalg.norm(lw, axis=1)
        nrs = np.linalg.norm(rw, axis=1)
        valid_c = (nls > 1e-8) & (nrs > 1e-8)
        if np.any(valid_c):
            dots = np.sum(lw[valid_c] * rw[valid_c], axis=1)
            corr_min = float(np.min(dots / (nls[valid_c] * nrs[valid_c] + eps)))
        else:
            corr_min = corr_avg
    else:
        corr_min = corr_avg

    sos_lp = butter(4, min(180.0, 0.45 * sr) / (0.5 * sr), btype="lowpass", output="sos")
    low_src = audio
    if len(audio) > 60 * sr:
        c_len = 6 * sr
        l_starts = np.linspace(0, len(audio) - c_len, 10, dtype=int)
        low_src = np.concatenate([audio[s : s + c_len] for s in l_starts], axis=0)
    low = sosfilt(sos_lp, low_src, axis=0)
    nll = float(np.linalg.norm(low[:, 0]))
    nlr = float(np.linalg.norm(low[:, 1]))
    low_corr = float(np.dot(low[:, 0], low[:, 1]) / (nll * nlr + eps)) if (nll > 1e-9 and nlr > 1e-9) else 1.0

    mono = 0.5 * (L + R)
    stereo_rms = float(np.sqrt(0.5 * (np.mean(L ** 2) + np.mean(R ** 2))))
    mono_rms = float(np.sqrt(np.mean(mono ** 2)))
    if stereo_rms < 1e-9:
        mono_loss_db = 0.0
        lr_bal = 0.0
    else:
        mono_loss_db = float(max(-120.0, 20.0 * np.log10(max(mono_rms, 1e-15) / stereo_rms)))
        rms_l = float(np.sqrt(np.mean(L ** 2)))
        rms_r = float(np.sqrt(np.mean(R ** 2)))
        lr_bal = float(np.clip(20.0 * np.log10(max(rms_l, 1e-15) / max(rms_r, 1e-15)), -60.0, 60.0))

    return StereoMetrics(
        phase_correlation_avg=round(corr_avg, 3),
        phase_correlation_min=round(corr_min, 3),
        low_end_below_180hz_corr=round(low_corr, 3),
        mono_sum_loss_db=round(mono_loss_db, 2),
        lr_balance_db=round(lr_bal, 2),
    )


def _spectrum_and_diagnostics(
    audio: np.ndarray,
    sr: int,
    *,
    unified_spec: UnifiedSpectrum | None = None,
) -> tuple[SpectrumBands, DiagnosticsInfo]:
    uni = unified_spec if unified_spec is not None else compute_unified_spectrum(audio, sr)
    freqs = uni.freqs
    db_spec = 10.0 * np.log10(uni.p_stereo + 1e-18)
    rel_bands = uni.eight_band_stereo_rel_db

    clipped = int(np.sum(np.abs(audio) >= 0.9999))
    dc = round(float(np.mean(audio)), 6)

    hum_hz = None
    for cand in (50, 60):
        idx = int(np.argmin(np.abs(freqs - cand)))
        neigh = np.concatenate([db_spec[max(0, idx - 4) : max(0, idx - 1)], db_spec[idx + 2 : idx + 5]])
        if neigh.size > 0 and (db_spec[idx] - float(np.median(neigh))) > 12.0:
            hum_hz = cand
            break

    active = freqs[db_spec > (float(np.max(db_spec)) - 55.0)]
    hf_cutoff = round(float(np.max(active)) if active.size > 0 else 0.0, 1)
    suspected_lossy = bool(sr >= 44100 and 13000.0 <= hf_cutoff <= 16500.0)

    return (
        SpectrumBands(**rel_bands),
        DiagnosticsInfo(
            hard_clipped_samples=clipped,
            dc_offset=dc,
            mains_hum_detected_hz=hum_hz,
            suspected_lossy_source=suspected_lossy,
            hf_cutoff_hz=hf_cutoff,
        ),
    )


def analyze_audio(
    path: str | Path,
    target_lufs: float = -14.0,
    ceiling_dbtp: float = -1.0,
    genre: str = "general",
    ref_path: str | Path | None = None,
    use_cache: bool = True,
    input_mode: str = "stereo_proxy",
) -> AnalysisReport:
    p = Path(path)
    src_file_sha = compute_file_sha256_fast(p) if use_cache else None
    ref_file_sha = compute_file_sha256_fast(ref_path) if (use_cache and ref_path) else None

    if use_cache and src_file_sha is not None:
        cache_key = GLOBAL_ANALYSIS_CACHE.make_key(
            src_file_sha,
            target_lufs=target_lufs,
            ceiling_dbtp=ceiling_dbtp,
            genre=genre,
            ref_sha256=ref_file_sha,
            input_mode=input_mode,
        )
        cached = GLOBAL_ANALYSIS_CACHE.get(cache_key)
        if isinstance(cached, AnalysisReport):
            cached.file.name = p.name
            return cached
    else:
        cache_key = None

    loaded: LoadedAudio = load_audio(p)
    audio = loaded.data
    sr = loaded.sample_rate
    duration_sec = round(loaded.data.shape[0] / loaded.sample_rate, 2)

    fingerprint = compute_source_fingerprint(p, audio, sr, loaded.channels)
    kw_arr = _k_weight(audio, sr)
    kw_power = np.sum(kw_arr * kw_arr, axis=1)
    del kw_arr
    loud_dict = measure_lufs_and_true_peak(audio, sr, precomputed_kw_power=kw_power)
    loud_metrics = LoudnessMetrics(**loud_dict)
    loud_dist = compute_loudness_distribution(audio, sr, loud_dict, precomputed_kw_power=kw_power)
    stereo = _stereo_metrics(audio, sr)
    unified_spec = compute_unified_spectrum(audio, sr)
    spectrum_8, diag = _spectrum_and_diagnostics(audio, sr, unified_spec=unified_spec)

    band_crests = compute_band_crest_factors(audio, sr)
    transients = compute_transient_analysis(audio, sr, band_crests=band_crests)
    spectral_intel = compute_spectral_intelligence(
        audio, sr, band_crests=band_crests, precomputed_unified=unified_spec
    )
    sections = detect_musical_sections(
        audio,
        sr,
        track_lufs=loud_metrics.integrated_lufs,
        track_spec_rel=dump_model(spectrum_8),
        precomputed_kw_power=kw_power,
    )

    psycho = compute_psychoacoustic_analysis(audio, sr, integrated_lufs=loud_metrics.integrated_lufs)
    masking = compute_auditory_masking_intelligence(
        audio,
        sr,
        psycho=psycho,
        spectrum_8=spectrum_8,
        spectral=spectral_intel,
        sections=sections,
    )
    perceptual_dyn = compute_perceptual_dynamics_intelligence(
        audio,
        sr,
        loudness=loud_metrics,
        loud_dist=loud_dist,
        transients=transients,
        sections=sections,
    )

    reference_delta_db = None
    ref_intel = None
    if ref_path:
        from mastercli.workflow.ref_match import build_reference_intelligence, compute_reference_delta_from_spectrum

        reference_delta_db = compute_reference_delta_from_spectrum(spectrum_8, ref_path)
        _, ref_intel = build_reference_intelligence(
            mix_loudness=loud_metrics,
            mix_loud_dist=loud_dist,
            mix_transients=transients,
            mix_stereo=stereo,
            mix_spectrum_8=spectrum_8,
            mix_spectral=spectral_intel,
            mix_sections=sections,
            ref_path=ref_path,
            mix_psycho=psycho,
            mix_masking=masking,
            mix_perceptual_dyn=perceptual_dyn,
        )

    fatigue = compute_listening_fatigue_indicators(
        psycho=psycho,
        perceptual_dyn=perceptual_dyn,
        loudness=loud_metrics,
        loud_dist=loud_dist,
        transients=transients,
        spectrum_8=spectrum_8,
        spectral=spectral_intel,
        preflight=diag,
        duration_sec=duration_sec,
        genre=genre,
        ref_intel=ref_intel,
    )

    diagnostics = build_mastering_diagnostics(
        loudness=loud_metrics,
        loud_dist=loud_dist,
        transients=transients,
        stereo=stereo,
        spectrum_8=spectrum_8,
        spectral=spectral_intel,
        preflight=diag,
        sections=sections,
        target_lufs=target_lufs,
        ceiling_dbtp=ceiling_dbtp,
        ref_intel=ref_intel,
        psycho=psycho,
        masking=masking,
        perceptual_dyn=perceptual_dyn,
        fatigue=fatigue,
    )
    guidance = build_processor_guidance(
        loudness=loud_metrics,
        loud_dist=loud_dist,
        transients=transients,
        stereo=stereo,
        spectrum_8=spectrum_8,
        spectral=spectral_intel,
        preflight=diag,
        diagnostics=diagnostics,
        target_lufs=target_lufs,
        ceiling_dbtp=ceiling_dbtp,
        ref_intel=ref_intel,
    )
    feasibility = estimate_mastering_feasibility(
        loudness=loud_metrics,
        loud_dist=loud_dist,
        transients=transients,
        spectrum_8=spectrum_8,
        target_lufs=target_lufs,
        ceiling_dbtp=ceiling_dbtp,
    )

    report = AnalysisReport(
        file=FileInfo(
            name=loaded.path.name,
            duration_sec=duration_sec,
            sample_rate_hz=loaded.sample_rate,
            bit_depth=loaded.bit_depth,
            channels=loaded.channels,
        ),
        loudness=loud_metrics,
        stereo=stereo,
        spectrum_db_rel_mean=spectrum_8,
        diagnostics=diag,
        target_context=TargetContext(
            genre=genre,
            platform_target_lufs=target_lufs,
            ceiling_dbtp=ceiling_dbtp,
            reference_delta_db=reference_delta_db,
        ),
        source_fingerprint=fingerprint,
        loudness_distribution=loud_dist,
        transients=transients,
        spectral_intelligence=spectral_intel,
        psychoacoustics=psycho,
        masking_intelligence=masking,
        perceptual_dynamics=perceptual_dyn,
        listening_fatigue=fatigue,
        musical_sections=sections,
        mastering_diagnostics=diagnostics,
        processor_guidance=guidance,
        feasibility=feasibility,
        reference_intelligence=ref_intel,
        vocal_intelligence=compute_vocal_intelligence(
            audio,
            sr,
            input_mode=input_mode,  # type: ignore[arg-type]
            unified_spec=unified_spec,
            spectral=spectral_intel,
            masking=masking,
            sections=sections,
        ),
    )

    if use_cache and cache_key is not None:
        GLOBAL_ANALYSIS_CACHE.put(cache_key, report)
    return report


def _recipe_skeleton_dict(target_lufs: float, ceiling_dbtp: float, sample_rate_hz: int = 48000) -> dict[str, Any]:
    return {
        "schema_version": "recipe.v1",
        "rationale": "Concise mastering notes based on physical and psychoacoustic evidence.",
        "chain": [
            {
                "module": "pre_stage",
                "bypass": False,
                "params": {
                    "gain_db": 0.0,
                    "remove_dc": True,
                    "hpf_hz": 25.0,
                    "hpf_slope_db": 18,
                },
            },
            {
                "module": "eq",
                "bypass": False,
                "params": {
                    "phase_mode": "minimum",
                    "bands": [
                        {
                            "channel": "stereo",
                            "type": "bell",
                            "freq_hz": 250.0,
                            "gain_db": -1.5,
                            "q": 1.2,
                            "dynamic_db": 0.0,
                        }
                    ],
                },
            },
            {
                "module": "bus_comp",
                "bypass": False,
                "params": {
                    "threshold_db": -16.0,
                    "ratio": 1.6,
                    "attack_ms": 40.0,
                    "release_ms": 180.0,
                    "knee_db": 4.0,
                    "sc_hpf_hz": 100.0,
                    "makeup_db": 0.0,
                    "mix": 1.0,
                },
            },
            {
                "module": "saturation",
                "bypass": True,
                "params": {
                    "mode": "tape",
                    "drive_db": 1.5,
                    "mix": 0.25,
                    "oversample": 4,
                },
            },
            {
                "module": "imager",
                "bypass": False,
                "params": {
                    "mono_below_hz": 140.0,
                    "mid_width": 1.0,
                    "high_width": 1.05,
                    "high_crossover_hz": 2000.0,
                },
            },
            {
                "module": "limiter",
                "bypass": False,
                "params": {
                    "target_lufs": target_lufs,
                    "ceiling_dbtp": ceiling_dbtp,
                    "lookahead_ms": 2.0,
                    "release_ms": 80.0,
                    "oversample": 4,
                },
            },
        ],
        "export": {
            "format": "wav",
            "sample_rate_hz": sample_rate_hz,
            "bit_depth": 24,
            "dither": "none",
            "fade_in_ms": 10.0,
            "fade_out_ms": 100.0,
            "metadata": {
                "title": None,
                "artist": None,
                "album": None,
                "isrc": None,
            },
        },
    }


def _compact_privacy_safe_analysis_dict(report: AnalysisReport) -> dict[str, Any]:
    """Prepare a privacy-safe, compact `analysis.v1` JSON copy for external AI chat prompts."""
    d = copy.deepcopy(dump_model(report))
    ext = Path(report.file.name).suffix.lower() or ".wav"
    d["file"]["name"] = f"source_mix{ext}"
    # Omit dense raw plotting curves already represented by 31-band RTA and Bark/ERB summaries
    spec_i = d.get("spectral_intelligence")
    if isinstance(spec_i, dict):
        spec_i.pop("smoothed_curve_hz", None)
        spec_i.pop("smoothed_curve_rel_db", None)
    psy = d.get("psychoacoustics")
    if isinstance(psy, dict) and isinstance(psy.get("erb_bands"), list):
        # Compact 24 verbose ERB objects into key-value summary maps for token efficiency
        erb_list = psy.pop("erb_bands")
        psy["erb_perceptual_rel_db"] = {
            f"{b['center_hz']:g}Hz": b["perceptual_weighted_rel_db"]
            for b in erb_list
            if b.get("available") and b.get("perceptual_weighted_rel_db") is not None
        }
        psy["erb_audible_margin_db"] = {
            f"{b['center_hz']:g}Hz": b["audible_margin_db"]
            for b in erb_list
            if b.get("available") and b.get("audible_margin_db") is not None
        }
    return d


def build_ai_prompt(report: AnalysisReport) -> str:
    payload = json.dumps(_compact_privacy_safe_analysis_dict(report), indent=2)
    target_lufs = report.target_context.platform_target_lufs
    ceiling_dbtp = report.target_context.ceiling_dbtp
    skeleton = json.dumps(
        _recipe_skeleton_dict(target_lufs, ceiling_dbtp, report.file.sample_rate_hz),
        indent=2,
    )
    ref_note = (
        "- `target_context.reference_delta_db` and `reference_intelligence` report loudness-matched `ref - mix` physical & ERB deltas "
        "(positive = reference has more energy; separate measurable headroom facts from artistic choices—never clone a reference EQ/compression curve 1:1).\n"
        if report.target_context.reference_delta_db
        else ""
    )

    brief_lines: list[str] = []
    if report.feasibility is not None:
        f = report.feasibility
        brief_lines.append(
            f"- Feasibility ({f.classification}): gain req {f.required_loudness_gain_db:+.2f} dB, "
            f"headroom {f.available_peak_headroom_db:+.2f} dB, est peak reduction ~{f.estimated_peak_reduction_db:.2f} dB "
            f"(source PLR {f.source_plr_db:.1f} dB). {f.dynamics_tradeoff_summary}"
        )
    if report.psychoacoustics is not None and not report.psychoacoustics.is_silent:
        p = report.psychoacoustics
        brief_lines.append(
            f"- Psychoacoustic Balance (uncalibrated relative weighting): perceptual centroid {p.perceptual_centroid_hz:.0f} Hz "
            f"({p.perceptual_centroid_cam:.1f} Cam), warmth-vs-glare {p.perceptual_warmth_to_glare_db:+.2f} dB, "
            f"auditory contrast {p.perceptual_spectral_contrast_db:.2f} dB, Bark {p.bark_region_rel_db}"
        )
    if report.masking_intelligence is not None and report.masking_intelligence.findings:
        m_str = "; ".join(
            f"{mf.finding_id} ({mf.masker_range_hz[0]:.0f}-{mf.masker_range_hz[1]:.0f}Hz -> "
            f"{mf.masked_range_hz[0]:.0f}-{mf.masked_range_hz[1]:.0f}Hz, margin {mf.estimated_masking_margin_db:+.1f} dB, conf={mf.confidence:.2f})"
            for mf in report.masking_intelligence.findings[:4]
        )
        brief_lines.append(f"- Potential Auditory Masking (weigh vs intentional arrangement): {m_str}")
    if report.perceptual_dynamics is not None:
        pd = report.perceptual_dynamics
        ind_ids = [i.indicator_id for i in pd.indicators]
        brief_lines.append(
            f"- Perceptual Dynamics: loudness-invariant punch {pd.loudness_invariant_punch_db:.1f} dB, "
            f"attack/sustain {pd.attack_to_sustain_db:.1f} dB, micro/macro contrast {pd.micro_contrast_50ms_db:.1f} dB / {pd.macro_contrast_3s_lu:.1f} LU"
            + (f", indicators={ind_ids}" if ind_ids else "")
        )
    if report.listening_fatigue is not None and report.listening_fatigue.indicators:
        f_str = "; ".join(
            f"{fi.factor_id} ({fi.severity})" for fi in report.listening_fatigue.indicators[:4]
        )
        brief_lines.append(f"- Experimental Fatigue Risk Indicators: {f_str}")
    if report.musical_sections:
        sec_str = "; ".join(
            f"{s.section_id} ({s.start_sec:.1f}-{s.end_sec:.1f}s, {s.loudness_lufs:.1f} LUFS, "
            f"crest {s.crest_factor_db:.1f} dB, width {s.stereo_width_ratio:.2f})"
            for s in report.musical_sections[:6]
        )
        brief_lines.append(f"- Musical Sections ({len(report.musical_sections)}): {sec_str}")
    if report.mastering_diagnostics:
        diag_str = "; ".join(
            f"[{d.severity.upper()} conf={d.confidence:.2f}] {d.finding_id}: {d.description}"
            for d in report.mastering_diagnostics[:6]
        )
        brief_lines.append(f"- Key Diagnostics: {diag_str}")
    if report.processor_guidance:
        active_recs = [
            f"{g.module}({g.action})"
            for g in report.processor_guidance
            if g.action != "bypass_recommended"
        ]
        bypass_recs = [g.module for g in report.processor_guidance if g.action == "bypass_recommended"]
        brief_lines.append(
            f"- Processor Guidance: engage [{', '.join(active_recs)}] | recommended bypass [{', '.join(bypass_recs)}]"
        )
    if report.vocal_intelligence is not None and not report.vocal_intelligence.is_silent:
        vi = report.vocal_intelligence
        v_find = "; ".join(f"{vf.finding_id}(conf={vf.confidence:.2f})" for vf in vi.findings[:4])
        brief_lines.append(
            f"- Vocal Intelligence ({vi.input_mode}): center_ratio={vi.center_energy_ratio:.2f}, "
            f"sib_bursts={vi.sibilance_burst_count} ({vi.sibilance_burst_density_per_sec:.2f}/s), "
            f"plosives={vi.plosive_burst_count}, phrase_spread={vi.phrase_dynamic_spread_db:.1f} dB"
            + (f", findings=[{v_find}]" if v_find else "")
        )
        brief_lines.append(
            f"- Conditional Vocal Profiles (select only if evidence matches): {', '.join(VOCAL_PROCESSING_PROFILES.keys())}"
        )

    brief_block = ("MUSICAL INTELLIGENCE BRIEF:\n" + "\n".join(brief_lines) + "\n\n") if brief_lines else ""

    from mastercli.schemas.recipe import MasteringRecipe

    capability_schema = json.dumps(MasteringRecipe.model_json_schema(), separators=(",", ":"))
    return (
        "You are a senior mastering engineer. Analyze the `analysis.v1` JSON below and return ONLY "
        "a valid `recipe.v1` JSON object (no commentary outside the JSON block).\n\n"
        "Rules:\n"
        "- Strict schema (`extra=\"forbid\"`): use ONLY keys supported by the authoritative schema; the skeleton is a minimal example.\n"
        "- Allowed module names: pre_stage, eq, bus_comp, saturation, imager, limiter, deesser, clipper, multiband, resonance, transient, upward_comp, exciter, low_end, spectral_balance, dynamic_stereo, vocal_leveler, expander, vocal_presence, plosive_control, breath_control.\n"
        "- Vocal engineering rules: identify requested vocal character; distinguish stereo_proxy findings from isolated_vocal findings; preserve instrumental balance and natural vocal dynamics; never enable vocal_leveler or breath_control on stereo mixes.\n"
        "- Evidence-based minimal processing: select processors strictly from measured evidence in `mastering_diagnostics`, `masking_intelligence`, `perceptual_dynamics`, and `processor_guidance`; set `bypass: true` for unnecessary stages.\n"
        "- Distinguish corrective processing (DC/subsonic HPF, dynamic resonance/masking relief, mono bass protection) from creative enhancement (gentle bus glue, subtle parallel saturation, M/S air) and explain both in `rationale`.\n"
        "- Preserve intentional musical character, arrangement density, transient punch, and section-to-section dynamic/stereo contrasts; do not automatically carve out frequencies solely because masking overlap is estimated.\n"
        "- Avoid excessive static corrective EQ: prefer gentle +/-0.5 to 2.5 dB moves and use `dynamic_db` on minimum-phase `bell` bands for intermittent resonances, climax buildup, or ear-canal glare.\n"
        "- Consider perceptual trade-offs (pushing loudness vs transient smearing, flat-top limiting, and 2-5 kHz listening fatigue).\n"
        "- Place `limiter` last with `bypass: false` and `ceiling_dbtp <= -1.0`. By default the local closed-loop optimizer adjusts only final limiter gain trim and codec ceiling headroom within `max_gr_db` and never alters upstream artistic stages unless `perceptual_optimization` is explicitly enabled.\n"
        "- Respect safe mastering bounds: EQ gain [-12, +12] dB (max 6 bands), comp ratio [1.0, 8.0], "
        "saturation drive [0, 12] dB, limiter ceiling [-3.0, -0.1] dBTP.\n"
        f"{ref_note}"
        f"- Target integrated loudness: {target_lufs} LUFS. Explain active processor reasoning in `rationale`.\n\n"
        "Allowed enum values:\n"
        "- pre_stage.params.hpf_slope_db: 12 | 18 | 24\n"
        "- eq.params.phase_mode: \"minimum\" | \"linear\"\n"
        "- eq.params.bands[].channel: \"stereo\" | \"mid\" | \"side\"\n"
        "- eq.params.bands[].type: \"bell\" | \"low_shelf\" | \"high_shelf\" | \"low_cut\" | \"high_cut\"\n"
        "- saturation.params.mode: \"tape\" | \"tube\" | \"soft_clip\"\n"
        "- saturation.params.oversample: 2 | 4 | 8\n"
        "- limiter.params.oversample: 4 | 8\n"
        "- export.format: \"wav\" | \"flac\" (legacy schema also lists aiff, mp3, aac; do not request them)\n"
        "- export.bit_depth: 16 | 24 | 32\n"
        "- export.dither: \"none\" | \"tpdf\"\n\n"
        f"{brief_block}"
        f"RECIPE.V1 SKELETON (copy this structure and tune values):\n```json\n{skeleton}\n```\n\n"
        f"INPUT ANALYSIS:\n```json\n{payload}\n```\n\n"
        "OPTIONAL PROCESSORS: deesser, clipper, multiband, resonance, transient, upward_comp, exciter, low_end, spectral_balance, dynamic_stereo, vocal_leveler, expander, vocal_presence, plosive_control, breath_control. "
        "Dynamic EQ uses dynamic_db on minimum-phase bell bands only. "
        "Use only justified effects; do not treat a genre as evidence. Bypass unnecessary stages. "
        "Never force loudness at the expense of dynamics; the final limiter may return a quieter result. "
        "Use WAV or FLAC for delivery; other formats are not guaranteed. Optional VST3 availability is not guaranteed. "
        "Explain choices in rationale, and use the complete authoritative schema below for extra optional keys.\n"
        f"FULL RECIPE SCHEMA:\n{capability_schema}"
    )


def build_qc_report(
    out_path: str | Path,
    target_lufs: float,
    ceiling_dbtp: float,
    run_codec_sim: bool = True,
) -> QcReport:
    loaded = load_audio(out_path)
    loud = measure_lufs_and_true_peak(loaded.data, loaded.sample_rate)
    stereo = _stereo_metrics(loaded.data, loaded.sample_rate)

    lufs_delta = round(loud["integrated_lufs"] - target_lufs, 2)
    warnings: list[str] = []
    status = "PASS"

    if loud["true_peak_dbtp"] > ceiling_dbtp + 0.15:
        status = "FAIL"
        warnings.append(
            f"True Peak {loud['true_peak_dbtp']} dBTP exceeded ceiling {ceiling_dbtp} dBTP."
        )
    if abs(lufs_delta) > 1.2:
        status = "FAIL" if status == "FAIL" else "WARN"
        warnings.append(
            f"Integrated LUFS {loud['integrated_lufs']} missed target {target_lufs} by {lufs_delta:+.2f} LU."
        )

    codec_check = None
    if run_codec_sim:
        from mastercli.workflow.codec_sim import run_codec_simulation

        codec_check = run_codec_simulation(out_path)
        if codec_check.status == "WARN":
            status = "FAIL" if status == "FAIL" else "WARN"
            warnings.append(
                f"AAC/MP3 Codec Check WARN (AAC 256k: {codec_check.aac_256k_dbtp} dBTP, "
                f"MP3 320k: {codec_check.mp3_320k_dbtp} dBTP)."
            )

    return QcReport(
        status=status,
        target_lufs=target_lufs,
        actual_lufs=loud["integrated_lufs"],
        lufs_delta_lu=lufs_delta,
        ceiling_dbtp=ceiling_dbtp,
        actual_true_peak_dbtp=loud["true_peak_dbtp"],
        lra_lu=loud["lra_lu"],
        phase_correlation_avg=stereo.phase_correlation_avg,
        mono_sum_loss_db=stereo.mono_sum_loss_db,
        platform_offsets_db={
            "spotify_-14": round(-14.0 - loud["integrated_lufs"], 2),
            "apple_music_-16": round(-16.0 - loud["integrated_lufs"], 2),
            "youtube_-14": round(-14.0 - loud["integrated_lufs"], 2),
        },
        codec_check=codec_check,
        warnings=warnings,
        output_file=str(Path(out_path).resolve()),
    )


def _redact_metadata_dict(recipe_dict: dict[str, Any] | None) -> None:
    if isinstance(recipe_dict, dict) and isinstance(recipe_dict.get("export"), dict):
        meta = recipe_dict["export"].get("metadata")
        if isinstance(meta, dict):
            for k in ("title", "artist", "album", "isrc"):
                if meta.get(k):
                    meta[k] = "<redacted>"


def _sanitize_qc_for_prompt(qc_dict: dict[str, Any]) -> dict[str, Any]:
    """Redact local filesystem paths, private metadata, and redundant passport copies before external AI copy."""
    clean = copy.deepcopy(qc_dict)
    if clean.get("output_file"):
        ext = Path(str(clean["output_file"])).suffix.lower() or ".wav"
        clean["output_file"] = f"master_output{ext}"
    for eng in clean.get("processing_engines") or []:
        if isinstance(eng, dict) and eng.get("plugin_path"):
            eng["plugin_path"] = None
    _redact_metadata_dict(clean.get("requested_recipe"))
    _redact_metadata_dict(clean.get("effective_recipe"))
    # Keep perceptual_diagnostics summary from quality_passport while omitting duplicate recipe/engine blobs
    passport = clean.pop("quality_passport", None)
    if isinstance(passport, dict) and passport.get("perceptual_diagnostics"):
        clean["perceptual_diagnostics_summary"] = passport["perceptual_diagnostics"]
    return clean


def build_pass2_qc_prompt(
    qc: QcReport | dict | str,
    previous_recipe: dict | None = None,
) -> str:
    """Build a self-contained, privacy-safe Pass 2 AI refinement prompt from `qc_delta.v1`."""
    if isinstance(qc, QcReport):
        raw_qc_dict = dump_model(qc)
    elif isinstance(qc, str):
        try:
            raw_qc_dict = json.loads(qc)
        except Exception:
            return (
                "Here is the Pass 1 post-master QC report. Please adjust the previous recipe.v1 JSON "
                "to hit the target LUFS and ceiling cleanly, returning ONLY valid recipe.v1 JSON:\n\n"
                f"```json\n{qc}\n```"
            )
    else:
        raw_qc_dict = dict(qc)

    qc_dict = _sanitize_qc_for_prompt(raw_qc_dict)
    target_lufs = float(qc_dict.get("target_lufs", -14.0))
    ceiling_dbtp = float(qc_dict.get("ceiling_dbtp", -1.0))

    summary_lines: list[str] = [
        f"- Overall QC Status: {qc_dict.get('status', 'UNKNOWN')}",
        f"- Loudness: target {target_lufs} LUFS | actual {qc_dict.get('actual_lufs')} LUFS "
        f"(delta {qc_dict.get('lufs_delta_lu', 0.0):+.2f} LU)",
        f"- True Peak: requested ceiling {ceiling_dbtp} dBTP | "
        f"actual exported {qc_dict.get('actual_true_peak_dbtp')} dBTP",
    ]

    opt = qc_dict.get("optimization") or {}
    if opt:
        summary_lines.append(
            f"- Closed-Loop Optimizer: {opt.get('iterations_run', 1)} iteration(s), "
            f"converged={opt.get('converged')}, codec_status={opt.get('codec_status', 'NOT_RUN')}, "
            f"effective ceiling={opt.get('effective_ceiling_dbtp')} dBTP, "
            f"gain trim={opt.get('applied_gain_offset_db', 0.0):+.2f} dB ({opt.get('stop_reason', '')})"
        )
        popt = opt.get("perceptual_optimization")
        if isinstance(popt, dict) and popt.get("enabled"):
            summary_lines.append(
                f"- Perceptual Candidate Search: evaluated {popt.get('candidates_evaluated', 0)} candidate(s), "
                f"selected='{popt.get('selected_candidate_id')}', improved_over_baseline={popt.get('improved_over_baseline')} "
                f"({popt.get('selection_rationale', '')})"
            )
        if opt.get("transparent_limit_reached") and not opt.get("loudness_target_reached"):
            summary_lines.append(
                "- Transparency Constraint Hit: Limiter alone could not push louder without exceeding dynamic/GR "
                "guardrails. Shape crest factor or excess sub-bass upstream (e.g., gentle pre_stage HPF, subtle "
                "bus_comp/multiband/clipper, or dynamic EQ) rather than forcing excessive final limiting."
            )
        if (opt.get("effective_ceiling_dbtp") or -1.0) < (opt.get("requested_ceiling_dbtp") or -1.0) - 0.01:
            summary_lines.append(
                f"- Codec Headroom Note: Optimizer lowered ceiling to {opt.get('effective_ceiling_dbtp')} dBTP "
                "to prevent AAC/MP3 peak overshoot; keep `ceiling_dbtp` at or below this value."
            )

    pdiag = qc_dict.get("perceptual_diagnostics_summary") or {}
    if isinstance(pdiag, dict) and isinstance(pdiag.get("before_after_perceptual_dynamics"), dict):
        bapd = pdiag["before_after_perceptual_dynamics"]
        summary_lines.append(
            f"- Perceptual Dynamics Delta (master vs source): punch {bapd.get('punch_delta_db', 0.0):+.2f} dB, "
            f"attack/sustain {bapd.get('attack_to_sustain_delta_db', 0.0):+.2f} dB, "
            f"macro contrast {bapd.get('macro_contrast_3s_delta_lu', 0.0):+.2f} LU"
        )

    sec_qc = qc_dict.get("section_qc") or {}
    if sec_qc:
        summary_lines.append(
            f"- Section-Aware Contrast: source {sec_qc.get('source_contrast_lu', 0.0):.2f} LU -> "
            f"master {sec_qc.get('master_contrast_lu', 0.0):.2f} LU "
            f"(delta {sec_qc.get('contrast_delta_lu', 0.0):+.2f} LU)"
        )
        for s_issue in sec_qc.get("flagged_issues") or []:
            summary_lines.append(f"  * [SECTION QC] {s_issue}")

    v_qc = qc_dict.get("vocal_qc") or {}
    if v_qc:
        summary_lines.append(
            f"- Vocal QC ({v_qc.get('input_mode', 'stereo_proxy')}): "
            f"body_delta={v_qc.get('body_warmth_delta_db')}, "
            f"intel_delta={v_qc.get('intelligibility_delta_db')}, "
            f"presence_delta={v_qc.get('presence_delta_db')}, "
            f"sib_delta={v_qc.get('sibilance_delta_db')}, "
            f"sib_bursts {v_qc.get('sibilance_burst_count_before')}->{v_qc.get('sibilance_burst_count_after')}"
        )

    dyn = qc_dict.get("dynamics_and_artifacts") or {}
    indicators = dyn.get("indicators") or []
    if indicators:
        summary_lines.append("- Technical Indicators (objective measurements, weigh alongside musical intent):")
        for ind in indicators:
            summary_lines.append(f"  * [{ind.get('severity', 'info').upper()}] {ind.get('note', '')}")

    unresolved = qc_dict.get("unresolved_issues") or []
    if unresolved:
        summary_lines.append("- Unresolved Technical Issues:")
        for item in unresolved:
            summary_lines.append(f"  * {item}")

    recipe_ref = copy.deepcopy(previous_recipe or qc_dict.get("requested_recipe") or qc_dict.get("effective_recipe"))
    _redact_metadata_dict(recipe_ref)

    sr_hz = int((qc_dict.get("effective_parameters") or {}).get("sample_rate_hz", 48000))
    skeleton_block = (
        f"\nRECIPE.V1 SKELETON:\n```json\n{json.dumps(_recipe_skeleton_dict(target_lufs, ceiling_dbtp, sr_hz), indent=2)}\n```\n"
        if recipe_ref is None
        else f"\nPREVIOUS RECIPE.V1:\n```json\n{json.dumps(recipe_ref, indent=2)}\n```\n"
    )

    from mastercli.schemas.recipe import MasteringRecipe

    capability_schema = json.dumps(MasteringRecipe.model_json_schema(), separators=(",", ":"))
    qc_json_str = json.dumps(qc_dict, indent=2)
    digest = "\n".join(summary_lines)
    return (
        "You are a senior mastering engineer performing Pass 2 refinement. Review the Pass 1 post-master "
        "`qc_delta.v1` report, psychoacoustic/perceptual dynamics deltas, section-aware QC findings, and "
        "closed-loop optimization summary below. Refine the `recipe.v1` upstream processing using minimal "
        "evidence-based moves (distinguishing corrective fixes from creative polish, preserving transients and "
        "musical contrast), and return ONLY a valid `recipe.v1` JSON object (strict `extra=\"forbid\"`, "
        "`limiter` last with `bypass: false`).\n\n"
        "Contract bounds: allowed modules = pre_stage, eq, bus_comp, saturation, imager, limiter, deesser, clipper, "
        "multiband, resonance, transient, upward_comp, exciter, low_end, spectral_balance, dynamic_stereo. "
        "EQ gain [-12, +12] dB (max 6 bands, dynamic_db only on minimum-phase bell), comp ratio [1.0, 8.0], "
        "saturation drive [0, 12] dB, limiter ceiling [-3.0, -0.1] dBTP, export format \"wav\" | \"flac\".\n\n"
        f"PASS 1 ENGINEERING SUMMARY:\n{digest}\n"
        f"{skeleton_block}\n"
        f"PASS 1 QC REPORT (`qc_delta.v1`):\n```json\n{qc_json_str}\n```\n\n"
        f"FULL RECIPE SCHEMA:\n{capability_schema}"
    )

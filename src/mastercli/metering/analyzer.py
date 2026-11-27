from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.signal import butter, lfilter, resample_poly, sosfilt

from mastercli.io.loader import LoadedAudio, load_audio
from mastercli.schemas.analysis import (
    AnalysisReport,
    DiagnosticsInfo,
    FileInfo,
    LoudnessMetrics,
    SpectrumBands,
    StereoMetrics,
    TargetContext,
)
from mastercli.schemas.qc import QcReport
from mastercli.schemas.compat import dump_model


from mastercli.metering.precision import k_weight as _k_weight, measure_lufs_and_true_peak


def _stereo_metrics(audio: np.ndarray, sr: int) -> StereoMetrics:
    eps = 1e-12
    L, R = audio[:, 0], audio[:, 1]
    corr_avg = float(np.dot(L, R) / (np.linalg.norm(L) * np.linalg.norm(R) + eps))

    # Min correlation across 500ms windows
    win = max(1, int(0.5 * sr))
    corrs = []
    for i in range(0, max(1, len(L) - win + 1), win):
        l_s, r_s = L[i : i + win], R[i : i + win]
        corrs.append(float(np.dot(l_s, r_s) / (np.linalg.norm(l_s) * np.linalg.norm(r_s) + eps)))
    corr_min = min(corrs) if corrs else corr_avg

    sos_lp = butter(4, min(180.0, 0.45 * sr) / (0.5 * sr), btype="lowpass", output="sos")
    low = sosfilt(sos_lp, audio, axis=0)
    low_corr = float(np.dot(low[:, 0], low[:, 1]) / (np.linalg.norm(low[:, 0]) * np.linalg.norm(low[:, 1]) + eps))

    mono = 0.5 * (L + R)
    stereo_rms = np.sqrt(0.5 * (np.mean(L ** 2) + np.mean(R ** 2)) + eps)
    mono_rms = np.sqrt(np.mean(mono ** 2) + eps)
    mono_loss_db = float(20.0 * np.log10(mono_rms / stereo_rms))

    lr_bal = float(20.0 * np.log10((np.sqrt(np.mean(L ** 2) + eps)) / (np.sqrt(np.mean(R ** 2) + eps))))

    return StereoMetrics(
        phase_correlation_avg=round(corr_avg, 3),
        phase_correlation_min=round(corr_min, 3),
        low_end_below_180hz_corr=round(low_corr, 3),
        mono_sum_loss_db=round(mono_loss_db, 2),
        lr_balance_db=round(lr_bal, 2),
    )


def _spectrum_and_diagnostics(audio: np.ndarray, sr: int) -> tuple[SpectrumBands, DiagnosticsInfo]:
    mono = 0.5 * (audio[:, 0] + audio[:, 1])
    n_fft = 16384
    step = n_fft // 2
    window = np.hanning(n_fft)
    psd = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    count = 0
    for start in range(0, max(1, len(mono) - n_fft + 1), step):
        seg = mono[start : start + n_fft]
        if len(seg) < n_fft:
            seg = np.pad(seg, (0, n_fft - len(seg)))
        mag = np.abs(np.fft.rfft(seg * window)) ** 2
        psd += mag
        count += 1
    psd /= max(1, count)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    db_spec = 10.0 * np.log10(psd + 1e-18)

    band_defs = {
        "sub_20_60": (20, 60),
        "bass_60_150": (60, 150),
        "low_mid_150_400": (150, 400),
        "mid_400_1k": (400, 1000),
        "upper_mid_1k_3k": (1000, 3000),
        "presence_3k_6k": (3000, 6000),
        "brilliance_6k_12k": (6000, 12000),
        "air_12k_20k": (12000, 20000),
    }
    raw_bands: dict[str, float] = {}
    for k, (lo, hi) in band_defs.items():
        mask = (freqs >= lo) & (freqs < min(hi, sr * 0.49))
        raw_bands[k] = float(np.mean(db_spec[mask])) if np.any(mask) else -90.0

    mean_db = float(np.mean(list(raw_bands.values())))
    rel_bands = {k: round(v - mean_db, 2) for k, v in raw_bands.items()}

    # Diagnostics
    clipped = int(np.sum(np.abs(audio) >= 0.9999))
    dc = round(float(np.mean(audio)), 6)

    # Check 50 / 60 Hz hum spike (> 12 dB above neighbors)
    hum_hz = None
    for cand in (50, 60):
        idx = int(np.argmin(np.abs(freqs - cand)))
        neigh = np.concatenate([db_spec[max(0, idx - 4) : idx - 1], db_spec[idx + 2 : idx + 5]])
        if neigh.size > 0 and (db_spec[idx] - float(np.median(neigh))) > 12.0:
            hum_hz = cand
            break

    # Estimate HF cutoff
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
) -> AnalysisReport:
    loaded: LoadedAudio = load_audio(path)
    loud = measure_lufs_and_true_peak(loaded.data, loaded.sample_rate)
    stereo = _stereo_metrics(loaded.data, loaded.sample_rate)
    spectrum, diag = _spectrum_and_diagnostics(loaded.data, loaded.sample_rate)

    reference_delta_db = None
    if ref_path:
        from mastercli.workflow.ref_match import compute_reference_delta_from_spectrum

        reference_delta_db = compute_reference_delta_from_spectrum(spectrum, ref_path)

    return AnalysisReport(
        file=FileInfo(
            name=loaded.path.name,
            duration_sec=round(loaded.data.shape[0] / loaded.sample_rate, 2),
            sample_rate_hz=loaded.sample_rate,
            bit_depth=loaded.bit_depth,
            channels=loaded.channels,
        ),
        loudness=LoudnessMetrics(**loud),
        stereo=stereo,
        spectrum_db_rel_mean=spectrum,
        diagnostics=diag,
        target_context=TargetContext(
            genre=genre,
            platform_target_lufs=target_lufs,
            ceiling_dbtp=ceiling_dbtp,
            reference_delta_db=reference_delta_db,
        ),
    )


def build_ai_prompt(report: AnalysisReport) -> str:
    payload = json.dumps(dump_model(report), indent=2)
    target_lufs = report.target_context.platform_target_lufs
    ceiling_dbtp = report.target_context.ceiling_dbtp
    skeleton = json.dumps(
        {
            "schema_version": "recipe.v1",
            "rationale": "Concise mastering notes based on the analysis metrics.",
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
                "sample_rate_hz": report.file.sample_rate_hz,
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
        },
        indent=2,
    )
    ref_note = (
        "- `target_context.reference_delta_db` is `ref - mix` per band in dB "
        "(positive = boost toward reference, negative = cut toward reference); use musical EQ moves.\n"
        if report.target_context.reference_delta_db
        else ""
    )
    from mastercli.schemas.recipe import MasteringRecipe
    capability_schema = json.dumps(MasteringRecipe.model_json_schema(), separators=(",", ":"))
    return (
        "You are a senior mastering engineer. Analyze the `analysis.v1` JSON below and return ONLY "
        "a valid `recipe.v1` JSON object (no commentary outside the JSON block).\n\n"
        "Rules:\n"
        "- Strict schema (`extra=\"forbid\"`): use ONLY keys supported by the authoritative schema; the skeleton is a minimal example.\n"
        "- Allowed module names: pre_stage, eq, bus_comp, saturation, imager, limiter, deesser, clipper, multiband, resonance, transient, upward_comp, exciter, low_end, spectral_balance, dynamic_stereo.\n"
        "- Set `bypass: true` for any stage the song does not need.\n"
        "- Place `limiter` last with `bypass: false` and `ceiling_dbtp <= -1.0`.\n"
        "- Respect safe mastering bounds: EQ gain [-12, +12] dB (max 6 bands), comp ratio [1.0, 8.0], "
        "saturation drive [0, 12] dB, limiter ceiling [-3.0, -0.1] dBTP.\n"
        f"{ref_note}"
        f"- Target integrated loudness: {target_lufs} LUFS.\n\n"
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
        f"RECIPE.V1 SKELETON (copy this structure and tune values):\n```json\n{skeleton}\n```\n\n"
        f"INPUT ANALYSIS:\n```json\n{payload}\n```\n\n"
        "OPTIONAL PROCESSORS: deesser, clipper, multiband, resonance, transient, upward_comp, exciter, low_end, spectral_balance, dynamic_stereo. "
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


def build_pass2_qc_prompt(
    qc: QcReport | dict | str,
    previous_recipe: dict | None = None,
) -> str:
    """Build an enriched Pass 2 AI refinement prompt from a `qc_delta.v1` report."""
    if isinstance(qc, QcReport):
        qc_dict = dump_model(qc)
    elif isinstance(qc, str):
        try:
            qc_dict = json.loads(qc)
        except Exception:
            return (
                "Here is the Pass 1 post-master QC report. Please adjust the previous recipe.v1 JSON "
                "to hit the target LUFS and ceiling cleanly, returning ONLY valid recipe.v1 JSON:\n\n"
                f"```json\n{qc}\n```"
            )
    else:
        qc_dict = dict(qc)

    summary_lines: list[str] = [
        f"- Overall QC Status: {qc_dict.get('status', 'UNKNOWN')}",
        f"- Loudness: target {qc_dict.get('target_lufs')} LUFS | actual {qc_dict.get('actual_lufs')} LUFS "
        f"(delta {qc_dict.get('lufs_delta_lu', 0.0):+.2f} LU)",
        f"- True Peak: requested ceiling {qc_dict.get('ceiling_dbtp')} dBTP | "
        f"actual exported {qc_dict.get('actual_true_peak_dbtp')} dBTP",
    ]

    opt = qc_dict.get("optimization") or {}
    if opt:
        summary_lines.append(
            f"- Closed-Loop Optimizer: {opt.get('iterations_run', 1)} iteration(s), "
            f"converged={opt.get('converged')}, effective ceiling={opt.get('effective_ceiling_dbtp')} dBTP, "
            f"gain trim={opt.get('applied_gain_offset_db', 0.0):+.2f} dB ({opt.get('stop_reason', '')})"
        )
        if opt.get("transparent_limit_reached") and not opt.get("loudness_target_reached"):
            summary_lines.append(
                "- Transparency Constraint Hit: Limiter alone could not push louder without exceeding dynamic/GR "
                "guardrails. If closer target loudness is needed, shape crest factor or excess sub-bass upstream "
                "(e.g., gentle pre_stage HPF, subtle bus_comp/multiband/clipper, or taming resonant peaks) rather "
                "than forcing excessive final limiting."
            )
        if (opt.get("effective_ceiling_dbtp") or -1.0) < (opt.get("requested_ceiling_dbtp") or -1.0) - 0.01:
            summary_lines.append(
                f"- Codec Headroom Note: Optimizer lowered ceiling to {opt.get('effective_ceiling_dbtp')} dBTP "
                "to prevent AAC/MP3 peak overshoot; keep `ceiling_dbtp` at or below this value."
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

    recipe_ref = previous_recipe or qc_dict.get("requested_recipe") or qc_dict.get("effective_recipe")
    recipe_section = (
        f"\nPREVIOUS RECIPE.V1:\n```json\n{json.dumps(recipe_ref, indent=2)}\n```\n"
        if recipe_ref is not None
        else ""
    )

    qc_json_str = json.dumps(qc_dict, indent=2)
    digest = "\n".join(summary_lines)
    return (
        "You are a senior mastering engineer performing Pass 2 refinement. Review the Pass 1 post-master "
        "`qc_delta.v1` report and closed-loop optimization summary below, refine the `recipe.v1` upstream "
        "processing to resolve any remaining tonal, dynamic, stereo, or headroom issues, and return ONLY a "
        "valid `recipe.v1` JSON object (strict `extra=\"forbid\"`, `limiter` last with `bypass: false`).\n\n"
        f"PASS 1 ENGINEERING SUMMARY:\n{digest}\n"
        f"{recipe_section}\n"
        f"PASS 1 QC REPORT (`qc_delta.v1`):\n```json\n{qc_json_str}\n```"
    )

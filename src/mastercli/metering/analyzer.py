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


def _k_weight(audio: np.ndarray, sr: int) -> np.ndarray:
    """ITU-R BS.1770 K-weighting approximation (high-shelf + 38 Hz HPF)."""
    # Stage 1: +4 dB high-shelf above ~1500 Hz via bilinear design
    # Stage 2: 2nd-order Butterworth HPF at 38 Hz
    sos_hp = butter(2, 38.0 / (0.5 * sr), btype="highpass", output="sos")
    y = sosfilt(sos_hp, audio, axis=0)
    # Mild upper-mid/high presence shelf (~1.5 kHz, +3.5 dB)
    w0 = 2.0 * np.pi * 1500.0 / sr
    A = 10.0 ** (3.5 / 40.0)
    alpha = np.sin(w0) / (2.0 * 0.707)
    cos_w = np.cos(w0)
    b0 = A * ((A + 1) + (A - 1) * cos_w + 2 * np.sqrt(A) * alpha)
    b1 = -2 * A * ((A - 1) + (A + 1) * cos_w)
    b2 = A * ((A + 1) + (A - 1) * cos_w - 2 * np.sqrt(A) * alpha)
    a0 = (A + 1) - (A - 1) * cos_w + 2 * np.sqrt(A) * alpha
    a1 = 2 * ((A - 1) - (A + 1) * cos_w)
    a2 = (A + 1) - (A - 1) * cos_w - 2 * np.sqrt(A) * alpha
    b = np.array([b0, b1, b2]) / a0
    a = np.array([1.0, a1 / a0, a2 / a0])
    return lfilter(b, a, y, axis=0)


def measure_lufs_and_true_peak(audio: np.ndarray, sr: int) -> dict[str, float]:
    """Compute Integrated/Short-Term/Momentary LUFS, LRA, Sample Peak, and 4x FIR True Peak."""
    eps = 1e-12
    sample_peak = float(np.max(np.abs(audio)))
    sample_peak_dbfs = 20.0 * np.log10(max(sample_peak, eps))

    # 4x FIR oversampled True Peak (dBTP)
    up = resample_poly(audio, 4, 1, axis=0)
    true_peak = float(np.max(np.abs(up)))
    true_peak_dbtp = 20.0 * np.log10(max(true_peak, eps))

    kw = _k_weight(audio, sr)
    block_400ms = max(1, int(0.4 * sr))
    step_100ms = max(1, int(0.1 * sr))
    n = kw.shape[0]

    block_lufs: list[float] = []
    for start in range(0, max(1, n - block_400ms + 1), step_100ms):
        seg = kw[start : start + block_400ms]
        power = float(np.mean(seg[:, 0] ** 2) + np.mean(seg[:, 1] ** 2))
        lufs = -0.691 + 10.0 * np.log10(max(power, eps))
        block_lufs.append(lufs)

    arr = np.array(block_lufs, dtype=np.float64)
    momentary_max = float(np.max(arr))

    # Gated integrated loudness (ITU-R BS.1770 absolute -70, relative -10)
    above_abs = arr[arr > -70.0]
    if above_abs.size == 0:
        integrated = -70.0
    else:
        rel_thresh = float(np.mean(above_abs)) - 10.0
        gated = above_abs[above_abs > rel_thresh]
        integrated = float(np.mean(gated)) if gated.size > 0 else float(np.mean(above_abs))

    # 3-second short-term windows
    win_3s = max(1, int(3.0 * sr))
    st_vals: list[float] = []
    for start in range(0, max(1, n - win_3s + 1), max(1, int(0.5 * sr))):
        seg = kw[start : start + win_3s]
        power = float(np.mean(seg[:, 0] ** 2) + np.mean(seg[:, 1] ** 2))
        st_vals.append(-0.691 + 10.0 * np.log10(max(power, eps)))
    st_arr = np.array(st_vals, dtype=np.float64)
    short_term_max = float(np.max(st_arr))
    valid_st = st_arr[st_arr > -70.0]
    lra = float(np.percentile(valid_st, 95) - np.percentile(valid_st, 10)) if valid_st.size >= 2 else 0.0

    rms = float(np.sqrt(np.mean(audio ** 2)))
    rms_db = 20.0 * np.log10(max(rms, eps))
    crest = sample_peak_dbfs - rms_db

    return {
        "integrated_lufs": round(integrated, 2),
        "short_term_max_lufs": round(short_term_max, 2),
        "momentary_max_lufs": round(momentary_max, 2),
        "lra_lu": round(max(0.0, lra), 2),
        "sample_peak_dbfs": round(sample_peak_dbfs, 2),
        "true_peak_dbtp": round(true_peak_dbtp, 2),
        "crest_factor_db": round(max(0.0, crest), 2),
    }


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
    return (
        "You are a senior mastering engineer. Analyze the `analysis.v1` JSON below and return ONLY "
        "a valid `recipe.v1` JSON object (no commentary outside the JSON block).\n\n"
        "Rules:\n"
        "- Strict schema (`extra=\"forbid\"`): use ONLY the exact keys shown in the skeleton below.\n"
        "- Allowed module names: pre_stage, eq, bus_comp, saturation, imager, limiter.\n"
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
        "- saturation.params.oversample: 2 | 4\n"
        "- limiter.params.oversample: 4 | 8\n"
        "- export.format: \"wav\" | \"flac\" | \"aiff\" | \"mp3\" | \"aac\"\n"
        "- export.bit_depth: 16 | 24 | 32\n"
        "- export.dither: \"none\" | \"tpdf\"\n\n"
        f"RECIPE.V1 SKELETON (copy this structure and tune values):\n```json\n{skeleton}\n```\n\n"
        f"INPUT ANALYSIS:\n```json\n{payload}\n```"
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

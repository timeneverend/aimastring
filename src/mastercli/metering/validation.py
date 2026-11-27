"""Independent metering validation against ITU-R BS.1770-5, EBU Tech 3341/3342 vectors, pyloudnorm, and FFmpeg."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from mastercli.metering.precision import METERING_VERSION, measure_loudness_detailed

try:
    import pyloudnorm as pyln
except ImportError:
    pyln = None

try:
    import soundfile as sf
except ImportError:
    sf = None


def _windowed_sine(freq_hz: float, duration_sec: float, sr: int, amp_lin: float, phase_rad: float = 0.0) -> np.ndarray:
    n = int(round(sr * duration_sec))
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = amp_lin * np.sin(2.0 * np.pi * freq_hz * t + phase_rad)
    fade = min(n // 8, max(8, int(round(0.02 * sr))))
    if fade > 1:
        w = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / (fade - 1)))
        sig[:fade] *= w
        sig[-fade:] *= w[::-1]
    return np.column_stack([sig, sig])


def _ffmpeg_ebur128_reference(audio: np.ndarray, sr: int) -> dict[str, float] | None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or sf is None:
        return None
    with tempfile.TemporaryDirectory() as td:
        wav_p = Path(td) / "ref_vec.wav"
        sf.write(str(wav_p), np.asarray(audio, dtype=np.float64), sr, subtype="DOUBLE")
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-nostats",
                "-hide_banner",
                "-i",
                str(wav_p),
                "-filter_complex",
                "ebur128=peak=true:framelog=verbose",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            return None
        lines = proc.stderr.splitlines()
        parsed: dict[str, float] = {}
        for i, ln in enumerate(lines):
            if "Integrated loudness:" in ln:
                for sub in lines[i : i + 16]:
                    s = sub.strip()
                    if s.startswith("I:") and "LUFS" in s:
                        parsed["integrated_lufs"] = float(s.split()[1])
                    elif s.startswith("LRA:") and "LU" in s:
                        parsed["lra_lu"] = float(s.split()[1])
                    elif s.startswith("Peak:") and "dBFS" in s:
                        parsed["true_peak_dbtp"] = float(s.split()[1])
        return parsed if parsed else None


def run_metering_validation_suite(*, include_ffmpeg: bool = True) -> dict[str, Any]:
    """Validate loudness, gating, LRA, sample peak, and True Peak against analytical & external references."""
    cases: list[dict[str, Any]] = []

    def _add_case(
        name: str,
        metric: str,
        actual: float,
        expected: float,
        tolerance: float,
        reference_source: str,
        sample_rate_hz: int,
        notes: str = "",
    ) -> None:
        err = float(actual - expected)
        cases.append(
            {
                "case": name,
                "metric": metric,
                "sample_rate_hz": sample_rate_hz,
                "expected": round(float(expected), 4),
                "actual": round(float(actual), 4),
                "error": round(err, 4),
                "abs_error": round(abs(err), 4),
                "tolerance": round(float(tolerance), 4),
                "passed": bool(abs(err) <= tolerance),
                "reference_source": reference_source,
                "notes": notes,
            }
        )

    # 1. Multi-sample-rate 997 Hz stereo calibration tones (-23.0 LUFS target).
    # In ITU-R BS.1770-5, Stage 1 K-weighting has +0.691 dB gain at 997 Hz, which cancels the -0.691 constant,
    # so a -23.000 dBFS peak stereo 997 Hz sine (-26.01 dBFS RMS per ch) equals -23.000 LKFS/LUFS!
    amp_23 = 10.0 ** (-23.0 / 20.0)
    for sr in (44100, 48000, 96000):
        t = np.arange(sr * 5, dtype=np.float64) / sr
        s = amp_23 * np.sin(2.0 * np.pi * 997.0 * t)
        stereo = np.column_stack([s, s])
        m = measure_loudness_detailed(stereo, sr)
        _add_case(
            f"bs1770_cal_997hz_{sr}hz",
            "integrated_lufs",
            m["integrated_lufs"],
            -23.0,
            0.10,
            "ITU-R BS.1770-5 997 Hz stereo reference (-23.0 dBFS peak -> -23.0 LUFS, +/-0.1 LU)",
            sr,
        )
        _add_case(
            f"sample_peak_997hz_{sr}hz",
            "sample_peak_dbfs",
            m["sample_peak_dbfs"],
            -23.0,
            0.02,
            "Analytical sine peak amplitude",
            sr,
        )
        if pyln is not None:
            ref_pyln = float(pyln.Meter(sr, filter_class="DeMan").integrated_loudness(stereo))
            _add_case(
                f"pyloudnorm_cross_check_{sr}hz",
                "integrated_lufs",
                m["integrated_lufs"],
                ref_pyln,
                0.05,
                "pyloudnorm (DeMan arbitrary-SR K-weighting)",
                sr,
            )

    # 2. Absolute Gate (-70 LUFS) and Relative Gate (-10 LU) synthetic compliance vectors (ITU-R BS.1770-5 Section 2.2)
    sr = 48000
    t6 = np.arange(sr * 6, dtype=np.float64) / sr
    # Block 1: -23.0 LUFS (6s) + Block 2: -75.0 LUFS (6s, below -70 LUFS absolute gate -> excluded!)
    s_23 = (10.0 ** (-23.0 / 20.0)) * np.sin(2.0 * np.pi * 997.0 * t6)
    s_75 = (10.0 ** (-75.0 / 20.0)) * np.sin(2.0 * np.pi * 997.0 * t6)
    sig_abs_gate = np.column_stack([np.r_[s_23, s_75], np.r_[s_23, s_75]])
    m_abs = measure_loudness_detailed(sig_abs_gate, sr)
    _add_case(
        "bs1770_absolute_gate_minus70lufs",
        "integrated_lufs",
        m_abs["integrated_lufs"],
        -23.0,
        0.15,
        "ITU-R BS.1770-5 -70 LKFS absolute gate exclusion vector",
        sr,
        notes="6s @ -23 LUFS followed by 6s @ -75 LUFS; boundary 400ms overlap introduces ~0.08 LU transition.",
    )

    # Relative gate (-10 LU): 6s @ -20.0 LUFS + 6s @ -36.0 LUFS (-36 LUFS falls below relative gate -> excluded!)
    s_20 = (10.0 ** (-20.0 / 20.0)) * np.sin(2.0 * np.pi * 997.0 * t6)
    s_36 = (10.0 ** (-36.0 / 20.0)) * np.sin(2.0 * np.pi * 997.0 * t6)
    sig_rel_gate = np.column_stack([np.r_[s_20, s_36], np.r_[s_20, s_36]])
    m_rel = measure_loudness_detailed(sig_rel_gate, sr)
    _add_case(
        "bs1770_relative_gate_minus10lu",
        "integrated_lufs",
        m_rel["integrated_lufs"],
        -20.0,
        0.15,
        "ITU-R BS.1770-5 -10 LU relative gate exclusion vector",
        sr,
        notes="6s @ -20 LUFS + 6s @ -36 LUFS; -36 LUFS falls below -32.9 LUFS relative threshold.",
    )

    # 3. Short-Term Loudness (3.0 s window, 100 ms hop) misaligned 3.0 s burst test (EBU Tech 3341)
    buf_st = np.zeros((sr * 6, 2), dtype=np.float64)
    t3 = np.arange(sr * 3, dtype=np.float64) / sr
    s_burst = (10.0 ** (-18.0 / 20.0)) * np.sin(2.0 * np.pi * 997.0 * t3)
    buf_st[int(1.55 * sr) : int(4.55 * sr)] = np.column_stack([s_burst, s_burst])
    m_st = measure_loudness_detailed(buf_st, sr)
    _add_case(
        "tech3341_short_term_max_subsecond_burst",
        "short_term_max_lufs",
        m_st["short_term_max_lufs"],
        -18.0,
        0.12,
        "EBU Tech 3341 3.0s short-term max on 1.55s-offset burst",
        sr,
    )

    # 4. Momentary Max Loudness (400 ms window, 100 ms hop) on 0.5 s tone burst
    buf_mom = np.zeros((sr * 2, 2), dtype=np.float64)
    t05 = np.arange(int(0.5 * sr), dtype=np.float64) / sr
    s_mom = (10.0 ** (-14.0 / 20.0)) * np.sin(2.0 * np.pi * 997.0 * t05)
    buf_mom[int(0.45 * sr) : int(0.95 * sr)] = np.column_stack([s_mom, s_mom])
    m_mom = measure_loudness_detailed(buf_mom, sr)
    _add_case(
        "tech3341_momentary_max_500ms_burst",
        "momentary_max_lufs",
        m_mom["momentary_max_lufs"],
        -14.0,
        0.10,
        "EBU Tech 3341 400ms momentary max on 500ms burst",
        sr,
    )

    # 5. EBU Tech 3342 Loudness Range (LRA): 20s @ -20 LUFS + 20s @ -35 LUFS -> 15.0 LU; and -20 LU relative gate exclusion (45s @ -20 + 45s @ -45)
    t20 = np.arange(sr * 20, dtype=np.float64) / sr
    s20_hi = (10.0 ** (-20.0 / 20.0)) * np.sin(2.0 * np.pi * 997.0 * t20)
    s20_mid = (10.0 ** (-35.0 / 20.0)) * np.sin(2.0 * np.pi * 997.0 * t20)

    sig_lra_15 = np.column_stack([np.r_[s20_hi, s20_mid], np.r_[s20_hi, s20_mid]])
    m_lra_15 = measure_loudness_detailed(sig_lra_15, sr)
    _add_case(
        "tech3342_lra_step_15lu",
        "lra_lu",
        m_lra_15["lra_lu"],
        15.0,
        1.0,
        "EBU Tech 3342 synthetic 20s/20s (-20 / -35 LUFS) LRA test (+/-1.0 LU tolerance)",
        sr,
    )
    if include_ffmpeg:
        ff_ref = _ffmpeg_ebur128_reference(sig_lra_15, sr)
        if ff_ref and "lra_lu" in ff_ref:
            _add_case(
                "ffmpeg_ebur128_lra_cross_check",
                "lra_lu",
                m_lra_15["lra_lu"],
                ff_ref["lra_lu"],
                0.25,
                "FFmpeg libavfilter ebur128 independent cross-check",
                sr,
            )

    t45 = np.arange(sr * 45, dtype=np.float64) / sr
    s45_hi = (10.0 ** (-20.0 / 20.0)) * np.sin(2.0 * np.pi * 997.0 * t45)
    s45_vlo = (10.0 ** (-45.0 / 20.0)) * np.sin(2.0 * np.pi * 997.0 * t45)
    sig_lra_gate = np.column_stack([np.r_[s45_hi, s45_vlo], np.r_[s45_hi, s45_vlo]])
    m_lra_gate = measure_loudness_detailed(sig_lra_gate, sr)
    _add_case(
        "tech3342_lra_relative_gate_minus20lu",
        "lra_lu",
        m_lra_gate["lra_lu"],
        0.0,
        1.0,
        "EBU Tech 3342 -20 LU relative gate (45s @ -20 / 45s @ -45 LUFS -> -45 LUFS gated out)",
        sr,
    )

    # 6. ITU-R BS.1770-5 Annex 2 Inter-Sample True-Peak Vectors
    for sr_tp in (44100, 48000):
        n_tp = sr_tp
        k_idx = np.arange(n_tp, dtype=np.float64)
        fade = 512
        env = np.ones(n_tp, dtype=np.float64)
        w = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / (fade - 1)))
        env[:fade] = w
        env[-fade:] = w[::-1]
        isp_fs4 = 0.5 * env * np.cos(0.5 * np.pi * k_idx + 0.25 * np.pi)
        m_isp4 = measure_loudness_detailed(np.column_stack([isp_fs4, isp_fs4]), sr_tp)
        _add_case(
            f"bs1770_true_peak_fs4_isp_{sr_tp}hz",
            "true_peak_dbtp",
            m_isp4["true_peak_dbtp"],
            -6.0206,
            0.10,
            "ITU-R BS.1770-5 Annex 2 fs/4 pi/4 (+3.01 dB inter-sample peak)",
            sr_tp,
            notes=f"Sample peak = {m_isp4['sample_peak_dbfs']:.2f} dBFS, True Peak = {m_isp4['true_peak_dbtp']:.2f} dBTP.",
        )

        isp_20k = _windowed_sine(19997.0, 0.5, sr_tp, 0.5, phase_rad=0.37)
        m_isp20 = measure_loudness_detailed(isp_20k, sr_tp)
        _add_case(
            f"bs1770_true_peak_20khz_{sr_tp}hz",
            "true_peak_dbtp",
            m_isp20["true_peak_dbtp"],
            -6.0206,
            0.15,
            "20 kHz near-Nyquist True-Peak passband accuracy",
            sr_tp,
        )

    passed_all = all(c["passed"] for c in cases)
    max_lufs_err = max((c["abs_error"] for c in cases if c["metric"] == "integrated_lufs"), default=0.0)
    max_lra_err = max((c["abs_error"] for c in cases if c["metric"] == "lra_lu"), default=0.0)
    max_tp_err = max((c["abs_error"] for c in cases if c["metric"] == "true_peak_dbtp"), default=0.0)

    return {
        "metering_version": METERING_VERSION,
        "all_passed": passed_all,
        "total_cases": len(cases),
        "passed_cases": sum(1 for c in cases if c["passed"]),
        "max_integrated_lufs_abs_error_lu": round(max_lufs_err, 4),
        "max_lra_abs_error_lu": round(max_lra_err, 4),
        "max_true_peak_abs_error_db": round(max_tp_err, 4),
        "external_references_used": {
            "pyloudnorm": pyln is not None,
            "ffmpeg_ebur128": bool(include_ffmpeg and shutil.which("ffmpeg") and sf is not None),
        },
        "cases": cases,
        "untested_conditions_and_limitations": [
            "Multichannel surround (5.1 / 7.1.4 with 1.41 surround channel weights) is out of scope; AI Master Studio processes mono/stereo mixes only.",
            "Validation uses analytical ITU-R BS.1770-5 / EBU Tech 3341 & 3342 signals plus independent cross-checks against pyloudnorm and FFmpeg ebur128; this is not a formal third-party broadcast certification.",
            "Clips shorter than 400 ms use explicit zero-padded window energy so short test signals remain finite and deterministic.",
        ],
    }

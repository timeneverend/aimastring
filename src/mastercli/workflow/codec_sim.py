from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Optional

from mastercli.io.loader import load_audio
from mastercli.metering.analyzer import measure_lufs_and_true_peak
from mastercli.schemas.qc import CodecCheckResult

DEFAULT_SETTINGS_PATH = Path(__file__).resolve().parents[3] / "config" / "settings.json"


def resolve_ffmpeg_path(
    ffmpeg_bin: Optional[str] = None,
    settings_path: Path = DEFAULT_SETTINGS_PATH,
) -> Optional[str]:
    """Locate an executable FFmpeg binary from explicit override, settings.json, or PATH."""
    candidates: list[str] = []
    if ffmpeg_bin:
        candidates.append(ffmpeg_bin)
    elif settings_path.exists():
        try:
            cfg = json.loads(settings_path.read_text(encoding="utf-8"))
            if cfg.get("ffmpeg_path"):
                candidates.append(str(cfg["ffmpeg_path"]))
        except Exception:
            pass
    if "ffmpeg" not in candidates:
        candidates.append("ffmpeg")

    for cand in candidates:
        p = Path(cand)
        if p.is_file():
            return str(p)
        found = shutil.which(cand)
        if found:
            return found
    return None


def _transcode_and_measure_tp(
    master_wav: Path,
    ffmpeg_cmd: str,
    codec_args: list[str],
    ext: str,
    work_dir: Path,
) -> float:
    """Transcode WAV -> lossy format -> decoded float32 WAV and measure 4x FIR True Peak."""
    encoded = work_dir / f"codec_test.{ext}"
    decoded = work_dir / f"codec_test_{ext}_decoded.wav"

    subprocess.run(
        [
            ffmpeg_cmd,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(master_wav),
            *codec_args,
            str(encoded),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        [
            ffmpeg_cmd,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(encoded),
            "-c:a",
            "pcm_f32le",
            str(decoded),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    loaded = load_audio(decoded)
    metrics = measure_lufs_and_true_peak(loaded.data, loaded.sample_rate)
    return float(metrics["true_peak_dbtp"])


def run_codec_simulation(
    master_wav: str | Path,
    threshold_dbtp: float = 0.0,
    ffmpeg_bin: Optional[str] = None,
    settings_path: Path = DEFAULT_SETTINGS_PATH,
) -> CodecCheckResult:
    """Transcode rendered master to AAC 256k and MP3 320k via FFmpeg and measure post-codec True Peak."""
    wav_path = Path(master_wav)
    if not wav_path.exists():
        raise FileNotFoundError(f"Master WAV not found: {wav_path}")

    ffmpeg_cmd = resolve_ffmpeg_path(ffmpeg_bin=ffmpeg_bin, settings_path=settings_path)
    if not ffmpeg_cmd:
        return CodecCheckResult(
            status="SKIPPED",
            threshold_dbtp=threshold_dbtp,
            message="FFmpeg not found; AAC/MP3 codec peak check skipped.",
        )

    aac_tp: Optional[float] = None
    mp3_tp: Optional[float] = None
    aac_status = "SKIPPED"
    mp3_status = "SKIPPED"
    notes: list[str] = []

    with tempfile.TemporaryDirectory() as td:
        work_dir = Path(td)
        try:
            aac_tp = round(
                _transcode_and_measure_tp(wav_path, ffmpeg_cmd, ["-c:a", "aac", "-b:a", "256k"], "m4a", work_dir),
                2,
            )
            aac_status = "WARN" if aac_tp > threshold_dbtp else "PASS"
        except Exception as exc:
            aac_status = "WARN"
            notes.append(f"AAC 256k check failed: {exc}")

        try:
            mp3_tp = round(
                _transcode_and_measure_tp(
                    wav_path, ffmpeg_cmd, ["-c:a", "libmp3lame", "-b:a", "320k"], "mp3", work_dir
                ),
                2,
            )
            mp3_status = "WARN" if mp3_tp > threshold_dbtp else "PASS"
        except Exception as exc:
            mp3_status = "WARN"
            notes.append(f"MP3 320k check failed: {exc}")

    if aac_status == "WARN" or mp3_status == "WARN":
        overall = "WARN"
        if not notes:
            notes.append(f"Post-codec True Peak exceeded {threshold_dbtp:+.1f} dBTP.")
    else:
        overall = "PASS"
        notes.append(f"Post-codec True Peak stayed <= {threshold_dbtp:+.1f} dBTP.")

    return CodecCheckResult(
        status=overall,
        threshold_dbtp=threshold_dbtp,
        aac_256k_dbtp=aac_tp,
        mp3_320k_dbtp=mp3_tp,
        aac_status=aac_status,
        mp3_status=mp3_status,
        message=" ".join(notes),
    )


def format_codec_check_banner(codec_check: Optional[CodecCheckResult | dict[str, Any]]) -> tuple[str, str]:
    """Return display text and status ('PASS' | 'WARN' | 'SKIPPED') for the UI QC Report tab."""
    if not codec_check:
        return "AAC/MP3 Codec Check: SKIPPED (not run)", "SKIPPED"

    if isinstance(codec_check, CodecCheckResult):
        status = codec_check.status
        aac_tp = codec_check.aac_256k_dbtp
        mp3_tp = codec_check.mp3_320k_dbtp
        msg = codec_check.message
    else:
        status = str(codec_check.get("status", "SKIPPED"))
        aac_tp = codec_check.get("aac_256k_dbtp")
        mp3_tp = codec_check.get("mp3_320k_dbtp")
        msg = str(codec_check.get("message", ""))

    if status == "SKIPPED":
        detail = f" ({msg})" if msg else ""
        return f"AAC/MP3 Codec Check: SKIPPED{detail}", "SKIPPED"

    parts: list[str] = []
    if aac_tp is not None:
        parts.append(f"AAC 256k: {aac_tp:+.2f} dBTP")
    if mp3_tp is not None:
        parts.append(f"MP3 320k: {mp3_tp:+.2f} dBTP")
    detail = f" ({', '.join(parts)})" if parts else ""
    return f"AAC/MP3 Codec Check: {status}{detail}", status

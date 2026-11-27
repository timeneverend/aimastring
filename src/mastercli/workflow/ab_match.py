from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from mastercli.io.exporter import export_audio
from mastercli.io.loader import load_audio
from mastercli.metering.analyzer import measure_lufs_and_true_peak
from mastercli.schemas.recipe import ExportSettings


def dry_matched_output_path(master_output_wav: str | Path) -> Path:
    """Return the companion loudness-matched dry WAV path next to the master WAV."""
    p = Path(master_output_wav)
    return p.with_name(f"{p.stem}_dry_matched.wav")


def export_loudness_matched_dry(
    input_wav: str | Path,
    master_output_wav: str | Path,
    target_lufs: float = -14.0,
    export_settings: Optional[ExportSettings] = None,
) -> Path:
    """Scale the dry input mix to target_lufs and write a companion WAV for fair A/B comparison."""
    loaded = load_audio(input_wav)
    metrics = measure_lufs_and_true_peak(loaded.data, loaded.sample_rate)
    if Path(master_output_wav).exists():
        master = load_audio(master_output_wav)
        target_lufs = measure_lufs_and_true_peak(master.data, master.sample_rate)["integrated_lufs"]
    measured_lufs = metrics["integrated_lufs"]

    if measured_lufs <= -69.5:
        gain_db = 0.0
    else:
        gain_db = float(np.clip(target_lufs - measured_lufs, -24.0, 24.0))

    gain_lin = float(10.0 ** (gain_db / 20.0))
    matched = loaded.data * gain_lin
    # Avoid destructive clipping; dry-only export cannot always achieve equal loudness.
    peak = float(np.max(np.abs(matched)))
    if peak > .99:
        matched *= .99 / peak

    settings = export_settings or ExportSettings(
        format="wav",
        sample_rate_hz=loaded.sample_rate,
        bit_depth=24,
        dither="none",
        fade_in_ms=0.0,
        fade_out_ms=0.0,
    )
    out_path = dry_matched_output_path(master_output_wav)
    return export_audio(matched, loaded.sample_rate, out_path, settings, ceiling_dbtp=-0.1)

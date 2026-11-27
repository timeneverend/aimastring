from __future__ import annotations

from typing import Literal, Optional
from pydantic import Field
from mastercli.schemas.compat import StrictModel


class CodecCheckResult(StrictModel):
    status: Literal["PASS", "WARN", "SKIPPED"]
    threshold_dbtp: float = 0.0
    aac_256k_dbtp: Optional[float] = None
    mp3_320k_dbtp: Optional[float] = None
    aac_status: Literal["PASS", "WARN", "SKIPPED"] = "SKIPPED"
    mp3_status: Literal["PASS", "WARN", "SKIPPED"] = "SKIPPED"
    message: str = ""


class QcReport(StrictModel):
    schema_version: Literal["qc_delta.v1"] = "qc_delta.v1"
    status: Literal["PASS", "WARN", "FAIL"]
    target_lufs: float
    actual_lufs: float
    lufs_delta_lu: float
    ceiling_dbtp: float
    actual_true_peak_dbtp: float
    lra_lu: float
    phase_correlation_avg: float
    mono_sum_loss_db: float
    platform_offsets_db: dict[str, float] = Field(default_factory=dict)
    codec_check: Optional[CodecCheckResult] = None
    warnings: list[str] = Field(default_factory=list)
    output_file: str = ""
    stage_measurements: list[dict] = Field(default_factory=list)
    source_measurements: dict[str, float] = Field(default_factory=dict)
    effective_recipe: Optional[dict] = None

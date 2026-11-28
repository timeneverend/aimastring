"""Optional isolated-vocal production & restoration workflow (`vocal_recipe.v1`), AI prompt, and QC."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
import soundfile as sf
from pydantic import ValidationError

from mastercli.dsp.pro import amp, db
from mastercli.dsp.restoration import RESTORATION_EFFECTS
from mastercli.dsp.vocal_production import (
    PitchCorrectProcessor,
    VocalDelayProcessor,
    VocalDoublerProcessor,
    VocalReverbProcessor,
    apply_spatial_ducking,
)
from mastercli.io.loader import load_audio
from mastercli.metering.cache import compute_source_fingerprint
from mastercli.metering.pitch import analyze_vocal_pitch_and_phrases
from mastercli.metering.precision import measure_lufs_and_true_peak
from mastercli.metering.vocal_intelligence import (
    VOCAL_PROCESSING_PROFILES,
    compare_vocal_before_after,
    compute_vocal_intelligence,
)
from mastercli.plugins.registry import build_processor_for_module
from mastercli.schemas.compat import dump_model, validate_model
from mastercli.schemas.vocal_production import VocalProductionRecipe


def sanitize_vocal_recipe_text(raw_text: str) -> VocalProductionRecipe:
    """Extract and strictly validate a `vocal_recipe.v1` JSON payload."""
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    else:
        s, e = text.find("{"), text.rfind("}")
        if s != -1 and e != -1 and e > s:
            text = text[s : e + 1]
    text = re.sub(r",\s*([}\]])", r"\1", text)
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid vocal_recipe.v1 JSON: {exc}") from exc
    try:
        return validate_model(VocalProductionRecipe, data)
    except ValidationError as exc:
        raise ValueError(f"vocal_recipe.v1 validation failed:\n{exc}") from exc


def analyze_isolated_vocal(
    wav_path: str | Path,
    *,
    key: Optional[str] = None,
    scale: str = "chromatic",
) -> dict[str, Any]:
    """Analyze an isolated vocal recording (restoration, pitch, phrases, and vocal spectral regions)."""
    p = Path(wav_path)
    loaded = load_audio(p)
    audio = loaded.data
    sr = loaded.sample_rate
    fp = compute_source_fingerprint(p, audio, sr, loaded.channels)
    loud = measure_lufs_and_true_peak(audio, sr)
    vi = compute_vocal_intelligence(audio, sr, input_mode="isolated_vocal")
    pitch = analyze_vocal_pitch_and_phrases(audio, sr, key=key, scale=scale)

    clipped = int(np.sum(np.abs(audio) >= 0.995))
    dc_off = round(float(np.mean(audio)), 6)

    return {
        "schema_version": "vocal_analysis.v1",
        "input_mode": "isolated_vocal",
        "file": {
            "name": p.name,
            "duration_sec": round(len(audio) / float(sr), 2),
            "sample_rate_hz": sr,
            "channels": loaded.channels,
        },
        "source_fingerprint": dump_model(fp),
        "loudness": loud,
        "recording_condition": {
            "hard_clipped_samples": clipped,
            "dc_offset": dc_off,
            "noise_floor_dbfs": vi.noise_floor_dbfs,
            "sibilance_burst_count": vi.sibilance_burst_count,
            "plosive_burst_count": vi.plosive_burst_count,
            "breath_candidate_count": vi.breath_candidate_count,
        },
        "vocal_intelligence": dump_model(vi),
        "pitch_and_phrases": pitch,
    }


def build_vocal_production_prompt(analysis: dict[str, Any]) -> str:
    """Build a compact, privacy-safe external AI prompt for `vocal_recipe.v1`."""
    safe = json.loads(json.dumps(analysis))
    if isinstance(safe.get("file"), dict):
        ext = Path(str(safe["file"].get("name", "vocal.wav"))).suffix or ".wav"
        safe["file"]["name"] = f"isolated_vocal{ext}"
    skeleton = dump_model(VocalProductionRecipe(rationale="Evidence-based isolated vocal restoration and production."))
    schema_json = json.dumps(VocalProductionRecipe.model_json_schema(), separators=(",", ":"))
    return (
        "You are a senior vocal producer and audio restoration engineer. Review the isolated-vocal "
        "`vocal_analysis.v1` JSON below and return ONLY a valid `vocal_recipe.v1` JSON object.\n\n"
        "Rules:\n"
        "1. Distinguish restoration (`noise_reduction`, `de_hum`, `de_click`, `de_clip`) from creative enhancement.\n"
        "2. Select only necessary processors based on measured evidence; leave unneeded modules bypassed.\n"
        "3. Preserve vocal identity, natural expression, vibrato, and consonant articulation.\n"
        "4. Avoid unnecessary pitch correction; never impose a musical key without explicit context.\n"
        "5. Avoid excessive denoising or un-ducked spatial effects.\n"
        "6. Retain mixing headroom (`target_peak_headroom_dbfs` around -6 dBFS); do not loudness-normalize stems.\n"
        "7. Strict schema (`extra=\"forbid\"`): use only supported parameters.\n\n"
        f"CONDITIONAL VOCAL PROFILES: {', '.join(VOCAL_PROCESSING_PROFILES.keys())}\n\n"
        f"VOCAL_RECIPE.V1 SKELETON:\n```json\n{json.dumps(skeleton, indent=2)}\n```\n\n"
        f"ISOLATED VOCAL ANALYSIS:\n```json\n{json.dumps(safe, indent=2)}\n```\n\n"
        f"FULL VOCAL_RECIPE.V1 SCHEMA:\n{schema_json}"
    )


def run_vocal_production(
    input_wav: str | Path,
    recipe: VocalProductionRecipe,
    output_wav: str | Path,
) -> dict[str, Any]:
    """Execute isolated-vocal restoration, pitch correction, tonal/dynamics, ducked spatial sends, and QC."""
    in_path = Path(input_wav)
    out_path = Path(output_wav)
    loaded = load_audio(in_path)
    orig = np.asarray(loaded.data, dtype=np.float64)
    sr = loaded.sample_rate
    if len(orig) == 0 or not np.all(np.isfinite(orig)):
        raise ValueError("Input vocal audio is empty or contains non-finite samples.")

    buf = orig.copy()
    stage_reports: list[dict[str, Any]] = []
    total_latency_samples = 0

    # 1. Serial restoration chain
    for mod in recipe.restoration_chain:
        if mod.bypass:
            continue
        cls = RESTORATION_EFFECTS[mod.module]
        proc = cls(mod.params)
        out = proc.process(buf, sr)
        if out.shape != buf.shape or not np.all(np.isfinite(out)):
            raise RuntimeError(f"Restoration processor {mod.module} produced invalid audio.")
        total_latency_samples += int(getattr(proc, "latency_samples", 0))
        stage_reports.append({"stage": "restoration", "module": mod.module, "stats": proc.stats})
        buf = out

    # 2. Optional offline pitch correction
    if not recipe.pitch_correction.bypass:
        pc = PitchCorrectProcessor(recipe.pitch_correction.params)
        out = pc.process(buf, sr)
        if out.shape != buf.shape or not np.all(np.isfinite(out)):
            raise RuntimeError("Pitch correction produced invalid audio.")
        stage_reports.append({"stage": "pitch_correction", "module": "pitch_correct", "stats": pc.stats})
        buf = out

    # 3. Serial tonal & dynamics chain (reusing validated mastering/vocal modules)
    for mod in recipe.tonal_dynamics_chain:
        if mod.bypass:
            continue
        proc = build_processor_for_module(mod, prefer_vst3=False)
        out = proc.process(buf, sr)
        if out.shape != buf.shape or not np.all(np.isfinite(out)):
            raise RuntimeError(f"Vocal tonal/dynamics module {mod.module} produced invalid audio.")
        stage_reports.append({"stage": "tonal_dynamics", "module": mod.module, "stats": getattr(proc, "stats", {})})
        buf = out

    dry_vocal = buf.copy()

    # 4. Parallel creative sends (doubler, reverb, delay) + optional spatial ducking
    sends = recipe.effects_sends
    has_reverb = not sends.reverb.bypass and sends.reverb.params.wet_level > 0.0
    has_delay = not sends.delay.bypass and sends.delay.params.mix > 0.0
    has_doubler = not sends.doubler.bypass and sends.doubler.params.mix > 0.0

    tail_sec = 0.0
    if recipe.export.tail_policy == "preserve_tail" and (has_reverb or has_delay):
        est_tail = 0.0
        if has_reverb:
            est_tail = max(est_tail, float(sends.reverb.params.decay_sec))
        if has_delay:
            est_tail = max(est_tail, min(3.0, VocalDelayProcessor(sends.delay.params).effective_delay_ms() / 1000.0 * 4.0))
        tail_sec = min(float(recipe.export.max_tail_sec), est_tail)
    tail_samples = round(sr * tail_sec)

    n_tot = len(dry_vocal) + tail_samples
    dry_padded = np.zeros((n_tot, 2), dtype=np.float64)
    dry_padded[: len(dry_vocal)] = dry_vocal

    spatial_bus = np.zeros((n_tot, 2), dtype=np.float64)
    if has_reverb:
        rv = VocalReverbProcessor(sends.reverb.params)
        spatial_bus += rv.process_wet_tail(dry_vocal, sr, tail_samples=tail_samples) * float(sends.reverb.params.wet_level)
        stage_reports.append({"stage": "send", "module": "vocal_reverb", "stats": {"profile": sends.reverb.params.profile, "decay_sec": sends.reverb.params.decay_sec}})
    if has_delay:
        dl = VocalDelayProcessor(sends.delay.params)
        spatial_bus += dl.process_wet_tail(dry_vocal, sr, tail_samples=tail_samples) * float(sends.delay.params.mix)
        stage_reports.append({"stage": "send", "module": "vocal_delay", "stats": {"effective_delay_ms": round(dl.effective_delay_ms(), 2), "mode": sends.delay.params.mode}})

    duck_stats = {"max_duck_db": 0.0, "mean_duck_db": 0.0}
    if sends.ducking.enabled and (has_reverb or has_delay):
        spatial_bus, duck_stats = apply_spatial_ducking(spatial_bus, dry_vocal, sr, sends.ducking)

    doubler_bus = np.zeros((n_tot, 2), dtype=np.float64)
    if has_doubler:
        db_proc = VocalDoublerProcessor(sends.doubler.params)
        doubler_bus[: len(dry_vocal)] = db_proc.process_wet(dry_vocal, sr) * float(sends.doubler.params.mix)
        stage_reports.append({"stage": "send", "module": "vocal_doubler", "stats": {"mix": sends.doubler.params.mix}})

    summed = dry_padded + spatial_bus + doubler_bus

    # 5. Headroom-preserving peak trim (never loudness-normalizing limiter!)
    pk = float(np.max(np.abs(summed))) if len(summed) else 0.0
    target_pk_lin = float(amp(recipe.export.target_peak_headroom_dbfs))
    headroom_trim_db = 0.0
    if pk > target_pk_lin and pk > 1e-12:
        scale = target_pk_lin / pk
        headroom_trim_db = round(float(20.0 * np.log10(scale)), 3)
        summed = summed * scale

    # Atomic export preserving any prior output on failure
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".tmp" + out_path.suffix)
    subtype = {16: "PCM_16", 24: "PCM_24", 32: "FLOAT"}[recipe.export.bit_depth]
    try:
        sf.write(str(tmp_path), summed, sr, subtype=subtype)
        os.replace(str(tmp_path), str(out_path))
    finally:
        tmp_path.unlink(missing_ok=True)

    # 6. Vocal Production QC report
    out_loud = measure_lufs_and_true_peak(summed, sr)
    in_loud = measure_lufs_and_true_peak(orig, sr)
    vocal_qc = compare_vocal_before_after(orig, sr, summed[: len(orig)], sr, input_mode=recipe.input_mode)
    pitch_before = analyze_vocal_pitch_and_phrases(orig, sr, key=recipe.pitch_correction.params.key, scale=recipe.pitch_correction.params.scale)
    pitch_after = analyze_vocal_pitch_and_phrases(summed[: len(orig)], sr, key=recipe.pitch_correction.params.key, scale=recipe.pitch_correction.params.scale)

    qc_report = {
        "schema_version": "vocal_production_qc.v1",
        "status": "PASS",
        "input_mode": recipe.input_mode,
        "output_file": str(out_path.resolve()),
        "processing_latency_samples": total_latency_samples,
        "effect_tail_sec": round(tail_samples / float(sr), 3),
        "headroom_trim_applied_db": headroom_trim_db,
        "before_loudness": in_loud,
        "after_loudness": out_loud,
        "spatial_ducking": duck_stats,
        "stage_reports": stage_reports,
        "vocal_qc": vocal_qc,
        "pitch_before_cents": pitch_before["mean_abs_cents_deviation"],
        "pitch_after_cents": pitch_after["mean_abs_cents_deviation"],
        "limitations": [
            "Subjective vocal naturalness and emotional quality must be verified by ear.",
            "Processed vocal stem retains mixing headroom and is not loudness-normalized for final delivery.",
        ],
    }
    out_path.with_suffix(".vocal_qc.json").write_text(json.dumps(qc_report, indent=2), encoding="utf-8")
    return qc_report


from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from mastercli.schemas.compat import validate_model
from mastercli.schemas.recipe import LimiterModule, MasteringRecipe


@dataclass
class SanitizeResult:
    recipe: MasteringRecipe
    warnings: list[str] = field(default_factory=list)


def _extract_json_block(raw_text: str) -> str:
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    # Tolerate trailing commas before } or ]
    text = re.sub(r",\s*([}\]])", r"\1", text)
    return text


def _clamp(value: float, lo: float, hi: float, label: str, warnings: list[str]) -> float:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite parameter: {label}")
    if value < lo:
        warnings.append(f"Clamped {label}: {value} -> {lo}")
        return lo
    if value > hi:
        warnings.append(f"Clamped {label}: {value} -> {hi}")
        return hi
    return value


def sanitize_recipe_text(raw_text: str, strict: bool = False) -> SanitizeResult:
    """Extract, validate, and clamp an AI-generated recipe.v1 JSON payload."""
    cleaned = _extract_json_block(raw_text)
    try:
        data: Any = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON syntax at line {exc.lineno}, col {exc.colno}: {exc.msg}") from exc

    try:
        recipe = validate_model(MasteringRecipe, data)
    except ValidationError as exc:
        raise ValueError(f"Schema validation failed:\n{exc}") from exc

    warnings: list[str] = []

    # Enforce single final limiter rule
    limiters = [m for m in recipe.chain if m.module == "limiter"]
    non_limiters = [m for m in recipe.chain if m.module != "limiter"]

    if len(limiters) > 1:
        warnings.append(f"Found {len(limiters)} limiters; keeping only the last limiter to prevent double-limiting.")
        limiters = [limiters[-1]]

    if not limiters:
        warnings.append("No limiter in recipe; appended safety limiter at -14.0 LUFS / -1.0 dBTP.")
        limiters = [LimiterModule()]

    if limiters[0].bypass:
        warnings.append("Final limiter was bypassed; forced active to protect true-peak ceiling.")
        limiters[0].bypass = False

    if recipe.chain and recipe.chain[-1].module != "limiter":
        warnings.append("Moved limiter to the end of the chain so no processor runs after true-peak limiting.")

    recipe.chain = non_limiters + limiters
    if len(recipe.chain) > 24:
        raise ValueError("Recipe exceeds 24 processing stages")

    # Clamp parameters to safe mastering ranges
    for idx, mod in enumerate(recipe.chain):
        p = mod.params
        prefix = f"chain[{idx}].{mod.module}"
        if mod.module == "pre_stage":
            p.gain_db = _clamp(p.gain_db, -18.0, 12.0, f"{prefix}.gain_db", warnings)
            p.hpf_hz = _clamp(p.hpf_hz, 0.0, 60.0, f"{prefix}.hpf_hz", warnings)
        elif mod.module == "eq":
            if len(p.bands) > 6:
                warnings.append(f"Truncated {prefix}.bands from {len(p.bands)} to 6 bands.")
                p.bands = p.bands[:6]
            for b_idx, band in enumerate(p.bands):
                band.freq_hz = _clamp(band.freq_hz, 20.0, 20000.0, f"{prefix}.bands[{b_idx}].freq_hz", warnings)
                band.gain_db = _clamp(band.gain_db, -12.0, 12.0, f"{prefix}.bands[{b_idx}].gain_db", warnings)
                band.q = _clamp(band.q, 0.2, 12.0, f"{prefix}.bands[{b_idx}].q", warnings)
                band.dynamic_db = _clamp(band.dynamic_db, -6, 6, f"{prefix}.dynamic_db", warnings)
                band.dynamic_threshold_db = _clamp(band.dynamic_threshold_db, -70, 0, f"{prefix}.dynamic_threshold_db", warnings)
                band.dynamic_attack_ms = _clamp(band.dynamic_attack_ms, .1, 150, f"{prefix}.dynamic_attack_ms", warnings)
                band.dynamic_release_ms = _clamp(band.dynamic_release_ms, 5, 1000, f"{prefix}.dynamic_release_ms", warnings)
                band.dynamic_ratio = _clamp(band.dynamic_ratio, 1.0, 20.0, f"{prefix}.dynamic_ratio", warnings)
                band.dynamic_knee_db = _clamp(band.dynamic_knee_db, 0.0, 12.0, f"{prefix}.dynamic_knee_db", warnings)
                band.dynamic_stereo_link = _clamp(band.dynamic_stereo_link, 0.0, 1.0, f"{prefix}.dynamic_stereo_link", warnings)
                if band.dynamic_det_freq_hz is not None:
                    band.dynamic_det_freq_hz = _clamp(
                        band.dynamic_det_freq_hz, 20.0, 20000.0, f"{prefix}.dynamic_det_freq_hz", warnings
                    )
                if band.dynamic_det_q is not None:
                    band.dynamic_det_q = _clamp(band.dynamic_det_q, 0.2, 12.0, f"{prefix}.dynamic_det_q", warnings)
                if band.dynamic_db and (p.phase_mode != "minimum" or band.type not in ("bell", "low_shelf", "high_shelf")):
                    raise ValueError("Dynamic EQ requires a minimum-phase bell or shelf band")
        elif mod.module == "bus_comp":
            p.threshold_db = _clamp(p.threshold_db, -36.0, 0.0, f"{prefix}.threshold_db", warnings)
            p.ratio = _clamp(p.ratio, 1.0, 8.0, f"{prefix}.ratio", warnings)
            p.attack_ms = _clamp(p.attack_ms, 1.0, 150.0, f"{prefix}.attack_ms", warnings)
            p.release_ms = _clamp(p.release_ms, 10.0, 1000.0, f"{prefix}.release_ms", warnings)
            p.makeup_db = _clamp(p.makeup_db, -6.0, 12.0, f"{prefix}.makeup_db", warnings)
            p.mix = _clamp(p.mix, 0.0, 1.0, f"{prefix}.mix", warnings)
            p.knee_db = _clamp(p.knee_db, 0, 12, f"{prefix}.knee_db", warnings)
            p.sc_hpf_hz = _clamp(p.sc_hpf_hz, 0, 500, f"{prefix}.sc_hpf_hz", warnings)
            p.max_gr_db = _clamp(p.max_gr_db, 0, 12, f"{prefix}.max_gr_db", warnings)
            p.rms_window_ms = _clamp(p.rms_window_ms, 1.0, 200.0, f"{prefix}.rms_window_ms", warnings)
            p.peak_hold_ms = _clamp(p.peak_hold_ms, 0.0, 20.0, f"{prefix}.peak_hold_ms", warnings)
            p.stereo_link = _clamp(p.stereo_link, 0.0, 1.0, f"{prefix}.stereo_link", warnings)
            p.sc_band_gain_db = _clamp(p.sc_band_gain_db, -12.0, 12.0, f"{prefix}.sc_band_gain_db", warnings)
            if p.sc_band_hz is not None:
                p.sc_band_hz = _clamp(p.sc_band_hz, 40.0, 16000.0, f"{prefix}.sc_band_hz", warnings)
        elif mod.module == "saturation":
            p.drive_db = _clamp(p.drive_db, 0.0, 12.0, f"{prefix}.drive_db", warnings)
            p.mix = _clamp(p.mix, 0.0, 1.0, f"{prefix}.mix", warnings)
            p.input_hpf_hz = _clamp(p.input_hpf_hz, 0.0, 10000.0, f"{prefix}.input_hpf_hz", warnings)
            p.input_lpf_hz = _clamp(p.input_lpf_hz, 0.0, 20000.0, f"{prefix}.input_lpf_hz", warnings)
            p.output_hpf_hz = _clamp(p.output_hpf_hz, 0.0, 10000.0, f"{prefix}.output_hpf_hz", warnings)
            p.output_lpf_hz = _clamp(p.output_lpf_hz, 0.0, 20000.0, f"{prefix}.output_lpf_hz", warnings)
        elif mod.module == "imager":
            p.mono_below_hz = _clamp(p.mono_below_hz, 60.0, 250.0, f"{prefix}.mono_below_hz", warnings)
            p.mid_width = _clamp(p.mid_width, 0.5, 1.5, f"{prefix}.mid_width", warnings)
            p.high_width = _clamp(p.high_width, 0.5, 1.5, f"{prefix}.high_width", warnings)
            p.low_width = _clamp(p.low_width, 0, 1.5, f"{prefix}.low_width", warnings)
            p.high_crossover_hz = _clamp(p.high_crossover_hz, 500, 10000, f"{prefix}.high_crossover_hz", warnings)
        elif mod.module == "limiter":
            p.target_lufs = _clamp(p.target_lufs, -24.0, -6.0, f"{prefix}.target_lufs", warnings)
            p.ceiling_dbtp = _clamp(p.ceiling_dbtp, -3.0, -0.1, f"{prefix}.ceiling_dbtp", warnings)
            p.lookahead_ms = _clamp(p.lookahead_ms, 0.5, 10.0, f"{prefix}.lookahead_ms", warnings)
            p.release_ms = _clamp(p.release_ms, 10.0, 500.0, f"{prefix}.release_ms", warnings)

            p.max_gr_db = _clamp(p.max_gr_db, 0, 12, f"{prefix}.max_gr_db", warnings)
        elif mod.module == "resonance" and p.low_hz >= p.high_hz:
            raise ValueError("Resonance frequency range must be increasing")
        elif mod.module in ("vocal_leveler", "breath_control") and not mod.bypass:
            if recipe.input_mode in ("stereo_mix", "stereo_proxy"):
                warnings.append(
                    f"{prefix} is intended for isolated_vocal or supplied_vocal_stem; "
                    "auto-bypassed on stereo mix to protect instrumental dynamics."
                )
                mod.bypass = True
        elif mod.module == "vocal_presence" and not mod.bypass:
            if recipe.input_mode in ("isolated_vocal", "supplied_vocal_stem"):
                p.input_mode = "isolated_vocal"
            else:
                p.input_mode = "stereo_mix"
                p.maximum_tonal_change_db = _clamp(
                    p.maximum_tonal_change_db, 0.5, 3.0, f"{prefix}.maximum_tonal_change_db", warnings
                )

    if not 8000 <= recipe.export.sample_rate_hz <= 192000:
        raise ValueError("Unsupported export sample rate")
    recipe.export.fade_in_ms = _clamp(recipe.export.fade_in_ms, 0, 10000, "export.fade_in_ms", warnings)
    recipe.export.fade_out_ms = _clamp(recipe.export.fade_out_ms, 0, 10000, "export.fade_out_ms", warnings)

    if recipe.perceptual_optimization is not None:
        po = recipe.perceptual_optimization
        global_limits: dict[str, tuple[float, float]] = {
            "eq.dynamic_db": (-6.0, 6.0),
            "bus_comp.ratio": (1.0, 8.0),
            "bus_comp.threshold_db": (-36.0, 0.0),
            "saturation.drive_db": (0.0, 12.0),
            "clipper.drive_db": (0.0, 6.0),
            "limiter.gain_offset_db": (-12.0, 6.0),
            "limiter.ceiling_dbtp": (-3.0, -0.1),
        }
        cleaned_bounds: dict[str, list[float]] = {}
        for p_key, b_vals in po.parameter_bounds.items():
            if p_key not in global_limits:
                raise ValueError(f"Unsupported perceptual_optimization parameter_bounds key: {p_key}")
            if len(b_vals) != 2:
                raise ValueError(f"parameter_bounds[{p_key}] must be a [min, max] pair")
            glo, ghi = global_limits[p_key]
            lo_v = _clamp(float(b_vals[0]), glo, ghi, f"perceptual_optimization.parameter_bounds.{p_key}[0]", warnings)
            hi_v = _clamp(float(b_vals[1]), glo, ghi, f"perceptual_optimization.parameter_bounds.{p_key}[1]", warnings)
            if lo_v > hi_v:
                raise ValueError(f"parameter_bounds[{p_key}] min ({lo_v}) > max ({hi_v})")
            cleaned_bounds[p_key] = [lo_v, hi_v]
        po.parameter_bounds = cleaned_bounds

    if strict and warnings:
        raise ValueError("Strict mode rejected recipe due to guardrail warnings:\n- " + "\n- ".join(warnings))

    return SanitizeResult(recipe=recipe, warnings=warnings)

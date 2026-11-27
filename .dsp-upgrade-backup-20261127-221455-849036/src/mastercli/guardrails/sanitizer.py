from __future__ import annotations

import json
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
        elif mod.module == "bus_comp":
            p.threshold_db = _clamp(p.threshold_db, -36.0, 0.0, f"{prefix}.threshold_db", warnings)
            p.ratio = _clamp(p.ratio, 1.0, 8.0, f"{prefix}.ratio", warnings)
            p.attack_ms = _clamp(p.attack_ms, 1.0, 150.0, f"{prefix}.attack_ms", warnings)
            p.release_ms = _clamp(p.release_ms, 10.0, 1000.0, f"{prefix}.release_ms", warnings)
            p.makeup_db = _clamp(p.makeup_db, -6.0, 12.0, f"{prefix}.makeup_db", warnings)
            p.mix = _clamp(p.mix, 0.0, 1.0, f"{prefix}.mix", warnings)
        elif mod.module == "saturation":
            p.drive_db = _clamp(p.drive_db, 0.0, 12.0, f"{prefix}.drive_db", warnings)
            p.mix = _clamp(p.mix, 0.0, 1.0, f"{prefix}.mix", warnings)
        elif mod.module == "imager":
            p.mono_below_hz = _clamp(p.mono_below_hz, 60.0, 250.0, f"{prefix}.mono_below_hz", warnings)
            p.mid_width = _clamp(p.mid_width, 0.5, 1.5, f"{prefix}.mid_width", warnings)
            p.high_width = _clamp(p.high_width, 0.5, 1.5, f"{prefix}.high_width", warnings)
        elif mod.module == "limiter":
            p.target_lufs = _clamp(p.target_lufs, -24.0, -6.0, f"{prefix}.target_lufs", warnings)
            p.ceiling_dbtp = _clamp(p.ceiling_dbtp, -3.0, -0.1, f"{prefix}.ceiling_dbtp", warnings)
            p.lookahead_ms = _clamp(p.lookahead_ms, 0.5, 10.0, f"{prefix}.lookahead_ms", warnings)
            p.release_ms = _clamp(p.release_ms, 10.0, 500.0, f"{prefix}.release_ms", warnings)

    if strict and warnings:
        raise ValueError("Strict mode rejected recipe due to guardrail warnings:\n- " + "\n- ".join(warnings))

    return SanitizeResult(recipe=recipe, warnings=warnings)

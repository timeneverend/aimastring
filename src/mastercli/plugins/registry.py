from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mastercli.dsp.processors import (
    BusCompProcessor,
    EqProcessor,
    ImagerProcessor,
    LimiterProcessor,
    PreStageProcessor,
    SaturationProcessor,
)
from mastercli.plugins.base import BaseProcessor
from mastercli.dsp.effects import EFFECTS
from mastercli.plugins.vst3_adapter import VST3Adapter
from mastercli.schemas.recipe import ChainModule
from mastercli.schemas.compat import dump_model

DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parents[3] / "config" / "plugins_registry.json"
DEFAULT_SETTINGS_PATH = Path(__file__).resolve().parents[3] / "config" / "settings.json"


def _find_vst3(filename: str | None, search_paths: list[str]) -> Path | None:
    if not filename:
        return None
    for root in search_paths:
        base = Path(root).expanduser()
        cand = base / filename
        if cand.exists():
            return cand
    return None


def _build_builtin(mod: ChainModule) -> BaseProcessor:
    if mod.module == "pre_stage":
        return PreStageProcessor(mod.params)
    if mod.module == "eq":
        return EqProcessor(mod.params)
    if mod.module == "bus_comp":
        return BusCompProcessor(mod.params)
    if mod.module == "saturation":
        return SaturationProcessor(mod.params)
    if mod.module == "imager":
        return ImagerProcessor(mod.params)
    if mod.module == "limiter":
        return LimiterProcessor(mod.params)
    if mod.module in EFFECTS:
        return EFFECTS[mod.module](mod.params)
    raise ValueError(f"Unsupported module: {mod.module}")


def _map_freeeq8_params(mod: ChainModule, param_map: dict[str, Any]) -> dict[str, Any]:
    bands = getattr(mod.params, "bands", [])
    max_bands = int(param_map.get("max_bands", 8))
    type_map: dict[str, str] = param_map.get("band_type_map", {})
    channel_map: dict[str, str] = param_map.get("channel_map", {})

    has_ms = any(b.channel in ("mid", "side") for b in bands)
    mapped: dict[str, Any] = {
        param_map.get("processing_mode_key", "processing_mode"): "Mid-Side" if has_ms else "Stereo",
        param_map.get("linear_phase_key", "linear_phase"): getattr(mod.params, "phase_mode", "minimum") == "linear",
    }
    for idx in range(1, max_bands + 1):
        if idx <= len(bands):
            band = bands[idx - 1]
            mapped[f"band_{idx}_on"] = True
            mapped[f"band_{idx}_type"] = type_map.get(band.type, "Bell")
            mapped[f"band_{idx}_channel"] = channel_map.get(band.channel, "Both")
            mapped[f"band_{idx}_freq"] = float(band.freq_hz)
            mapped[f"band_{idx}_gain"] = float(band.gain_db)
            mapped[f"band_{idx}_q"] = float(band.q)
        else:
            mapped[f"band_{idx}_on"] = False
            mapped[f"band_{idx}_gain"] = 0.0
    return mapped


def build_processor_for_module(
    mod: ChainModule,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    settings_path: Path = DEFAULT_SETTINGS_PATH,
    prefer_vst3: bool = True,
) -> BaseProcessor:
    """Resolve a recipe module to an installed open-source VST3 or built-in Python fallback."""
    # Use built-in for capabilities not represented in verified legacy mappings.
    if mod.module == "limiter" or (mod.module == "eq" and (mod.params.auto_gain or any(b.dynamic_db for b in mod.params.bands))) or (mod.module == "bus_comp" and (mod.params.detector != "peak" or mod.params.auto_gain or mod.params.max_gr_db != 6 or mod.params.knee_db != 4 or mod.params.sc_hpf_hz != 100)):
        return _build_builtin(mod)
    if not prefer_vst3 or not registry_path.exists():
        return _build_builtin(mod)

    reg: dict[str, Any] = json.loads(registry_path.read_text(encoding="utf-8"))
    entry = reg.get("modules", {}).get(mod.module, {})
    if entry.get("engine") != "vst3_or_fallback":
        return _build_builtin(mod)

    search_paths: list[str] = []
    if settings_path.exists():
        search_paths = json.loads(settings_path.read_text(encoding="utf-8")).get("vst3_search_paths", [])

    vst_path = _find_vst3(entry.get("preferred_vst3"), search_paths)
    param_map: dict[str, Any] = entry.get("param_map", {})
    if vst_path is None or not param_map:
        return _build_builtin(mod)

    try:
        if param_map.get("adapter_mode") == "freeeq8_bands":
            if not getattr(mod.params, "bands", []):
                return _build_builtin(mod)
            mapped = _map_freeeq8_params(mod, param_map)
            return VST3Adapter(mod.module, vst_path, mapped)

        params_dict = dump_model(mod.params)
        mapped = {
            spec["vst_key"]: params_dict[k]
            for k, spec in param_map.items()
            if isinstance(spec, dict) and k in params_dict and "vst_key" in spec
        }
        mix = float(params_dict["mix"]) if ("mix" in params_dict and "mix" not in param_map) else 1.0
        return VST3Adapter(mod.module, vst_path, mapped, mix=mix)
    except Exception:
        return _build_builtin(mod)

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mastercli.dsp.effects import EFFECTS
from mastercli.dsp.processors import (
    BusCompProcessor,
    EqProcessor,
    ImagerProcessor,
    LimiterProcessor,
    PreStageProcessor,
    SaturationProcessor,
)
from mastercli.plugins.base import BaseProcessor
from mastercli.plugins.vst3_adapter import VST3Adapter
from mastercli.schemas.compat import dump_model
from mastercli.schemas.recipe import ChainModule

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


def classify_process_crash_code(exit_code: int) -> bool:
    """Return True if an OS process exit code indicates an abnormal native crash (SIGSEGV/ABRT/NTSTATUS)."""
    if exit_code < 0:
        return True
    # Windows unsigned NTSTATUS crash codes (e.g. 0xC0000005 Access Violation = 3221225477)
    if exit_code >= 0x80000000 or exit_code in (134, 139, 255):
        return True
    return False


def _tag_processor(
    proc: BaseProcessor,
    *,
    requested_engine: str = "Built-in",
    plugin_name: str | None = None,
    plugin_path: Path | str | None = None,
    fallback_used: bool = False,
    fallback_type: str = "none",
    fallback_reason: str | None = None,
) -> BaseProcessor:
    setattr(proc, "requested_engine", requested_engine)
    setattr(proc, "plugin_name", plugin_name)
    if not isinstance(getattr(proc, "plugin_path", None), Path):
        setattr(proc, "plugin_path", Path(plugin_path) if plugin_path else None)
    setattr(proc, "fallback_used", fallback_used)
    setattr(proc, "fallback_type", fallback_type)
    setattr(proc, "fallback_reason", fallback_reason)
    return proc


def _build_builtin(mod: ChainModule) -> BaseProcessor:
    if mod.module == "pre_stage":
        return _tag_processor(PreStageProcessor(mod.params))
    if mod.module == "eq":
        return _tag_processor(EqProcessor(mod.params))
    if mod.module == "bus_comp":
        return _tag_processor(BusCompProcessor(mod.params))
    if mod.module == "saturation":
        return _tag_processor(SaturationProcessor(mod.params))
    if mod.module == "imager":
        return _tag_processor(ImagerProcessor(mod.params))
    if mod.module == "limiter":
        return _tag_processor(LimiterProcessor(mod.params))
    if mod.module in EFFECTS:
        return _tag_processor(EFFECTS[mod.module](mod.params))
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
    if (
        mod.module == "limiter"
        or (mod.module == "eq" and (mod.params.auto_gain or any(b.dynamic_db for b in mod.params.bands)))
        or (
            mod.module == "bus_comp"
            and (
                mod.params.detector != "peak"
                or mod.params.auto_gain
                or mod.params.max_gr_db != 6
                or mod.params.knee_db != 4
                or mod.params.sc_hpf_hz != 100
                or getattr(mod.params, "rms_window_ms", 10.0) != 10.0
                or getattr(mod.params, "peak_hold_ms", 1.5) != 1.5
                or getattr(mod.params, "program_dependent_release", False)
                or getattr(mod.params, "dual_stage_release", False)
                or getattr(mod.params, "sc_band_hz", None) is not None
                or getattr(mod.params, "stereo_link", 1.0) != 1.0
            )
        )
        or (
            mod.module == "saturation"
            and (
                mod.params.mode not in ("tape", "tube", "soft_clip")
                or getattr(mod.params, "band_focus", "full") != "full"
                or getattr(mod.params, "input_hpf_hz", 0.0) > 0.0
                or getattr(mod.params, "input_lpf_hz", 0.0) > 0.0
                or getattr(mod.params, "output_hpf_hz", 0.0) > 0.0
                or getattr(mod.params, "output_lpf_hz", 0.0) > 0.0
            )
        )
    ):
        return _build_builtin(mod)
    if not prefer_vst3 or not registry_path.exists():
        return _build_builtin(mod)

    reg: dict[str, Any] = json.loads(registry_path.read_text(encoding="utf-8"))
    entry = reg.get("modules", {}).get(mod.module, {})
    if entry.get("engine") != "vst3_or_fallback":
        return _build_builtin(mod)

    preferred_name = entry.get("preferred_vst3")
    search_paths: list[str] = []
    if settings_path.exists():
        search_paths = json.loads(settings_path.read_text(encoding="utf-8")).get("vst3_search_paths", [])

    vst_path = _find_vst3(preferred_name, search_paths)
    param_map: dict[str, Any] = entry.get("param_map", {})
    if vst_path is None or not param_map:
        return _tag_processor(
            _build_builtin(mod),
            requested_engine="VST3 (optional)",
            plugin_name=preferred_name,
            fallback_used=False,
            fallback_reason="Preferred VST3 not installed or unmapped; using built-in DSP",
        )

    try:
        if param_map.get("adapter_mode") == "freeeq8_bands":
            if not getattr(mod.params, "bands", []):
                return _build_builtin(mod)
            mapped = _map_freeeq8_params(mod, param_map)
            adapter = VST3Adapter(mod.module, vst_path, mapped)
            return _tag_processor(
                adapter,
                requested_engine="VST3",
                plugin_name=vst_path.name,
                plugin_path=str(vst_path),
            )

        params_dict = dump_model(mod.params)
        mapped = {
            spec["vst_key"]: params_dict[k]
            for k, spec in param_map.items()
            if isinstance(spec, dict) and k in params_dict and "vst_key" in spec
        }
        mix = float(params_dict["mix"]) if ("mix" in params_dict and "mix" not in param_map) else 1.0
        adapter = VST3Adapter(mod.module, vst_path, mapped, mix=mix)
        return _tag_processor(
            adapter,
            requested_engine="VST3",
            plugin_name=vst_path.name,
            plugin_path=str(vst_path),
        )
    except Exception as exc:
        return _tag_processor(
            _build_builtin(mod),
            requested_engine="VST3",
            plugin_name=vst_path.name,
            plugin_path=str(vst_path),
            fallback_used=True,
            fallback_type="init_error",
            fallback_reason=f"VST3 initialization failed ({exc}); used built-in DSP",
        )

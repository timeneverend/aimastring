from __future__ import annotations

from pathlib import Path
import numpy as np


def inspect_vst3(plugin_path: str | Path) -> dict[str, dict[str, str]]:
    """Inspect and return all parameter names, ranges, and units of a VST3/AU plugin."""
    from pedalboard import load_plugin

    plugin = load_plugin(str(plugin_path))
    info: dict[str, dict[str, str]] = {}
    for k, param in plugin.parameters.items():
        info[k] = {
            "raw_value": str(getattr(param, "raw_value", "")),
            "range": str(getattr(param, "range", "")),
            "units": str(getattr(param, "units", "")),
        }
    return info


def smoke_test_vst3(plugin_path: str | Path, sample_rate: int = 48000) -> bool:
    """Run a 1-second stereo test tone through a VST3 and verify finite, non-silent output."""
    from pedalboard import load_plugin

    t = np.linspace(0.0, 1.0, sample_rate, endpoint=False)
    tone = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    stereo = np.vstack([tone, tone])
    plugin = load_plugin(str(plugin_path))
    plugin.reset()
    out = plugin(stereo, sample_rate=sample_rate, buffer_size=4096)
    return bool(np.all(np.isfinite(out)) and np.max(np.abs(out)) > 1e-6)

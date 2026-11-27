from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

try:
    from pedalboard import load_plugin
except ImportError:
    load_plugin = None


class VST3Adapter:
    """Wraps a pedalboard VST3/AU plugin with chunked processing, reset(), and safety checks."""

    engine_label = "VST3"

    def __init__(
        self,
        name: str,
        plugin_path: str | Path,
        vst_params: dict[str, Any],
        mix: float = 1.0,
    ) -> None:
        if load_plugin is None:
            raise RuntimeError("pedalboard is not installed. Run: pip install pedalboard")
        self.name = name
        self.plugin_path = Path(plugin_path)
        self.vst_params = vst_params
        self.mix = float(np.clip(mix, 0.0, 1.0))

    def process(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        plugin = load_plugin(str(self.plugin_path))
        plugin.reset()
        available = set(plugin.parameters.keys())
        for key, val in self.vst_params.items():
            if key not in available:
                raise ValueError(f"Unsupported VST3 parameter: {key}")
            setattr(plugin, key, val)

        # pedalboard expects (channels, samples) float32
        buf = np.ascontiguousarray(audio.T, dtype=np.float32)
        rendered = plugin(buf, sample_rate=sample_rate, buffer_size=8192)
        out = np.ascontiguousarray(rendered.T, dtype=np.float64)
        if not np.all(np.isfinite(out)):
            raise RuntimeError(f"VST3 plugin '{self.plugin_path.name}' produced NaN/Inf samples.")
        if self.mix < 1.0:
            out = (1.0 - self.mix) * audio + self.mix * out
        return out

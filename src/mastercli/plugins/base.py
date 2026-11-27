from __future__ import annotations

from typing import Protocol
import numpy as np


class BaseProcessor(Protocol):
    name: str
    engine_label: str  # "Built-in" or "VST3"

    def process(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        ...

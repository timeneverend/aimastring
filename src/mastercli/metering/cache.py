from __future__ import annotations

from collections import OrderedDict
import copy
import hashlib
from pathlib import Path
from typing import Any, Optional

import numpy as np

from mastercli.schemas.intelligence import SourceFingerprint

ANALYZER_VERSION = "intelligence.v3"


def compute_source_fingerprint(
    path: str | Path | None,
    audio: np.ndarray,
    sr: int,
    channels: int,
) -> SourceFingerprint:
    """Compute a deterministic SHA-256 identity fingerprint for an audio source."""
    h = hashlib.sha256()
    h.update(ANALYZER_VERSION.encode("utf-8"))
    h.update(f"|sr={sr}|ch={channels}|n={len(audio)}|".encode("utf-8"))

    p = Path(path) if path is not None else None
    if p is not None and p.is_file():
        with p.open("rb") as fh:
            while True:
                chunk = fh.read(65536)
                if not chunk:
                    break
                h.update(chunk)
    else:
        arr = np.ascontiguousarray(audio, dtype=np.float64)
        step = max(1, len(arr) // 8192)
        h.update(arr[::step].tobytes())
        h.update(np.array([np.mean(arr), np.std(arr), np.max(np.abs(arr))], dtype=np.float64).tobytes())

    return SourceFingerprint(
        sha256=h.hexdigest(),
        sample_rate_hz=int(sr),
        channels=int(channels),
        num_samples=int(len(audio)),
        duration_sec=round(len(audio) / max(1, sr), 3),
        analyzer_version=ANALYZER_VERSION,
    )


def compute_file_sha256_fast(path: str | Path | None) -> Optional[str]:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


class AnalysisCache:
    """Bounded deterministic LRU cache keyed by source fingerprint and analysis configuration."""

    def __init__(self, max_entries: int = 24) -> None:
        self.max_entries = max(1, int(max_entries))
        self._store: OrderedDict[tuple[Any, ...], Any] = OrderedDict()

    def make_key(
        self,
        source_sha256: str,
        *,
        target_lufs: float,
        ceiling_dbtp: float,
        genre: str,
        ref_sha256: Optional[str],
        input_mode: str = "stereo_proxy",
    ) -> tuple[Any, ...]:
        return (
            ANALYZER_VERSION,
            source_sha256,
            round(float(target_lufs), 3),
            round(float(ceiling_dbtp), 3),
            str(genre),
            ref_sha256 or "",
            str(input_mode),
        )

    def get(self, key: tuple[Any, ...]) -> Optional[Any]:
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return copy.deepcopy(self._store[key])

    def put(self, key: tuple[Any, ...], value: Any) -> None:
        self._store[key] = copy.deepcopy(value)
        self._store.move_to_end(key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()


GLOBAL_ANALYSIS_CACHE = AnalysisCache(max_entries=24)


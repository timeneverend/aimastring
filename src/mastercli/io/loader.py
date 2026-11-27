from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile

try:
    import soundfile as sf
except ImportError:
    sf = None


@dataclass
class LoadedAudio:
    data: np.ndarray  # shape (N, 2), float64
    sample_rate: int
    bit_depth: int
    channels: int
    path: Path


def load_audio(path: str | Path) -> LoadedAudio:
    """Load audio into stereo float64 array shape (N, 2)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")

    if sf is not None:
        info = sf.info(str(p))
        data, sr = sf.read(str(p), dtype="float64", always_2d=True)
        bit_depth = 32 if "FLOAT" in info.subtype else (24 if "24" in info.subtype else 16)
    else:
        sr, raw = wavfile.read(str(p))
        if raw.dtype == np.int16:
            data = raw.astype(np.float64) / 32768.0
            bit_depth = 16
        elif raw.dtype == np.int32:
            data = raw.astype(np.float64) / 2147483648.0
            bit_depth = 32
        else:
            data = raw.astype(np.float64)
            bit_depth = 32
        if data.ndim == 1:
            data = data[:, None]

    if not len(data) or not np.isfinite(data).all() or not 8000 <= sr <= 192000:
        raise ValueError("Audio must be nonempty, finite and 8–192 kHz")
    orig_channels = data.shape[1]
    if orig_channels == 1:
        data = np.repeat(data, 2, axis=1)
    elif orig_channels > 2:
        raise ValueError("Multichannel input is not supported; provide a stereo mix")

    return LoadedAudio(
        data=np.ascontiguousarray(data, dtype=np.float64),
        sample_rate=int(sr),
        bit_depth=bit_depth,
        channels=orig_channels,
        path=p,
    )

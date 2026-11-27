from __future__ import annotations

from typing import Literal, Optional

from pydantic import Field

from mastercli.schemas.compat import StrictModel


class AlbumTrackEntry(StrictModel):
    file: str
    recipe: Optional[str] = None
    title: Optional[str] = None
    artist: Optional[str] = None
    isrc: Optional[str] = None
    loudness_offset_lu: float = 0.0
    fade_in_ms: Optional[float] = None
    fade_out_ms: Optional[float] = None
    pregap_sec: float = 0.0


class AlbumManifest(StrictModel):
    schema_version: Literal["album.v1"] = "album.v1"
    title: str
    artist: str
    genre: Optional[str] = None
    date: Optional[str] = None
    catalog: Optional[str] = None
    target_lufs: float = -14.0
    ceiling_dbtp: float = -1.0
    default_recipe: Optional[str] = None
    fade_in_ms: float = 10.0
    fade_out_ms: float = 100.0
    export_format: Literal["wav", "flac"] = "wav"
    sample_rate_hz: int = 48000
    bit_depth: Literal[16, 24, 32] = 24
    dither: Literal["none", "tpdf"] = "none"
    tracks: list[AlbumTrackEntry] = Field(min_length=1)

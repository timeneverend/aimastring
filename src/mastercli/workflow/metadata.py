from __future__ import annotations

import struct
from datetime import datetime
from pathlib import Path
from typing import Optional


def _pad_ascii(text: str, length: int) -> bytes:
    raw = text.encode("ascii", errors="ignore")[:length]
    return raw.ljust(length, b"\x00")


def write_wav_bwf_bext_chunk(
    wav_path: str | Path,
    description: str = "",
    originator: str = "AI Master Studio",
    originator_ref: str = "",
    origination_date: Optional[str] = None,
    origination_time: Optional[str] = None,
    coding_history: str = "",
) -> None:
    """Append a Broadcast Wave Format (BWF) 'bext' chunk to a RIFF/WAVE file."""
    p = Path(wav_path)
    data = p.read_bytes()
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError(f"Not a valid RIFF/WAVE file: {p}")

    now = datetime.now()
    date_str = origination_date or now.strftime("%Y-%m-%d")
    time_str = origination_time or now.strftime("%H:%M:%S")

    # Standard BWF bext v1 fixed header (602 bytes) + optional CodingHistory
    bext_fixed = b"".join([
        _pad_ascii(description, 256),       # Description (256)
        _pad_ascii(originator, 32),         # Originator (32)
        _pad_ascii(originator_ref, 32),     # OriginatorReference (32)
        _pad_ascii(date_str, 10),           # OriginationDate YYYY-MM-DD (10)
        _pad_ascii(time_str, 8),            # OriginationTime HH:MM:SS (8)
        struct.pack("<Q", 0),               # TimeReference (8)
        struct.pack("<H", 1),               # Version = 1 (2)
        b"\x00" * 64,                       # UMID (64)
        b"\x00" * 190,                      # Reserved (190)
    ])
    history_bytes = (coding_history + "\r\n").encode("ascii", errors="ignore") if coding_history else b""
    bext_payload = bext_fixed + history_bytes
    pad_byte = b"\x00" if (len(bext_payload) % 2 == 1) else b""
    bext_chunk = b"bext" + struct.pack("<I", len(bext_payload)) + bext_payload + pad_byte

    # Ensure existing RIFF body is even-padded before appending new chunk
    body_pad = b"\x00" if (len(data) % 2 == 1) else b""
    new_data = bytearray(data + body_pad + bext_chunk)
    new_riff_size = len(new_data) - 8
    new_data[4:8] = struct.pack("<I", new_riff_size)
    p.write_bytes(bytes(new_data))


def embed_track_metadata(
    audio_path: str | Path,
    *,
    title: Optional[str] = None,
    artist: Optional[str] = None,
    album: Optional[str] = None,
    isrc: Optional[str] = None,
    track_number: Optional[int] = None,
    total_tracks: Optional[int] = None,
    genre: Optional[str] = None,
    date: Optional[str] = None,
) -> Path:
    """Embed release metadata (ID3v2 / Vorbis / WAV-BWF bext + ISRC) via mutagen."""
    try:
        from mutagen.flac import FLAC
        from mutagen.id3 import ID3, TALB, TCON, TDRC, TIT2, TPE1, TRCK, TSRC
        from mutagen.wave import WAVE
    except ImportError as exc:
        raise ImportError(
            "mutagen is required for metadata embedding. Install with: pip install -e .[audio-extra]"
        ) from exc

    p = Path(audio_path)
    ext = p.suffix.lower()

    if ext == ".wav":
        # Write BWF bext chunk first so RIFF size stays consistent before mutagen writes id3 chunk
        desc_parts = [part for part in (artist, title) if part]
        coding_hist = f"ISRC={isrc}" if isrc else ""
        write_wav_bwf_bext_chunk(
            p,
            description=" - ".join(desc_parts),
            originator="AI Master Studio",
            originator_ref=isrc or "",
            origination_date=date if (date and len(date) == 10) else None,
            coding_history=coding_hist,
        )

        wav = WAVE(str(p))
        if wav.tags is None:
            wav.add_tags()
        _apply_id3_frames(
            wav.tags,
            title=title,
            artist=artist,
            album=album,
            isrc=isrc,
            track_number=track_number,
            total_tracks=total_tracks,
            genre=genre,
            date=date,
            frames=(TIT2, TPE1, TALB, TRCK, TCON, TDRC, TSRC),
        )
        wav.save()
        return p

    if ext == ".flac":
        fl = FLAC(str(p))
        if title:
            fl["TITLE"] = title
        if artist:
            fl["ARTIST"] = artist
        if album:
            fl["ALBUM"] = album
        if isrc:
            fl["ISRC"] = isrc
        if track_number is not None:
            fl["TRACKNUMBER"] = str(track_number)
        if total_tracks is not None:
            fl["TRACKTOTAL"] = str(total_tracks)
        if genre:
            fl["GENRE"] = genre
        if date:
            fl["DATE"] = date
        fl.save()
        return p

    if ext == ".mp3":
        try:
            tags = ID3(str(p))
        except Exception:
            tags = ID3()
        _apply_id3_frames(
            tags,
            title=title,
            artist=artist,
            album=album,
            isrc=isrc,
            track_number=track_number,
            total_tracks=total_tracks,
            genre=genre,
            date=date,
            frames=(TIT2, TPE1, TALB, TRCK, TCON, TDRC, TSRC),
        )
        tags.save(str(p))
        return p

    raise ValueError(f"Unsupported metadata target format: {ext}")


def _apply_id3_frames(
    tags,
    *,
    title: Optional[str],
    artist: Optional[str],
    album: Optional[str],
    isrc: Optional[str],
    track_number: Optional[int],
    total_tracks: Optional[int],
    genre: Optional[str],
    date: Optional[str],
    frames,
) -> None:
    TIT2, TPE1, TALB, TRCK, TCON, TDRC, TSRC = frames
    if title:
        tags.add(TIT2(encoding=3, text=title))
    if artist:
        tags.add(TPE1(encoding=3, text=artist))
    if album:
        tags.add(TALB(encoding=3, text=album))
    if track_number is not None:
        trck = f"{track_number}/{total_tracks}" if total_tracks else str(track_number)
        tags.add(TRCK(encoding=3, text=trck))
    if genre:
        tags.add(TCON(encoding=3, text=genre))
    if date:
        tags.add(TDRC(encoding=3, text=date))
    if isrc:
        tags.add(TSRC(encoding=3, text=isrc))

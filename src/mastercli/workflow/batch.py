from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from mastercli.core.engine import run_mastering_chain
from mastercli.guardrails.sanitizer import sanitize_recipe_text
from mastercli.schemas.album import AlbumManifest, AlbumTrackEntry
from mastercli.schemas.compat import dump_model, validate_model
from mastercli.schemas.qc import QcReport
from mastercli.schemas.recipe import ExportSettings, LimiterModule, LimiterParams, MasteringRecipe, TrackMetadata
from mastercli.workflow.metadata import embed_track_metadata


@dataclass
class BatchTrackResult:
    track_number: int
    title: str
    artist: str
    isrc: Optional[str]
    pregap_sec: float
    input_path: Path
    output_path: Path
    target_lufs: float
    qc: QcReport


@dataclass
class BatchAlbumResult:
    album_title: str
    album_artist: str
    output_dir: Path
    cue_path: Path
    summary_path: Path
    tracks: list[BatchTrackResult] = field(default_factory=list)


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*]+', "_", name).strip()
    return cleaned or "untitled"


def format_cue_timestamp(seconds: float) -> str:
    """Format seconds into Red Book CD MM:SS:FF (75 frames per second)."""
    total_frames = max(0, int(round(seconds * 75.0)))
    frames = total_frames % 75
    total_sec = total_frames // 75
    secs = total_sec % 60
    mins = total_sec // 60
    return f"{mins:02d}:{secs:02d}:{frames:02d}"


def load_album_manifest(folder_or_manifest: str | Path) -> tuple[AlbumManifest, Path]:
    """Load and strictly validate album.yaml from a folder or direct file path."""
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required for batch mastering. Install with: pip install pyyaml") from exc

    p = Path(folder_or_manifest)
    if p.is_dir():
        manifest_path = p / "album.yaml"
        if not manifest_path.exists():
            alt = p / "album.yml"
            if alt.exists():
                manifest_path = alt
            else:
                raise FileNotFoundError(f"No album.yaml found in {p}")
        base_dir = p
    else:
        if not p.exists():
            raise FileNotFoundError(f"Album manifest not found: {p}")
        manifest_path = p
        base_dir = p.parent

    raw_data = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, dict):
        raise ValueError(f"Invalid album manifest format in {manifest_path}")
    manifest = validate_model(AlbumManifest, raw_data)
    return manifest, base_dir


def generate_cue_sheet(
    manifest: AlbumManifest,
    tracks: list[BatchTrackResult],
    cue_path: str | Path,
) -> Path:
    """Generate a CD-Text compliant .cue sheet for the mastered album."""
    lines: list[str] = []
    if manifest.genre:
        lines.append(f'REM GENRE "{manifest.genre}"')
    if manifest.date:
        lines.append(f"REM DATE {manifest.date}")
    lines.append('REM COMMENT "Mastered by AI Master Studio"')
    if manifest.catalog:
        lines.append(f"CATALOG {manifest.catalog}")
    lines.append(f'PERFORMER "{manifest.artist}"')
    lines.append(f'TITLE "{manifest.title}"')

    file_type = "MP3" if manifest.export_format == "mp3" else "WAVE"
    for tr in tracks:
        lines.append(f'FILE "{tr.output_path.name}" {file_type}')
        lines.append(f"  TRACK {tr.track_number:02d} AUDIO")
        lines.append(f'    TITLE "{tr.title}"')
        lines.append(f'    PERFORMER "{tr.artist}"')
        if tr.isrc:
            lines.append(f"    ISRC {tr.isrc}")
        if tr.pregap_sec > 0.0:
            lines.append(f"    PREGAP {format_cue_timestamp(tr.pregap_sec)}")
        lines.append("    INDEX 01 00:00:00")

    out = Path(cue_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def _build_track_recipe(
    manifest: AlbumManifest,
    entry: AlbumTrackEntry,
    base_dir: Path,
    aligned_lufs: float,
) -> MasteringRecipe:
    recipe_rel = entry.recipe or manifest.default_recipe
    if recipe_rel:
        recipe_path = base_dir / recipe_rel
        sanitized = sanitize_recipe_text(recipe_path.read_text(encoding="utf-8"))
        recipe = sanitized.recipe
    else:
        recipe = MasteringRecipe(
            rationale=f"Album batch loudness alignment for '{entry.title or Path(entry.file).stem}'.",
            chain=[
                LimiterModule(
                    bypass=False,
                    params=LimiterParams(
                        target_lufs=aligned_lufs,
                        ceiling_dbtp=manifest.ceiling_dbtp,
                    ),
                )
            ],
        )

    # Apply sequenced loudness alignment to final limiter
    for mod in recipe.chain:
        if mod.module == "limiter":
            mod.bypass = False
            mod.params.target_lufs = aligned_lufs
            mod.params.ceiling_dbtp = manifest.ceiling_dbtp

    # Apply album/track head & tail fades, format, and release metadata
    recipe.export = ExportSettings(
        format=manifest.export_format,
        sample_rate_hz=manifest.sample_rate_hz,
        bit_depth=manifest.bit_depth,
        dither=manifest.dither,
        fade_in_ms=entry.fade_in_ms if entry.fade_in_ms is not None else manifest.fade_in_ms,
        fade_out_ms=entry.fade_out_ms if entry.fade_out_ms is not None else manifest.fade_out_ms,
        metadata=TrackMetadata(
            title=entry.title or Path(entry.file).stem,
            artist=entry.artist or manifest.artist,
            album=manifest.title,
            isrc=entry.isrc,
        ),
    )
    return recipe


def run_batch_mastering(
    folder_or_manifest: str | Path,
    output_dir: str | Path | None = None,
    prefer_vst3: bool = True,
    export_dry_ab: bool = False,
    export_plots: bool = False,
) -> BatchAlbumResult:
    """Master an album folder defined by album.yaml with loudness alignment, fades, metadata, and .cue."""
    manifest, base_dir = load_album_manifest(folder_or_manifest)
    out_dir = Path(output_dir) if output_dir else (base_dir / "mastered_album")
    out_dir.mkdir(parents=True, exist_ok=True)

    total_tracks = len(manifest.tracks)
    track_results: list[BatchTrackResult] = []

    for idx, entry in enumerate(manifest.tracks, start=1):
        in_path = base_dir / entry.file
        if not in_path.exists():
            raise FileNotFoundError(f"Track {idx:02d} audio file not found: {in_path}")

        title = entry.title or in_path.stem
        artist = entry.artist or manifest.artist
        aligned_lufs = max(-24.0, min(-6.0, round(manifest.target_lufs + entry.loudness_offset_lu, 2)))
        recipe = _build_track_recipe(manifest, entry, base_dir, aligned_lufs)

        out_name = f"{idx:02d}_{_safe_filename(title)}.{manifest.export_format}"
        out_path = out_dir / out_name

        qc = run_mastering_chain(
            in_path,
            recipe,
            out_path,
            prefer_vst3=prefer_vst3,
            export_dry_ab=export_dry_ab,
            export_plots=export_plots,
        )

        embed_track_metadata(
            out_path,
            title=title,
            artist=artist,
            album=manifest.title,
            isrc=entry.isrc,
            track_number=idx,
            total_tracks=total_tracks,
            genre=manifest.genre,
            date=manifest.date,
        )

        track_results.append(
            BatchTrackResult(
                track_number=idx,
                title=title,
                artist=artist,
                isrc=entry.isrc,
                pregap_sec=entry.pregap_sec,
                input_path=in_path,
                output_path=out_path,
                target_lufs=aligned_lufs,
                qc=qc,
            )
        )

    cue_path = generate_cue_sheet(manifest, track_results, out_dir / f"{_safe_filename(manifest.title)}.cue")

    summary_payload = {
        "schema_version": "album_qc.v1",
        "album_title": manifest.title,
        "album_artist": manifest.artist,
        "target_lufs": manifest.target_lufs,
        "ceiling_dbtp": manifest.ceiling_dbtp,
        "cue_file": str(cue_path.resolve()),
        "tracks": [
            {
                "track_number": tr.track_number,
                "title": tr.title,
                "artist": tr.artist,
                "isrc": tr.isrc,
                "target_lufs": tr.target_lufs,
                "actual_lufs": tr.qc.actual_lufs,
                "actual_true_peak_dbtp": tr.qc.actual_true_peak_dbtp,
                "status": tr.qc.status,
                "output_file": str(tr.output_path.resolve()),
            }
            for tr in track_results
        ],
    }
    summary_path = out_dir / "album_qc_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    return BatchAlbumResult(
        album_title=manifest.title,
        album_artist=manifest.artist,
        output_dir=out_dir,
        cue_path=cue_path,
        summary_path=summary_path,
        tracks=track_results,
    )

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from mastercli.core.engine import run_mastering_chain
from mastercli.guardrails.sanitizer import sanitize_recipe_text
from mastercli.io.loader import load_audio
from mastercli.metering.spectral import BROAD_8_BANDS, compute_loudness_distribution, compute_transient_analysis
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
    loudness_offset_lu: float
    qc: QcReport


@dataclass
class BatchAlbumResult:
    album_title: str
    album_artist: str
    output_dir: Path
    cue_path: Path
    summary_path: Path
    tracks: list[BatchTrackResult] = field(default_factory=list)
    cohesion: dict[str, Any] = field(default_factory=dict)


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

    for mod in recipe.chain:
        if mod.module == "limiter":
            mod.bypass = False
            mod.params.target_lufs = aligned_lufs
            mod.params.ceiling_dbtp = manifest.ceiling_dbtp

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


def _series_stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"median": 0.0, "mean": 0.0, "std": 0.0, "mad": 0.0, "min": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    return {
        "median": round(med, 2),
        "mean": round(float(np.mean(arr)), 2),
        "std": round(float(np.std(arr)), 2),
        "mad": round(mad, 2),
        "min": round(float(np.min(arr)), 2),
        "max": round(float(np.max(arr)), 2),
    }


def analyze_album_cohesion(
    manifest: AlbumManifest,
    tracks: list[BatchTrackResult],
) -> dict[str, Any]:
    """Evaluate cross-track loudness, tonal, dynamic, transient, stereo, and codec cohesion across an album."""
    raw_rows: list[dict[str, Any]] = []

    for tr in tracks:
        loaded = load_audio(tr.output_path)
        audio = loaded.data
        sr = loaded.sample_rate

        ba_master = (tr.qc.before_after.master if tr.qc.before_after is not None else {}) or {}
        loud_m = ba_master.get("loudness") or {
            "integrated_lufs": tr.qc.actual_lufs,
            "short_term_max_lufs": tr.qc.actual_lufs,
            "momentary_max_lufs": tr.qc.actual_lufs,
            "lra_lu": tr.qc.lra_lu,
            "sample_peak_dbfs": tr.qc.actual_true_peak_dbtp,
            "true_peak_dbtp": tr.qc.actual_true_peak_dbtp,
            "crest_factor_db": tr.qc.dynamics_and_artifacts.crest_factor_master_db if tr.qc.dynamics_and_artifacts else 10.0,
        }
        spec_m: dict[str, float] = ba_master.get("spectrum_db_rel_mean") or {}
        if not spec_m:
            from mastercli.workflow.ref_match import compute_band_spectrum_rel_mean

            spec_m = compute_band_spectrum_rel_mean(audio, sr)

        loud_dist = compute_loudness_distribution(audio, sr, loud_m)
        trans = compute_transient_analysis(audio, sr, band_crests={"low_20_200": 0.0, "mid_200_3k": 0.0, "high_3k_20k": 0.0})

        mid = 0.5 * (audio[:, 0] + audio[:, 1])
        side = 0.5 * (audio[:, 0] - audio[:, 1])
        width_ratio = round(float(np.linalg.norm(side) / (np.linalg.norm(mid) + 1e-12)), 3)

        low_energy = round(0.5 * (float(spec_m.get("sub_20_60", 0.0)) + float(spec_m.get("bass_60_150", 0.0))), 2)
        high_energy = round(0.5 * (float(spec_m.get("presence_3k_6k", 0.0)) + float(spec_m.get("brilliance_6k_12k", 0.0))), 2)
        tonal_tilt = round(high_energy - low_energy, 2)

        codec_status = tr.qc.codec_check.status if tr.qc.codec_check is not None else "NOT_RUN"
        residual_lu = round(tr.qc.actual_lufs - tr.target_lufs, 2)

        raw_rows.append(
            {
                "track_number": tr.track_number,
                "title": tr.title,
                "target_lufs": tr.target_lufs,
                "intentional_loudness_offset_lu": tr.loudness_offset_lu,
                "actual_lufs": tr.qc.actual_lufs,
                "residual_loudness_deviation_lu": residual_lu,
                "short_term_p10_p90_spread_lu": round(loud_dist.short_term_p90_lufs - loud_dist.short_term_p10_lufs, 2),
                "plr_db": loud_dist.plr_db,
                "crest_factor_db": float(loud_m["crest_factor_db"]),
                "lra_lu": tr.qc.lra_lu,
                "transient_punch_db": trans.transient_punch_db,
                "transient_density_per_sec": trans.transient_density_per_sec,
                "spectrum_8band_rel_db": {k: round(float(spec_m.get(k, 0.0)), 2) for k in BROAD_8_BANDS},
                "low_end_rel_db": low_energy,
                "high_presence_rel_db": high_energy,
                "tonal_tilt_high_minus_low_db": tonal_tilt,
                "stereo_width_ratio": width_ratio,
                "phase_correlation_avg": tr.qc.phase_correlation_avg,
                "mono_sum_loss_db": tr.qc.mono_sum_loss_db,
                "codec_status": codec_status,
            }
        )

    n_tracks = len(raw_rows)
    album_spec_median = {
        b: round(float(np.median([r["spectrum_8band_rel_db"][b] for r in raw_rows])), 2) if raw_rows else 0.0
        for b in BROAD_8_BANDS
    }

    stats = {
        "track_count": n_tracks,
        "actual_lufs": _series_stats([r["actual_lufs"] for r in raw_rows]),
        "residual_loudness_deviation_lu": _series_stats([r["residual_loudness_deviation_lu"] for r in raw_rows]),
        "crest_factor_db": _series_stats([r["crest_factor_db"] for r in raw_rows]),
        "lra_lu": _series_stats([r["lra_lu"] for r in raw_rows]),
        "transient_punch_db": _series_stats([r["transient_punch_db"] for r in raw_rows]),
        "low_end_rel_db": _series_stats([r["low_end_rel_db"] for r in raw_rows]),
        "tonal_tilt_db": _series_stats([r["tonal_tilt_high_minus_low_db"] for r in raw_rows]),
        "stereo_width_ratio": _series_stats([r["stereo_width_ratio"] for r in raw_rows]),
        "mono_sum_loss_db": _series_stats([r["mono_sum_loss_db"] for r in raw_rows]),
        "album_median_8band_rel_db": album_spec_median,
        "codec_status_counts": {
            st: sum(1 for r in raw_rows if r["codec_status"] == st)
            for st in ("PASS", "WARN", "SKIPPED", "NOT_RUN")
        },
    }

    med_crest = stats["crest_factor_db"]["median"]
    mad_crest = max(1.0, stats["crest_factor_db"]["mad"])
    med_lra = stats["lra_lu"]["median"]
    med_punch = stats["transient_punch_db"]["median"]
    med_low = stats["low_end_rel_db"]["median"]
    mad_low = max(1.0, stats["low_end_rel_db"]["mad"])
    med_tilt = stats["tonal_tilt_db"]["median"]
    mad_tilt = max(1.2, stats["tonal_tilt_db"]["mad"])
    med_width = stats["stereo_width_ratio"]["median"]

    per_track_cohesion: list[dict[str, Any]] = []
    consistency_findings: list[dict[str, Any]] = []
    suggested_actions: list[str] = []

    for r in raw_rows:
        tnum = r["track_number"]
        title = r["title"]
        rel_8band = {
            b: round(r["spectrum_8band_rel_db"][b] - album_spec_median[b], 2)
            for b in BROAD_8_BANDS
        }
        crest_diff = round(r["crest_factor_db"] - med_crest, 2)
        lra_diff = round(r["lra_lu"] - med_lra, 2)
        punch_diff = round(r["transient_punch_db"] - med_punch, 2)
        low_diff = round(r["low_end_rel_db"] - med_low, 2)
        tilt_diff = round(r["tonal_tilt_high_minus_low_db"] - med_tilt, 2)
        width_diff = round(r["stereo_width_ratio"] - med_width, 3)

        flags: list[str] = []

        # 1. Unintentional loudness deviation (explicitly respects intentional `loudness_offset_lu`!)
        if abs(r["residual_loudness_deviation_lu"]) > 0.85:
            flags.append("unintentional_loudness_deviation")
            consistency_findings.append(
                {
                    "track_number": tnum,
                    "title": title,
                    "type": "unintentional_loudness_deviation",
                    "severity": "moderate" if abs(r["residual_loudness_deviation_lu"]) > 1.5 else "advisory",
                    "detail": (
                        f"Track {tnum:02d} ('{title}') missed its offset-adjusted target {r['target_lufs']:.2f} LUFS "
                        f"(offset {r['intentional_loudness_offset_lu']:+.2f} LU) by {r['residual_loudness_deviation_lu']:+.2f} LU."
                    ),
                }
            )
            suggested_actions.append(
                f"Track {tnum:02d} ('{title}'): inspect crest/sub-bass headroom or adjust track recipe to align within +/-0.8 LU of {r['target_lufs']:.1f} LUFS."
            )

        # 2. Tonal tilt / low-end outlier (only when >= 2 tracks; higher confidence when >= 3 tracks)
        if n_tracks >= 2:
            low_thresh = max(3.5, 3.0 * mad_low) if n_tracks >= 3 else 4.5
            tilt_thresh = max(4.5, 3.0 * mad_tilt) if n_tracks >= 3 else 6.0
            if abs(low_diff) >= low_thresh:
                flags.append("low_end_tonal_outlier")
                direction = "heavier" if low_diff > 0 else "leaner"
                consistency_findings.append(
                    {
                        "track_number": tnum,
                        "title": title,
                        "type": "low_end_tonal_outlier",
                        "severity": "advisory",
                        "detail": (
                            f"Track {tnum:02d} ('{title}') low-end balance is {low_diff:+.2f} dB ({direction}) "
                            "relative to album median; verify transition continuity."
                        ),
                    }
                )
                suggested_actions.append(
                    f"Track {tnum:02d} ('{title}'): review 20-150 Hz EQ shelf/bell (+/-1-2 dB) if low-end shift is unintentional."
                )
            elif abs(tilt_diff) >= tilt_thresh:
                flags.append("brightness_tilt_outlier")
                direction = "brighter" if tilt_diff > 0 else "darker"
                consistency_findings.append(
                    {
                        "track_number": tnum,
                        "title": title,
                        "type": "brightness_tilt_outlier",
                        "severity": "advisory",
                        "detail": (
                            f"Track {tnum:02d} ('{title}') spectral tilt is {tilt_diff:+.2f} dB ({direction}) "
                            "relative to album median."
                        ),
                    }
                )
                suggested_actions.append(
                    f"Track {tnum:02d} ('{title}'): check high-mid/air balance relative to neighboring album tracks."
                )

            # 3. Crest / dynamics outlier (ignore gentle acoustic ballads that intentionally carry negative loudness offset)
            crest_thresh = max(3.8, 3.0 * mad_crest) if n_tracks >= 3 else 4.5
            if abs(crest_diff) >= crest_thresh and abs(r["intentional_loudness_offset_lu"]) < 1.5:
                flags.append("dynamics_crest_outlier")
                consistency_findings.append(
                    {
                        "track_number": tnum,
                        "title": title,
                        "type": "dynamics_crest_outlier",
                        "severity": "advisory",
                        "detail": (
                            f"Track {tnum:02d} ('{title}') crest factor ({r['crest_factor_db']:.1f} dB) differs by "
                            f"{crest_diff:+.2f} dB from album median ({med_crest:.1f} dB)."
                        ),
                    }
                )
                suggested_actions.append(
                    f"Track {tnum:02d} ('{title}'): compare punch and bus compression/limiter density against adjacent tracks."
                )

            # 4. Stereo width outlier
            if abs(width_diff) >= 0.35:
                flags.append("stereo_width_outlier")
                consistency_findings.append(
                    {
                        "track_number": tnum,
                        "title": title,
                        "type": "stereo_width_outlier",
                        "severity": "info",
                        "detail": (
                            f"Track {tnum:02d} ('{title}') stereo width ratio ({r['stereo_width_ratio']:.2f}) differs by "
                            f"{width_diff:+.2f} from album median ({med_width:.2f})."
                        ),
                    }
                )

        # 5. Mono compatibility & codec safety per track
        if r["mono_sum_loss_db"] < -3.0:
            flags.append("mono_compatibility_warning")
            consistency_findings.append(
                {
                    "track_number": tnum,
                    "title": title,
                    "type": "mono_compatibility_warning",
                    "severity": "moderate",
                    "detail": f"Track {tnum:02d} ('{title}') mono sum loss is {r['mono_sum_loss_db']:+.2f} dB.",
                }
            )
            suggested_actions.append(f"Track {tnum:02d} ('{title}'): enable `dynamic_stereo` or `imager` mono protection.")

        if r["codec_status"] == "WARN":
            flags.append("codec_peak_warning")
            consistency_findings.append(
                {
                    "track_number": tnum,
                    "title": title,
                    "type": "codec_peak_warning",
                    "severity": "moderate",
                    "detail": f"Track {tnum:02d} ('{title}') reported AAC/MP3 post-codec peak overshoot.",
                }
            )

        per_track_cohesion.append(
            {
                **r,
                "tonal_delta_vs_album_8band_db": rel_8band,
                "low_end_delta_vs_album_db": low_diff,
                "tonal_tilt_delta_vs_album_db": tilt_diff,
                "crest_delta_vs_album_db": crest_diff,
                "lra_delta_vs_album_lu": lra_diff,
                "transient_punch_delta_vs_album_db": punch_diff,
                "stereo_width_delta_vs_album": width_diff,
                "outlier_flags": flags,
            }
        )

    conf = round(min(0.90, 0.45 + 0.08 * n_tracks), 2) if n_tracks >= 2 else 0.35
    limitations = [
        "Album cohesion analysis is diagnostic and advisory; tracks are never automatically forced to identical EQ, dynamics, or loudness.",
        "Intentional per-track `loudness_offset_lu` values in `album.yaml` are honored as musical sequencing choices.",
    ]
    if n_tracks < 3:
        limitations.append("Fewer than 3 tracks present; statistical median/MAD outlier confidence is limited.")

    return {
        "mode": "diagnostic_advisory",
        "album_statistics": stats,
        "intentional_offsets_lu": {
            f"{tr.track_number:02d}_{tr.title}": tr.loudness_offset_lu for tr in tracks
        },
        "per_track_cohesion": per_track_cohesion,
        "consistency_findings": consistency_findings,
        "outlier_track_numbers": [r["track_number"] for r in per_track_cohesion if r["outlier_flags"]],
        "suggested_corrective_actions": suggested_actions,
        "confidence": conf,
        "limitations": limitations,
    }


def run_batch_mastering(
    folder_or_manifest: str | Path,
    output_dir: str | Path | None = None,
    prefer_vst3: bool = True,
    export_dry_ab: bool = False,
    export_plots: bool = False,
) -> BatchAlbumResult:
    """Master an album folder defined by album.yaml with loudness alignment, fades, metadata, .cue, and cohesion QC."""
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
                loudness_offset_lu=entry.loudness_offset_lu,
                qc=qc,
            )
        )

    cue_path = generate_cue_sheet(manifest, track_results, out_dir / f"{_safe_filename(manifest.title)}.cue")
    cohesion = analyze_album_cohesion(manifest, track_results)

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
                "loudness_offset_lu": tr.loudness_offset_lu,
                "actual_lufs": tr.qc.actual_lufs,
                "actual_true_peak_dbtp": tr.qc.actual_true_peak_dbtp,
                "status": tr.qc.status,
                "output_file": str(tr.output_path.resolve()),
            }
            for tr in track_results
        ],
        "cohesion": cohesion,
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
        cohesion=cohesion,
    )

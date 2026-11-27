# Changelog

All notable changes to AI Master Studio are documented in this file.

## [Unreleased]
### Added
- Phase 1 foundation: project layout, `pyproject.toml`, `AGENTS.md`, living `docs/`, and frozen `analysis.v1` / `recipe.v1` / `qc_delta.v1` Pydantic v2 schemas.
- Guardrail sanitizer (`guardrails/sanitizer.py`) with Markdown fence stripping, trailing-comma tolerance, safe parameter clamping, and forced final-limiter validation.
- Runnable PySide6 dark-studio desktop UI (`ui/main_window.py`) matching the 5-row wireframe with drag-and-drop, `Paste JSON`, 3-tab center view, inline error banner, and `QProcess` worker wiring.
- Phase 2 built-in offline mastering loop: `soundfile`/`scipy` I/O, ITU-R BS.1770 K-weighted LUFS + 4x FIR True-Peak analyzer, 6-stage `float64` DSP chain, session folder export, and post-master QC delta generation.
- Phase 3 scaffolding: `BaseProcessor` protocol, `VST3Adapter` (`pedalboard`), `plugins_registry.json`, and `inspect-vst3` / `test-plugins` CLI commands.
- Verified end-to-end VST3 parameter mappings for `FreeEQ8.vst3` and `Versatile Compressor.vst3` in `config/plugins_registry.json`, parallel dry/wet mix support in `VST3Adapter`, 5-second WAV fixture (`tests/fixtures/test_mix_5s.wav`), and integration test (`tests/test_vst3_integration.py`).
- Phase 4 AAC/MP3 codec clipping check (`workflow/codec_sim.py`): FFmpeg AAC 256k & MP3 320k round-trip True-Peak verification in `build_qc_report`, `CodecCheckResult` schema in `qc_delta.v1`, `AAC/MP3 Codec Check: PASS/WARN` banner in the UI QC Report tab, and unit tests (`tests/test_codec_sim.py`).
- Phase 4 loudness-matched dry A/B export (`workflow/ab_match.py`): writes a `-14 LUFS` (or recipe target LUFS) loudness-matched dry WAV alongside the master when `Export Loudness-Matched Dry` is checked in Row 4 of the UI or `--export-dry-ab` is passed to the CLI/worker, with tests (`tests/test_ab_match.py`).
- Embedded strict-valid `recipe.v1` JSON skeleton and allowed enum values into `build_ai_prompt()` (`metering/analyzer.py`) so external AI chats pass Pydantic validation on Pass 1 with zero retries, verified by unit test in `tests/test_pipeline.py`.
- Phase 4 reference-track spectral matching (`workflow/ref_match.py`): computes loudness-invariant 8-band `ref - mix` spectral delta into `target_context.reference_delta_db` via `analyze --ref <ref.wav>` (CLI & worker) and an optional Reference WAV picker in Row 1 of the UI, with tests (`tests/test_ref_match.py`).
- Phase 4 static QC plots (`workflow/plots.py`): exports dark-theme `spectrum_compare.png`, `lufs_timeline.png`, and `goniometer.png` into the session output folder via `--plots` (CLI/worker) or the Row 4 `Export QC Plots` checkbox in the UI, with `matplotlib` added under `[project.optional-dependencies].plots` in `pyproject.toml` and tests (`tests/test_plots.py`).
- Phase 4 batch/album mastering & release metadata (`mastercli batch <folder/>`, `workflow/batch.py`, `workflow/metadata.py`, `schemas/album.py`): supports `album.yaml` manifests for sequenced loudness alignment, head/tail fades, WAV-BWF (`bext`) + ID3v2 / FLAC Vorbis ISRC metadata embedding via `mutagen`, CD-Text `.cue` sheet generation, and `album_qc_summary.json`, with tests (`tests/test_batch.py`).

## [Unreleased] — DSP upgrade candidate
- Added precision loudness metering and upgraded core processors.
- Added optional de-esser, clipper, multiband compressor, resonance suppression, transient shaper, upward compressor, exciter, coordinated low-end control, spectral balancing and dynamic stereo.
- Added stage reports, explicit VST3 fallback and post-resampling peak protection.
- Full repository, GUI and native VST3 validation pending.

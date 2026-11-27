# System Architecture

## Two-Process Isolation Model
- **Process A — PySide6 Desktop UI (`src/mastercli/ui/main_window.py`)**:
  - Handles file selection, drag-and-drop, clipboard copy/paste, Pydantic validation preview, and QC display.
  - **Never** loads VST3 plugins directly.
- **Process B — Subprocess Worker (`src/mastercli/core/worker.py`)**:
  - Invoked via `QProcess` (or directly via `mastercli` CLI).
  - Streams newline-delimited JSON progress events to `stdout`: `{"event": "progress", "stage": "bus_comp", "pct": 50}`.
  - Exits cleanly after rendering `final.wav` and `qc_report.json`, releasing all C++/VST3 memory.

## Serial 6-Stage Mastering Chain (`core/engine.py`)
1. `pre_stage` — Gain trim, DC offset removal, 20-30 Hz high-pass filter.
2. `eq` — Corrective/tonal EQ (minimum-phase or linear-phase, Stereo or Mid/Side).
3. `bus_comp` — Gentle bus glue compression with sidechain HPF and parallel `mix`.
4. `saturation` — 2x/4x oversampled harmonic saturation (`tape`, `tube`, `soft_clip`).
5. `imager` — Linkwitz-Riley mono-maker below `mono_below_hz` + mid/high stereo width.
6. `limiter` — Look-ahead 4x oversampled True-Peak limiter (**always runs last**).

## Inter-Stage Safety Rules
- Internal audio buffer is stereo `float64` shape `(num_samples, 2)`.
- Every stage output is checked for `NaN`/`Inf` and runaway peaks (`> +18 dBFS`).
- Processing is strictly serial to avoid uncompensated parallel latency comb filtering.

## Post-Master QC & Release Workflow (`src/mastercli/workflow/`)
- **AAC/MP3 Codec Simulation (`workflow/codec_sim.py`)**: Runs inside the worker's post-master QC step (`build_qc_report`) using FFmpeg to round-trip transcode the rendered master to AAC 256k and MP3 320k, measures 4x FIR post-codec True Peak (dBTP), and reports `PASS` (`<= 0.0 dBTP`), `WARN` (`> 0.0 dBTP`), or `SKIPPED` (if FFmpeg is not installed). The UI's QC Report tab displays this status banner (`AAC/MP3 Codec Check: PASS/WARN`) directly from the worker's JSON payload.
- **Loudness-Matched Dry A/B Export (`workflow/ab_match.py`)**: Triggered when the Row 4 `Export Loudness-Matched Dry` UI checkbox (or `--export-dry-ab` CLI/worker flag) is enabled. Scales the unprocessed dry mix to the recipe's target loudness (default `-14.0 LUFS`) and writes `<master_stem>_dry_matched.wav` alongside the rendered master for unbiased ear comparison.
- **Static QC Plots (`workflow/plots.py`)**: Triggered when the Row 4 `Export QC Plots` UI checkbox (or `--plots` CLI/worker flag) is enabled. Uses `matplotlib` (`Agg` backend, optional dependency `pip install -e .[plots]`) inside the worker subprocess to write three dark-theme PNG charts (`spectrum_compare.png`, `lufs_timeline.png`, `goniometer.png`) into the song's session output folder.
- **Batch / Album Mastering & Release Metadata (`workflow/batch.py`, `workflow/metadata.py`, `schemas/album.py`)**: Driven by `mastercli batch <folder/>` using a strict Pydantic `album.yaml` (`album.v1`) manifest. Performs sequenced per-track loudness alignment (`target_lufs + loudness_offset_lu`), applies album/track head and tail fades, embeds release metadata (WAV Broadcast Wave `bext` chunk + ID3v2 / FLAC Vorbis / MP3 ID3v2 including ISRC via `mutagen`), and generates a Red Book CD-Text `.cue` sheet alongside `album_qc_summary.json`.

## DSP upgrade candidate
`dsp/pro.py` contains shared envelopes, oversampling and band splitting; `dsp/core_upgrade.py` upgrades the six existing processors; `dsp/effects.py` provides optional built-in modules. The UI and worker protocol are unchanged. The final built-in limiter is mandatory and the exporter checks oversampled peak after resampling. Per-stage measurements are written to `.stages.json`.

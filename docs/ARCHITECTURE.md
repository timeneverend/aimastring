# System Architecture

## Two-Process Isolation Model
- **Process A — PySide6 Desktop UI (`src/mastercli/ui/main_window.py`)**:
  - Handles file selection, drag-and-drop, clipboard copy/paste, Pydantic validation preview, and QC display.
  - **Never** imports `pedalboard` or loads VST3 plugins directly.
  - Launches `mastercli.core.worker` via `QProcess` with the local `src/` path prepended to `PYTHONPATH` for deterministic package resolution.
- **Process B — Subprocess Worker (`src/mastercli/core/worker.py`)**:
  - Invoked via `QProcess` (or directly via `mastercli` CLI).
  - Streams newline-delimited JSON progress events to `stdout`: `{"event": "progress", "stage": "bus_comp", "pct": 50}`.
  - Exits cleanly after rendering `final.wav` and `qc_report.json`, releasing all C++/VST3 memory.

## Serial Mastering Chain & Optional Processors (`core/engine.py`, `dsp/`)
1. `pre_stage` — Gain trim, DC offset removal, 20–60 Hz high-pass filter.
2. `eq` — Corrective/tonal EQ (minimum-phase or delay-compensated linear-phase FIR, Stereo or Mid/Side, plus optional dynamic bell bands in minimum-phase mode).
3. `bus_comp` — Bus glue compression (`peak` or `rms` detector, soft knee, sidechain HPF, `max_gr_db`, parallel `mix`).
4. `saturation` — 2x/4x/8x oversampled harmonic saturation (`tape`, `tube`, `soft_clip`).
5. `imager` — Complementary Linkwitz-Riley mono-maker below `mono_below_hz` + mid/high stereo width + optional mono side-energy protection.
6. Optional evidence-driven processors (`dsp/effects.py`): `deesser`, `clipper`, `multiband`, `resonance`, `transient`, `upward_comp`, `exciter`, `low_end`, `spectral_balance`, `dynamic_stereo`.
7. `limiter` — Look-ahead 4x/8x oversampled True-Peak limiter (**always enforced last**).

## Inter-Stage Safety Rules
- Internal audio buffer is stereo `float64` shape `(num_samples, 2)`.
- Every stage output is checked for shape preservation, `NaN`/`Inf`, and runaway peaks (`> +18 dBFS`).
- If a VST3 stage fails initialization, crashes at runtime, alters buffer geometry, or outputs non-finite/runaway samples, the engine automatically falls back to the built-in `float64` processor and logs the fallback in `qc.processing_engines` and `qc.warnings`.
- Processing is strictly serial to avoid uncompensated parallel latency comb filtering.

## Closed-Loop Mastering Optimizer (`core/optimizer.py`)
`run_mastering_chain()` executes a bounded `Analyze -> Render -> Measure -> Evaluate -> Correct -> Verify` loop (`max_iterations = 5` by default; toggleable via `--no-optimize` / `--max-iterations` on CLI/worker):
1. **Upstream Preservation & Safe Caching**:
   - All active upstream (non-limiter) modules run deterministically from the original input mix (`float64`) with exact AI parameters and user-selected `bypass` states.
   - EQ, compression, saturation, stereo width, and optional artistic stages are **never** silently altered by the optimizer.
   - Because upstream processing is invariant across limiter/ceiling adjustments, the `float64` pre-limiter stem is safely reused in memory so every candidate originates cleanly from the original mix (never re-limiting an already limited file) without redundant full-track FIR/VST3 passes.
2. **Automatic Loudness Convergence & Dynamics Guardrails**:
   - Adjusts bounded `limiter.gain_offset_db` (`[-12.0, +6.0]` dB) to converge exported integrated loudness within `±0.15 LU` of `target_lufs`.
   - Enforces dynamics protection constraints (`max_gr_db` peak reduction budget, sustained 95th-percentile GR, crest-factor collapse limit, loudness-invariant 5ms/100ms transient punch retention, and LRA preservation).
   - If reaching `target_lufs` would violate dynamic transparency (or if the source is below `-70.0 LUFS` gating silence), optimization halts cleanly and reports `transparent_limit_reached = True` plus explicit `unresolved_issues` rather than crushing the audio.
3. **3-Stage True-Peak Protection & Atomic Export (`io/exporter.py`)**:
   - Verifies 4x/8x oversampled True Peak after DSP (`post_dsp_true_peak_dbtp`), after sample-rate conversion (`post_src_true_peak_dbtp`), and by re-loading the quantized/dithered file on disk (`exported_true_peak_dbtp`).
   - Applies quantization/TPDF-dither headroom compensation and micro-trimming before atomic promotion (`NamedTemporaryFile` -> `os.replace`) so previous valid outputs are preserved if any render fails and zero temporary candidate files remain.
4. **Codec-Aware Ceiling Optimization (`workflow/codec_sim.py`)**:
   - Once PCM loudness/peaks settle, runs FFmpeg AAC 256k and MP3 320k round-trip simulation.
   - If post-codec True Peak exceeds `0.0 dBTP`, conservatively lowers `effective_ceiling_dbtp` (`overshoot + 0.20 dB`, minimum `0.25 dB` step, down to `-3.0 dBTP`), re-renders from the pre-limiter stem, and re-verifies `PASS`. Degrades gracefully to `SKIPPED` if FFmpeg is unavailable.
5. **Technical Indicators & Pass 2 QC Feedback**:
   - Evaluates limiter GR, crest-factor delta, LRA delta, transient delta, stereo compatibility, clipping, finiteness, and 8-band spectral shifts as objective `TechnicalIndicator` items in `qc.dynamics_and_artifacts`.
   - `build_pass2_qc_prompt()` formats an engineering summary + previous `recipe.v1` + full `qc_delta.v1` JSON for the existing **Copy QC Delta for Pass 2** button without modifying any UI controls.

## Post-Master QC & Release Workflow (`src/mastercli/workflow/`)
- **AAC/MP3 Codec Simulation (`workflow/codec_sim.py`)**: Measures 4x FIR post-codec True Peak (`PASS`, `WARN`, or `SKIPPED`) for both standalone `verify` and closed-loop optimization, driving the UI QC Report banner.
- **Loudness-Matched Dry A/B Export (`workflow/ab_match.py`)**: Triggered by Row 4 `Export Loudness-Matched Dry` or `--export-dry-ab`; matches dry input loudness to the final optimized master WAV.
- **Static QC Plots (`workflow/plots.py`)**: Triggered by Row 4 `Export QC Plots` or `--plots`; writes dark-theme `spectrum_compare.png`, `lufs_timeline.png`, and `goniometer.png` into the session folder.
- **Batch / Album Mastering & Release Metadata (`workflow/batch.py`, `workflow/metadata.py`, `schemas/album.py`)**: Driven by `mastercli batch <folder/>` (`album.v1`), running closed-loop mastering per track with sequenced loudness offsets, fades, WAV BWF `bext` + ID3v2 / FLAC Vorbis ISRC tags, CD-Text `.cue`, and `album_qc_summary.json`.

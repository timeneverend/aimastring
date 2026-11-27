# System Architecture

## Two-Process Isolation & Crash Recovery Model
- **Process A — PySide6 Desktop UI (`src/mastercli/ui/main_window.py`)**:
  - Handles file selection, drag-and-drop, clipboard copy/paste, Pydantic validation preview, and QC display.
  - **Never** imports `pedalboard` or loads VST3 plugins directly.
  - Launches `mastercli.core.worker` via `QProcess` with local `src/` prepended to `PYTHONPATH`.
  - Distinguishes **native C++ VST3 crashes** (`QProcess.CrashExit`, POSIX signals `< 0`, or Windows NTSTATUS `>= 0x80000000`) from catchable Python JSON errors, automatically retrying `master` once with `--no-vst3 --vst3-crash-recovered` so mastering completes cleanly via built-in `float64` DSP and records `fallback_type: "native_crash"`.
- **Process B — Subprocess Worker (`src/mastercli/core/worker.py`)**:
  - Invoked via `QProcess` (or directly via `mastercli` CLI).
  - Streams newline-delimited JSON progress events to `stdout`: `{"event": "progress", "stage": "bus_comp", "pct": 50}`.
  - Exits cleanly after rendering `final.wav` and `qc_report.json`, releasing all C++/VST3 memory.

## Musical Intelligence & Metering Pipeline (`src/mastercli/metering/`)
1. **Source Fingerprinting & Deterministic Cache (`metering/cache.py`)**:
   - Computes streaming SHA-256 `SourceFingerprint` (`sha256`, `sample_rate_hz`, `channels`, `num_samples`, `duration_sec`, `analyzer_version`).
   - Bounded LRU `GLOBAL_ANALYSIS_CACHE` caches `AnalysisReport` strictly by `(analyzer_version, source_sha256, target_lufs, ceiling_dbtp, genre, ref_sha256)` and invalidates automatically on any content or target change.
2. **Advanced Spectral & Transient Intelligence (`metering/spectral.py`)**:
   - Single-pass Parseval-normalized Hann FFT/STFT (up to `32768` pts, bounded frame sampling on long files) producing ISO 31-band 1/3-octave RTA (explicitly marking bands above Nyquist or below clip resolution as `available=False` / `None`), 48-point smoothed curve, L/R & Mid/Side 8-band spectra, 5-band frequency-dependent cross-spectral correlation and mono loss, spectral centroid/roll-off/flux, and temporal-persistence-verified narrowband resonance indicators.
   - Computes gated loudness percentiles, PLR/PSR (`LoudnessDistribution`), frequency-dependent crest factors (`low_20_200`, `mid_200_3k`, `high_3k_20k`), and strictly scale-invariant 5ms/100ms transient punch & 10ms log-onset density (`TransientAnalysis`).
3. **Time-Segmented Musical Analysis & Source-Aligned Section QC (`metering/sections.py`)**:
   - Detects non-fragmented structural regions from loudness, 4-band spectral, stereo width, crest, and silence-boundary novelty on a `0.5 s` grid; keeps neutral labels (`Section A`, `Quiet region`, `High-energy region`) unless multi-factor confidence (`>= 0.65`) supports `probable_role`.
   - `evaluate_section_qc()` evaluates source and master on **identical source-aligned `[start_sec, end_sec]` time spans** (even across SRC such as `48 kHz -> 44.1 kHz`), attributing 100 Hz max-pooled limiter GR per section and flagging transient crunch, macro-contrast collapse, bass over-compression, HF harshness jumps, mono loss, or stereo narrowing.
4. **Diagnostics, Processor Selection Guidance & Feasibility (`metering/diagnostics.py`)**:
   - Generates evidence-backed findings across `low_end`, `midrange`, `high_frequency`, `dynamics`, and `stereo` domains (with `confidence`, `frequency_range_hz`, `time_ranges_sec`, `potential_risks`, and `better_in_mix`), maps them to all 16 supported `recipe.v1` modules with conflict protection, and estimates pre-render `MasteringFeasibility` (explicitly non-guaranteed).

## Serial Mastering Chain & Closed-Loop Optimizer (`core/engine.py`, `core/optimizer.py`, `dsp/`)
1. **Stages**: `pre_stage`, `eq` (minimum/linear phase + dynamic minimum-phase bells), `bus_comp`, `saturation`, `imager`, optional built-in modules (`deesser`, `clipper`, `multiband`, `resonance`, `transient`, `upward_comp`, `exciter`, `low_end`, `spectral_balance`, `dynamic_stereo`), and mandatory final `limiter`.
2. **Closed-Loop Safety Invariants**:
   - Upstream stages run deterministically from the original `float64` mix; EQ, compression, saturation, and stereo parameters are **never** silently altered.
   - **Hard Acceptance Gate**: Candidates violating finiteness, unexpected clipping, `requested_ceiling_dbtp + 0.02 dB`, or `max_gr_db` policy are marked `valid=False` and can **never** be chosen by weighted score. If zero valid candidates exist, promotion aborts and any pre-existing `output_wav` is preserved intact.
   - **3-Stage True-Peak & Independent Post-Promotion Verification (`io/exporter.py`, `core/optimizer.py`)**: Verifies True Peaks post-DSP, post-SRC, post-export, and again independently after atomic `os.replace` promotion (with rollback backup).
   - **Codec-Aware Ceiling Optimization (`workflow/codec_sim.py`)**: Distinguishes `PASS` (`codec_verified=True`), `WARN`, `SKIPPED`, and `NOT_RUN`; conservatively lowers `effective_ceiling_dbtp` when AAC 256k / MP3 320k peaks exceed `0.0 dBTP`.

## Release Workflows (`src/mastercli/workflow/`)
- **Reference Intelligence (`workflow/ref_match.py`)**: Computes 8-band & 31-band loudness-invariant deltas, dynamic/transient/stereo deltas, and matched high-energy / low-energy region comparisons with arrangement-similarity confidence.
- **Loudness-Matched Dry A/B (`workflow/ab_match.py`)** & **Static QC Plots (`workflow/plots.py`)**: Operate on the final verified master WAV.
- **Batch / Album Mastering & Cohesion (`workflow/batch.py`, `workflow/metadata.py`)**: Executes sequenced per-track mastering (`target_lufs + loudness_offset_lu`), embeds BWF `bext` + ID3v2 / Vorbis ISRC metadata, writes CD-Text `.cue`, and appends cross-track `cohesion` diagnostics to `album_qc_summary.json` (diagnostic/advisory mode; automatic cross-track EQ/dynamics forcing is intentionally deferred).

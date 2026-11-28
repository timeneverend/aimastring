# System Architecture

## Two-Process Isolation & Crash Recovery Model
- **Process A — PySide6 Desktop UI (`src/mastercli/ui/main_window.py`)**:
  - Preserves the exact 5-row dark-studio UI layout, controls, and manual AI chat workflow.
  - **Never** imports `pedalboard` or loads VST3 plugins directly.
  - Launches `mastercli.core.worker` via `QProcess` with local `src/` prepended to `PYTHONPATH`.
  - Distinguishes **native C++ VST3 crashes** (`QProcess.CrashExit`, POSIX signals `< 0`, or Windows NTSTATUS `>= 0x80000000`) from catchable Python JSON errors, automatically retrying `master` once with `--no-vst3 --vst3-crash-recovered` (`fallback_type: "native_crash"`).
- **Process B — Subprocess Worker (`src/mastercli/core/worker.py`)**:
  - Invoked via `QProcess` (or directly via `mastercli` CLI).
  - Streams newline-delimited JSON progress events to `stdout` and writes verified audio, `.qc.json`, `.recipe.json`, `.stages.json`, and `.passport.json` sidecars.

## Physical, Musical & Psychoacoustic Metering Pipeline (`src/mastercli/metering/`)
1. **Source Fingerprinting & Deterministic Cache (`metering/cache.py`)**:
   - Streaming SHA-256 `SourceFingerprint` (`analyzer_version = "intelligence.v3"`) and bounded LRU `GLOBAL_ANALYSIS_CACHE` keyed by `(analyzer_version, source_sha256, target_lufs, ceiling_dbtp, genre, ref_sha256)`.
2. **Independently Cross-Validated Precision Metering (`metering/precision.py`, `metering/validation.py`)**:
   - Arbitrary-sample-rate analytical K-weighting (De Man parameterization), `400 ms` momentary (`100 ms` hop), `3.0 s` short-term & EBU Tech 3342 LRA (`100 ms` / `10 Hz` hop with `-70 LUFS` absolute and `-10 LU` / `-20 LU` relative gates), and chunked Kaiser polyphase inter-sample True-Peak detection.
3. **Physical Spectral & Transient Intelligence (`metering/spectral.py`)**:
   - Parseval-normalized Hann FFT/STFT producing ISO 31-band 1/3-octave RTA (`available=False` / `None` above Nyquist), L/R & Mid/Side 8-band spectra, 5-band phase correlation & mono loss, spectral centroid/roll-off/flux, persistent narrowband resonances, `LoudnessDistribution` (PLR, PSR, percentiles), and scale-invariant `TransientAnalysis`.
4. **Deterministic Psychoacoustic, Masking, Perceptual Dynamics & Fatigue Engine (`metering/psychoacoustic.py`)**:
   - **Psychoacoustics**: 24 Glasberg-Moore (1990) ERB gammatone-magnitude bands, Traunmueller Bark macro regions, uncalibrated Terhardt outer/middle-ear relative sensitivity weighting (`calibrated_spl_available=False`), level-adaptive asymmetric Bark spreading excitation, simultaneous masking thresholds, and loudness-dependent tonal interpretation.
   - **Auditory Masking**: Evaluates upward bass-to-low-mid spread, persistent low-mid concentration, midrange competition, upper-mid shadowing of air, temporal co-activation overlap, and climax congestion—explicitly distinguishing possible masking from intentional dense musical arrangement.
   - **Perceptual Dynamics**: Evaluates 2ms/5ms transient snap, onset attack-to-sustain ratio, 4-band transient-to-sustain, 50ms/400ms/3s temporal contrast, flat-top limiting density, low-triggered high-mid pumping modulation, and strictly scale-invariant punch.
   - **Experimental Fatigue Risk Factors**: Reports individual mechanism-level risk contributors (`experimental=True`, genre/reference aware, zero universal fatigue score).
5. **Time-Segmented Musical Analysis & Diagnostics (`metering/sections.py`, `metering/diagnostics.py`)**:
   - Non-fragmented structural novelty segmentation, source-aligned post-master `section_qc` across SRC, 16-module processor selection guidance, and non-guaranteed pre-render `MasteringFeasibility`.

## Validated DSP Engine, Oversampling & Multi-Objective Optimizer (`dsp/`, `core/`, `benchmark/`)
1. **Precision Linear-Phase Polyphase Oversampling (`dsp/oversampling.py`)**:
   - Odd-length symmetric Kaiser (`beta=9.0`, `half_len_1x=64`) FIR (`< 0.002 dB` passband droop at `20 kHz @ 44.1 kHz`, `> 85 dB` stopband attenuation, `0` net sample latency) with overlap-save chunking (`DEFAULT_CHUNK_FRAMES_1X = 262144`) so long tracks maintain bounded RAM.
2. **Upgraded Built-In `float64` Processors (`dsp/pro.py`, `dsp/core_upgrade.py`, `dsp/effects.py`)**:
   - Composite analytical DFT Type-I FIR linear-phase EQ, causal 1.5 ms peak-hold ripple-free compressor detector, zero-phase 5 Hz dynamic DC-blocked tube saturation, zero-phase LR4 complementary crossovers (`low + high == x`), 75%-overlap WOLA STFT spectral resonance suppressor, and chunked lookahead True-Peak limiter.
   - Audited continuously by `src/mastercli/benchmark/` (`mastercli benchmark --extended --ffmpeg`).
3. **Closed-Loop Technical & Optional Constrained Perceptual Optimizer (`core/optimizer.py`)**:
   - **Default Mode**: Optimizes only final limiter gain trim and codec-safe ceiling headroom; never alters upstream artistic parameters.
   - **Opt-in Authorized Perceptual Mode (`recipe.perceptual_optimization`)**: Evaluates bounded variations only on active (`bypass=False`) explicitly authorized parameters using a serialized **stage-prefix cache** (automatically invalidating downstream cached audio whenever an upstream stage changes), enforces hard safety gates first, evaluates a 5-axis **Pareto frontier** (`loudness_error_lu`, `transient_loss_db`, `masking_crowding_db`, `glare_and_limiting_strain_db`, `section_contrast_loss_lu`—no arbitrary single sound-quality score), and retains baseline honestly whenever no candidate achieves a supported improvement.
   - Writes reproducible `MasteringPassport` (`<master>.passport.json` and `qc.quality_passport`).

## Release & Evaluation Workflows (`src/mastercli/workflow/`)
- **Perceptual Reference Intelligence (`workflow/ref_match.py`)**: Physical 8/31-band + 24-band ERB deltas, masking/perceptual-dynamics deltas, matched high/low-energy region comparisons, and measurable-vs-artistic guidance.
- **Loudness-Matched Candidate Comparison (`workflow/ab_match.py`)**: Cross-correlation latency alignment, peak-safe common-LUFS matching (never modifying the delivery master WAV), and companion `_ab_comparison.json` diagnostics.
- **Controlled Local Listening Tests (`workflow/listening_test.py`)**: Seeded blind multi-stimulus (`impairment_preference` with optional hidden reference) and `abx` discrimination packs (`mastercli listening-test`) with sealed keys and exact binomial $p$-value response scoring.
- **Album Mastering & Cohesion (`workflow/batch.py`, `workflow/metadata.py`)**: Sequenced loudness alignment respecting `loudness_offset_lu`, BWF `bext`/ID3/Vorbis ISRC embedding, CD-Text `.cue`, and `album_qc_summary.json`.
- **Vocal Intelligence & Optional Aligned-Stem Mastering (`metering/vocal_intelligence.py`, `dsp/vocal.py`, `workflow/stem_processing.py`)**: 8-region vocal spectral analysis (`stereo_proxy` vs `isolated_vocal` / `supplied_vocal_stem`), bypass-by-default vocal enhancement modules (`vocal_leveler`, `expander`, `vocal_presence`, `plosive_control`, `breath_control`), and `mastercli stems` aligned-stem summation + optional vocal-triggered dynamic EQ.
- **Isolated-Vocal Production & Restoration (`dsp/restoration.py`, `dsp/vocal_production.py`, `metering/pitch.py`, `workflow/vocal_production.py`)**: Separate `vocal_recipe.v1` pipeline (restoration -> optional pitch correction -> tonal/dynamics -> ducked parallel sends -> headroom-preserving atomic export + `.vocal_qc.json`) via `mastercli vocal-analyze` and `mastercli vocal-produce`.

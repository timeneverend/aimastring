# Master Plan — AI Master Studio

## Phase 1 — Foundation, Contracts & Runnable UI Skeleton (v0.1) — Implemented
- [x] Project layout, `pyproject.toml`, `AGENTS.md`, `config/`, and `docs/`.
- [x] Frozen Pydantic v2 schemas: `analysis.v1`, `recipe.v1`, `qc_delta.v1`.
- [x] Guardrail sanitizer: Markdown fence stripping, strict key check, parameter clamping, forced final limiter.
- [x] Dark-studio PySide6 desktop window matching the 5-row wireframe with `QProcess` worker hookup.

## Phase 2 — Metering Engine & Built-In Mastering Loop (v0.2) — Implemented
- [x] Lossless `float64` WAV I/O, sample rate conversion, and 16-bit TPDF dithering.
- [x] ITU-R BS.1770 K-weighted loudness, True Peak, stereo/mono checks, 8-band spectrum, and pre-flight diagnostics.
- [x] 6-stage built-in `float64` DSP chain (`pre_stage`, `eq`, `bus_comp`, `saturation`, `imager`, `limiter`).
- [x] Timestamped session folders, QC report, and `Copy QC Delta` for Pass 2.

## Phase 3 — Open-Source VST3 Integration (v0.3) — Implemented
- [x] `BaseProcessor` protocol, `VST3Adapter` (`pedalboard`), `plugins_registry.json`, and `inspect-vst3` / `test-plugins` CLI commands.
- [x] Verified `vst_key` mappings for **FreeEQ8** and **Versatile Compressor** in `config/plugins_registry.json`.
- [x] End-to-end VST3 rendering parity and `-1.0 dBTP` ceiling compliance (`tests/test_vst3_integration.py`).

## Phase 4 — Release Workflow & Polish (v1.0+) — Implemented
- [x] FFmpeg AAC-256k / MP3-320k round-trip post-codec True-Peak check inside `verify` / `build_qc_report` and UI QC Report banner.
- [x] Loudness-matched dry A/B export toggle wired to UI checkbox.
- [x] Optional reference-track FFT delta in `analyze --ref <ref.wav>`.
- [x] Optional static QC plots (`spectrum_compare.png`, `lufs_timeline.png`, `goniometer.png`) via `matplotlib`.
- [x] Batch/album mastering (`mastercli batch`) with head/tail fades and ISRC / ID3 / CD-Text `.cue` embedding.

## Phase 5 — Pro DSP & Self-Correcting Closed-Loop Mastering (v1.1) — Implemented
- [x] Upgraded 6-stage core processors and 10 optional built-in mastering processors (`dsp/effects.py`, `schemas/effects.py`).
- [x] Closed-loop mastering optimizer (`core/optimizer.py`) with hard safety acceptance gating, bounded loudness convergence, 3-stage True-Peak protection, and FFmpeg AAC/MP3 codec-overshoot ceiling auto-correction.
- [x] Native VST3 crash recovery (`fallback_type`: `"python_exception"` vs `"native_crash"` vs `"init_error"`).

## Phase 6 — Musical Intelligence, Section-Aware Diagnostics & Album Cohesion (v1.2) — Implemented
- [x] Advanced Spectral Intelligence (`metering/spectral.py`), Time-Segmented Musical Analysis & Source-Aligned Section QC (`metering/sections.py`), Diagnostics & 16-Module Guidance (`metering/diagnostics.py`), SHA-256 Analysis Cache (`metering/cache.py`), and Album Cohesion (`workflow/batch.py`).

## Phase 7 — Psychoacoustic Intelligence, Perceptual Optimization & DSP Validation (v1.3) — Implemented
- [x] **Independently Cross-Checked Metering & Precision Polyphase Oversampling (`metering/precision.py`, `metering/validation.py`, `dsp/oversampling.py`)**:
  - Upgraded short-term loudness & EBU Tech 3342 LRA step to `100 ms` (`10 Hz`), verified against analytical ITU-R BS.1770-5 / Tech 3341 / Tech 3342 vectors plus `pyloudnorm` and FFmpeg `ebur128` (`<= 0.11 LU` max integrated error, `0.00 LU` LRA error vs FFmpeg, `<= 0.001 dB` True-Peak error).
  - Replaced default `resample_poly` (`-1.57 dB` droop at 20 kHz @ 44.1 kHz) with zero-latency Kaiser `beta=9.0` polyphase FIR (`< 0.002 dB` droop at 20 kHz @ 44.1 kHz, `> 85 dB` stopband attenuation, overlap-save memory-bounded chunking).
- [x] **Built-in DSP Quality Audit & Defect Corrections (`dsp/pro.py`, `dsp/core_upgrade.py`, `dsp/effects.py`)**:
  - Fixed `tube` saturation dynamic DC offset leak into silent sections via zero-phase 5 Hz DC blocker.
  - Fixed linear-phase EQ low-frequency high-Q attenuation (`-3.75 dB` -> `< 0.15 dB` error at 40 Hz Q=4 @ 96 kHz) via composite analytical DFT Type-I FIR synthesis.
  - Fixed peak compressor sinusoidal zero-crossing ripple (`+0.72 dB` -> `< 0.05 dB` steady-state error) via causal 1.5 ms peak-hold envelope and accelerated `smooth()`.
- [x] **Professional DSP Benchmark Suite (`benchmark/`, `mastercli benchmark`)**: 14 deterministic signal generators, THD+N/IMD/alias/phase/group-delay/latency/CPU/RAM measurements, and machine-readable `benchmark.v1` JSON reports (`quick` vs `extended`).
- [x] **Psychoacoustics, Auditory Masking, Perceptual Dynamics & Experimental Fatigue (`metering/psychoacoustic.py`)**: 24-band ERB + Bark critical-band excitation, simultaneous masking margins, arrangement-aware masking findings, loudness-invariant perceptual dynamics, and experimental multi-factor fatigue indicators (no arbitrary universal score).
- [x] **Perceptual Reference Matching, Sample-Aligned Peak-Safe A/B & Local Listening Tests (`workflow/ref_match.py`, `workflow/ab_match.py`, `workflow/listening_test.py`)**: ERB/masking/dynamics reference deltas, read-only peak-safe common-loudness candidate comparison, and local blind ABX / BS.1116-inspired preference packs (`mastercli listening-test`).
- [x] **Constrained Pareto Perceptual Optimizer, AI Prompt Upgrade & Mastering Quality Passport (`core/optimizer.py`, `metering/analyzer.py`, `schemas/qc.py`)**: Opt-in `perceptual_optimization` with stage-prefix cache invalidation and 5-axis Pareto selection (preserving baseline when no candidate improves), compact privacy-redacted Pass 1/2 prompts, and `.passport.json` (`passport.v1`) mastering records.

## Status Classification Summary
- **Implemented & Regression-Tested**: Full 16-module `float64` DSP chain, precision oversampling, closed-loop loudness/True-Peak/codec optimizer, constrained Pareto perceptual candidate search, physical + ERB/Bark psychoacoustic analysis, section QC, album cohesion, Mastering Quality Passport, DSP benchmark CLI, and local blind listening-test pack generator.
- **Independently Cross-Validated (Not Formally Certified)**: Loudness, gating, LRA, and inter-sample True-Peak metering cross-validated against analytical ITU-R BS.1770-5 / EBU Tech 3341 & 3342 vectors, `pyloudnorm`, and FFmpeg `ebur128` on mono/stereo signals (`44.1 / 48 / 96 kHz`). Multichannel surround (`5.1+`) and formal third-party broadcast lab certification are not claimed.
- **Experimental**: Multi-factor listening fatigue risk indicators (`listening_fatigue.experimental = True`) and stereo-mix simultaneous masking margins (uncalibrated relative perceptual models without room SPL calibration or isolated mix stems).
- **Intentionally Deferred**:
  - [ ] **Automatic Cross-Track Artistic EQ/Dynamics Normalization**: Album cohesion remains diagnostic/advisory so intentional track-to-track character is never silently overwritten.
  - [ ] **Time-Varying Section Parameter Automation (`automation.v1`)**: Section-aware diagnostics currently guide dynamic processors (`dynamic_db` EQ, `deesser`, `multiband`, `dynamic_stereo`) rather than time-keyframed parameter envelopes.
  - [ ] **Verified VST3 Parameter Maps for `Airwindows Consolidated.vst3` & `LSP Limiter Stereo.vst3`**: Cleanly use upgraded built-in oversampled saturation and built-in True-Peak limiter.

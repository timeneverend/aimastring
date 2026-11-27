# Master Plan — AI Master Studio

## Phase 1 — Foundation, Contracts & Runnable UI Skeleton (v0.1) — Implemented
- [x] Project layout, `pyproject.toml`, `AGENTS.md`, `config/`, and `docs/`.
- [x] Frozen Pydantic v2 schemas: `analysis.v1`, `recipe.v1`, `qc_delta.v1`.
- [x] Guardrail sanitizer: Markdown fence stripping, strict key check, parameter clamping, forced final limiter.
- [x] Dark-studio PySide6 desktop window matching the 5-row wireframe with `QProcess` worker hookup.

## Phase 2 — Metering Engine & Built-In Mastering Loop (v0.2) — Implemented
- [x] Lossless `float64` WAV I/O, sample rate conversion, and 16-bit TPDF dithering.
- [x] ITU-R BS.1770 K-weighted loudness (Integrated, Short-Term, Momentary, LRA), 4x FIR True Peak, stereo/mono checks, 8-band spectrum, and pre-flight diagnostics.
- [x] 6-stage built-in `float64` DSP chain (`pre_stage`, `eq`, `bus_comp`, `saturation`, `imager`, `limiter`).
- [x] Timestamped session folders (`outputs/<song>_vN/`), QC report, and `Copy QC Delta` for Pass 2.

## Phase 3 — Open-Source VST3 Integration (v0.3) — Implemented
- [x] `BaseProcessor` protocol, `VST3Adapter` (`pedalboard`), `plugins_registry.json`, and `inspect-vst3` / `test-plugins` CLI commands.
- [x] Run `mastercli inspect-vst3` on local machine for **FreeEQ8** and **Versatile Compressor** and lock verified `vst_key` mappings in `config/plugins_registry.json`.
- [x] Verify end-to-end VST3 rendering parity and `-1.0 dBTP` ceiling compliance (`tests/test_vst3_integration.py`).

## Phase 4 — Release Workflow & Polish (v1.0+) — Implemented
- [x] FFmpeg AAC-256k / MP3-320k round-trip post-codec True-Peak check inside `verify` / `build_qc_report` and UI QC Report banner.
- [x] Loudness-matched dry A/B export toggle wired to UI checkbox.
- [x] Optional reference-track FFT delta in `analyze --ref <ref.wav>`.
- [x] Optional static QC plots (`spectrum_compare.png`, `lufs_timeline.png`, `goniometer.png`) via `matplotlib`.
- [x] Batch/album mastering (`mastercli batch`) with head/tail fades and ISRC / ID3 / CD-Text `.cue` embedding.

## Phase 5 — Pro DSP & Self-Correcting Closed-Loop Mastering (v1.1) — Implemented
- [x] Precision BS.1770 loudness metering (`metering/precision.py`), upgraded 6-stage core processors (`dsp/core_upgrade.py`, `dsp/pro.py`), and 10 optional built-in mastering processors (`dsp/effects.py`, `schemas/effects.py`).
- [x] Closed-loop mastering optimizer (`core/optimizer.py`) with hard safety acceptance gating, bounded loudness convergence, dynamics/transient/crest/LRA protection, 3-stage True-Peak protection (`post_dsp`, `post_src`, and independent post-promotion `exported` re-verification), and FFmpeg AAC/MP3 codec-overshoot ceiling auto-correction.
- [x] Native VST3 crash recovery (`fallback_type`: `"python_exception"` vs `"native_crash"` vs `"init_error"`) and distinct codec states (`"PASS"`, `"WARN"`, `"SKIPPED"`, `"NOT_RUN"`).

## Phase 6 — Musical Intelligence, Section-Aware Diagnostics & Album Cohesion (v1.2) — Implemented
- [x] Advanced Spectral Intelligence (`metering/spectral.py`): ISO 31-band 1/3-octave RTA (distinguishing unavailable Nyquist/short-clip bands from low-energy bands), separate L/R & M/S spectra, 5-band frequency-dependent correlation & mono loss, spectral centroid/roll-off/flux, persistent narrowband resonance detection, and frequency-dependent crest factors.
- [x] Time-Segmented Musical Analysis & Source-Aligned Section QC (`metering/sections.py`): Deterministic multi-feature novelty segmentation with neutral structural labels, cautious evidence-backed `probable_role` assignment, and post-master section-by-section before/after QC (with per-section limiter GR attribution and macro-contrast checks).
- [x] Evidence-Based Mastering Diagnostics, Processor Selection Guidance & Feasibility Estimator (`metering/diagnostics.py`): Covers all 16 supported `recipe.v1` modules with conflict protection and non-guaranteed loudness feasibility estimation.
- [x] Advanced Reference Intelligence (`workflow/ref_match.py`), SHA-256 Source Fingerprints & Deterministic LRU Analysis Cache (`metering/cache.py`), and Privacy-Safe Self-Contained Pass 1 / Pass 2 Prompts (`metering/analyzer.py`).
- [x] Album-Level Mastering Cohesion (`workflow/batch.py`): Cross-track loudness, tonal, dynamic, transient, stereo, and codec outlier diagnostics in `album_qc_summary.json` respecting intentional `loudness_offset_lu` track offsets.

## Deferred / Future Capabilities
- [ ] **Automatic Cross-Track Artistic EQ/Dynamics Normalization**: Intentionally deferred; album cohesion currently operates in diagnostic/advisory mode unless explicitly authorized in future manifest/recipe revisions.
- [ ] **Time-Varying Section Parameter Automation (`automation.v1`)**: Currently deferred; section-aware diagnostics guide dynamic processors (`dynamic_db` EQ, `deesser`, `multiband`, `dynamic_stereo`, `upward_comp`) rather than time-keyframed parameter envelopes.
- [ ] **Verified VST3 Parameter Maps for `Airwindows Consolidated.vst3` & `LSP Limiter Stereo.vst3`**: Optional unmapped plugins cleanly fall back to built-in oversampled saturation and built-in True-Peak limiter.

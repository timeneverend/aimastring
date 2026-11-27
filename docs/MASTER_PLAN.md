# Master Plan — AI Master Studio

## Phase 1 — Foundation, Contracts & Runnable UI Skeleton (v0.1)
- [x] Project layout, `pyproject.toml`, `AGENTS.md`, `config/`, and `docs/`.
- [x] Frozen Pydantic v2 schemas: `analysis.v1`, `recipe.v1`, `qc_delta.v1`.
- [x] Guardrail sanitizer: Markdown fence stripping, strict key check, parameter clamping, forced final limiter.
- [x] Dark-studio PySide6 desktop window matching the 5-row wireframe with `QProcess` worker hookup.

## Phase 2 — Metering Engine & Built-In Mastering Loop (v0.2)
- [x] Lossless `float64` WAV I/O, sample rate conversion, and 16-bit TPDF dithering.
- [x] ITU-R BS.1770 K-weighted loudness (Integrated, Short-Term, Momentary, LRA), 4x FIR True Peak, stereo/mono checks, 8-band spectrum, and pre-flight diagnostics.
- [x] 6-stage built-in `float64` DSP chain (`pre_stage`, `eq`, `bus_comp`, `saturation`, `imager`, `limiter`).
- [x] Timestamped session folders (`outputs/<song>_vN/`), QC report, and `Copy QC Delta` for Pass 2.

## Phase 3 — Open-Source VST3 Integration (v0.3)
- [x] `BaseProcessor` protocol, `VST3Adapter` (`pedalboard`), `plugins_registry.json`, and `inspect-vst3` / `test-plugins` CLI commands.
- [x] Run `mastercli inspect-vst3` on local machine for **FreeEQ8** and **Versatile Compressor** and lock verified `vst_key` mappings in `config/plugins_registry.json`.
- [x] Verify end-to-end VST3 rendering parity and `-1.0 dBTP` ceiling compliance (`tests/test_vst3_integration.py`).

## Phase 4 — Release Workflow & Polish (v1.0+)
- [x] FFmpeg AAC-256k / MP3-320k round-trip post-codec True-Peak check inside `verify` / `build_qc_report` and UI QC Report banner.
- [x] Loudness-matched dry A/B export toggle wired to UI checkbox.
- [x] Optional reference-track FFT delta in `analyze --ref <ref.wav>`.
- [x] Optional static QC plots (`spectrum_compare.png`, `lufs_timeline.png`, `goniometer.png`) via `matplotlib`.
- [x] Batch/album mastering (`mastercli batch`) with head/tail fades and ISRC / ID3 / CD-Text `.cue` embedding.

## Phase 5 — Pro DSP & Self-Correcting Closed-Loop Mastering (v1.1+)
- [x] Precision BS.1770 loudness metering (`metering/precision.py`), upgraded 6-stage core processors (`dsp/core_upgrade.py`, `dsp/pro.py`), and 10 optional built-in mastering processors (`dsp/effects.py`, `schemas/effects.py`).
- [x] Closed-loop mastering optimizer (`core/optimizer.py`): bounded `Analyze -> Render -> Measure -> Evaluate -> Correct -> Verify` loop originating every candidate from the original mix while preserving AI artistic stages and user bypasses.
- [x] Automatic loudness convergence with dynamics, crest-factor, loudness-range, and transient preservation constraints, plus honest reporting when target LUFS cannot be reached transparently.
- [x] 3-stage True-Peak protection (`post_dsp`, `post_src`, and re-loaded `exported` file verification) with atomic temporary-file writes (`io/exporter.py`) and automatic FFmpeg AAC/MP3 codec-overshoot ceiling correction.
- [x] Extended `qc_delta.v1` diagnostics (`before_after`, `optimization`, `dynamics_and_artifacts` technical indicators, `final_verification`, `processing_engines`, `unresolved_issues`) and upgraded `Copy QC Delta for Pass 2` prompt (`build_pass2_qc_prompt`).

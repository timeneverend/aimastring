# Data Contracts (`analysis.v1`, `recipe.v1`, `qc_delta.v1`)

All contracts are enforced with **Pydantic v2** (`StrictModel`: `extra="forbid"`, `allow_inf_nan=False`).

## 1. `analysis.v1` (CLI -> AI Chat)
Contains file metadata, ITU-R BS.1770 loudness metrics (`integrated_lufs`, `short_term_max_lufs`, `momentary_max_lufs`, `lra_lu`, `sample_peak_dbfs`, `true_peak_dbtp`, `crest_factor_db`), stereo metrics (`phase_correlation_avg`, `phase_correlation_min`, `low_end_below_180hz_corr`, `mono_sum_loss_db`, `lr_balance_db`), 8-band spectrum relative to mean, pre-flight diagnostics (`hard_clipped_samples`, `dc_offset`, `mains_hum_detected_hz`, `suspected_lossy_source`, `hf_cutoff_hz`), and `target_context` (`genre`, `platform_target_lufs`, `ceiling_dbtp`, and optional `reference_delta_db`).

- **`target_context.reference_delta_db`**: Populated when `analyze --ref <ref.wav>` (or the optional Reference WAV picker in Row 1 of the UI) is provided. Contains an 8-band `ref - mix` spectral balance delta in dB (`sub_20_60` through `air_12k_20k`), normalized to each track's mean spectrum so overall loudness differences cancel out. Positive values indicate the reference has more energy in that band (boost direction); negative values indicate excess energy in the input mix (cut direction).

## 2. `recipe.v1` (AI Chat -> CLI)
Ordered `chain` of modules (`pre_stage`, `eq`, `bus_comp`, `saturation`, `imager`, `limiter`, plus optional `deesser`, `clipper`, `multiband`, `resonance`, `transient`, `upward_comp`, `exciter`, `low_end`, `spectral_balance`, `dynamic_stereo`) with `"bypass": bool` and typed `params`, plus `export` settings (`format`, `sample_rate_hz`, `bit_depth`, `dither`, `fade_in_ms`, `fade_out_ms`, `metadata`).

### Clamping Guardrails (`guardrails/sanitizer.py`)
- `pre_stage`: `gain_db` in `[-18, +12]`, `hpf_hz` in `[0, 60]`
- `eq`: max `6` bands, `freq_hz` in `[20, 20000]`, `gain_db` in `[-12, +12]`, `q` in `[0.2, 12.0]`, `dynamic_db` in `[-6, +6]` (minimum-phase bell bands only)
- `bus_comp`: `threshold_db` in `[-36, 0]`, `ratio` in `[1.0, 8.0]`, `attack_ms` in `[1, 150]`, `release_ms` in `[10, 1000]`, `knee_db` in `[0, 12]`, `sc_hpf_hz` in `[0, 500]`, `max_gr_db` in `[0, 12]`, `mix` in `[0, 1]`
- `saturation`: `drive_db` in `[0, 12]`, `mix` in `[0, 1]`, `oversample` in `{2, 4, 8}`
- `imager`: `mono_below_hz` in `[60, 250]`, `mid_width` & `high_width` in `[0.5, 1.5]`, `low_width` in `[0, 1.5]`, `high_crossover_hz` in `[500, 10000]`
- `limiter`: `target_lufs` in `[-24, -6]`, `ceiling_dbtp` in `[-3.0, -0.1]`, `lookahead_ms` in `[0.5, 10.0]`, `release_ms` in `[10, 500]`, `max_gr_db` in `[0, 12]`, `oversample` in `{4, 8}`; **always enforced as final active stage**.
- Optional modules (`schemas/effects.py`): strictly bounded via Pydantic `Field(ge=..., le=...)`; max 24 total chain stages; unknown keys and `NaN`/`Inf` values are rejected.

## 3. `qc_delta.v1` (Post-Master QC & Closed-Loop Optimization Report)
Defined in `src/mastercli/schemas/qc.py` (`QcReport`). All extended fields default cleanly so minimal legacy `qc_delta.v1` payloads remain 100% valid:

- **Core Summary Metrics**:
  - `status` (`"PASS" | "WARN" | "FAIL"`), `target_lufs`, `actual_lufs`, `lufs_delta_lu`, `ceiling_dbtp`, `actual_true_peak_dbtp`, `lra_lu`, `phase_correlation_avg`, `mono_sum_loss_db`, `platform_offsets_db`, `codec_check` (`CodecCheckResult`), `warnings`, `output_file`.
- **Recipe & Parameter Provenance**:
  - `requested_recipe`: Exact input `recipe.v1` dictionary before sanitizer/optimizer adjustments.
  - `effective_recipe`: Effective `recipe.v1` dictionary reflecting sanitized stages and effective limiter ceiling.
  - `effective_parameters`: Summary of effective runtime parameters (`limiter_gain_offset_db`, `limiter_input_gain_db`, `effective_ceiling_dbtp`, `export_trim_applied_db`, sample rate, bit depth, dither, and active stage/engine list).
  - `processing_engines` (`list[StageEngineInfo]`): Per-stage `requested_engine`, `effective_engine` (`"Built-in"`, `"VST3"`, `"Bypassed"`), `plugin_name`, `plugin_path`, `fallback_used`, and `fallback_reason`.
- **Before / After Measurements (`before_after: BeforeAfterComparison`)**:
  - Full `source`, `pre_limiter`, and `master` measurements (loudness, stereo, 8-band spectrum, diagnostics) plus `deltas` (`integrated_lufs_lu`, `true_peak_db`, `crest_factor_db`, `lra_lu`, `phase_correlation_avg`, `mono_sum_loss_db`).
  - `source_measurements` & `stage_measurements` (also written to `<stem>.stages.json`).
- **Closed-Loop Optimization Audit (`optimization: OptimizationSummary`)**:
  - `enabled`, `converged`, `loudness_target_reached`, `transparent_limit_reached`, `true_peak_safe`, `codec_safe`, `iterations_run`, `max_iterations`, `selected_iteration`, `stop_reason`, `applied_gain_offset_db`, `requested_ceiling_dbtp`, `effective_ceiling_dbtp`.
  - `iteration_history` (`list[OptimizationIteration]`): Per-candidate parameters, LUFS, 3-stage True Peaks (`post_dsp`, `post_src`, `exported`), limiter GR, crest factor, LRA, codec peaks, validity, and objective score.
  - `applied_corrections` (`list[AppliedCorrection]`), `correction_reasons`, and `unresolved_issues`.
- **Dynamics & Artifact Protection (`dynamics_and_artifacts: DynamicsAndArtifactsReport`)**:
  - Quantitative measurements (`limiter_max_gr_db`, `limiter_p95_gr_db`, `limiter_mean_gr_db`, `limiter_active_ratio`, `crest_factor_*_db`, `lra_*_lu`, loudness-invariant `transient_*_db`, stereo correlation/mono loss/balance, hard-clipped sample counts, `all_finite`, 8-band `spectral_band_deltas_db`, `max_abs_spectral_deviation_db`) and objective `indicators` (`list[TechnicalIndicator]`, explicitly framed as technical measurements rather than artistic judgments).
- **Final Export Verification (`final_verification: FinalVerificationReport`)**:
  - Confirms `verified`, `all_finite`, `no_unexpected_clipping`, `post_dsp_true_peak_dbtp`, `post_src_true_peak_dbtp`, re-loaded `exported_true_peak_dbtp`, `exported_sample_peak_dbfs`, `ceiling_headroom_db`, `export_trim_applied_db`, `sample_rate_hz`, `bit_depth`, and `codec_verification_status`.

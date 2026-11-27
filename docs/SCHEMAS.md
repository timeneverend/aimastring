# Data Contracts (`analysis.v1`, `recipe.v1`, `qc_delta.v1`)

All contracts are enforced with **Pydantic v2** (`extra="forbid"`).

## 1. `analysis.v1` (CLI -> AI Chat)
Contains file metadata, ITU-R BS.1770 loudness metrics (`integrated_lufs`, `short_term_max_lufs`, `momentary_max_lufs`, `lra_lu`, `sample_peak_dbfs`, `true_peak_dbtp`, `crest_factor_db`), stereo metrics (`phase_correlation_avg`, `phase_correlation_min`, `low_end_below_180hz_corr`, `mono_sum_loss_db`, `lr_balance_db`), 8-band spectrum relative to mean, pre-flight diagnostics (`hard_clipped_samples`, `dc_offset`, `mains_hum_detected_hz`, `suspected_lossy_source`, `hf_cutoff_hz`), and `target_context` (`genre`, `platform_target_lufs`, `ceiling_dbtp`, and optional `reference_delta_db`).

- **`target_context.reference_delta_db`**: Populated when `analyze --ref <ref.wav>` (or the optional Reference WAV picker in Row 1 of the UI) is provided. Contains an 8-band `ref - mix` spectral balance delta in dB (`sub_20_60` through `air_12k_20k`), normalized to each track's mean spectrum so overall loudness differences cancel out. Positive values indicate the reference has more energy in that band (boost direction); negative values indicate excess energy in the input mix (cut direction).

## 2. `recipe.v1` (AI Chat -> CLI)
Ordered `chain` of modules (`pre_stage`, `eq`, `bus_comp`, `saturation`, `imager`, `limiter`) with `"bypass": bool` and typed `params`, plus `export` settings (`format`, `sample_rate_hz`, `bit_depth`, `dither`, `fade_in_ms`, `fade_out_ms`, `metadata`).

### Clamping Guardrails (`guardrails/sanitizer.py`)
- `pre_stage`: `gain_db` in `[-18, +12]`, `hpf_hz` in `[0, 60]`
- `eq`: max `6` bands, `freq_hz` in `[20, 20000]`, `gain_db` in `[-12, +12]`, `q` in `[0.2, 12.0]`
- `bus_comp`: `threshold_db` in `[-36, 0]`, `ratio` in `[1.0, 8.0]`, `attack_ms` in `[1, 150]`, `release_ms` in `[10, 1000]`, `mix` in `[0, 1]`
- `saturation`: `drive_db` in `[0, 12]`, `mix` in `[0, 1]`, `oversample` in `{2, 4}`
- `imager`: `mono_below_hz` in `[60, 250]`, `mid_width` & `high_width` in `[0.5, 1.5]`
- `limiter`: `target_lufs` in `[-24, -6]`, `ceiling_dbtp` in `[-3.0, -0.1]`, `oversample` in `{4, 8}`; **always enforced as final active stage**.

## 3. `qc_delta.v1` (Post-Master Pass 2 Feedback)
Compact summary comparing `target_lufs` vs `actual_lufs`, `ceiling_dbtp` vs `actual_true_peak_dbtp`, `lra_lu`, optional `codec_check` (`status`, `aac_256k_dbtp`, `mp3_320k_dbtp`, `aac_status`, `mp3_status`, `threshold_dbtp`, `message`), and `status` (`PASS`, `WARN`, `FAIL`).

## Backward-compatible recipe.v1 extensions
Optional modules: deesser, clipper, multiband, resonance, transient, upward_comp, exciter, low_end, spectral_balance, dynamic_stereo. EQ supports dynamic bell parameters in minimum-phase mode. See `schemas/effects.py` and the generated Pydantic schema for fields and bounds. Unknown keys/nonfinite values are rejected.

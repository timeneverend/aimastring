# Data Contracts (`analysis.v1`, `recipe.v1`, `qc_delta.v1`, `album_qc.v1`)

All Pydantic contracts inherit `StrictModel` (`extra="forbid"`, `allow_inf_nan=False`). All newly added intelligence and QC fields have defaults (`None` or empty collections) for 100% backward compatibility with legacy payloads.

## 1. `analysis.v1` (`schemas/analysis.py`, `schemas/intelligence.py`)
### Core Legacy Fields (Always Populated)
- `file` (`FileInfo`), `loudness` (`LoudnessMetrics`), `stereo` (`StereoMetrics`), `spectrum_db_rel_mean` (`SpectrumBands`: 8 bands), `diagnostics` (`DiagnosticsInfo`), `target_context` (`TargetContext`, including optional 8-band `reference_delta_db`).

### Extended Musical Intelligence Fields (Implemented)
- `source_fingerprint` (`SourceFingerprint`): `sha256`, `sample_rate_hz`, `channels`, `num_samples`, `duration_sec`, `analyzer_version`.
- `loudness_distribution` (`LoudnessDistribution`): `plr_db`, `psr_db`, short-term percentiles (`p10..p95`), momentary percentiles (`p50`, `p95`), 400ms crest percentiles (`p10`, `p50`, `p90`), `active_frame_ratio`.
- `transients` (`TransientAnalysis`): Loudness-invariant `transient_punch_db`, `transient_crest_p50_db`, `transient_density_per_sec`, `percussive_activity_ratio`, and `low/mid/high_band_crest_db`.
- `spectral_intelligence` (`SpectralIntelligence`):
  - `third_octave_31_bands` (`list[ThirdOctaveBandValue]`): ISO 31-band 1/3-octave centers (`20 Hz..20 kHz`) with `available: bool`, `rel_db`, and Parseval `abs_dbfs` (`None` when unavailable due to Nyquist or clip duration, listed in `unavailable_bands_hz`).
  - `smoothed_curve_hz` & `smoothed_curve_rel_db` (48-pt log profile; omitted in external AI clipboard copy for compactness).
  - `left_8band_rel_db`, `right_8band_rel_db`, `mid_8band_dbfs`, `side_8band_dbfs`, `side_to_mid_8band_db`.
  - `band_stereo` (`list[BandStereoMetrics]`): 5-band frequency-dependent phase correlation, mono loss, side/mid ratio, and L/R balance.
  - `spectral_centroid_hz`, `spectral_rolloff_85_hz`, `spectral_rolloff_95_hz`, `spectral_flux_mean`, `spectral_flux_p95`, `band_energy_distributions`, `band_crest_factors_db`, and `resonances` (`list[ResonanceIndicator]`: `freq_hz`, `prominence_db`, `estimated_q`, `persistence_ratio`, `confidence`, `channel_focus`).
- `musical_sections` (`list[MusicalSectionProfile]`): `section_id` (neutral labels by default), `start_sec`, `end_sec`, `duration_sec`, cautious `probable_role` + `role_confidence`, `is_silent`, `loudness_lufs`, `relative_energy_lu`, `sample_peak_dbfs`, `true_peak_dbtp`, `crest_factor_db`, `transient_punch_db`, `transient_density_per_sec`, `spectrum_8band_rel_db`, `spectral_delta_vs_track_db`, `phase_correlation`, `mono_sum_loss_db`, `stereo_width_ratio`.
- `mastering_diagnostics` (`list[MasteringDiagnostic]`): Evidence-backed findings across `low_end`, `midrange`, `high_frequency`, `dynamics`, and `stereo` with `severity`, `confidence`, `supporting_measurements`, `frequency_range_hz`, `time_ranges_sec`, `recommended_processors`, `potential_risks`, and `better_in_mix`.
- `processor_guidance` (`list[ProcessorGuidanceItem]`): Covers all 16 supported `recipe.v1` modules (`engage_corrective`, `engage_creative`, `bypass_recommended`, `mandatory_safety`) with `conflicts_with` and `tradeoffs`.
- `feasibility` (`MasteringFeasibility`): Pre-render technical loudness/headroom estimate (`transparent`, `moderate_limiting`, `challenging_needs_crest_control`, `unlikely_transparent`, `not_applicable_silent`), `conservative_alternative_target_lufs`, `confidence`, and explicit non-guarantee `limitations`.
- `reference_intelligence` (`ReferenceIntelligence`, populated when `--ref` is supplied): 8-band & 31-band deltas, dynamics/transient/stereo/band-correlation/distribution deltas, matched `high_energy_region_comparison` & `low_energy_region_comparison`, `structural_similarity_confidence`, `cautions`, and `limitations`.

## 2. `recipe.v1` (`schemas/recipe.py`, `schemas/effects.py`)
Ordered `chain` (max 24 stages) of supported modules: `pre_stage`, `eq`, `bus_comp`, `saturation`, `imager`, `limiter` (**always enforced active & last**), plus optional `deesser`, `clipper`, `multiband`, `resonance`, `transient`, `upward_comp`, `exciter`, `low_end`, `spectral_balance`, `dynamic_stereo`.

## 3. `qc_delta.v1` (`schemas/qc.py`, `schemas/intelligence.py`)
- Core summary (`status`, `target_lufs`, `actual_lufs`, `lufs_delta_lu`, `ceiling_dbtp`, `actual_true_peak_dbtp`, `lra_lu`, `phase_correlation_avg`, `mono_sum_loss_db`, `platform_offsets_db`, `codec_check`, `warnings`, `output_file`).
- Provenance & Engines: `source_fingerprint`, `requested_recipe`, `effective_recipe`, `effective_parameters`, and `processing_engines` (`StageEngineInfo` including `fallback_type`: `"none" | "python_exception" | "native_crash" | "init_error"`).
- Optimization & Verification: `before_after` (`BeforeAfterComparison`), `optimization` (`OptimizationSummary` with `codec_verified: bool` and `codec_status: "PASS" | "WARN" | "SKIPPED" | "NOT_RUN"`), `dynamics_and_artifacts` (`DynamicsAndArtifactsReport`), `final_verification` (`FinalVerificationReport` with `independently_reverified: bool`), `section_qc` (`SectionQcSummary`: source-aligned per-section deltas, per-section limiter GR, macro-contrast delta, and `flagged_issues` without any single numerical quality score), and `unresolved_issues`.

## 4. `album_qc.v1` (`workflow/batch.py`)
Written to `album_qc_summary.json` by `mastercli batch`. Preserves `tracks` list (including `loudness_offset_lu`) and adds `cohesion` (`mode: "diagnostic_advisory"`, `album_statistics`, `intentional_offsets_lu`, `per_track_cohesion`, `consistency_findings`, `outlier_track_numbers`, `suggested_corrective_actions`, `confidence`, `limitations`).

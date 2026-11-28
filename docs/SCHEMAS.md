# Data Contracts (`analysis.v1`, `recipe.v1`, `qc_delta.v1`, `passport.v1`, `benchmark.v1`, `album_qc.v1`)

All Pydantic contracts inherit `StrictModel` (`extra="forbid"`, `allow_inf_nan=False`). All extended intelligence, perceptual optimization, and passport fields carry defaults (`None` or empty collections) for 100% backward compatibility with legacy payloads.

## 1. `analysis.v1` (`schemas/analysis.py`, `schemas/intelligence.py`)
### Core Legacy Fields (Always Populated)
- `file` (`FileInfo`), `loudness` (`LoudnessMetrics`), `stereo` (`StereoMetrics`), `spectrum_db_rel_mean` (`SpectrumBands`: 8 bands), `diagnostics` (`DiagnosticsInfo`), `target_context` (`TargetContext`, including optional 8-band `reference_delta_db`).

### Extended Physical, Musical & Psychoacoustic Fields (Implemented)
- `source_fingerprint` (`SourceFingerprint`): `sha256`, `sample_rate_hz`, `channels`, `num_samples`, `duration_sec`, `analyzer_version` (`"intelligence.v3"`).
- `loudness_distribution` (`LoudnessDistribution`): `plr_db`, `psr_db`, short-term (`p10..p95`), momentary (`p50`, `p95`), 400ms crest percentiles, `active_frame_ratio`.
- `transients` (`TransientAnalysis`): Scale-invariant `transient_punch_db`, `transient_crest_p50_db`, `transient_density_per_sec`, `percussive_activity_ratio`, and 3-band crests.
- `spectral_intelligence` (`SpectralIntelligence`): ISO 31-band 1/3-octave RTA (`available` + `unavailable_bands_hz`), 48-pt smoothed curve, L/R & Mid/Side 8-band spectra, 5-band stereo correlation & mono loss, centroid/roll-off/flux, band energy distributions, and temporal-persistence-verified `resonances`.
- `psychoacoustics` (`PsychoacousticAnalysis`): `calibrated_spl_available: False`, 24 Glasberg-Moore `erb_bands` (`AuditoryBandValue`: physical dBFS/rel dB, ear sensitivity weight, perceptual weighted rel dB, Bark spreading `excitation_rel_db`, `simultaneous_mask_rel_db`, `audible_margin_db`), `bark_region_rel_db`, `perceptual_centroid_hz`, `perceptual_centroid_cam`, `perceptual_warmth_to_glare_db`, `perceptual_spectral_contrast_db`, `temporal_excitation_variation_db`, `dominant_perceptual_bands_hz`, `loudness_dependent_interpretation`, and `methodology_and_limitations`.
- `masking_intelligence` (`MaskingAnalysis`): `perceptual_clarity_index_db`, `low_to_lowmid_spread_db`, `midrange_crowding_db`, `upper_mid_to_air_shadow_db`, and `findings` (`list[MaskingFinding]` with `masker_range_hz`, `masked_range_hz`, `time_ranges_sec`, `section_ids`, `estimated_masking_margin_db`, `temporal_overlap_ratio`, `arrangement_vs_masking_note`, `confidence`, `suggested_processors`, `adverse_processing_risks`).
- `perceptual_dynamics` (`PerceptualDynamicsAnalysis`): Scale-invariant `loudness_invariant_punch_db`, `fast_transient_crest_2ms_db`, `short_transient_crest_5ms_db`, `attack_to_sustain_db`, 4-band `band_transient_to_sustain_db`, `micro_contrast_50ms_db`, `meso_contrast_400ms_db`, `macro_contrast_3s_lu`, `flat_top_peak_ratio`, `low_freq_pumping_modulation_db`, `crest_percentiles_db`, `section_dynamic_arc_lu`, and `indicators` (`loss_of_punch`, `excessive_flattening`, `reduced_musical_contrast`, `over_compression`, `pumping_risk`, `transient_smearing`).
- `listening_fatigue` (`ListeningFatigueAnalysis`, **Experimental**): `experimental: True`, `genre_context`, `reference_provided`, mechanism-level `indicators` (`list[FatigueRiskIndicator]`—no universal percentage/score), `elevated_factor_count`, `advisory_factor_count`, and `limitations`.
- `musical_sections` (`list[MusicalSectionProfile]`), `mastering_diagnostics` (`list[MasteringDiagnostic]`, including `"masking"` domain), `processor_guidance` (all 21 modules), `feasibility` (`MasteringFeasibility`), `reference_intelligence` (`ReferenceIntelligence`), and `vocal_intelligence` (`VocalIntelligenceAnalysis`: `input_mode`, 8 `VocalRegionMetric` regions, `VocalFinding` list with heuristic confidence & limitations).

## 2. `recipe.v1` (`schemas/recipe.py`, `schemas/effects.py`, `schemas/vocal.py`)
- Ordered `chain` (max 24 stages) of 21 supported modules (`pre_stage`, `eq`, `bus_comp`, `saturation`, `imager`, `deesser`, `clipper`, `multiband`, `resonance`, `transient`, `upward_comp`, `exciter`, `low_end`, `spectral_balance`, `dynamic_stereo`, `vocal_leveler`, `expander`, `vocal_presence`, `plosive_control`, `breath_control`, and mandatory final `limiter`).
- Optional `input_mode` (`"stereo_mix" | "stereo_proxy" | "isolated_vocal" | "supplied_vocal_stem"`) and `codec_policy` (`"advisory" | "required"`).
- Optional `perceptual_optimization` (`PerceptualOptimizationConfig`, default `None` / `enabled=False`):
  - `enabled: bool = False`
  - `authorized_parameters: list["eq.dynamic_db" | "bus_comp.ratio" | "bus_comp.threshold_db" | "saturation.drive_db" | "clipper.drive_db" | "limiter.gain_offset_db" | "limiter.ceiling_dbtp"]`
  - `max_candidates: int` (`1..8`, default `4`)
  - `parameter_bounds: dict[str, list[float]]` (`[min, max]` clamped within global safety guardrails).

## 3. `qc_delta.v1` & `passport.v1` (`schemas/qc.py`)
- `QcReport` (`qc_delta.v1`): Preserves all summary, provenance, `before_after`, `optimization` (now including optional `perceptual_optimization: PerceptualOptimizationSummary` with 5-axis `objectives` and `pareto_frontier_ids`), `dynamics_and_artifacts`, `final_verification`, `processing_engines`, `section_qc`, `unresolved_issues`, and adds `quality_passport` (`MasteringPassport`).
- `MasteringPassport` (`passport.v1`, also written to `<master>.passport.json`): `source_fingerprint`, `output_fingerprint` (SHA-256 of verified delivery file), `requested_recipe`, `effective_recipe`, `engine_versions` (including `dsp_algorithm_versions`), `processing_engines`, `optimization_history`, `physical_measurements`, `perceptual_diagnostics`, `section_comparisons`, `codec_verification`, `delivery_format`, `unresolved_issues`, and `measurement_limitations`.

## 4. `benchmark.v1`, `ab_comparison.v1`, `listening_worksheet.v1` & `album_qc.v1`
- `benchmark.v1` (`benchmark/suite.py`): Machine-readable DSP, oversampling, and metering validation report.
- `ab_comparison.v1` (`workflow/ab_match.py`): Sample-aligned, peak-safe common-loudness candidate comparison sidecar (`_ab_comparison.json`).
- `listening_worksheet.v1` & `listening_key.v1` (`workflow/listening_test.py`): Blind listener rating/ABX templates and sealed randomization key.
- `album_qc.v1` (`workflow/batch.py`): Cross-track album mastering summary and diagnostic cohesion report.

## 5. `vocal_recipe.v1`, `vocal_analysis.v1` & `vocal_production_qc.v1` (`schemas/vocal_production.py`, `workflow/vocal_production.py`)
- Kept strictly separate from `recipe.v1` mastering contracts; restricts `input_mode` to `"isolated_vocal" | "supplied_vocal_stem"`.
- Supports `restoration_chain` (`noise_reduction`, `de_hum`, `de_click`, `de_clip`), optional `pitch_correction` (`pitch_correct`), `tonal_dynamics_chain`, parallel `effects_sends` (`vocal_doubler`, `vocal_reverb`, `vocal_delay`, `ducking`), and headroom-preserving `VocalExportSettings` (`target_peak_headroom_dbfs`, `tail_policy`).

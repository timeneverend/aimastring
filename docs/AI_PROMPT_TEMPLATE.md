# Copy-for-AI Prompt Templates

Both Pass 1 (`build_ai_prompt`) and Pass 2 (`build_pass2_qc_prompt`) in `src/mastercli/metering/analyzer.py` are **privacy-safe** (redacting local directories, plugin paths, private source/output filenames to `"source_mix.<ext>"` / `"master_output.<ext>"`, and personal track metadata strings to `"<redacted>"`), **compact** (condensing raw 48-point plotting arrays and verbose 24-object ERB lists into token-efficient key-value maps), and **self-contained** (embedding a strict-valid `recipe.v1` skeleton plus the authoritative `MasteringRecipe.model_json_schema()`).

## 1. Pass 1 — Psychoacoustic & Musical Intelligence Prompt (`Copy Json File`)
Generated when clicking **Copy Json File** in the UI or running `mastercli analyze --prompt-out`.

Includes:
1. **Strict Evidence-Based Engineering Rules**:
   - Select processors strictly from measured evidence in `mastering_diagnostics`, `masking_intelligence`, `perceptual_dynamics`, and `processor_guidance`; set `bypass: true` for unnecessary stages.
   - Distinguish **corrective processing** (DC/rumble HPF, dynamic resonance/masking relief, mono bass protection) from **creative enhancement** (gentle bus glue, parallel saturation, subtle M/S air) and explain both in `rationale`.
   - Preserve intentional musical character, arrangement density, transient punch, and section-to-section dynamic/stereo contrast; never automatically carve frequencies solely because masking overlap is estimated.
   - Prefer gentle `+/-0.5 to 2.5 dB` moves and `dynamic_db` on minimum-phase `bell` bands over deep static EQ cuts.
   - Weigh perceptual trade-offs (loudness push vs transient smearing, flat-top limiting, and 2–5 kHz ear-canal listening fatigue).
   - Keep `limiter` last (`bypass: false`, `ceiling_dbtp <= -1.0`), noting that the local optimizer adjusts only final limiter trim/ceiling unless `perceptual_optimization` is explicitly authorized.
2. **Allowed Enum Values & Parameter Bounds**.
3. **Musical & Psychoacoustic Intelligence Brief**: Compact digest of `feasibility`, `psychoacoustics` (ERB/Cam centroid, warmth-vs-glare, Bark balance), `masking_intelligence`, `perceptual_dynamics`, experimental `listening_fatigue` factors, `musical_sections`, `mastering_diagnostics`, `processor_guidance`, `vocal_intelligence` (`input_mode`, sibilance/plosive counts, findings), and conditional `VOCAL_PROCESSING_PROFILES`.
4. **`RECIPE.V1 SKELETON`**: Strict-valid minimal `recipe.v1` JSON block (zero guardrail warnings).
5. **`INPUT ANALYSIS`**: Compact, filename-redacted `analysis.v1` JSON.
6. **`FULL RECIPE SCHEMA`**: Authoritative JSON Schema for all 21 supported processors and optional `perceptual_optimization`.

## 2. Pass 2 — Self-Contained Perceptual & Section-Aware QC Refinement Prompt (`Copy QC Delta for Pass 2`)
Generated when clicking **Copy QC Delta for Pass 2** in the UI QC Report tab.

Includes:
1. **Pass 1 Engineering Summary**:
   - Target vs. actual loudness & True Peak.
   - Closed-loop technical & optional Pareto perceptual optimization summary (`iterations_run`, `converged`, `codec_status`, `effective_ceiling_dbtp`, `applied_gain_offset_db`, `perceptual_optimization` outcome, and upstream crest/sub-bass guidance when `transparent_limit_reached` is hit).
   - **Perceptual Dynamics Delta** (`punch_delta_db`, `attack_to_sustain_delta_db`, `macro_contrast_3s_delta_lu`).
   - **Section-Aware Contrast & Flagged Section Issues** (`section_qc`).
   - Objective `TechnicalIndicator` items and `unresolved_issues`.
2. **`PREVIOUS RECIPE.V1`** (metadata-redacted, or `RECIPE.V1 SKELETON` fallback if standalone).
3. **`PASS 1 QC REPORT (qc_delta.v1)`**: Path- and metadata-redacted `qc_delta.v1` JSON with compact `perceptual_diagnostics_summary`.
4. **`FULL RECIPE SCHEMA`**: Authoritative `recipe.v1` JSON Schema so Pass 2 works cleanly in any fresh LLM chat session.

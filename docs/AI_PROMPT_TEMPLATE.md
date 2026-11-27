# Copy-for-AI Prompt Templates

Both Pass 1 (`build_ai_prompt`) and Pass 2 (`build_pass2_qc_prompt`) in `src/mastercli/metering/analyzer.py` are **privacy-safe** (redacting local directories, plugin paths, and private source/output filenames to `"source_mix.<ext>"` / `"master_output.<ext>"`) and **self-contained** (embedding a valid `recipe.v1` JSON structure plus the authoritative `MasteringRecipe.model_json_schema()`).

## 1. Pass 1 — Musical Intelligence & Analysis Prompt (`Copy Json File`)
Generated when clicking **Copy Json File** in the UI or running `mastercli analyze --prompt-out`.

Includes:
1. **Strict Engineering Rules**: Evidence-based module selection from `mastering_diagnostics` and `processor_guidance`, preserving intentional musical section contrasts and transients, preferring dynamic EQ (`dynamic_db` on minimum-phase `bell` bands) over deep static cuts, avoiding redundant/conflicting processors, keeping `limiter` last (`bypass: false`, `ceiling_dbtp <= -1.0`), and explaining active decisions in `rationale`.
2. **Allowed Enum Values & Parameter Bounds**.
3. **Musical Intelligence Brief**: Compact digest of `feasibility`, `musical_sections`, `mastering_diagnostics`, and `processor_guidance` (`engage` vs `bypass_recommended`).
4. **`RECIPE.V1 SKELETON`**: Strict-valid minimal `recipe.v1` JSON block (zero guardrail warnings).
5. **`INPUT ANALYSIS`**: Compact, filename-redacted `analysis.v1` JSON (with 31-band RTA, L/R & M/S balance, 5-band stereo correlation, resonances, loudness distribution, transients, sections, diagnostics, guidance, feasibility, and optional `reference_intelligence`).
6. **`FULL RECIPE SCHEMA`**: Authoritative JSON Schema for all 16 supported processors.

## 2. Pass 2 — Self-Contained Section-Aware QC Refinement Prompt (`Copy QC Delta for Pass 2`)
Generated when clicking **Copy QC Delta for Pass 2** in the UI QC Report tab.

Includes:
1. **Pass 1 Engineering Summary**:
   - Target vs. actual loudness & True Peak.
   - Closed-loop optimizer summary (`iterations_run`, `converged`, `codec_status`, `effective_ceiling_dbtp`, `applied_gain_offset_db`, `stop_reason`, and upstream crest/sub-bass guidance when `transparent_limit_reached` is hit).
   - **Section-Aware Contrast & Flagged Section Issues** (`section_qc`: source vs. master section loudness contrast and any per-section transient, bass, harshness, mono, or width flags).
   - Objective `TechnicalIndicator` items and `unresolved_issues`.
2. **`PREVIOUS RECIPE.V1`** (or `RECIPE.V1 SKELETON` fallback if standalone).
3. **`PASS 1 QC REPORT (qc_delta.v1)`**: Path-redacted `qc_delta.v1` JSON.
4. **`FULL RECIPE SCHEMA`**: Authoritative `recipe.v1` JSON Schema so Pass 2 works cleanly even in a fresh LLM chat session.

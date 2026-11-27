# Agent Instructions (AI Master Studio)

Use this file whenever handing this repository to a coding agent (Cursor, Claude Code, Gemini, Copilot, etc.) so work continues cleanly with zero lost context.

## Core Architectural Invariants
1. **Strictly Offline / Manual AI Chat:** Never add LLM API clients or cloud telemetry. All AI interaction happens through copy-paste JSON contracts (`analysis.v1`, `recipe.v1`, `qc_delta.v1`).
2. **100% Open-Source Only:** Never add closed-source freeware or commercial DRM plugins to default configs. Every mastering stage must keep a working built-in Python fallback.
3. **Process Isolation:** `src/mastercli/ui/` must **never** import `pedalboard` or load VST3 plugins directly. All analysis and DSP rendering runs through `src/mastercli/core/worker.py` via `QProcess`.
4. **Limiter Last & Safety Guardrails:** Enforce `extra="forbid"` in Pydantic schemas, clamp out-of-range parameters with warnings, check `NaN`/`Inf` between stages, and guarantee a final True-Peak limiter runs last.

## Mandatory Post-Task Documentation Protocol
No task is complete until all four steps are done:
1. Run `pytest` (or `python -m unittest discover -s tests -v`) and confirm all tests pass.
2. Update `docs/PROGRESS.md` (mark completed tasks `[x]` with date and notes).
3. Update affected technical docs:
   - Schema / guardrail changes -> `docs/SCHEMAS.md` and `docs/AI_PROMPT_TEMPLATE.md`
   - DSP / UI / worker changes -> `docs/ARCHITECTURE.md`
   - VST3 mapping changes -> `docs/PLUGIN_MAPPING.md` and `config/plugins_registry.json`
4. Add a concise entry under `[Unreleased]` in `CHANGELOG.md`.

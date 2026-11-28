# AI Master Studio

100% local, offline Python + PySide6 song mastering application powered by a manual AI chat JSON loop—no LLM API keys, no paid plugin licenses, and no DRM.

## Workflow
1. Load a `.wav` mix in the desktop UI (or CLI) and click **Analyze** -> generates `analysis.v1.json` (with physical 8-band/31-band RTA, L/R & M/S stereo spectra, Glasberg-Moore ERB/Bark psychoacoustic excitation, potential auditory masking indicators, loudness-invariant perceptual dynamics, experimental listening-fatigue risk factors, musical section profiles, narrowband resonances, mastering feasibility, and processor selection guidance).
2. Click **Copy Json File** -> copies a compact, privacy-safe, ready-to-paste prompt + `analysis.v1` JSON + authoritative `recipe.v1` schema to your clipboard.
3. Paste into any AI chat (ChatGPT, Claude, Gemini, or local LLM) -> receive a `recipe.v1` JSON.
4. Click **Paste JSON** (or **Browse File**) -> inspect active/bypassed stages & guardrail warnings -> click **Process**.
5. Receive a mastered `.wav` (automatically verified through closed-loop loudness, 3-stage True-Peak, dynamics, optional constrained Pareto perceptual optimization, and AAC/MP3 codec peak protection) + section-aware **QC Report** + reproducible **Mastering Quality Passport** (`.passport.json`) + self-contained **Copy QC Delta for Pass 2** refinements.

## Quickstart
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -e ".[ui,vst3,audio-extra,dev]"
```

### Run the Desktop UI
```bash
mastercli-ui
# or: python -m mastercli.ui.main_window
```

### Run via CLI
```bash
mastercli analyze path/to/mix.wav --target-lufs -14.0 --out analysis.json --prompt-out prompt.txt
mastercli master path/to/mix.wav --recipe recipe.json --out mastered.wav
mastercli verify mastered.wav --target-lufs -14.0
mastercli batch path/to/album_folder/
mastercli benchmark --extended --ffmpeg --out benchmark_report.json
mastercli listening-test path/to/mix.wav path/to/mastered.wav --mode impairment_preference
mastercli stems path/to/vocal.wav path/to/inst.wav --out stem_master.wav --sidechain-duck
mastercli vocal-analyze path/to/dry_vocal.wav --out vocal_analysis.json --prompt-out vocal_prompt.txt
mastercli vocal-produce path/to/dry_vocal.wav --recipe vocal_recipe.json --out produced_vocal.wav
mastercli inspect-vst3 "C:/Program Files/Common Files/VST3/ZL Equalizer.vst3"
```

### Run Tests
```bash
pytest
# or without pytest installed:
python -m unittest discover -s tests -v
```

## Open-Source VST3 Plugins (Optional Upgrade Over Built-In DSP)
The app works immediately out of the box with its validated built-in `float64` DSP chain and precision linear-phase Kaiser polyphase oversampling. To enable studio open-source VST3 plugins via `pedalboard`, install any of the following and configure paths/keys in `config/plugins_registry.json`:
- **EQ:** FreeEQ8 / ZL Equalizer (GPL-3.0 / AGPL-3.0, VST3/AU)
- **Bus Compressor:** AP Mastering Versatile Compressor (Open-Source JUCE, VST3/AU)
- **Saturation:** Airwindows Consolidated (MIT, VST3/AU)
- **Limiter:** LSP Limiter (LGPL, VST3, Win/Linux) or built-in precision-oversampled True-Peak Limiter

## Documentation Map
- [AGENTS.md](AGENTS.md) — Core architectural invariants and post-task protocol.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Two-process isolation, DSP chain, psychoacoustics, and optimizer design.
- [docs/SCHEMAS.md](docs/SCHEMAS.md) — Strict Pydantic contracts (`analysis.v1`, `recipe.v1`, `qc_delta.v1`, `passport.v1`, `benchmark.v1`, `album_qc.v1`).
- [docs/DSP_BENCHMARK_AND_PSYCHOACOUSTICS.md](docs/DSP_BENCHMARK_AND_PSYCHOACOUSTICS.md) — DSP benchmark methodology, independent metering validation, psychoacoustic/fatigue model scope, and local listening tests.
- [docs/MASTER_PLAN.md](docs/MASTER_PLAN.md) & [docs/PROGRESS.md](docs/PROGRESS.md) — Milestone status and known/deferred boundaries.

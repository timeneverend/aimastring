# Open-Source Plugin Mapping Guide

## Approved Open-Source Lineup
| Stage | Plugin | License | OS | Fallback |
| :--- | :--- | :--- | :--- | :--- |
| `pre_stage` | Built-in Python (`scipy`) | BSD | All | Native `butterworth_dc_hpf.v2` |
| `eq` | **FreeEQ8** (`FreeEQ8.vst3`) / ZL Equalizer | GPL-3.0 / AGPL-3.0 | Win, macOS, Linux | `rbj_biquad_composite_linphase_fir.v2` |
| `bus_comp` | **Versatile Compressor** (`Versatile Compressor.vst3`) | Open-Source JUCE | Win, macOS, Linux | `linked_decoupled_softknee_comp.v2` |
| `saturation` | Airwindows Consolidated (VST3/AU) | MIT | Win, macOS, Linux | Kaiser-oversampled `oversampled_waveshaper_dyn_dcblock.v2` |
| `imager` | Built-in Python (`scipy` M/S) | BSD | All | Native `zero_phase_lr4_ms_imager.v2` |
| `limiter` | LSP Limiter Stereo (VST3) | LGPL | Win, Linux | Built-in Kaiser-oversampled `oversampled_lookahead_tp_limiter.v2` |

## Verified VST3 Parameter Mappings (`config/plugins_registry.json`)

### `eq` -> `FreeEQ8.vst3`
- `processing_mode`: `"Stereo"` (all stereo bands) or `"Mid-Side"` (when any band uses `mid` / `side`)
- `linear_phase`: `True` when `phase_mode == "linear"`, else `False`
- Per-band slots (`band_1_*` through `band_8_*`):
  - `band_i_on`: `True` for active bands, `False` for unused slots
  - `band_i_type`: `bell -> Bell`, `low_shelf -> LowShelf`, `high_shelf -> HighShelf`, `low_cut -> HighPass`, `high_cut -> LowPass`
  - `band_i_channel`: `stereo -> Both`, `mid -> L / Mid`, `side -> R / Side`
  - `band_i_freq`: `[20.0, 20000.0]` Hz
  - `band_i_gain`: `[-24.0, 24.0]` dB (clamped to `[-12.0, 12.0]` by sanitizer)
  - `band_i_q`: `[0.1, 24.0]` (clamped to `[0.2, 12.0]` by sanitizer)

### `bus_comp` -> `Versatile Compressor.vst3`
- `threshold_db` -> `threshold` (`[-36.0, 0.0]` dB)
- `ratio` -> `ratio` (`[1.0, 8.0]`)
- `attack_ms` -> `attack` (`[1.0, 150.0]` ms)
- `release_ms` -> `release` (`[10.0, 1000.0]` ms)
- `makeup_db` -> `output_gain` (`[-6.0, 12.0]` dB)
- Parallel `mix < 1.0` is blended in `VST3Adapter` since `Versatile Compressor.vst3` has no native wet/dry parameter.

## Verifying Exact VST3 Parameter Keys
```bash
mastercli inspect-vst3 "/path/to/Plugin.vst3"
mastercli test-plugins "/path/to/Plugin.vst3"
```
End-to-end VST3 rendering verification is covered by `tests/test_vst3_integration.py` using `tests/fixtures/test_mix_5s.wav`.

## Built-In DSP Parity, Provenance & Crash Recovery
- The final `limiter`, dynamic EQ bands (`dynamic_db != 0`), `auto_gain`, and non-default upgraded compressor controls (`detector="rms"`, custom `knee_db` / `sc_hpf_hz` / `max_gr_db`) automatically route to the validated built-in `float64` DSP engine.
- `StageEngineInfo` (`qc_delta.v1` and `passport.v1`) records exact per-stage engine provenance (`requested_engine`, `effective_engine`, `plugin_name`, `fallback_used`, and `fallback_type`: `"none" | "init_error" | "python_exception" | "native_crash"`), while `MasteringPassport.engine_versions.dsp_algorithm_versions` records exact built-in algorithm versions.

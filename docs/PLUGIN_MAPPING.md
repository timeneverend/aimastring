# Open-Source Plugin Mapping Guide

## Approved Open-Source Lineup
| Stage | Plugin | License | OS | Fallback |
| :--- | :--- | :--- | :--- | :--- |
| `pre_stage` | Built-in Python (`scipy`) | BSD | All | Native |
| `eq` | **FreeEQ8** (`FreeEQ8.vst3`) / ZL Equalizer | GPL-3.0 / AGPL-3.0 | Win, macOS, Linux | SciPy SOS/FIR EQ |
| `bus_comp` | **Versatile Compressor** (`Versatile Compressor.vst3`) | Open-Source JUCE | Win, macOS, Linux | `pedalboard.Compressor` / Built-in |
| `saturation` | Airwindows Consolidated (VST3/AU) | MIT | Win, macOS, Linux | 4x Oversampled `tanh` |
| `imager` | Built-in Python (`scipy` M/S) | BSD | All | Native |
| `limiter` | LSP Limiter Stereo (VST3) | LGPL | Win, Linux | Built-in 4x True-Peak Limiter |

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
Run this once per installed VST3 to print its exact parameter keys:
```bash
mastercli inspect-vst3 "/path/to/Plugin.vst3"
```
Copy the verified keys into `config/plugins_registry.json`, then run:
```bash
mastercli test-plugins "/path/to/Plugin.vst3"
```
End-to-end VST3 rendering verification is covered by `tests/test_vst3_integration.py` using the 5-second stereo fixture `tests/fixtures/test_mix_5s.wav`.

## DSP upgrade & Crash Recovery
The final limiter uses built-in DSP for explicit loudness and ceiling control. Dynamic EQ and non-default upgraded compressor controls use built-in DSP. `StageEngineInfo` (`qc_delta.v1`) distinguishes `fallback_type` values: `"init_error"` (plugin load/init failure), `"python_exception"` (in-process parameter/runtime/NaN/shape error retried immediately with built-in DSP), and `"native_crash"` (OS-level worker crash such as `SIGSEGV` / `0xC0000005` detected by `MainWindow` and automatically retried once with `--no-vst3 --vst3-crash-recovered`). Verified mappings are locked for `FreeEQ8.vst3` and `Versatile Compressor.vst3`; parameter maps for `Airwindows Consolidated.vst3` and `LSP Limiter Stereo.vst3` remain optional/unmapped and cleanly use built-in DSP.

# DSP Benchmarking, Independent Metering Validation, Psychoacoustics & Controlled Listening Tests

This document details the validation methodology, mathematical foundations, and explicit scientific boundaries of AI Master Studio's DSP, metering, psychoacoustic, and listening-evaluation subsystems.

## 1. Professional DSP Benchmark Suite (`src/mastercli/benchmark/`)
Run locally via CLI:
```bash
# Fast deterministic CI regression suite (48 kHz)
mastercli benchmark --out quick_benchmark.json

# Extended multi-sample-rate validation (44.1 / 48 / 96 kHz + 2x..16x oversampling + FFmpeg ebur128 cross-check)
mastercli benchmark --extended --ffmpeg --out extended_benchmark.json
```
- **Deterministic Test Signals (`benchmark/signals.py`)**: Sine waves, logarithmic sweeps, unit impulses, DC steps, Newman-phase multitones, `1/f` pink noise, white noise, percussive transient trains, dynamic step envelopes, correlated stereo, anti-phase stereo, digital silence, near-Nyquist tones, and high-crest signals.
- **Measured Metrics (`benchmark/metrics.py`)**: Sinusoidal frequency-response error (dB), THD+N and harmonic THD (dB), SMPTE two-tone intermodulation distortion (`60 Hz + 7 kHz`), folded non-harmonic alias energy (dB), digital silence noise floor (dBFS), static/dynamic DC offset, impulse latency & pre/post symmetry, group delay spread (ms), Mid/Side & LR4 crossover reconstruction error (dB), transient deviation (dB), CPU time (ms), and peak RAM (`tracemalloc` MB).
- **Nonlinear Evaluation Principle**: Saturation, clipping, and harmonic excitation *intentionally* generate harmonics and intermodulation (`intentional_nonlinearity: true`); benchmark pass criteria verify harmonic generation occurs while enforcing strict alias suppression and zero silent-section DC leakage.

## 2. Precision Polyphase Oversampling (`src/mastercli/dsp/oversampling.py`)
- Uses odd-length symmetric Kaiser-windowed sinc polyphase FIR filters (`beta = 9.0`, `half_len_1x = 64` for `2x/4x/8x`, `48` for `16x`) with centered `upfirdn` trimming (`0` net sample latency) and overlap-save chunking (`262,144` 1x frames per chunk).
- **Measured Improvement Over Legacy `resample_poly` Default (`beta = 5.0`)**:
  - `20 kHz` round-trip passband droop at `44.1 kHz`: improved from **`-1.565 dB` -> `< 0.002 dB`**.
  - Stopband attenuation: **`> 85 dB`** (vs `~53 dB` previously).
  - High-frequency `tanh` 3rd-harmonic alias rejection (`0.365 * fs`, `+9 dB` drive at `4x`): **`< -115 dB`**.
  - Note on sharp clipping (`clipper`): `4x` oversampling suppresses 3rd–9th harmonic aliases, whereas 11th+ harmonics of `>16 kHz` hard/soft clipping can still fold around `-54 dB`; select `oversample: 8` or `16` when driving `clipper` hard on bright HF program material.

## 3. Independent Metering Validation (`src/mastercli/metering/validation.py`)
Validated against analytical ITU-R BS.1770-5, EBU Tech 3341, and EBU Tech 3342 vectors plus independent cross-checks against `pyloudnorm` (De Man arbitrary-SR K-weighting) and FFmpeg `libavfilter/ebur128`:
- **Integrated Loudness & Gating**: Verified at `44.1`, `48`, and `96 kHz` on `997 Hz` calibration tones, `-70 LKFS` absolute gate step vectors, and `-10 LU` relative gate step vectors (`<= 0.11 LU` max error).
- **Short-Term Loudness & LRA**: Upgraded sliding `3.0 s` window step from `1.0 s` to `100 ms` (`10 Hz` update rate per EBU Tech 3341/3342), reducing misaligned `3.0 s` burst error from `-0.80 LU` to `< 0.05 LU` and matching FFmpeg `ebur128` LRA within `0.00–0.10 LU`.
- **Inter-Sample True Peak**: Verified on `fs/4` (`pi/4` phase, `+3.01 dB` inter-sample overshoot) and `20 kHz` near-Nyquist tones (`<= 0.01 dB` error).
- **Scope Boundary**: AI Master Studio processes mono and stereo mixes (`8–192 kHz`). Multichannel surround (`5.1 / 7.1.4`) is out of scope, and validation does not claim formal third-party broadcast hardware/lab certification.

## 4. Psychoacoustics, Masking & Experimental Fatigue Scope (`src/mastercli/metering/psychoacoustic.py`)
- **Physical vs. Perceptual Separation**: Physical measurements (`dBFS`, `LUFS`, `Hz`, phase correlation) are always preserved alongside perceptual models (`ERB/Cam`, `Bark`, Terhardt relative outer/middle-ear transfer, asymmetric Bark excitation spread).
- **Uncalibrated SPL Caveat (`calibrated_spl_available: false`)**: Digital audio files do not encode room monitoring SPL. Equal-loudness and ear-sensitivity weightings represent *relative* spectral sensitivity normalized at `1 kHz` and must never be interpreted as calibrated `dB SPL`, `phon`, or `sone` values.
- **Masking vs. Musical Arrangement**: Stereo mixes combine all instruments into two channels. Masking findings estimate spectral/temporal excitation overlap (`temporal_overlap_ratio` and `audible_margin_db`) and explicitly remind both the user and external AI that dense guitars, pads, or brass may be intentional arrangement choices rather than mix defects.
- **Experimental Fatigue Risk Indicators (`experimental: true`)**: Reports separate acoustic mechanisms (2–5 kHz ear-canal dominance, sustained HF wash, repetitive sharp HF bursts, low-PSR hyper-compression, flat-top clipping density, lack of dynamic respite, persistent 1.2–5.5 kHz resonances) with genre and reference context. No universal listening-fatigue score or percentage exists.

## 5. Controlled Local Listening Test Workflow (`src/mastercli/workflow/listening_test.py`)
Generate a blind listening pack without altering the desktop UI:
```bash
# BS.1116 / BS.1534-inspired multi-stimulus preference & impairment pack (with hidden reference)
mastercli listening-test mix.wav master.wav --extra alt_candidate.wav --mode impairment_preference --seed 42

# Blind ABX discrimination pack (8 randomized X trials)
mastercli listening-test mix.wav master.wav --mode abx --seed 42
```
- ** Safeguards**: Sample-aligns candidates via cross-correlation, trims identical loopable excerpts with `15 ms` click-free cosine micro-fades, matches all stimuli to a **peak-safe common BS.1770 loudness** (never modifying the delivery master WAV), separates `listening_worksheet.json` from `sealed_key.json`, and distinguishes **ABX audible discrimination** (one-sided exact binomial $p$-value) from **subjective preference/impairment grading**.
- **Limitation**: Designed as a rigorous local studio evaluation aid; it is not a formally compliant ITU-R BS.1116 / BS.1534 laboratory test unless conducted in a calibrated room with screened listeners, and reports `NO_LISTENER_DATA` until human responses are entered.


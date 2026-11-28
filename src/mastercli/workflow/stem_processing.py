"""Optional aligned-stem mastering workflow (vocal + instrumental stems, sidechain ducking, shared master)."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Optional

import numpy as np
import soundfile as sf

from mastercli.core.optimizer import run_closed_loop_mastering
from mastercli.dsp.pro import dynamic_eq_band
from mastercli.metering.vocal_intelligence import compute_stem_vocal_masking
from mastercli.plugins.registry import build_processor_for_module
from mastercli.schemas.compat import dump_model
from mastercli.schemas.recipe import EqBand, MasteringRecipe
from mastercli.io.loader import LoadedAudio, load_audio


def validate_aligned_stems(vocal: LoadedAudio, inst: LoadedAudio) -> tuple[np.ndarray, np.ndarray, int]:
    """Validate sample rate, channels, length alignment, and finiteness for supplied stems."""
    if vocal.sample_rate != inst.sample_rate:
        raise ValueError(
            f"Stem sample rate mismatch: vocal={vocal.sample_rate} Hz, instrumental={inst.sample_rate} Hz"
        )
    if vocal.data.shape[0] != inst.data.shape[0]:
        raise ValueError(
            f"Stem length mismatch: vocal={vocal.data.shape[0]} samples, instrumental={inst.data.shape[0]} samples"
        )
    v_data = np.asarray(vocal.data, dtype=np.float64)
    i_data = np.asarray(inst.data, dtype=np.float64)
    if v_data.shape[1] != i_data.shape[1]:
        raise ValueError(f"Stem channel mismatch: vocal={v_data.shape[1]}, instrumental={i_data.shape[1]}")
    if not np.all(np.isfinite(v_data)) or not np.all(np.isfinite(i_data)):
        raise ValueError("Supplied stems contain non-finite (NaN/Inf) samples")
    return v_data, i_data, vocal.sample_rate


def apply_vocal_sidechain_ducking(
    inst_audio: np.ndarray,
    vocal_audio: np.ndarray,
    sr: int,
    *,
    target_freqs_hz: Optional[list[float]] = None,
    max_cut_db: float = 1.5,
    threshold_db: float = -30.0,
    attack_ms: float = 10.0,
    release_ms: float = 120.0,
) -> tuple[np.ndarray, list[dict[str, float]]]:
    """Apply conservative vocal-triggered dynamic EQ attenuation to competing instrumental frequencies."""
    freqs = target_freqs_hz if target_freqs_hz else [400.0, 2200.0]
    cut_db = -float(np.clip(abs(max_cut_db), 0.1, 4.0))
    y = inst_audio.copy()
    stats: list[dict[str, float]] = []
    for f0 in freqs[:3]:
        band = EqBand(
            channel="mid" if y.shape[1] >= 2 else "stereo",
            type="bell",
            freq_hz=float(np.clip(f0, 150.0, sr * 0.43)),
            gain_db=0.0,
            q=1.2,
            dynamic_db=cut_db,
            dynamic_threshold_db=threshold_db,
            dynamic_attack_ms=attack_ms,
            dynamic_release_ms=release_ms,
            dynamic_ratio=2.0,
            dynamic_knee_db=4.0,
            dynamic_detector="rms",
            dynamic_sidechain="external",
        )
        if band.channel == "mid" and y.shape[1] >= 2:
            m = ((y[:, 0] + y[:, 1]) * 0.5)[:, None]
            s = (y[:, 0] - y[:, 1]) * 0.5
            v_m = ((vocal_audio[:, 0] + vocal_audio[:, 1]) * 0.5)[:, None]
            m_out, st = dynamic_eq_band(m, sr, band, sidechain=v_m)
            y = np.column_stack((m_out[:, 0] + s, m_out[:, 0] - s))
        else:
            y, st = dynamic_eq_band(y, sr, band, sidechain=vocal_audio)
        stats.append(st)
    return y, stats


def _render_stem_upstream(audio: np.ndarray, sr: int, recipe: Optional[MasteringRecipe], prefer_vst3: bool) -> np.ndarray:
    if recipe is None:
        return audio.copy()
    buf = audio.copy()
    for mod in recipe.chain:
        if mod.bypass or mod.module == "limiter":
            continue
        proc = build_processor_for_module(mod, prefer_vst3=prefer_vst3)
        out = proc.process(buf, sr)
        if out.shape != buf.shape or not np.all(np.isfinite(out)):
            raise RuntimeError(f"Stem processor {mod.module} produced invalid output")
        buf = out
    return buf


def process_aligned_stems(
    vocal_wav: str | Path,
    inst_wav: str | Path,
    output_wav: str | Path,
    *,
    vocal_recipe: Optional[MasteringRecipe] = None,
    inst_recipe: Optional[MasteringRecipe] = None,
    master_recipe: Optional[MasteringRecipe] = None,
    enable_vocal_sidechain_ducking: bool = False,
    sidechain_max_cut_db: float = 1.5,
    prefer_vst3: bool = False,
    optimize: bool = True,
    run_codec_sim: bool = False,
) -> dict[str, Any]:
    """Process aligned vocal and instrumental stems, sum cleanly, and run final shared mastering chain."""
    v_loaded = load_audio(vocal_wav)
    i_loaded = load_audio(inst_wav)
    v_data, i_data, sr = validate_aligned_stems(v_loaded, i_loaded)

    masking_info = compute_stem_vocal_masking(v_data, i_data, sr)
    v_proc = _render_stem_upstream(v_data, sr, vocal_recipe, prefer_vst3=prefer_vst3)
    i_proc = _render_stem_upstream(i_data, sr, inst_recipe, prefer_vst3=prefer_vst3)

    duck_stats: list[dict[str, float]] = []
    if enable_vocal_sidechain_ducking:
        target_freqs = masking_info.get("suggested_instrumental_duck_freqs_hz") or [400.0, 2200.0]
        i_proc, duck_stats = apply_vocal_sidechain_ducking(
            i_proc, v_proc, sr, target_freqs_hz=target_freqs, max_cut_db=sidechain_max_cut_db
        )

    summed = v_proc + i_proc
    peak_sum = float(np.max(np.abs(summed))) if len(summed) else 0.0
    summation_trim_db = 0.0
    if peak_sum > 0.98:
        scale = 0.95 / peak_sum
        summation_trim_db = round(float(20.0 * np.log10(scale)), 3)
        summed = summed * scale

    if master_recipe is None:
        from mastercli.schemas.recipe import LimiterModule, LimiterParams

        master_recipe = MasteringRecipe(
            rationale="Default shared stem mastering limiter.",
            input_mode="stereo_mix",
            chain=[LimiterModule(bypass=False, params=LimiterParams(target_lufs=-14.0, ceiling_dbtp=-1.0))],
        )

    out_path = Path(output_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        summed_wav = Path(td) / "stems_summed.wav"
        sf.write(str(summed_wav), summed, sr, subtype="DOUBLE")
        qc = run_closed_loop_mastering(
            summed_wav,
            master_recipe,
            out_path,
            prefer_vst3=prefer_vst3,
            optimize=optimize,
            run_codec_sim=run_codec_sim,
        )

    report = {
        "stem_masking": masking_info,
        "vocal_sidechain_ducking_enabled": enable_vocal_sidechain_ducking,
        "vocal_sidechain_ducking_stats": duck_stats,
        "summation_trim_db": summation_trim_db,
        "qc": dump_model(qc),
    }
    out_path.with_suffix(".stem_qc.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


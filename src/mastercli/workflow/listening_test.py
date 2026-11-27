"""Local controlled listening-test export & response scoring workflow (ABX & BS.1116/BS.1534-inspired multi-stimulus).

Designed as a local engineering evaluation aid using existing folder/CLI workflows with zero desktop UI changes.
Explicitly avoids claiming formal laboratory compliance or subjective preference without real human listener responses.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import random
from typing import Any, Literal

import numpy as np

from mastercli.io.exporter import _resample, export_audio
from mastercli.io.loader import load_audio
from mastercli.metering.precision import measure_lufs_and_true_peak
from mastercli.schemas.recipe import ExportSettings
from mastercli.workflow.ab_match import (
    compute_peak_safe_common_loudness,
    select_representative_excerpt,
    verify_and_align_latency,
)


def _slice_excerpt(audio: np.ndarray, sr: int, start_sec: float, end_sec: float) -> np.ndarray:
    i0 = max(0, min(len(audio), int(round(start_sec * sr))))
    i1 = max(i0 + 1, min(len(audio), int(round(end_sec * sr))))
    seg = audio[i0:i1].copy()
    # Apply gentle 15 ms cosine micro-fades at excerpt boundaries so loop playback is click-free
    fade = min(len(seg) // 6, max(4, int(round(0.015 * sr))))
    if fade > 1:
        w = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade) / (fade - 1)))[:, None]
        seg[:fade] *= w
        seg[-fade:] *= w[::-1]
    return seg


def export_listening_test_pack(
    reference_wav: str | Path,
    candidates: dict[str, str | Path],
    output_dir: str | Path,
    *,
    mode: Literal["impairment_preference", "abx"] = "impairment_preference",
    include_hidden_reference: bool = True,
    excerpt_duration_sec: float = 12.0,
    abx_trials: int = 8,
    seed: int = 42,
    ceiling_dbtp: float = -1.0,
) -> dict[str, Any]:
    """Export loudness-matched, sample-aligned, anonymized excerpts + blind worksheet + sealed key."""
    if not candidates:
        raise ValueError("At least one candidate audio file is required")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_loaded = load_audio(reference_wav)
    sr = ref_loaded.sample_rate
    ref_full = ref_loaded.data

    excerpt = select_representative_excerpt(ref_full, sr, preferred_duration_sec=excerpt_duration_sec)
    s_t = float(excerpt["start_sec"])
    e_t = float(excerpt["end_sec"])

    stimuli_raw: dict[str, np.ndarray] = {
        "reference": _slice_excerpt(ref_full, sr, s_t, e_t),
    }
    alignment_info: dict[str, Any] = {}

    for label, c_path in candidates.items():
        if label == "reference":
            raise ValueError("Candidate label cannot be reserved name 'reference'")
        c_load = load_audio(c_path)
        c_rs = _resample(c_load.data, c_load.sample_rate, sr)
        c_aligned, al_meta = verify_and_align_latency(ref_full, c_rs, sr)
        stimuli_raw[label] = _slice_excerpt(c_aligned, sr, s_t, e_t)
        alignment_info[label] = al_meta

    common_lufs, gain_plan = compute_peak_safe_common_loudness(stimuli_raw, sr, ceiling_dbtp=ceiling_dbtp)

    exp_cfg = ExportSettings(
        format="wav",
        sample_rate_hz=sr,
        bit_depth=24,
        dither="none",
        fade_in_ms=0.0,
        fade_out_ms=0.0,
    )

    matched_arrays: dict[str, np.ndarray] = {}
    for name, seg in stimuli_raw.items():
        g_db = float(gain_plan[name]["applied_gain_db"])
        matched_arrays[name] = seg * float(10.0 ** (g_db / 20.0))

    ref_out = out_dir / "reference_R.wav"
    export_audio(matched_arrays["reference"], sr, ref_out, exp_cfg, ceiling_dbtp=ceiling_dbtp)
    ref_verified = measure_lufs_and_true_peak(load_audio(ref_out).data, sr)

    rng = random.Random(int(seed))
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"

    methodological_notes = [
        "Methodological design draws on ITU-R BS.1116 (small impairments with hidden reference) and ITU-R BS.1534 (MUSHRA multi-stimulus comparison) principles: sample alignment, consistent loopable excerpt boundaries, peak-safe BS.1770 loudness matching, and randomized anonymous stimuli.",
        "IMPORTANT LIMITATION: This local export pack is NOT a formally compliant ITU-R BS.1116 / BS.1534 laboratory test unless conducted in a calibrated listening environment with screened listeners and statistical sample sizes.",
        "ABX trials test audible discrimination (can the listener reliably tell A from B?), whereas preference/impairment ratings capture subjective listener preference; do not conflate the two.",
        "AI Master Studio never claims subjective quality improvements unless actual human listener responses are recorded and evaluated.",
    ]

    if mode == "impairment_preference":
        pool: list[str] = list(candidates.keys())
        if include_hidden_reference:
            pool.append("reference")
        rng.shuffle(pool)

        anon_map: dict[str, str] = {}
        stimulus_files: list[dict[str, str]] = []
        verified_metrics: dict[str, Any] = {"reference_R": ref_verified}

        for idx, true_label in enumerate(pool):
            anon_id = f"stimulus_{letters[idx % len(letters)]}" if idx < len(letters) else f"stimulus_{idx + 1:02d}"
            wav_name = f"{anon_id}.wav"
            wav_path = out_dir / wav_name
            export_audio(matched_arrays[true_label], sr, wav_path, exp_cfg, ceiling_dbtp=ceiling_dbtp)
            anon_map[anon_id] = true_label
            verified_metrics[anon_id] = measure_lufs_and_true_peak(load_audio(wav_path).data, sr)
            stimulus_files.append({"anonymous_id": anon_id, "file": wav_name})

        worksheet = {
            "schema_version": "listening_worksheet.v1",
            "mode": "impairment_preference",
            "listener_id": "",
            "monitoring_chain_notes": "",
            "instructions": (
                "Compare each anonymous stimulus against reference_R.wav on loop. "
                "Rate subjective preference (-3.0 much worse to +3.0 much better, 0.0 equal/indistinguishable) "
                "and optional BS.1116-style impairment grade (1.0 very annoying to 5.0 imperceptible vs hidden reference)."
            ),
            "reference_file": "reference_R.wav",
            "excerpt_sec": [s_t, e_t],
            "common_loudness_lufs": common_lufs,
            "ratings": [
                {
                    "anonymous_id": item["anonymous_id"],
                    "file": item["file"],
                    "preference_score_minus3_to_plus3": None,
                    "impairment_grade_1_to_5": None,
                    "comments": "",
                }
                for item in stimulus_files
            ],
            "methodological_notes": methodological_notes,
        }
        sealed_key = {
            "schema_version": "listening_key.v1",
            "mode": "impairment_preference",
            "seed": int(seed),
            "include_hidden_reference": include_hidden_reference,
            "excerpt": excerpt,
            "common_loudness_lufs": common_lufs,
            "alignment": alignment_info,
            "loudness_gains": gain_plan,
            "verified_exported_metrics": verified_metrics,
            "anonymous_to_candidate": anon_map,
            "methodological_notes": methodological_notes,
        }
    else:
        cand_names = list(candidates.keys())
        primary_cand = cand_names[0]
        n_trials = max(1, min(32, int(abx_trials)))

        export_audio(matched_arrays["reference"], sr, out_dir / "stimulus_A.wav", exp_cfg, ceiling_dbtp=ceiling_dbtp)
        export_audio(matched_arrays[primary_cand], sr, out_dir / "stimulus_B.wav", exp_cfg, ceiling_dbtp=ceiling_dbtp)

        trials_worksheet: list[dict[str, Any]] = []
        trials_key: dict[str, str] = {}
        for t_idx in range(1, n_trials + 1):
            pick = rng.choice(["A", "B"])
            true_src = "reference" if pick == "A" else primary_cand
            x_name = f"trial_{t_idx:02d}_X.wav"
            export_audio(matched_arrays[true_src], sr, out_dir / x_name, exp_cfg, ceiling_dbtp=ceiling_dbtp)
            t_id = f"trial_{t_idx:02d}"
            trials_key[t_id] = pick
            trials_worksheet.append(
                {
                    "trial_id": t_id,
                    "x_file": x_name,
                    "listener_choice_A_or_B": None,
                    "confidence_notes": "",
                }
            )

        worksheet = {
            "schema_version": "listening_worksheet.v1",
            "mode": "abx",
            "listener_id": "",
            "monitoring_chain_notes": "",
            "instructions": (
                "ABX Discrimination Test: stimulus_A.wav and stimulus_B.wav are fixed loudness-matched excerpts. "
                "For each trial_NN_X.wav, identify whether X is identical to 'A' or 'B'. "
                "Note: ABX measures audible detectability only, NOT which version sounds artistically better."
            ),
            "stimulus_A_file": "stimulus_A.wav",
            "stimulus_B_file": "stimulus_B.wav",
            "excerpt_sec": [s_t, e_t],
            "common_loudness_lufs": common_lufs,
            "trials": trials_worksheet,
            "methodological_notes": methodological_notes,
        }
        sealed_key = {
            "schema_version": "listening_key.v1",
            "mode": "abx",
            "seed": int(seed),
            "excerpt": excerpt,
            "common_loudness_lufs": common_lufs,
            "stimulus_A_identity": "reference",
            "stimulus_B_identity": primary_cand,
            "trial_answers": trials_key,
            "alignment": alignment_info,
            "loudness_gains": gain_plan,
            "methodological_notes": methodological_notes,
        }

    ws_path = out_dir / "listening_worksheet.json"
    key_path = out_dir / "sealed_key.json"
    md_path = out_dir / "LISTENING_TEST_INSTRUCTIONS.md"

    ws_path.write_text(json.dumps(worksheet, indent=2), encoding="utf-8")
    key_path.write_text(json.dumps(sealed_key, indent=2), encoding="utf-8")
    md_lines = [
        "# Local Controlled Listening Evaluation",
        "",
        f"- **Mode**: `{mode}`",
        f"- **Common Loudness**: `{common_lufs:.2f} LUFS` (peak-safe ceiling `{ceiling_dbtp:.2f} dBTP`)",
        f"- **Excerpt Window**: `{s_t:.2f}s – {e_t:.2f}s` (`{excerpt['section_id']}`)",
        "",
        "## Instructions",
        worksheet["instructions"],
        "",
        "1. Do **not** open `sealed_key.json` until you have recorded all ratings/choices in `listening_worksheet.json`.",
        "2. Keep playback volume constant throughout all comparisons.",
        "",
        "## Methodological Caveats",
        *[f"- {n}" for n in methodological_notes],
    ]
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "output_dir": str(out_dir.resolve()),
        "worksheet_path": str(ws_path.resolve()),
        "sealed_key_path": str(key_path.resolve()),
        "instructions_path": str(md_path.resolve()),
        "common_loudness_lufs": common_lufs,
        "excerpt": excerpt,
        "mode": mode,
    }


def _binomial_one_sided_p_value(k_correct: int, n_total: int) -> float:
    """Exact one-sided binomial p-value P(X >= k_correct | p = 0.5) for ABX discrimination."""
    if n_total <= 0 or k_correct <= 0:
        return 1.0
    total_comb = 2.0 ** n_total
    tail = sum(math.comb(n_total, i) for i in range(k_correct, n_total + 1))
    return round(float(tail / total_comb), 6)


def evaluate_listening_test_responses(
    worksheet_or_path: dict[str, Any] | str | Path,
    sealed_key_or_path: dict[str, Any] | str | Path,
) -> dict[str, Any]:
    """Unblind and summarize completed ABX or multi-stimulus preference/impairment listener responses."""
    ws = (
        json.loads(Path(worksheet_or_path).read_text(encoding="utf-8"))
        if isinstance(worksheet_or_path, (str, Path))
        else dict(worksheet_or_path)
    )
    key = (
        json.loads(Path(sealed_key_or_path).read_text(encoding="utf-8"))
        if isinstance(sealed_key_or_path, (str, Path))
        else dict(sealed_key_or_path)
    )

    mode = key.get("mode", ws.get("mode"))
    if mode == "abx":
        answers: dict[str, str] = key.get("trial_answers", {})
        completed = 0
        correct = 0
        for item in ws.get("trials", []):
            choice = item.get("listener_choice_A_or_B")
            t_id = item.get("trial_id")
            if choice in ("A", "B") and t_id in answers:
                completed += 1
                if choice == answers[t_id]:
                    correct += 1
        if completed == 0:
            return {
                "mode": "abx",
                "completed_trials": 0,
                "status": "NO_LISTENER_DATA",
                "summary": "No listener ABX responses recorded; audible difference is unverified.",
            }
        p_val = _binomial_one_sided_p_value(correct, completed)
        return {
            "mode": "abx",
            "evaluation_type": "audible_discrimination_only",
            "completed_trials": completed,
            "correct_trials": correct,
            "accuracy_ratio": round(correct / completed, 3),
            "one_sided_binomial_p_value": p_val,
            "statistically_discriminated_at_p05": bool(p_val < 0.05 and completed >= 5),
            "stimulus_A": key.get("stimulus_A_identity"),
            "stimulus_B": key.get("stimulus_B_identity"),
            "summary": (
                f"Listener scored {correct}/{completed} (p={p_val:.4f}). "
                "Note: ABX confirms audible difference only, not subjective preference."
            ),
        }

    anon_map: dict[str, str] = key.get("anonymous_to_candidate", {})
    unblinded: list[dict[str, Any]] = []
    hidden_ref_grade: float | None = None

    for row in ws.get("ratings", []):
        aid = row.get("anonymous_id", "")
        pref = row.get("preference_score_minus3_to_plus3")
        imp = row.get("impairment_grade_1_to_5")
        if pref is None and imp is None:
            continue
        true_name = anon_map.get(aid, "unknown")
        if true_name == "reference" and imp is not None:
            hidden_ref_grade = float(imp)
        unblinded.append(
            {
                "anonymous_id": aid,
                "candidate": true_name,
                "preference_score": float(pref) if pref is not None else None,
                "impairment_grade": float(imp) if imp is not None else None,
                "comments": row.get("comments", ""),
            }
        )

    if not unblinded:
        return {
            "mode": "impairment_preference",
            "completed_ratings": 0,
            "status": "NO_LISTENER_DATA",
            "summary": "No listener preference or impairment ratings recorded; subjective quality claims are not made.",
        }

    return {
        "mode": "impairment_preference",
        "evaluation_type": "subjective_preference_and_impairment",
        "completed_ratings": len(unblinded),
        "hidden_reference_impairment_grade": hidden_ref_grade,
        "listener_anchor_reliable": None if hidden_ref_grade is None else bool(hidden_ref_grade >= 4.5),
        "results": unblinded,
        "limitations": key.get("methodological_notes", []),
    }


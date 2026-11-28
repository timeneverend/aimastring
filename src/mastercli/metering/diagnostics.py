from __future__ import annotations

from typing import Any, Optional

from mastercli.schemas.analysis import DiagnosticsInfo, LoudnessMetrics, SpectrumBands, StereoMetrics
from mastercli.schemas.intelligence import (
    ListeningFatigueAnalysis,
    LoudnessDistribution,
    MaskingAnalysis,
    MasteringDiagnostic,
    MasteringFeasibility,
    MusicalSectionProfile,
    PerceptualDynamicsAnalysis,
    ProcessorGuidanceItem,
    PsychoacousticAnalysis,
    ReferenceIntelligence,
    SpectralIntelligence,
    TransientAnalysis,
)

ALL_SUPPORTED_MODULES: tuple[str, ...] = (
    "pre_stage",
    "eq",
    "deesser",
    "resonance",
    "low_end",
    "bus_comp",
    "multiband",
    "upward_comp",
    "transient",
    "saturation",
    "exciter",
    "spectral_balance",
    "imager",
    "dynamic_stereo",
    "vocal_leveler",
    "expander",
    "vocal_presence",
    "plosive_control",
    "breath_control",
    "clipper",
    "limiter",
)


def build_mastering_diagnostics(
    *,
    loudness: LoudnessMetrics,
    loud_dist: LoudnessDistribution,
    transients: TransientAnalysis,
    stereo: StereoMetrics,
    spectrum_8: SpectrumBands,
    spectral: SpectralIntelligence,
    preflight: DiagnosticsInfo,
    sections: list[MusicalSectionProfile],
    target_lufs: float,
    ceiling_dbtp: float,
    ref_intel: Optional[ReferenceIntelligence] = None,
    psycho: Optional[PsychoacousticAnalysis] = None,
    masking: Optional[MaskingAnalysis] = None,
    perceptual_dyn: Optional[PerceptualDynamicsAnalysis] = None,
    fatigue: Optional[ListeningFatigueAnalysis] = None,
) -> list[MasteringDiagnostic]:
    """Generate evidence-based mastering diagnostics across low-end, midrange, HF, dynamics, and stereo."""
    findings: list[MasteringDiagnostic] = []
    if loudness.integrated_lufs <= -70.0:
        return findings

    def _affected_times(predicate) -> list[list[float]]:
        spans = [[s.start_sec, s.end_sec] for s in sections if not s.is_silent and predicate(s)]
        return spans[:6]

    # --- 1. LOW-END DIAGNOSTICS ---
    sub_vs_bass = round(spectrum_8.sub_20_60 - spectrum_8.bass_60_150, 2)
    if spectrum_8.sub_20_60 > 6.5 and sub_vs_bass > 2.5:
        findings.append(
            MasteringDiagnostic(
                finding_id="low_excess_subsonic_energy",
                domain="low_end",
                description=(
                    f"Sub-bass energy (20-60 Hz: {spectrum_8.sub_20_60:+.1f} dB rel mean) exceeds upper bass "
                    f"(60-150 Hz: {spectrum_8.bass_60_150:+.1f} dB) and may consume headroom prematurely."
                ),
                severity="moderate" if spectrum_8.sub_20_60 > 9.5 else "advisory",
                confidence=round(min(0.90, 0.55 + 0.05 * max(0.0, sub_vs_bass)), 2),
                supporting_measurements={
                    "sub_20_60_rel_db": spectrum_8.sub_20_60,
                    "bass_60_150_rel_db": spectrum_8.bass_60_150,
                    "sub_minus_bass_db": sub_vs_bass,
                },
                frequency_range_hz=[20.0, 60.0],
                time_ranges_sec=_affected_times(lambda s: s.spectrum_8band_rel_db.get("sub_20_60", 0.0) > 6.5),
                recommended_processors=["pre_stage", "eq"],
                potential_risks=["Overly steep high-pass filtering above 35 Hz can thin kick/sub weight or shift phase."],
                better_in_mix=bool(spectrum_8.sub_20_60 > 12.0),
            )
        )

    bass_dist = spectral.band_energy_distributions.get("bass_60_150")
    if bass_dist is not None and bass_dist.spread_db >= 10.5:
        findings.append(
            MasteringDiagnostic(
                finding_id="low_inconsistent_bass_dynamics",
                domain="low_end",
                description=(
                    f"60-150 Hz band level varies by {bass_dist.spread_db:.1f} dB (p10..p90) across active frames, "
                    "indicating uneven low-frequency sustain or note-to-note dynamics."
                ),
                severity="advisory",
                confidence=round(min(0.85, 0.50 + 0.03 * (bass_dist.spread_db - 9.0)), 2),
                supporting_measurements={
                    "bass_p10_dbfs": bass_dist.p10_db,
                    "bass_p90_dbfs": bass_dist.p90_db,
                    "bass_spread_db": bass_dist.spread_db,
                },
                frequency_range_hz=[60.0, 160.0],
                recommended_processors=["low_end", "multiband"],
                potential_risks=["Aggressive low-band compression can cause audible pumping on sustained bass notes."],
                better_in_mix=bool(bass_dist.spread_db > 16.0),
            )
        )

    sub_stereo = next((b for b in spectral.band_stereo if b.band == "sub_20_90" and b.available), None)
    if (
        stereo.low_end_below_180hz_corr < 0.65
        or (sub_stereo is not None and sub_stereo.correlation is not None and sub_stereo.correlation < 0.65)
    ):
        sub_c = sub_stereo.correlation if (sub_stereo and sub_stereo.correlation is not None) else stereo.low_end_below_180hz_corr
        findings.append(
            MasteringDiagnostic(
                finding_id="low_stereo_phase_cancellation",
                domain="low_end",
                description=(
                    f"Low-frequency phase coherence is reduced (<180 Hz corr {stereo.low_end_below_180hz_corr:+.2f}, "
                    f"20-90 Hz corr {sub_c:+.2f}), risking bass loss on mono playback systems."
                ),
                severity="high" if sub_c < 0.15 else "moderate",
                confidence=0.88,
                supporting_measurements={
                    "low_end_below_180hz_corr": stereo.low_end_below_180hz_corr,
                    "sub_20_90_corr": float(sub_c),
                },
                frequency_range_hz=[20.0, 180.0],
                recommended_processors=["imager", "low_end", "dynamic_stereo"],
                potential_risks=[
                    "Summing severely out-of-phase bass directly to mono can attenuate low-end level; verify mono balance."
                ],
                better_in_mix=bool(sub_c < 0.0),
            )
        )

    if transients.low_band_crest_db >= transients.mid_band_crest_db + 4.5 and transients.low_band_crest_db >= 14.0:
        findings.append(
            MasteringDiagnostic(
                finding_id="low_bass_transient_dominance",
                domain="low_end",
                description=(
                    f"Low-band crest factor ({transients.low_band_crest_db:.1f} dB) exceeds midrange crest "
                    f"({transients.mid_band_crest_db:.1f} dB), indicating low-frequency peaks dominate peak headroom."
                ),
                severity="advisory",
                confidence=0.74,
                supporting_measurements={
                    "low_band_crest_db": transients.low_band_crest_db,
                    "mid_band_crest_db": transients.mid_band_crest_db,
                },
                frequency_range_hz=[30.0, 200.0],
                recommended_processors=["low_end", "clipper", "limiter"],
                potential_risks=["Clipping low-frequency transients hard can generate audible odd-harmonic buzz."],
                better_in_mix=False,
            )
        )

    req_gain = target_lufs - loudness.integrated_lufs
    headroom = ceiling_dbtp - loudness.true_peak_dbtp
    if req_gain - headroom > 3.5 and (spectrum_8.sub_20_60 > 4.0 or spectrum_8.bass_60_150 > 5.5):
        findings.append(
            MasteringDiagnostic(
                finding_id="low_energy_driving_limiter",
                domain="low_end",
                description=(
                    "Strong low-frequency energy combined with the requested loudness boost is likely to trigger "
                    "heavy wide-band limiter gain reduction unless gently controlled upstream."
                ),
                severity="moderate",
                confidence=0.78,
                supporting_measurements={
                    "required_gain_db": round(req_gain, 2),
                    "available_headroom_db": round(headroom, 2),
                    "bass_60_150_rel_db": spectrum_8.bass_60_150,
                },
                frequency_range_hz=[20.0, 150.0],
                recommended_processors=["pre_stage", "eq", "bus_comp"],
                potential_risks=["Over-cutting bass purely for loudness sacrifices warmth and weight."],
                better_in_mix=False,
            )
        )

    # --- 2. MIDRANGE DIAGNOSTICS ---
    mid_resonances = [r for r in spectral.resonances if 150.0 <= r.freq_hz <= 4500.0]
    if mid_resonances:
        top_r = mid_resonances[0]
        findings.append(
            MasteringDiagnostic(
                finding_id="mid_persistent_narrowband_resonance",
                domain="midrange",
                description=(
                    f"Detected {len(mid_resonances)} persistent narrowband spectral peak(s); strongest at "
                    f"{top_r.freq_hz:.0f} Hz ({top_r.prominence_db:+.1f} dB prominence, Q~{top_r.estimated_q:.1f}, "
                    f"persistence {top_r.persistence_ratio:.0%}). Note: sustained lead/synth tones can also measure narrowband."
                ),
                severity="moderate" if top_r.prominence_db >= 11.0 else "advisory",
                confidence=top_r.confidence,
                supporting_measurements={
                    "freq_hz": top_r.freq_hz,
                    "prominence_db": top_r.prominence_db,
                    "estimated_q": top_r.estimated_q,
                    "persistence_ratio": top_r.persistence_ratio,
                },
                frequency_range_hz=[round(top_r.freq_hz * 0.85, 1), round(top_r.freq_hz * 1.15, 1)],
                recommended_processors=["eq", "resonance"],
                potential_risks=["Deep static notch cuts can hollow out fundamental musical pitches; prefer dynamic bell cuts (1-2.5 dB)."],
                better_in_mix=bool(top_r.prominence_db >= 14.0),
            )
        )

    low_mid_excess = round(spectrum_8.low_mid_150_400 - 0.5 * (spectrum_8.mid_400_1k + spectrum_8.upper_mid_1k_3k), 2)
    if low_mid_excess >= 6.5:
        findings.append(
            MasteringDiagnostic(
                finding_id="mid_low_mid_density",
                domain="midrange",
                description=(
                    f"150-400 Hz energy exceeds 400 Hz-3 kHz average by {low_mid_excess:+.1f} dB; "
                    "may reflect warm instrumentation or low-mid buildup/congestion."
                ),
                severity="advisory",
                confidence=0.68,
                supporting_measurements={
                    "low_mid_150_400_rel_db": spectrum_8.low_mid_150_400,
                    "low_mid_vs_mid_db": low_mid_excess,
                },
                frequency_range_hz=[150.0, 400.0],
                time_ranges_sec=_affected_times(lambda s: s.spectrum_8band_rel_db.get("low_mid_150_400", 0.0) > spectrum_8.low_mid_150_400 + 1.0),
                recommended_processors=["eq"],
                potential_risks=["Broad cuts >2.5 dB at 250 Hz can strip body from vocals, guitars, and snare."],
                better_in_mix=bool(low_mid_excess >= 10.5),
            )
        )

    um_dist = spectral.band_energy_distributions.get("upper_mid_1k_3k")
    if um_dist is not None and (um_dist.p90_db - um_dist.p50_db) >= 5.5:
        burst_db = round(um_dist.p90_db - um_dist.p50_db, 2)
        findings.append(
            MasteringDiagnostic(
                finding_id="mid_dynamic_upper_mid_buildup",
                domain="midrange",
                description=(
                    f"1-3 kHz upper-midrange exhibits +{burst_db:.1f} dB intermittent surges (p90 vs median), "
                    "where dynamic EQ is safer than static attenuation."
                ),
                severity="advisory",
                confidence=0.72,
                supporting_measurements={"upper_mid_p90_minus_p50_db": burst_db, "upper_mid_rel_db": spectrum_8.upper_mid_1k_3k},
                frequency_range_hz=[1000.0, 3200.0],
                time_ranges_sec=_affected_times(lambda s: s.spectral_delta_vs_track_db.get("upper_mid_1k_3k", 0.0) >= 1.5),
                recommended_processors=["eq", "multiband"],
                potential_risks=["Static 1-3 kHz cuts dull quiet passages; use minimum-phase bell dynamic_db instead."],
                better_in_mix=False,
            )
        )

    if spectrum_8.upper_mid_1k_3k >= 4.0 and spectrum_8.presence_3k_6k >= 2.0:
        findings.append(
            MasteringDiagnostic(
                finding_id="mid_potential_upper_mid_glare",
                domain="midrange",
                description=(
                    f"Elevated energy across 1-6 kHz (1-3 kHz: {spectrum_8.upper_mid_1k_3k:+.1f} dB, "
                    f"3-6 kHz: {spectrum_8.presence_3k_6k:+.1f} dB rel mean) may sound forward or fatiguing at loud playback."
                ),
                severity="moderate" if spectrum_8.presence_3k_6k >= 4.5 else "advisory",
                confidence=0.70,
                supporting_measurements={
                    "upper_mid_1k_3k_rel_db": spectrum_8.upper_mid_1k_3k,
                    "presence_3k_6k_rel_db": spectrum_8.presence_3k_6k,
                },
                frequency_range_hz=[1500.0, 5500.0],
                recommended_processors=["eq", "resonance"],
                potential_risks=["Over-taming 2-4 kHz reduces intelligibility and articulation."],
                better_in_mix=False,
            )
        )

    # --- 3. HIGH-FREQUENCY DIAGNOSTICS ---
    bril_dist = spectral.band_energy_distributions.get("brilliance_6k_12k")
    if bril_dist is not None and (bril_dist.p90_db - bril_dist.p50_db) >= 6.0 and spectrum_8.brilliance_6k_12k > -8.0:
        hf_burst = round(bril_dist.p90_db - bril_dist.p50_db, 2)
        findings.append(
            MasteringDiagnostic(
                finding_id="hf_sibilance_or_burst_indicator",
                domain="high_frequency",
                description=(
                    f"6-12 kHz energy shows +{hf_burst:.1f} dB intermittent bursts above median, "
                    "consistent with sibilant peaks or sharp hi-hat/cymbal transients."
                ),
                severity="advisory",
                confidence=0.73,
                supporting_measurements={
                    "brilliance_p90_minus_p50_db": hf_burst,
                    "brilliance_6k_12k_rel_db": spectrum_8.brilliance_6k_12k,
                },
                frequency_range_hz=[5500.0, 11000.0],
                recommended_processors=["deesser", "eq"],
                potential_risks=["Low de-esser thresholds (< -35 dB) or wide cuts can cause lisping or dull cymbals."],
                better_in_mix=bool(hf_burst >= 11.0),
            )
        )

    hf_resonances = [r for r in spectral.resonances if r.freq_hz > 4500.0]
    if hf_resonances or (spectrum_8.brilliance_6k_12k > 1.5 and transients.high_band_crest_db < 9.0):
        findings.append(
            MasteringDiagnostic(
                finding_id="hf_dense_brilliance_harshness",
                domain="high_frequency",
                description=(
                    "Sustained high-frequency density or narrowband HF peaks above 4.5 kHz may indicate cymbal/synth harshness."
                ),
                severity="advisory",
                confidence=0.67,
                supporting_measurements={
                    "brilliance_6k_12k_rel_db": spectrum_8.brilliance_6k_12k,
                    "high_band_crest_db": transients.high_band_crest_db,
                },
                frequency_range_hz=[4500.0, 12000.0],
                recommended_processors=["deesser", "resonance", "eq"],
                potential_risks=["Avoid adding harmonic exciter or bright shelves on already dense HF content."],
                better_in_mix=False,
            )
        )

    if preflight.suspected_lossy_source or (0.0 < preflight.hf_cutoff_hz < 16500.0 and spectral.spectral_rolloff_95_hz < 14000.0):
        findings.append(
            MasteringDiagnostic(
                finding_id="hf_limited_bandwidth",
                domain="high_frequency",
                description=(
                    f"High-frequency bandwidth rolls off early (HF cutoff ~{preflight.hf_cutoff_hz:.0f} Hz, "
                    f"95% energy roll-off {spectral.spectral_rolloff_95_hz:.0f} Hz)."
                ),
                severity="advisory" if preflight.suspected_lossy_source else "info",
                confidence=0.80,
                supporting_measurements={
                    "hf_cutoff_hz": preflight.hf_cutoff_hz,
                    "rolloff_95_hz": spectral.spectral_rolloff_95_hz,
                },
                frequency_range_hz=[12000.0, 20000.0],
                recommended_processors=["exciter", "eq"],
                potential_risks=[
                    "Large high-shelf boosts above a lossy brickwall cutoff amplify quantization/imaging noise; "
                    "prefer subtle harmonic exciter or leave natural roll-off intact."
                ],
                better_in_mix=bool(preflight.suspected_lossy_source),
            )
        )

    if ref_intel is not None:
        air_diff = ref_intel.broad_8band_delta_db.get("air_12k_20k", 0.0)
        bril_diff = ref_intel.broad_8band_delta_db.get("brilliance_6k_12k", 0.0)
        if air_diff <= -4.0 or bril_diff <= -4.0:
            findings.append(
                MasteringDiagnostic(
                    finding_id="hf_brighter_than_reference",
                    domain="high_frequency",
                    description=(
                        f"Source mix carries substantially more 6-20 kHz energy than the provided reference "
                        f"(ref-mix delta: 6-12k {bril_diff:+.1f} dB, 12-20k {air_diff:+.1f} dB)."
                    ),
                    severity="advisory",
                    confidence=ref_intel.confidence,
                    supporting_measurements={"ref_minus_mix_brilliance_db": bril_diff, "ref_minus_mix_air_db": air_diff},
                    frequency_range_hz=[6000.0, 20000.0],
                    recommended_processors=["eq", "spectral_balance"],
                    potential_risks=["Verify whether brightness is an intentional stylistic choice before shelving down."],
                    better_in_mix=False,
                )
            )

    # --- 4. DYNAMICS DIAGNOSTICS ---
    if loudness.crest_factor_db <= 7.5 or loud_dist.plr_db <= 8.0 or preflight.hard_clipped_samples > 25:
        findings.append(
            MasteringDiagnostic(
                finding_id="dyn_already_heavily_compressed_or_clipped",
                domain="dynamics",
                description=(
                    f"Source already exhibits low crest/headroom (crest {loudness.crest_factor_db:.1f} dB, "
                    f"PLR {loud_dist.plr_db:.1f} dB, hard-clipped samples: {preflight.hard_clipped_samples})."
                ),
                severity="high" if preflight.hard_clipped_samples > 100 else "moderate",
                confidence=0.90,
                supporting_measurements={
                    "crest_factor_db": loudness.crest_factor_db,
                    "plr_db": loud_dist.plr_db,
                    "hard_clipped_samples": float(preflight.hard_clipped_samples),
                },
                recommended_processors=["pre_stage", "limiter"],
                potential_risks=[
                    "Adding bus compression, saturation, or clipping to an already squashed mix increases distortion and listener fatigue."
                ],
                better_in_mix=True,
            )
        )
    elif loud_dist.plr_db >= 17.5 and loudness.crest_factor_db >= 16.5:
        findings.append(
            MasteringDiagnostic(
                finding_id="dyn_high_crest_wide_plr",
                domain="dynamics",
                description=(
                    f"Wide peak-to-loudness ratio (PLR {loud_dist.plr_db:.1f} dB, crest {loudness.crest_factor_db:.1f} dB, "
                    f"transient punch {transients.transient_punch_db:.1f} dB); preserve natural punch or share gentle "
                    "peak control upstream if targeting competitive streaming loudness."
                ),
                severity="info",
                confidence=0.84,
                supporting_measurements={
                    "plr_db": loud_dist.plr_db,
                    "crest_factor_db": loudness.crest_factor_db,
                    "transient_punch_db": transients.transient_punch_db,
                },
                recommended_processors=["bus_comp", "clipper", "limiter"],
                potential_risks=["Fast compressor attacks (<15 ms) will dull drum/percussive transients."],
                better_in_mix=False,
            )
        )

    if loudness.lra_lu >= 9.5:
        findings.append(
            MasteringDiagnostic(
                finding_id="dyn_wide_macro_loudness_range",
                domain="dynamics",
                description=(
                    f"Macro loudness range is wide (LRA {loudness.lra_lu:.1f} LU; p10..p90 short-term "
                    f"{loud_dist.short_term_p10_lufs:.1f}..{loud_dist.short_term_p90_lufs:.1f} LUFS)."
                ),
                severity="info",
                confidence=0.86,
                supporting_measurements={"lra_lu": loudness.lra_lu},
                recommended_processors=["upward_comp", "bus_comp"],
                potential_risks=[
                    "Preserve intentional quiet-to-loud arrangement contrast; use gentle upward_comp only if quiet details get lost."
                ],
                better_in_mix=False,
            )
        )

    # --- 5. STEREO DIAGNOSTICS ---
    if stereo.phase_correlation_avg < 0.30 or stereo.phase_correlation_min < -0.25 or stereo.mono_sum_loss_db < -2.5:
        findings.append(
            MasteringDiagnostic(
                finding_id="stereo_phase_or_mono_loss",
                domain="stereo",
                description=(
                    f"Stereo phase/mono compatibility requires attention (avg corr {stereo.phase_correlation_avg:+.2f}, "
                    f"min corr {stereo.phase_correlation_min:+.2f}, mono sum loss {stereo.mono_sum_loss_db:+.2f} dB)."
                ),
                severity="high" if stereo.mono_sum_loss_db < -3.5 else "moderate",
                confidence=0.90,
                supporting_measurements={
                    "phase_correlation_avg": stereo.phase_correlation_avg,
                    "phase_correlation_min": stereo.phase_correlation_min,
                    "mono_sum_loss_db": stereo.mono_sum_loss_db,
                },
                time_ranges_sec=_affected_times(lambda s: s.phase_correlation < 0.25 or s.mono_sum_loss_db < -2.5),
                recommended_processors=["dynamic_stereo", "imager"],
                potential_risks=["Do not apply stereo widening (`high_width > 1.0`) when mono fold-down loss is already significant."],
                better_in_mix=bool(stereo.phase_correlation_avg < 0.0),
            )
        )

    if abs(stereo.lr_balance_db) >= 1.5:
        findings.append(
            MasteringDiagnostic(
                finding_id="stereo_lr_channel_imbalance",
                domain="stereo",
                description=(
                    f"Overall Left/Right RMS balance is offset by {stereo.lr_balance_db:+.2f} dB "
                    "(positive = Left louder, negative = Right louder)."
                ),
                severity="moderate" if abs(stereo.lr_balance_db) >= 2.8 else "advisory",
                confidence=0.85,
                supporting_measurements={"lr_balance_db": stereo.lr_balance_db},
                recommended_processors=["imager"],
                potential_risks=["Aggregate L/R offset can stem from intentional asymmetrical panning; verify center image by ear."],
                better_in_mix=True,
            )
        )

    active_secs = [s for s in sections if not s.is_silent]
    if len(active_secs) >= 2:
        widths = [s.stereo_width_ratio for s in active_secs]
        if max(widths) - min(widths) >= 0.35:
            findings.append(
                MasteringDiagnostic(
                    finding_id="stereo_section_width_contrast",
                    domain="stereo",
                    description=(
                        f"Stereo width varies substantially across sections ({min(widths):.2f} to {max(widths):.2f} Side/Mid ratio); "
                        "preserve intentional narrow-to-wide arrangement contrast."
                    ),
                    severity="info",
                    confidence=0.82,
                    supporting_measurements={"min_width_ratio": round(min(widths), 3), "max_width_ratio": round(max(widths), 3)},
                    recommended_processors=["dynamic_stereo"],
                    potential_risks=["Static heavy M/S widening can flatten the contrast between narrow verses and wide choruses."],
                    better_in_mix=False,
                )
            )

    # --- 6. PERCEPTUAL MASKING & DYNAMICS ENRICHMENT ---
    _ = psycho, fatigue
    if masking is not None:
        for mf in masking.findings[:2]:
            if mf.confidence >= 0.62:
                findings.append(
                    MasteringDiagnostic(
                        finding_id=mf.finding_id,
                        domain="masking",
                        description=f"{mf.estimated_relationship} {mf.arrangement_vs_masking_note}",
                        severity="moderate" if mf.confidence >= 0.78 else "advisory",
                        confidence=mf.confidence,
                        supporting_measurements={
                            **mf.relative_energy_measurements,
                            "temporal_overlap_ratio": mf.temporal_overlap_ratio,
                        },
                        frequency_range_hz=mf.masked_range_hz,
                        time_ranges_sec=mf.time_ranges_sec,
                        recommended_processors=mf.suggested_processors,
                        potential_risks=mf.adverse_processing_risks,
                        better_in_mix=False,
                    )
                )

    if perceptual_dyn is not None:
        for pd_ind in perceptual_dyn.indicators:
            if pd_ind.indicator_id in ("pumping_risk", "transient_smearing") and pd_ind.confidence >= 0.62:
                findings.append(
                    MasteringDiagnostic(
                        finding_id=f"dyn_perceptual_{pd_ind.indicator_id}",
                        domain="dynamics",
                        description=pd_ind.interpretation,
                        severity=pd_ind.severity,
                        confidence=pd_ind.confidence,
                        supporting_measurements=pd_ind.supporting_measurements,
                        recommended_processors=["limiter", "bus_comp"],
                        potential_risks=["Slow compressor attack (>=30 ms) and sidechain HPF (>=90 Hz) reduce low-end pumping and preserve leading transients."],
                        better_in_mix=False,
                    )
                )

    return findings


def build_processor_guidance(
    *,
    loudness: LoudnessMetrics,
    loud_dist: LoudnessDistribution,
    transients: TransientAnalysis,
    stereo: StereoMetrics,
    spectrum_8: SpectrumBands,
    spectral: SpectralIntelligence,
    preflight: DiagnosticsInfo,
    diagnostics: list[MasteringDiagnostic],
    target_lufs: float,
    ceiling_dbtp: float,
    ref_intel: Optional[ReferenceIntelligence] = None,
) -> list[ProcessorGuidanceItem]:
    """Connect diagnostic evidence to all 16 supported `recipe.v1` modules with conflict protection."""
    by_id = {d.finding_id: d for d in diagnostics}
    already_squashed = "dyn_already_heavily_compressed_or_clipped" in by_id
    guidance: list[ProcessorGuidanceItem] = []

    # 1. pre_stage
    need_headroom = loudness.true_peak_dbtp > -1.5 or abs(preflight.dc_offset) > 1e-4 or "low_excess_subsonic_energy" in by_id
    pre_gain = -2.0 if loudness.true_peak_dbtp > -0.5 else 0.0
    hpf_hz = 28.0 if "low_excess_subsonic_energy" in by_id else 22.0
    guidance.append(
        ProcessorGuidanceItem(
            module="pre_stage",
            action="engage_corrective" if need_headroom else "engage_corrective",
            priority="primary" if need_headroom else "secondary",
            confidence=0.90,
            rationale="Remove DC offset, gently roll off subsonic rumble below audible fundamentals, and establish clean internal headroom.",
            supporting_finding_ids=[k for k in ("low_excess_subsonic_energy", "dyn_already_heavily_compressed_or_clipped") if k in by_id],
            conservative_starting_params={"gain_db": pre_gain, "remove_dc": True, "hpf_hz": hpf_hz, "hpf_slope_db": 18},
            tradeoffs="Avoid setting hpf_hz above 35-40 Hz unless subsonic rumble is confirmed.",
        )
    )

    # 2. eq (Static + Dynamic EQ capability)
    eq_findings = [
        k
        for k in (
            "mid_low_mid_density",
            "mid_persistent_narrowband_resonance",
            "mid_dynamic_upper_mid_buildup",
            "mid_potential_upper_mid_glare",
            "hf_brighter_than_reference",
        )
        if k in by_id
    ]
    has_dyn_eq_need = "mid_dynamic_upper_mid_buildup" in by_id or "mid_persistent_narrowband_resonance" in by_id
    if eq_findings or (ref_intel is not None and max((abs(v) for v in ref_intel.broad_8band_delta_db.values()), default=0.0) >= 2.5):
        guidance.append(
            ProcessorGuidanceItem(
                module="eq",
                capability_variant="minimum_phase_with_dynamic_bell" if has_dyn_eq_need else "minimum_phase_tonal",
                action="engage_corrective",
                priority="primary",
                confidence=0.82,
                rationale=(
                    "Apply conservative tonal shaping (+/-0.5 to 2.5 dB). Use `dynamic_db` on minimum-phase `bell` bands "
                    "for intermittent resonances or upper-mid surges before resorting to deep static cuts."
                ),
                supporting_finding_ids=eq_findings,
                conservative_starting_params={"phase_mode": "minimum", "auto_gain": False},
                conflicts_with=["spectral_balance"] if "spectral_balance" in [m for d in diagnostics for m in d.recommended_processors] else [],
                tradeoffs="Dynamic EQ requires `phase_mode: 'minimum'` and `type: 'bell'`; do not duplicate large EQ moves with `spectral_balance`.",
            )
        )
    else:
        guidance.append(
            ProcessorGuidanceItem(
                module="eq",
                action="bypass_recommended",
                priority="bypass",
                confidence=0.75,
                rationale="Broadband tonal balance shows no strong technical anomalies; bypass unless subtle +/-1 dB artistic shaping is desired.",
                tradeoffs="Unnecessary EQ alters phase and peak envelope without clear benefit.",
            )
        )

    # 3. deesser
    if "hf_sibilance_or_burst_indicator" in by_id:
        guidance.append(
            ProcessorGuidanceItem(
                module="deesser",
                action="engage_corrective",
                priority="secondary",
                confidence=0.74,
                rationale="Intermittent 6-12 kHz bursts detected; gentle high-band dynamic cut controls sibilance without dulling quiet passages.",
                supporting_finding_ids=["hf_sibilance_or_burst_indicator"],
                conservative_starting_params={"freq_hz": 7000.0, "q": 1.8, "threshold_db": -26.0, "max_cut_db": 2.0},
                conflicts_with=["exciter"],
                tradeoffs="Keep max_cut_db <= 2.5 dB to preserve vocal/cymbal air.",
            )
        )
    else:
        guidance.append(
            ProcessorGuidanceItem(
                module="deesser",
                action="bypass_recommended",
                priority="bypass",
                confidence=0.85,
                rationale="No excessive 6-12 kHz sibilant burst pattern measured.",
            )
        )

    # 4. resonance
    strong_res = [r for r in spectral.resonances if r.prominence_db >= 9.5 and r.confidence >= 0.65]
    if strong_res and len(strong_res) >= 2:
        guidance.append(
            ProcessorGuidanceItem(
                module="resonance",
                action="engage_corrective",
                priority="optional",
                confidence=0.68,
                rationale="Multiple persistent narrowband peaks detected; light spectral peak suppression can gently tame ringing.",
                supporting_finding_ids=["mid_persistent_narrowband_resonance"],
                conservative_starting_params={"low_hz": 250.0, "high_hz": 10000.0, "sensitivity_db": 14.0, "max_cut_db": 1.2},
                conflicts_with=["eq"],
                tradeoffs="Do not stack heavy static EQ notches and `resonance` on the same frequencies; keep max_cut_db <= 1.5 dB.",
            )
        )
    else:
        guidance.append(
            ProcessorGuidanceItem(
                module="resonance",
                action="bypass_recommended",
                priority="bypass",
                confidence=0.85,
                rationale="Single resonances are more transparently addressed with a targeted dynamic bell in `eq` rather than STFT suppression.",
            )
        )

    # 5. low_end
    if "low_inconsistent_bass_dynamics" in by_id or ("low_stereo_phase_cancellation" in by_id and "low_bass_transient_dominance" in by_id):
        guidance.append(
            ProcessorGuidanceItem(
                module="low_end",
                action="engage_corrective",
                priority="secondary",
                confidence=0.76,
                rationale="Coordinated low-band compression and width tightening stabilizes sub/bass foundation.",
                supporting_finding_ids=[k for k in ("low_inconsistent_bass_dynamics", "low_stereo_phase_cancellation") if k in by_id],
                conservative_starting_params={"crossover_hz": 140.0, "width": 0.65},
                conflicts_with=["multiband", "imager"],
                tradeoffs="If `low_end` is active, avoid redundant heavy low-band compression in `multiband`.",
            )
        )
    else:
        guidance.append(
            ProcessorGuidanceItem(
                module="low_end",
                action="bypass_recommended",
                priority="bypass",
                confidence=0.82,
                rationale="Dedicated low-end dynamics module not required; `imager.mono_below_hz` handles standard bass mono-centering cleanly.",
            )
        )

    # 6. bus_comp
    if already_squashed or loudness.crest_factor_db < 9.0:
        guidance.append(
            ProcessorGuidanceItem(
                module="bus_comp",
                action="bypass_recommended",
                priority="bypass",
                confidence=0.88,
                rationale="Source already has compact dynamics; bypassing bus compression preserves remaining punch.",
            )
        )
    else:
        guidance.append(
            ProcessorGuidanceItem(
                module="bus_comp",
                action="engage_creative" if loudness.crest_factor_db < 14.0 else "engage_corrective",
                priority="secondary",
                confidence=0.78,
                rationale="Gentle slow-attack bus glue (1-2 dB GR, SC HPF >= 90 Hz) unifies dynamics while letting transients pass.",
                supporting_finding_ids=[k for k in ("dyn_high_crest_wide_plr", "low_energy_driving_limiter") if k in by_id],
                conservative_starting_params={
                    "threshold_db": round(loudness.integrated_lufs - 1.5, 1),
                    "ratio": 1.5,
                    "attack_ms": 35.0,
                    "release_ms": 160.0,
                    "sc_hpf_hz": 100.0,
                    "max_gr_db": 2.5,
                    "mix": 0.85,
                },
                conflicts_with=["multiband"],
                tradeoffs="Avoid combining heavy `bus_comp` and `multiband` compression.",
            )
        )

    # 7. multiband
    if not already_squashed and "low_inconsistent_bass_dynamics" in by_id and "mid_dynamic_upper_mid_buildup" in by_id:
        guidance.append(
            ProcessorGuidanceItem(
                module="multiband",
                action="engage_corrective",
                priority="optional",
                confidence=0.70,
                rationale="Independent band-level dynamic swings in both bass and upper-mids justify gentle 3-band control (<= 2 dB GR).",
                supporting_finding_ids=["low_inconsistent_bass_dynamics", "mid_dynamic_upper_mid_buildup"],
                conservative_starting_params={"low_hz": 140.0, "high_hz": 3500.0},
                conflicts_with=["bus_comp", "low_end"],
                tradeoffs="Keep per-band ratio <= 1.6 and max_gr_db <= 2.5 dB to preserve natural spectral balance.",
            )
        )
    else:
        guidance.append(
            ProcessorGuidanceItem(
                module="multiband",
                action="bypass_recommended",
                priority="bypass",
                confidence=0.84,
                rationale="Whole-track dynamics do not require multi-band splitting; prefer broadband `bus_comp` or dynamic `eq`.",
            )
        )

    # 8. upward_comp
    if "dyn_wide_macro_loudness_range" in by_id and loud_dist.short_term_p10_lufs < loudness.integrated_lufs - 8.0:
        guidance.append(
            ProcessorGuidanceItem(
                module="upward_comp",
                action="engage_creative",
                priority="optional",
                confidence=0.68,
                rationale="Wide macro dynamic range; subtle upward lift (<= 1.5 dB) can raise low-level detail without clamping peaks.",
                supporting_finding_ids=["dyn_wide_macro_loudness_range"],
                conservative_starting_params={"threshold_db": -36.0, "ratio": 1.25, "max_boost_db": 1.5},
                tradeoffs="Raises noise floor slightly in very quiet acoustic tails.",
            )
        )
    else:
        guidance.append(
            ProcessorGuidanceItem(
                module="upward_comp",
                action="bypass_recommended",
                priority="bypass",
                confidence=0.88,
                rationale="Low-level sustain is already balanced; upward compression is unnecessary.",
            )
        )

    # 9. transient
    if already_squashed and transients.transient_punch_db < 7.5 and preflight.hard_clipped_samples < 50:
        guidance.append(
            ProcessorGuidanceItem(
                module="transient",
                action="engage_creative",
                priority="optional",
                confidence=0.62,
                rationale="Blunted micro-dynamic attacks; a subtle +0.8 to +1.5 dB attack lift may restore articulation if headroom allows.",
                supporting_finding_ids=["dyn_already_heavily_compressed_or_clipped"],
                conservative_starting_params={"attack_db": 1.0, "sustain_db": 0.0, "fast_ms": 5.0, "slow_ms": 80.0},
                conflicts_with=["clipper"],
                tradeoffs="Increases peak crest before the final limiter, reducing achievable loudness.",
            )
        )
    else:
        guidance.append(
            ProcessorGuidanceItem(
                module="transient",
                action="bypass_recommended",
                priority="bypass",
                confidence=0.86,
                rationale="Natural transient envelope is healthy; bypass transient shaping.",
            )
        )

    # 10. saturation
    if not already_squashed and loudness.crest_factor_db >= 12.0 and "mid_potential_upper_mid_glare" not in by_id:
        guidance.append(
            ProcessorGuidanceItem(
                module="saturation",
                action="engage_creative",
                priority="optional",
                confidence=0.65,
                rationale="Clean dynamic headroom allows subtle parallel tape/tube warmth (drive <= 1.5 dB, mix <= 0.2) if desired.",
                conservative_starting_params={"mode": "tape", "drive_db": 1.0, "mix": 0.18, "oversample": 4},
                conflicts_with=["exciter", "clipper"],
                tradeoffs="Bypass for pristine acoustic/classical transparency.",
            )
        )
    else:
        guidance.append(
            ProcessorGuidanceItem(
                module="saturation",
                action="bypass_recommended",
                priority="bypass",
                confidence=0.84,
                rationale="Bypass saturation to avoid adding harmonic density to already dense or upper-mid-forward material.",
            )
        )

    # 11. exciter
    if "hf_limited_bandwidth" in by_id and "hf_dense_brilliance_harshness" not in by_id:
        guidance.append(
            ProcessorGuidanceItem(
                module="exciter",
                action="engage_creative",
                priority="optional",
                confidence=0.66,
                rationale="Early HF roll-off can benefit from subtle high-band harmonic synthesis rather than noisy high-shelf EQ.",
                supporting_finding_ids=["hf_limited_bandwidth"],
                conservative_starting_params={"crossover_hz": 5500.0, "drive_db": 1.5, "mix": 0.08, "oversample": 4},
                conflicts_with=["deesser", "saturation"],
                tradeoffs="Keep mix <= 0.12 to avoid brittle high-frequency artifacts.",
            )
        )
    else:
        guidance.append(
            ProcessorGuidanceItem(
                module="exciter",
                action="bypass_recommended",
                priority="bypass",
                confidence=0.88,
                rationale="High-frequency extension is adequate; harmonic excitation is unnecessary.",
            )
        )

    # 12. spectral_balance
    if ref_intel is not None and ref_intel.structural_similarity_confidence >= 0.65:
        guidance.append(
            ProcessorGuidanceItem(
                module="spectral_balance",
                action="engage_creative",
                priority="optional",
                confidence=round(ref_intel.confidence * 0.85, 2),
                rationale="Reference track provided; only use gentle bounded `spectral_balance` (strength <= 0.25, max_change_db <= 1.5) if not already shaping via `eq`.",
                conflicts_with=["eq"],
                tradeoffs="Never force 1:1 reference curve matching across different arrangements; prefer manual `eq` bands.",
            )
        )
    else:
        guidance.append(
            ProcessorGuidanceItem(
                module="spectral_balance",
                action="bypass_recommended",
                priority="bypass",
                confidence=0.90,
                rationale="No high-similarity reference target requires automatic 8-band curve matching; prefer targeted `eq`.",
            )
        )

    # 13. imager & 14. dynamic_stereo
    if "stereo_phase_or_mono_loss" in by_id or "stereo_section_width_contrast" in by_id:
        guidance.append(
            ProcessorGuidanceItem(
                module="dynamic_stereo",
                action="engage_corrective",
                priority="secondary",
                confidence=0.80,
                rationale="Dynamic side/mid ratio bounding protects mono fold-down while preserving natural section width changes.",
                supporting_finding_ids=[k for k in ("stereo_phase_or_mono_loss", "stereo_section_width_contrast") if k in by_id],
                conservative_starting_params={
                    "crossover_hz": 160.0,
                    "low_width": 0.6,
                    "high_width": 1.0,
                    "max_side_mid_ratio": 0.95,
                    "release_ms": 140.0,
                },
                conflicts_with=["imager"],
                tradeoffs="Bypass static `imager` if `dynamic_stereo` is active to avoid double M/S crossover filtering.",
            )
        )
        guidance.append(
            ProcessorGuidanceItem(
                module="imager",
                action="bypass_recommended",
                priority="bypass",
                confidence=0.80,
                rationale="Prefer `dynamic_stereo` over static `imager` when phase/section width control is needed.",
                conflicts_with=["dynamic_stereo"],
            )
        )
    elif "low_stereo_phase_cancellation" in by_id:
        guidance.append(
            ProcessorGuidanceItem(
                module="imager",
                action="engage_corrective",
                priority="secondary",
                confidence=0.82,
                rationale="Tighten low-frequency stereo spread below 140 Hz while keeping mid/high width neutral (1.0).",
                supporting_finding_ids=["low_stereo_phase_cancellation"],
                conservative_starting_params={
                    "mono_below_hz": 140.0,
                    "low_width": 0.0,
                    "mid_width": 1.0,
                    "high_width": 1.0,
                    "protect_mono": True,
                },
                conflicts_with=["dynamic_stereo", "low_end"],
                tradeoffs="Keep high_width <= 1.05 to preserve center image stability.",
            )
        )
        guidance.append(
            ProcessorGuidanceItem(
                module="dynamic_stereo",
                action="bypass_recommended",
                priority="bypass",
                confidence=0.82,
                rationale="Static low-band centering in `imager` is sufficient.",
            )
        )
    else:
        guidance.append(
            ProcessorGuidanceItem(
                module="imager",
                action="bypass_recommended",
                priority="bypass",
                confidence=0.80,
                rationale="Stereo coherence and low-end mono correlation are already stable; bypass imaging unless subtle air width (<=1.05) is desired.",
            )
        )
        guidance.append(
            ProcessorGuidanceItem(
                module="dynamic_stereo",
                action="bypass_recommended",
                priority="bypass",
                confidence=0.85,
                rationale="No stereo phase instability or excessive side-to-mid surges detected.",
            )
        )

    # 15. clipper
    req_gain = target_lufs - loudness.integrated_lufs
    est_peak_excess = max(0.0, req_gain - (ceiling_dbtp - loudness.true_peak_dbtp))
    if not already_squashed and est_peak_excess > 4.5 and transients.percussive_activity_ratio >= 0.05:
        guidance.append(
            ProcessorGuidanceItem(
                module="clipper",
                action="engage_corrective",
                priority="optional",
                confidence=0.70,
                rationale="High percussive crest vs loudness target; 1-1.5 dB of 8x oversampled soft clipping can shave brief drum spikes so the final limiter works more transparently.",
                supporting_finding_ids=[k for k in ("dyn_high_crest_wide_plr", "low_bass_transient_dominance") if k in by_id],
                conservative_starting_params={"mode": "soft", "ceiling_db": round(ceiling_dbtp, 2), "drive_db": 1.0, "oversample": 8},
                conflicts_with=["saturation", "transient"],
                tradeoffs="Never clip sustained bass or vocals (>2 dB reduction causes audible grit).",
            )
        )
    else:
        guidance.append(
            ProcessorGuidanceItem(
                module="clipper",
                action="bypass_recommended",
                priority="bypass",
                confidence=0.86,
                rationale="Final oversampled lookahead limiter has sufficient peak budget without pre-clipping.",
            )
        )

    # 16. limiter (mandatory final safety stage)
    guidance.append(
        ProcessorGuidanceItem(
            module="limiter",
            action="mandatory_safety",
            priority="primary",
            confidence=0.99,
            rationale=(
                "Mandatory final True-Peak safety stage. Closed-loop optimizer will automatically fine-tune limiter "
                "gain trim and AAC/MP3 codec ceiling headroom within `max_gr_db`."
            ),
            conservative_starting_params={
                "target_lufs": target_lufs,
                "ceiling_dbtp": min(ceiling_dbtp, -1.0),
                "lookahead_ms": 2.5,
                "release_ms": 90.0,
                "oversample": 4,
                "max_gr_db": 4.5 if loudness.crest_factor_db >= 14.0 else 6.0,
            },
            tradeoffs="Lower `max_gr_db` (3.0-4.5 dB) prioritizes transient integrity over forcing loudness.",
        )
    )

    for v_mod, v_reason in (
        ("vocal_leveler", "Isolated vocal / stem leveling only; bypass on stereo mixes."),
        ("expander", "Bypassed by default; enable only for isolated vocal noise-floor control."),
        ("vocal_presence", "Bypassed by default; enable only when vocal clarity/presence evidence supports it."),
        ("plosive_control", "Bypassed by default; enable only when isolated vocal plosive bursts are detected."),
        ("breath_control", "Bypassed by default; enable only on isolated vocals with excessive breath level."),
    ):
        guidance.append(
            ProcessorGuidanceItem(
                module=v_mod,
                action="bypass_recommended",
                priority="optional",
                confidence=0.90,
                rationale=v_reason,
                conservative_starting_params={},
                tradeoffs="Keep bypassed unless explicitly justified by input_mode and measured evidence.",
            )
        )

    return guidance


def estimate_mastering_feasibility(
    *,
    loudness: LoudnessMetrics,
    loud_dist: LoudnessDistribution,
    transients: TransientAnalysis,
    spectrum_8: SpectrumBands,
    target_lufs: float,
    ceiling_dbtp: float,
    assumed_max_gr_budget_db: float = 6.0,
    prior_optimizer_summary: Optional[dict[str, Any]] = None,
) -> MasteringFeasibility:
    """Estimate technical feasibility and dynamic trade-offs of reaching `target_lufs` at `ceiling_dbtp`."""
    limitations = [
        "Pre-render feasibility estimate based on source statistics; actual achievable loudness depends on upstream EQ/dynamics changes and is verified post-render by the closed-loop optimizer.",
        "Estimates must not be interpreted as guaranteed loudness attainment.",
    ]

    if loudness.integrated_lufs <= -70.0:
        return MasteringFeasibility(
            requested_target_lufs=target_lufs,
            requested_ceiling_dbtp=ceiling_dbtp,
            assumed_max_gr_budget_db=assumed_max_gr_budget_db,
            required_loudness_gain_db=0.0,
            available_peak_headroom_db=0.0,
            estimated_peak_reduction_db=0.0,
            source_plr_db=0.0,
            classification="not_applicable_silent",
            dynamics_tradeoff_summary="Input audio is below the -70.0 LUFS loudness gating floor; loudness normalization is not applicable.",
            conservative_alternative_target_lufs=None,
            confidence=0.98,
            limitations=limitations,
            prior_optimizer_summary=prior_optimizer_summary,
        )

    req_gain = round(target_lufs - loudness.integrated_lufs, 2)
    avail_headroom = round(ceiling_dbtp - loudness.true_peak_dbtp, 2)
    raw_peak_red = max(0.0, req_gain - avail_headroom)
    # Account for loudness loss under peak reduction (~15% extra drive needed above 2.5 dB GR) + heavy sub-bass factor
    sub_penalty = 0.6 if spectrum_8.sub_20_60 > 6.5 else 0.0
    est_peak_red = round(raw_peak_red * (1.12 if raw_peak_red > 2.5 else 1.0) + (sub_penalty if raw_peak_red > 1.0 else 0.0), 2)

    alt_target: Optional[float] = None
    if est_peak_red <= 2.0:
        cls = "transparent"
        summary = (
            f"Target {target_lufs:.1f} LUFS requires {req_gain:+.1f} dB gain with ~{est_peak_red:.1f} dB peak management; "
            "achievable transparently with minimal limiting."
        )
        conf = 0.88
    elif est_peak_red <= assumed_max_gr_budget_db * 0.85:
        cls = "moderate_limiting"
        summary = (
            f"Target {target_lufs:.1f} LUFS requires {req_gain:+.1f} dB gain and ~{est_peak_red:.1f} dB peak reduction; "
            "feasible within standard mastering limiter budgets with mild transient rounding on tallest peaks."
        )
        conf = 0.80
    elif est_peak_red <= assumed_max_gr_budget_db + 3.0:
        cls = "challenging_needs_crest_control"
        safe_lufs = round(max(-24.0, loudness.integrated_lufs + avail_headroom + min(4.0, assumed_max_gr_budget_db * 0.75)), 1)
        alt_target = safe_lufs if safe_lufs < target_lufs - 0.4 else None
        summary = (
            f"Reaching {target_lufs:.1f} LUFS from PLR {loud_dist.plr_db:.1f} dB requires ~{est_peak_red:.1f} dB peak management, "
            f"approaching or exceeding the {assumed_max_gr_budget_db:.1f} dB limiter budget. Gentle upstream crest/sub-bass "
            f"control or a more conservative target ({safe_lufs:.1f} LUFS) is recommended."
        )
        conf = 0.76
    else:
        cls = "unlikely_transparent"
        safe_lufs = round(max(-24.0, loudness.integrated_lufs + avail_headroom + min(4.5, assumed_max_gr_budget_db * 0.8)), 1)
        alt_target = safe_lufs if safe_lufs < target_lufs - 0.5 else None
        summary = (
            f"Reaching {target_lufs:.1f} LUFS requires ~{est_peak_red:.1f} dB peak reduction against source PLR "
            f"{loud_dist.plr_db:.1f} dB (transient punch {transients.transient_punch_db:.1f} dB), which is unlikely to be "
            f"achieved transparently by limiting alone. Consider {safe_lufs:.1f} LUFS to preserve dynamics."
        )
        conf = 0.84

    if prior_optimizer_summary:
        if prior_optimizer_summary.get("transparent_limit_reached") and not prior_optimizer_summary.get("loudness_target_reached"):
            cls = "unlikely_transparent"
            achieved = prior_optimizer_summary.get("actual_lufs")
            if isinstance(achieved, (int, float)):
                alt_target = round(float(achieved), 1)
            limitations.append(
                "Incorporates empirical Pass 1 closed-loop optimizer result where dynamic guardrails capped loudness boost."
            )

    return MasteringFeasibility(
        requested_target_lufs=target_lufs,
        requested_ceiling_dbtp=ceiling_dbtp,
        assumed_max_gr_budget_db=assumed_max_gr_budget_db,
        required_loudness_gain_db=req_gain,
        available_peak_headroom_db=avail_headroom,
        estimated_peak_reduction_db=est_peak_red,
        source_plr_db=loud_dist.plr_db,
        classification=cls,  # type: ignore[arg-type]
        dynamics_tradeoff_summary=summary,
        conservative_alternative_target_lufs=alt_target,
        confidence=conf,
        limitations=limitations,
        prior_optimizer_summary=prior_optimizer_summary,
    )


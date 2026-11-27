from __future__ import annotations

from pathlib import Path

import numpy as np

from mastercli.io.loader import load_audio
from mastercli.metering.analyzer import _k_weight

# Dark-studio theme palette matching src/mastercli/ui/main_window.py
BG_FIG = "#1E1E24"
BG_AX = "#26262F"
GRID_COLOR = "#3A3A48"
TEXT_COLOR = "#EAEAF0"
MUTED_TEXT = "#94A3B8"
DRY_COLOR = "#94A3B8"
MASTER_COLOR = "#3B82F6"
TARGET_COLOR = "#10B981"
MOMENTARY_COLOR = "#F59E0B"


def _import_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        return plt
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for static QC plots. Install with: pip install -e .[plots]"
        ) from exc


def _style_axes(ax) -> None:
    ax.set_facecolor(BG_AX)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)
    ax.tick_params(colors=TEXT_COLOR, labelsize=9)
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)
    ax.title.set_color(TEXT_COLOR)
    ax.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.6, alpha=0.7)


def _compute_psd_db(audio: np.ndarray, sr: int, n_fft: int = 16384) -> tuple[np.ndarray, np.ndarray]:
    mono = 0.5 * (audio[:, 0] + audio[:, 1])
    step = n_fft // 2
    window = np.hanning(n_fft)
    psd = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    count = 0
    for start in range(0, max(1, len(mono) - n_fft + 1), step):
        seg = mono[start : start + n_fft]
        if len(seg) < n_fft:
            seg = np.pad(seg, (0, n_fft - len(seg)))
        mag = np.abs(np.fft.rfft(seg * window)) ** 2
        psd += mag
        count += 1
    psd /= max(1, count)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    db_spec = 10.0 * np.log10(psd + 1e-18)
    # Normalize relative to peak bin so curves sit cleanly in [-80, 0] dB
    db_spec = db_spec - float(np.max(db_spec))
    return freqs, db_spec


def _plot_spectrum_compare(
    dry_audio: np.ndarray,
    dry_sr: int,
    master_audio: np.ndarray,
    master_sr: int,
    out_path: Path,
) -> Path:
    plt = _import_pyplot()
    f_dry, db_dry = _compute_psd_db(dry_audio, dry_sr)
    f_mst, db_mst = _compute_psd_db(master_audio, master_sr)

    # Log-spaced smoothing grid from 20 Hz to 20 kHz
    grid_f = np.geomspace(20.0, min(20000.0, 0.49 * min(dry_sr, master_sr)), 240)
    dry_interp = np.interp(grid_f, f_dry, db_dry)
    mst_interp = np.interp(grid_f, f_mst, db_mst)

    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=130)
    fig.patch.set_facecolor(BG_FIG)
    _style_axes(ax)

    ax.semilogx(grid_f, dry_interp, color=DRY_COLOR, linewidth=1.4, alpha=0.85, label="Dry Mix")
    ax.semilogx(grid_f, mst_interp, color=MASTER_COLOR, linewidth=1.8, label="Master")
    ax.fill_between(grid_f, dry_interp, mst_interp, color=MASTER_COLOR, alpha=0.12)

    ax.set_xlim(20, 20000)
    ax.set_ylim(-65, 5)
    ticks = [20, 50, 100, 250, 500, 1000, 2000, 4000, 8000, 16000]
    labels = ["20", "50", "100", "250", "500", "1k", "2k", "4k", "8k", "16k"]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Relative Magnitude (dB)")
    ax.set_title("Spectral Comparison — Dry Mix vs. Master", fontsize=12, fontweight="bold", pad=10)
    legend = ax.legend(facecolor=BG_FIG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    legend.get_frame().set_alpha(0.9)

    fig.tight_layout()
    fig.savefig(out_path, facecolor=BG_FIG)
    plt.close(fig)
    return out_path


def _plot_lufs_timeline(
    master_audio: np.ndarray,
    sr: int,
    target_lufs: float,
    out_path: Path,
) -> Path:
    plt = _import_pyplot()
    eps = 1e-12
    kw = _k_weight(master_audio, sr)
    n = kw.shape[0]

    # Momentary (400 ms window, 100 ms hop)
    win_m = max(1, int(0.4 * sr))
    hop_m = max(1, int(0.1 * sr))
    t_m: list[float] = []
    v_m: list[float] = []
    for start in range(0, max(1, n - win_m + 1), hop_m):
        seg = kw[start : start + win_m]
        power = float(np.mean(seg[:, 0] ** 2) + np.mean(seg[:, 1] ** 2))
        t_m.append((start + 0.5 * win_m) / sr)
        v_m.append(max(-70.0, -0.691 + 10.0 * np.log10(max(power, eps))))

    # Short-Term (3 s window, 250 ms hop)
    win_s = max(1, int(3.0 * sr))
    hop_s = max(1, int(0.25 * sr))
    t_s: list[float] = []
    v_s: list[float] = []
    for start in range(0, max(1, n - win_s + 1), hop_s):
        seg = kw[start : start + win_s]
        power = float(np.mean(seg[:, 0] ** 2) + np.mean(seg[:, 1] ** 2))
        t_s.append((start + 0.5 * win_s) / sr)
        v_s.append(max(-70.0, -0.691 + 10.0 * np.log10(max(power, eps))))

    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=130)
    fig.patch.set_facecolor(BG_FIG)
    _style_axes(ax)

    ax.plot(t_m, v_m, color=MOMENTARY_COLOR, linewidth=1.1, alpha=0.65, label="Momentary (400 ms)")
    if len(t_s) >= 2:
        ax.plot(t_s, v_s, color=MASTER_COLOR, linewidth=2.0, label="Short-Term (3 s)")
    else:
        ax.scatter(t_s, v_s, color=MASTER_COLOR, s=30, label="Short-Term (3 s)")
    ax.axhline(target_lufs, color=TARGET_COLOR, linestyle="--", linewidth=1.4, label=f"Target ({target_lufs:.1f} LUFS)")

    all_vals = v_m + v_s + [target_lufs]
    y_min = max(-60.0, min(all_vals) - 4.0)
    y_max = min(0.0, max(all_vals) + 4.0)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Loudness (LUFS)")
    ax.set_title("Master Loudness Timeline (ITU-R BS.1770)", fontsize=12, fontweight="bold", pad=10)
    legend = ax.legend(facecolor=BG_FIG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    legend.get_frame().set_alpha(0.9)

    fig.tight_layout()
    fig.savefig(out_path, facecolor=BG_FIG)
    plt.close(fig)
    return out_path


def _plot_goniometer(master_audio: np.ndarray, out_path: Path) -> Path:
    plt = _import_pyplot()
    n = master_audio.shape[0]
    max_pts = 40000
    step = max(1, n // max_pts)
    L = master_audio[::step, 0]
    R = master_audio[::step, 1]

    # Standard goniometer rotation: +Y = Mid (L+R), +X = Side (R-L)
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    x = (R - L) * inv_sqrt2
    y = (L + R) * inv_sqrt2

    eps = 1e-12
    corr = float(np.dot(master_audio[:, 0], master_audio[:, 1]) / (
        np.linalg.norm(master_audio[:, 0]) * np.linalg.norm(master_audio[:, 1]) + eps
    ))

    fig, ax = plt.subplots(figsize=(5.5, 5.5), dpi=130)
    fig.patch.set_facecolor(BG_FIG)
    _style_axes(ax)

    # Unit circle & L/R diagonal reference guides
    theta = np.linspace(0.0, 2.0 * np.pi, 256)
    ax.plot(np.cos(theta), np.sin(theta), color=GRID_COLOR, linewidth=0.9, linestyle=":")
    ax.plot([-1.0, 1.0], [0.0, 0.0], color=GRID_COLOR, linewidth=0.8)
    ax.plot([0.0, 0.0], [-1.0, 1.0], color=GRID_COLOR, linewidth=0.8)
    ax.plot([-inv_sqrt2, inv_sqrt2], [inv_sqrt2, -inv_sqrt2], color=GRID_COLOR, linewidth=0.7, linestyle="--")
    ax.plot([-inv_sqrt2, inv_sqrt2], [-inv_sqrt2, inv_sqrt2], color=GRID_COLOR, linewidth=0.7, linestyle="--")

    ax.scatter(x, y, s=1.2, color=MASTER_COLOR, alpha=0.28, edgecolors="none")

    ax.text(0.0, 1.05, "MID (+M)", color=MUTED_TEXT, ha="center", va="bottom", fontsize=8)
    ax.text(1.04, 0.0, "SIDE (+S)", color=MUTED_TEXT, ha="left", va="center", fontsize=8)
    ax.text(-inv_sqrt2 - 0.06, inv_sqrt2 + 0.04, "L", color=TEXT_COLOR, ha="right", va="bottom", fontsize=9, fontweight="bold")
    ax.text(inv_sqrt2 + 0.06, inv_sqrt2 + 0.04, "R", color=TEXT_COLOR, ha="left", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xlim(-1.18, 1.18)
    ax.set_ylim(-1.18, 1.18)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"Stereo Goniometer (Phase Corr: {corr:+.3f})", fontsize=11, fontweight="bold", pad=12)

    fig.tight_layout()
    fig.savefig(out_path, facecolor=BG_FIG)
    plt.close(fig)
    return out_path


def export_qc_plots(
    dry_wav: str | Path,
    master_wav: str | Path,
    output_dir: str | Path | None = None,
    target_lufs: float = -14.0,
) -> dict[str, Path]:
    """Export three dark-theme static QC PNG charts into the session output folder.

    Generates:
    - spectrum_compare.png
    - lufs_timeline.png
    - goniometer.png
    """
    _import_pyplot()  # Fail fast with helpful message if matplotlib is missing

    dry_loaded = load_audio(dry_wav)
    master_loaded = load_audio(master_wav)

    out_dir = Path(output_dir) if output_dir is not None else Path(master_wav).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    spectrum_path = _plot_spectrum_compare(
        dry_loaded.data,
        dry_loaded.sample_rate,
        master_loaded.data,
        master_loaded.sample_rate,
        out_dir / "spectrum_compare.png",
    )
    lufs_path = _plot_lufs_timeline(
        master_loaded.data,
        master_loaded.sample_rate,
        target_lufs,
        out_dir / "lufs_timeline.png",
    )
    goniometer_path = _plot_goniometer(
        master_loaded.data,
        out_dir / "goniometer.png",
    )

    return {
        "spectrum_compare": spectrum_path,
        "lufs_timeline": lufs_path,
        "goniometer": goniometer_path,
    }

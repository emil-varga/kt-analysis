"""
2D frequency-temperature acoustic response heatmaps for 10 nm, 15 nm, and 20 nm nanochannels.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from kt_analysis.config import (
    CHANNEL_NAMES,
    CHANNELS,
    get_figure_path,
    get_processed_data_path,
    load_npy_dict,
    normalize_channel,
)
from kt_analysis.fitting import FitResult, discover_and_sort_sweeps, extract_temperature

CHANNEL_CONFIGS: dict[str, dict[str, Any]] = {
    "10nm": {
        **CHANNELS["10nm"],
        "N": 5, "adaptive_N": False,
        "vmax_d": 0.2, "vmax_c": 0.15,
        "inset_xlim": (2.12, 2.18), "inset_ylim": (10.0, 450.0), "inset_text_pos": (2.16, 380.0),
        "f0_tmax": 2.1768, "f1_tmax": 2.164, "f0_min_f": 40.0,
        "output_filename": "heatmap_10nm.png", "data_filename": "heatmap_10nm.npy",
    },
    "15nm": {
        **CHANNELS["15nm"],
        "N": 15, "adaptive_N": True,
        "vmax_d": 0.2, "vmax_c": 0.3,
        "inset_xlim": (2.12, 2.18), "inset_ylim": (50.0, 500.0), "inset_text_pos": (2.16, 400.0),
        "f0_tmax": 2.1755, "f1_tmax": 2.1666, "f0_min_f": None,
        "output_filename": "heatmap_15nm.png", "data_filename": "heatmap_15nm.npy",
    },
    "20nm": {
        **CHANNELS["20nm"],
        "N": 3, "adaptive_N": False,
        "vmax_d": 0.08, "vmax_c": 0.12,
        "inset_xlim": (2.12, 2.18), "inset_ylim": (50.0, 600.0), "inset_text_pos": (2.16, 500.0),
        "f0_tmax": 2.1788, "f1_tmax": 2.1745, "f0_min_f": None,
        "output_filename": "heatmap_20nm.png", "data_filename": "heatmap_20nm.npy",
    },
}

_HM_SIGNAL_KEYS = ("ydir_x (V)", "ydir_y (V)", "xcross_x (V)", "xcross_y (V)")


def load_heatmap_data(channel: str, filename: str | None = None) -> dict[str, Any]:
    """Load precomputed 2D heatmap dataset; fail loudly if it has not been generated yet."""
    ch = normalize_channel(channel)
    path = get_processed_data_path(filename or CHANNEL_CONFIGS[ch]["data_filename"])
    if not path.exists():
        raise FileNotFoundError(
            f"Processed heatmap file not found: {path}. "
            f"Run `python -m kt_analysis.heatmap --channel {ch}` first."
        )
    return load_npy_dict(path)


def _load_fit_overlay(fit_data: FitResult | dict | str | Path | None, cfg: dict[str, Any]) -> FitResult:
    if isinstance(fit_data, FitResult):
        return fit_data
    if isinstance(fit_data, dict):
        return FitResult.from_dict(fit_data)
    if isinstance(fit_data, (str, Path)):
        return FitResult.load(fit_data)
    if fit_data is not None:
        raise TypeError(f"Unsupported type for fit_data: {type(fit_data)}")

    path = get_processed_data_path(cfg["default_fit"])
    if not path.exists():
        raise FileNotFoundError(
            f"Fitted resonance file not found: {path}. "
            f"Run `python -m kt_analysis.fitting --channel {normalize_channel(folder=cfg['folder'])}` first."
        )
    return FitResult.load(path)


def _compute_heatmap_matrices(
    target: str | Path,
    channel_key: str,
    cfg: dict[str, Any],
    recalT: bool,
    progress: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    temp_source = "recalibrated" if recalT else "readout"
    files, _ = discover_and_sort_sweeps(target, temp_source=temp_source, ascending=True)

    f_sample = np.asarray(load_npy_dict(files[0])["f (Hz)"])
    df = float(f_sample[1] - f_sample[0])
    f_start = float(cfg["fmin"]) if cfg.get("fmin") is not None else float(f_sample[0])
    f_end = float(cfg["fmax"])
    for idx in (0, len(files) // 4, len(files) // 2, 3 * len(files) // 4, len(files) - 1):
        f_end = min(f_end, float(load_npy_dict(files[idx])["f (Hz)"][-1]))
    f_common = np.arange(f_start, f_end + 1e-6, df)

    N_default, adaptive_N = int(cfg["N"]), bool(cfg["adaptive_N"])
    Ts, Ps, direct_list, cross_list = [], [], [], []
    acc = {k: np.zeros_like(f_common) for k in _HM_SIGNAL_KEYS}
    T_sum = P_sum = 0.0
    count = 0

    def flush():
        nonlocal acc, T_sum, P_sum, count
        Ts.append(T_sum / count)
        Ps.append(P_sum / count)
        direct_list.append((acc["ydir_x (V)"] + 1j * acc["ydir_y (V)"]) / count)
        cross_list.append((acc["xcross_x (V)"] + 1j * acc["xcross_y (V)"]) / count)
        acc = {k: np.zeros_like(f_common) for k in _HM_SIGNAL_KEYS}
        T_sum = P_sum = 0.0
        count = 0

    for file in tqdm(files, desc=f"Generating {channel_key} heatmap", unit="sweep", disable=not progress):
        d = load_npy_dict(file)
        T = extract_temperature(d, temp_source=temp_source)
        P = float(d.get("pressure (Torr)", 0.0))
        f_raw = np.asarray(d["f (Hz)"])
        same_grid = len(f_raw) == len(f_common) and np.isclose(f_raw[-1], f_common[-1])
        for k in _HM_SIGNAL_KEYS:
            acc[k] += np.asarray(d[k]) if same_grid else np.interp(f_common, f_raw, np.asarray(d[k]))
        T_sum += T
        P_sum += P
        count += 1
        if count >= (5 if (adaptive_N and T <= 2.0) else N_default):
            flush()
    if count > 0:
        flush()

    Ts_arr, Ps_arr = np.array(Ts), np.array(Ps)
    order = np.argsort(Ts_arr)
    return Ts_arr[order], Ps_arr[order], f_common, np.array(direct_list)[order], np.array(cross_list)[order]


def generate_heatmap(
    folder: str | Path | None = None,
    channel: str | None = None,
    fit_data: FitResult | dict | str | Path | None = None,
    overlay_fits: bool = True,
    save_fig: bool = True,
    show_plots: bool = False,
    output_filename: str | None = None,
    save_data: bool = True,
    data_filename: str | None = None,
    use_cached_data: bool = False,
    progress: bool = True,
    color_f0: str = "cyan",
    color_f1: str = "red",
    marker_size: float = 0.25,
    show_legend: bool = True,
    filter_superfluid: bool = True,
    recalT: bool = True,
    vmax_direct: float | None = None,
    vmax_cross: float | None = None,
) -> plt.Figure:
    """Generate 2D frequency-temperature acoustic response heatmaps with optional fitted mode overlays."""
    plt.close("all")
    channel_key = normalize_channel(channel, folder)
    cfg = CHANNEL_CONFIGS[channel_key]
    data_path = get_processed_data_path(data_filename or cfg["data_filename"])

    if use_cached_data and data_path.exists():
        cached = load_npy_dict(data_path)
        Ts = np.asarray(cached["T (K)"])
        Ps = np.asarray(cached.get("P (Torr)", np.zeros_like(Ts)))
        f_common = np.asarray(cached["f (Hz)"])
        direct_signal = np.asarray(cached["direct (V)"])
        cross_signal = np.asarray(cached["cross (V)"])
    else:
        target = cfg["folder"] if folder is None else folder
        Ts, Ps, f_common, direct_signal, cross_signal = _compute_heatmap_matrices(
            target, channel_key, cfg, recalT=recalT, progress=progress
        )
        if save_data:
            np.save(
                data_path,
                {
                    "T (K)": Ts,
                    "P (Torr)": Ps,
                    "f (Hz)": f_common,
                    "direct (V)": direct_signal,
                    "cross (V)": cross_signal,
                    "channel": channel_key,
                },
            )
            print(f"Saved processed heatmap data to: {data_path}")

    fit_res = _load_fit_overlay(fit_data, cfg) if overlay_fits else None

    X, Y = np.meshgrid(Ts, f_common)
    vmax_d = vmax_direct if vmax_direct is not None else float(cfg["vmax_d"])
    vmax_c = vmax_cross if vmax_cross is not None else float(cfg["vmax_c"])
    Tl = 2.1713
    x1, x2 = cfg["inset_xlim"]
    y1, y2 = cfg["inset_ylim"]
    tx, ty = cfg["inset_text_pos"]

    fig, axes = plt.subplots(1, 2, figsize=(5.14 * 2 / 3, 2), constrained_layout=True)
    insets = []
    for ax, signal, vmax, title in zip(axes, (direct_signal, cross_signal), (vmax_d, vmax_c), ("Direct", "Cross")):
        ax.pcolormesh(X, Y, signal.real.T, vmin=0, vmax=vmax, cmap="inferno")
        ax.tick_params(top=True, right=True, direction="in", color="white", width=2, labelsize=7)
        ax.axvline(Tl, ls="--", color="white", lw=1)
        ax.set_xlim([1.25, 2.18])
        ax.set_ylim([f_common.min(), cfg["fmax"]])
        ax.set_title(title, fontsize=7)
        ax.set_xlabel(r"$T$ (K)", fontsize=7)

        axins = ax.inset_axes([0.05, 0.05, 0.47, 0.47], xlim=(x1, x2), ylim=(y1, y2), xticklabels=[], yticklabels=[])
        axins.pcolormesh(X, Y, signal.real.T, vmin=0, vmax=vmax * 0.75, cmap="inferno")
        axins.tick_params(top=True, right=True, direction="in", color="white")
        axins.axvline(Tl, ls="--", color="white", lw=1)
        axins.text(tx, ty, r"$T_{\lambda}$", color="white", fontsize=7)
        ax.indicate_inset_zoom(axins, edgecolor="white", lw=2)
        for spine in axins.spines.values():
            spine.set_color("white")
        insets.append(axins)
    axes[0].set_ylabel("Frequency (Hz)", fontsize=7)

    if fit_res is not None:
        T_fit = np.asarray(fit_res.T)
        mode_pairs = (
            (np.asarray(fit_res.f01_dir), np.asarray(fit_res.f02_dir)),
            (np.asarray(fit_res.f01_cr), np.asarray(fit_res.f02_cr)),
        )
        for ax, axins, (f01, f02) in zip(axes, insets, mode_pairs):
            m1, m2 = ~np.isnan(f01), ~np.isnan(f02)
            if filter_superfluid:
                m1 &= T_fit <= cfg["f0_tmax"]
                m2 &= T_fit <= cfg["f1_tmax"]
                if cfg.get("f0_min_f") is not None:
                    m1 &= f01 >= cfg["f0_min_f"]
                if channel_key == "20nm":
                    m2 &= ~((T_fit > 2.16) & (f02 > 1000.0))

            for target_ax, with_label in ((ax, True), (axins, False)):
                target_ax.plot(T_fit[m1], f01[m1], "o", color=color_f0, ms=marker_size, label=r"$f_0$" if with_label else None)
                target_ax.plot(T_fit[m2], f02[m2], "o", color=color_f1, ms=marker_size, label=r"$f_1$" if with_label else None)

            if show_legend:
                ax.legend(
                    loc="upper right", framealpha=0.4, facecolor="black",
                    edgecolor="white", fontsize=6, labelcolor="white",
                )

    if save_fig:
        out_path = get_figure_path(output_filename or cfg["output_filename"])
        fig.savefig(out_path, dpi=600, transparent=True)
        print(f"Saved heatmap figure to: {out_path}")
    if show_plots:
        plt.show()
    return fig


def generate_all_heatmaps(
    channels: Sequence[str] = CHANNEL_NAMES,
    save_fig: bool = True,
    save_data: bool = True,
    show_plots: bool = False,
    progress: bool = True,
    use_cached_data: bool = False,
) -> dict[str, plt.Figure]:
    """Generate response heatmaps for all specified channels."""
    return {
        ch: generate_heatmap(
            channel=ch, save_fig=save_fig, save_data=save_data,
            show_plots=show_plots, progress=progress, use_cached_data=use_cached_data,
        )
        for ch in channels
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate 2D acoustic response heatmaps.")
    parser.add_argument("--channel", choices=[*CHANNEL_NAMES, "all"], default="all")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--no-save-data", action="store_true")
    parser.add_argument("--cached", action="store_true")
    args = parser.parse_args()

    targets = CHANNEL_NAMES if args.channel == "all" else (args.channel,)
    generate_all_heatmaps(
        channels=targets, save_fig=True, save_data=not args.no_save_data,
        show_plots=args.show, use_cached_data=args.cached,
    )

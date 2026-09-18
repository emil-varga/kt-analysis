"""
Heatmap generation for nanochannel acoustic response sweeps.

Constructs 2D frequency-temperature response amplitude color meshes
for direct and cross acoustic modes across the lambda transition
for 10 nm, 15 nm, and 20 nm confinements, with optional overlay
of fitted resonance frequencies. Saves both publication-ready figures
and processed 2D heatmap datasets in .npy format.
"""

import argparse
import importlib
import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

import matplotlib

# if os.environ.get("DISPLAY") is None:
#     matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from tqdm import tqdm
except ImportError:

    def tqdm(iterable, *args, **kwargs):
        return iterable


from kt_analysis.config import get_figure_path, get_processed_data_path, get_raw_data_path
from kt_analysis.fitting import FitResult, RtoT, discover_and_sort_sweeps

CHANNEL_CONFIGS: Dict[str, Dict[str, Any]] = {
    "10nm": {
        "folder": "10nm_cooldown",
        "default_fit": "10nm_meas31_cool.npy",
        "fit_module": "kt_analysis.channel_10nm",
        "fit_runner": "run_10nm_analysis",
        "fcut": 1400.0,
        "fmin": 10.0,
        "N": 5,
        "adaptive_N": False,
        "vmax_d": 0.2,
        "vmax_c": 0.15,
        "inset_xlim": (2.12, 2.18),
        "inset_ylim": (10.0, 450.0),
        "inset_text_pos": (2.16, 380.0),
        "f0_tmax": 2.1768,
        "f1_tmax": 2.164,
        "f0_min_f": 40.0,
        "output_filename": "heatmap_10nm.png",
        "data_filename": "heatmap_10nm.npy",
    },
    "15nm": {
        "folder": "15nm_cooldown",
        "default_fit": "15nm_meas6_cool.npy",
        "fit_module": "kt_analysis.channel_15nm",
        "fit_runner": "run_15nm_analysis",
        "fcut": 1500.0,
        "fmin": 10.0,
        "N": 15,
        "adaptive_N": True,
        "vmax_d": 0.2,
        "vmax_c": 0.3,
        "inset_xlim": (2.12, 2.18),
        "inset_ylim": (50.0, 500.0),
        "inset_text_pos": (2.16, 400.0),
        "f0_tmax": 2.1755,
        "f1_tmax": 2.1666,
        "f0_min_f": None,
        "output_filename": "heatmap_15nm.png",
        "data_filename": "heatmap_15nm.npy",
    },
    "20nm": {
        "folder": "20nm_cooldown",
        "default_fit": "20nm_meas782_cool.npy",
        "fit_module": "kt_analysis.channel_20nm",
        "fit_runner": "run_20nm_analysis",
        "fcut": 1500.0,
        "fmin": 10.0,
        "N": 3,
        "adaptive_N": False,
        "vmax_d": 0.08,
        "vmax_c": 0.12,
        "inset_xlim": (2.12, 2.18),
        "inset_ylim": (50.0, 600.0),
        "inset_text_pos": (2.16, 500.0),
        "f0_tmax": 2.1788,
        "f1_tmax": 2.1745,
        "f0_min_f": None,
        "output_filename": "heatmap_20nm.png",
        "data_filename": "heatmap_20nm.npy",
    },
}


def normalize_channel(
    channel: Optional[str] = None,
    folder: Optional[Union[str, Path]] = None,
) -> str:
    """
    Normalize channel or folder identifier to one of '10nm', '15nm', '20nm'.

    Parameters
    ----------
    channel : str, optional
        Channel string (e.g., '10', '10nm', 'channel_10nm').
    folder : str or Path, optional
        Folder name or path (e.g., '10nm_cooldown').

    Returns
    -------
    str
        Canonical channel key ('10nm', '15nm', or '20nm').
    """
    if channel:
        ch = str(channel).strip().lower()
        if "10" in ch:
            return "10nm"
        if "20" in ch:
            return "20nm"
        if "15" in ch:
            return "15nm"
    if folder:
        f_str = str(folder).strip().lower()
        if "10" in f_str:
            return "10nm"
        if "20" in f_str:
            return "20nm"
        if "15" in f_str:
            return "15nm"
    return "15nm"


def load_heatmap_data(
    channel: str = "15nm",
    filename: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Load precomputed 2D response heatmap dataset in .npy format.

    Parameters
    ----------
    channel : str, default '15nm'
        Channel identifier ('10nm', '15nm', '20nm').
    filename : str, optional
        Custom filename in data/processed/. If None, uses default for channel.

    Returns
    -------
    dict
        Dictionary containing temperature ('T'), frequency ('f'), direct ('direct'),
        and cross ('cross') response matrices and pressure ('P').
    """
    channel_key = normalize_channel(channel)
    cfg = CHANNEL_CONFIGS[channel_key]
    target_name = filename if filename is not None else cfg["data_filename"]
    path = get_processed_data_path(target_name)
    if not path.exists():
        # If cache does not exist, compute and save it
        print(f"Processed heatmap file {path} not found. Generating...")
        generate_heatmap(channel=channel_key, save_data=True, save_fig=False, progress=False)
    return np.load(path, allow_pickle=True).item()


def generate_heatmap(
    folder: Optional[Union[str, Path]] = None,
    channel: Optional[str] = None,
    fit_data: Optional[Union[FitResult, dict, str, Path]] = None,
    overlay_fits: bool = True,
    save_fig: bool = True,
    show_plots: bool = False,
    output_filename: Optional[str] = None,
    save_data: bool = True,
    data_filename: Optional[str] = None,
    use_cached_data: bool = False,
    progress: bool = True,
    color_f0: str = "cyan",
    color_f1: str = "red",
    marker_size: float = 0.25,
    show_legend: bool = True,
    filter_superfluid: bool = True,
    recalT: bool = True,
    subtract_baseline: bool = True,
    baseline_percentile: float = 10.0,
    vmax_direct: Optional[float] = None,
    vmax_cross: Optional[float] = None,
) -> plt.Figure:
    """
    Generate 2D acoustic response frequency vs temperature heatmaps with optional fitted frequencies overlay.

    Supports 10 nm, 15 nm, and 20 nm nanochannel confinements. Automatically harmonizes
    differing sweep frequency grids, removes DC baseline offsets across measurement runs,
    and optionally saves processed 2D mesh matrices to .npy format.

    Parameters
    ----------
    folder : str or Path, optional
        Folder containing raw sweep .npy files or confinement name. Defaults to the confinement for `channel`.
    channel : str, optional
        Channel identifier ('10nm', '15nm', or '20nm'). If None, inferred from `folder` or defaults to '15nm'.
    fit_data : FitResult, dict, str, or Path, optional
        Fitted resonance frequencies to plot on top of the heatmap. If None and overlay_fits is True,
        loads from the precomputed channel dataset in data/processed/.
    overlay_fits : bool, default True
        Whether to overlay fitted resonance frequency modes on top of the heatmap.
    save_fig : bool, default True
        Whether to save figure to the figures folder.
    show_plots : bool, default False
        Whether to call plt.show().
    output_filename : str, optional
        Filename to save within the figures directory. Defaults to 'heatmap_<channel>.png'.
    save_data : bool, default True
        Whether to save processed 2D frequency-temperature response arrays to data/processed/<data_filename>.npy.
    data_filename : str, optional
        Filename for saving processed heatmap data in data/processed/. Defaults to 'heatmap_<channel>.npy'.
    use_cached_data : bool, default False
        If True and cached .npy file exists, loads data directly from disk instead of reprocessing sweeps.
    progress : bool, default True
        Whether to display a progress bar when processing raw sweeps.
    color_f0 : str, default "cyan"
        Marker color for mode 0 ($f_0$).
    color_f1 : str, default "red"
        Marker color for mode 1 ($f_1$).
    marker_size : float, default 0.25
        Point marker size for overlaid frequencies.
    show_legend : bool, default True
        Whether to display a legend for the overlaid modes in each panel.
    filter_superfluid : bool, default True
        Whether to filter out high-temperature post-transition fitting artifacts near and above T_lambda.
    recalT : bool, default True
        Whether to recalibrate temperature from thermometer resistance using RtoT().
    subtract_baseline : bool, default True
        Whether to subtract the baseline noise floor per sweep (10th percentile by default)
        to remove DC level discontinuities across different lock-in runs.
    baseline_percentile : float, default 10.0
        Percentile of the sweep response to treat as the background baseline.
    vmax_direct : float, optional
        Maximum amplitude limit for Direct colormap. If None, uses channel default.
    vmax_cross : float, optional
        Maximum amplitude limit for Cross colormap. If None, uses channel default.

    Returns
    -------
    matplotlib.figure.Figure
        The constructed matplotlib figure object.
    """
    plt.close("all")

    channel_key = normalize_channel(channel, folder)
    cfg = CHANNEL_CONFIGS[channel_key]

    target_data_filename = data_filename if data_filename is not None else cfg["data_filename"]
    data_path = get_processed_data_path(target_data_filename)

    loaded_from_cache = False
    if use_cached_data and data_path.exists():
        cached_dict = np.load(data_path, allow_pickle=True).item()
        Ts = np.asarray(cached_dict["T"])
        f_common = np.asarray(cached_dict["f"])
        xdir_rs = np.asarray(cached_dict["direct"])
        xcr_rs = np.asarray(cached_dict["cross"])
        Ps = np.asarray(cached_dict.get("P", np.zeros_like(Ts)))
        loaded_from_cache = True

    if not loaded_from_cache:
        target = cfg["folder"] if folder is None else folder
        files, _ = discover_and_sort_sweeps(target, recalT=recalT, ascending=True)
        if not files:
            raise FileNotFoundError(f"No .npy sweep files found for target '{target}'")

        # Construct unified common frequency grid
        sample_d = np.load(files[0], allow_pickle=True).item()
        f_sample = np.array(sample_d["f (Hz)"])
        df = float(f_sample[1] - f_sample[0])
        f_start = float(cfg["fmin"]) if cfg.get("fmin") is not None else float(f_sample[0])
        f_end = float(cfg["fcut"])

        # Check sweep boundaries across representative files
        for sample_file in [files[0], files[len(files) // 4], files[len(files) // 2], files[3 * len(files) // 4], files[-1]]:
            f_check = np.load(sample_file, allow_pickle=True).item()["f (Hz)"]
            f_end = min(f_end, float(f_check[-1]))

        f_common = np.arange(f_start, f_end + 1e-6, df)

        # Accumulate and average sweeps
        N_default = int(cfg["N"])
        adaptive_N = bool(cfg.get("adaptive_N", False))

        Ts = []
        Ps = []
        xdir_rs = []
        xcr_rs = []

        count = 0
        ydir_xs = np.zeros_like(f_common)
        ydir_ys = np.zeros_like(f_common)
        xcross_xs = np.zeros_like(f_common)
        xcross_ys = np.zeros_like(f_common)
        Tss = 0.0
        Pss = 0.0

        for file in tqdm(
            files,
            desc=f"Generating {channel_key} heatmap",
            unit="sweep",
            disable=not progress,
        ):
            d = np.load(file, allow_pickle=True).item()
            R = d.get("TTRG_B (ohm)", 0.0)
            T = RtoT(R) if (recalT and R > 0) else d.get("TTRG_B (K)", 0.0)
            P = d.get("pressure (Torr)", 0.0)

            f_raw = np.array(d["f (Hz)"])
            if len(f_raw) == len(f_common) and np.isclose(f_raw[-1], f_common[-1]):
                yd_x = np.array(d["ydir_x (V)"])
                yd_y = np.array(d["ydir_y (V)"])
                xc_x = np.array(d["xcross_x (V)"])
                xc_y = np.array(d["ycross_x (V)"])
            else:
                yd_x = np.interp(f_common, f_raw, np.array(d["ydir_x (V)"]))
                yd_y = np.interp(f_common, f_raw, np.array(d["ydir_y (V)"]))
                xc_x = np.interp(f_common, f_raw, np.array(d["xcross_x (V)"]))
                xc_y = np.interp(f_common, f_raw, np.array(d["ycross_x (V)"]))

            ydir_xs += yd_x
            ydir_ys += yd_y
            xcross_xs += xc_x
            xcross_ys += xc_y
            Tss += T
            Pss += P
            count += 1

            N_target = 5 if (adaptive_N and T <= 2.0) else N_default
            if count >= N_target:
                yd_r = np.abs(ydir_xs / count + 1j * ydir_ys / count)
                xc_r = np.abs(xcross_xs / count + 1j * xcross_ys / count)

                if subtract_baseline:
                    yd_r = np.clip(yd_r - np.percentile(yd_r, baseline_percentile), 0, None)
                    xc_r = np.clip(xc_r - np.percentile(xc_r, baseline_percentile), 0, None)

                Ts.append(Tss / count)
                Ps.append(Pss / count)
                xdir_rs.append(yd_r)
                xcr_rs.append(xc_r)

                ydir_xs = np.zeros_like(f_common)
                ydir_ys = np.zeros_like(f_common)
                xcross_xs = np.zeros_like(f_common)
                xcross_ys = np.zeros_like(f_common)
                Tss = 0.0
                Pss = 0.0
                count = 0

        if count > 0:
            yd_r = np.abs(ydir_xs / count + 1j * ydir_ys / count)
            xc_r = np.abs(xcross_xs / count + 1j * xcross_ys / count)
            if subtract_baseline:
                yd_r = np.clip(yd_r - np.percentile(yd_r, baseline_percentile), 0, None)
                xc_r = np.clip(xc_r - np.percentile(xc_r, baseline_percentile), 0, None)
            Ts.append(Tss / count)
            Ps.append(Pss / count)
            xdir_rs.append(yd_r)
            xcr_rs.append(xc_r)

        xdir_rs = np.array(xdir_rs)
        xcr_rs = np.array(xcr_rs)

        Tsarg = np.argsort(Ts)
        Ts = np.sort(Ts)
        xdir_rs = xdir_rs[Tsarg]
        xcr_rs = xcr_rs[Tsarg]

        # Save processed heatmap data in .npy format
        if save_data:
            heatmap_data = {
                "T (K)": Ts,
                "P (Torr)": Ps,
                "f (Hz)": f_common,
                "direct (V)": xdir_rs,
                "cross (V)": xcr_rs,
                "T": Ts,
                "P": Ps,
                "f": f_common,
                "direct": xdir_rs,
                "cross": xcr_rs,
                "channel": channel_key,
                "baseline_subtracted": subtract_baseline,
            }
            np.save(data_path, heatmap_data)
            print(f"Saved processed heatmap data to: {data_path}")

            # If saving 15nm default, also save to heatmap.npy for backward compatibility
            if channel_key == "15nm" and target_data_filename != "heatmap.npy" and data_filename is None:
                compat_data_path = get_processed_data_path("heatmap.npy")
                np.save(compat_data_path, heatmap_data)
                print(f"Saved backward-compatible heatmap data to: {compat_data_path}")

    # Load fitted resonance frequencies if overlay is requested
    fit_res: Optional[FitResult] = None
    if overlay_fits:
        if fit_data is not None:
            if isinstance(fit_data, FitResult):
                fit_res = fit_data
            elif isinstance(fit_data, dict):
                fit_res = FitResult.from_dict(fit_data)
            elif isinstance(fit_data, (str, Path)):
                fit_res = FitResult.load(fit_data)
            else:
                raise TypeError(f"Unsupported type for fit_data: {type(fit_data)}")
        else:
            default_processed = get_processed_data_path(cfg["default_fit"])
            if default_processed.exists():
                fit_res = FitResult.load(default_processed)
            else:
                try:
                    mod = importlib.import_module(cfg["fit_module"])
                    runner = getattr(mod, cfg["fit_runner"])
                    data_dict = runner(save=True)
                    fit_res = FitResult.from_dict(data_dict)
                except Exception as exc:
                    print(f"Warning: Could not compute or load default fit data: {exc}")
                    fit_res = None

    X, Y = np.meshgrid(Ts, f_common)

    vmax_d = vmax_direct if vmax_direct is not None else float(cfg["vmax_d"])
    vmax_c = vmax_cross if vmax_cross is not None else float(cfg["vmax_c"])

    fig, ax = plt.subplots(1, 2, figsize=(5.14 * 2 / 3, 2), constrained_layout=True)
    ax[0].pcolormesh(X, Y, xdir_rs.T, vmin=0, vmax=vmax_d, cmap="inferno")
    ax[1].pcolormesh(X, Y, xcr_rs.T, vmin=0, vmax=vmax_c, cmap="inferno")

    ax[0].tick_params(top=True, right=True, direction="in", color="white", width=2, labelsize=7)
    ax[1].tick_params(top=True, right=True, direction="in", color="white", width=2, labelsize=7)

    Tl = 2.1713
    ax[0].axvline(Tl, ls="--", color="white", lw=1)
    ax[1].axvline(Tl, ls="--", color="white", lw=1)

    ax[0].set_xlim([1.25, 2.18])
    ax[1].set_xlim([1.25, 2.18])
    ax[0].set_ylim([f_common.min(), cfg["fcut"]])
    ax[1].set_ylim([f_common.min(), cfg["fcut"]])

    ax[0].set_title("Direct", fontsize=7)
    ax[1].set_title("Cross", fontsize=7)
    ax[0].set_ylabel("Frequency (Hz)", fontsize=7)
    ax[0].set_xlabel(r"$T$ (K)", fontsize=7)
    ax[1].set_xlabel(r"$T$ (K)", fontsize=7)

    # Insets
    x1, x2 = cfg["inset_xlim"]
    y1, y2 = cfg["inset_ylim"]
    tx, ty = cfg["inset_text_pos"]

    axins0 = ax[0].inset_axes([0.05, 0.05, 0.47, 0.47], xlim=(x1, x2), ylim=(y1, y2), xticklabels=[], yticklabels=[])
    axins0.pcolormesh(X, Y, xdir_rs.T, vmin=0, vmax=vmax_d * 0.75, cmap="inferno")
    axins0.tick_params(top=True, right=True, direction="in", color="white")
    axins0.axvline(Tl, ls="--", color="white", lw=1)
    axins0.text(tx, ty, r"$T_{\lambda}$", color="white", fontsize=7)
    ax[0].indicate_inset_zoom(axins0, edgecolor="white", lw=2)

    axins1 = ax[1].inset_axes([0.05, 0.05, 0.47, 0.47], xlim=(x1, x2), ylim=(y1, y2), xticklabels=[], yticklabels=[])
    axins1.pcolormesh(X, Y, xcr_rs.T, vmin=0, vmax=vmax_c * 0.75, cmap="inferno")
    axins1.tick_params(top=True, right=True, direction="in", color="white")
    axins1.axvline(Tl, ls="--", color="white", lw=1)
    axins1.text(tx, ty, r"$T_{\lambda}$", color="white", fontsize=7)
    ax[1].indicate_inset_zoom(axins1, edgecolor="white", lw=2)

    for spine in axins1.spines.values():
        spine.set_color("white")
    for spine in axins0.spines.values():
        spine.set_color("white")

    # Overlay fitted resonance frequencies on main axes and insets
    if overlay_fits and fit_res is not None:
        T_fit = np.asarray(fit_res.T)
        f01_d = np.asarray(fit_res.f01_dir)
        f02_d = np.asarray(fit_res.f02_dir)
        f01_c = np.asarray(fit_res.f01_cr)
        f02_c = np.asarray(fit_res.f02_cr)

        if filter_superfluid:
            tmax_0 = cfg["f0_tmax"]
            tmax_1 = cfg["f1_tmax"]
            min_f0 = cfg.get("f0_min_f")

            m_f01_d = (T_fit <= tmax_0) & ~np.isnan(f01_d)
            m_f02_d = (T_fit <= tmax_1) & ~np.isnan(f02_d)
            m_f01_c = (T_fit <= tmax_0) & ~np.isnan(f01_c)
            m_f02_c = (T_fit <= tmax_1) & ~np.isnan(f02_c)

            if min_f0 is not None:
                m_f01_d &= (f01_d >= min_f0)
                m_f01_c &= (f01_c >= min_f0)

            if channel_key == "20nm":
                # Reject spurious lock-in line pickup artifact near 1213 Hz above 2.16 K
                m_f02_d &= ~((T_fit > 2.16) & (f02_d > 1000.0))
                m_f02_c &= ~((T_fit > 2.16) & (f02_c > 1000.0))
        else:
            m_f01_d = ~np.isnan(f01_d)
            m_f02_d = ~np.isnan(f02_d)
            m_f01_c = ~np.isnan(f01_c)
            m_f02_c = ~np.isnan(f02_c)

        # Plot fitted resonance points on main panels
        ax[0].plot(
            T_fit[m_f01_d],
            f01_d[m_f01_d],
            "o",
            color=color_f0,
            ms=marker_size,
            label=r"$f_0$",
        )
        ax[0].plot(
            T_fit[m_f02_d],
            f02_d[m_f02_d],
            "o",
            color=color_f1,
            ms=marker_size,
            label=r"$f_1$",
        )
        ax[1].plot(
            T_fit[m_f01_c],
            f01_c[m_f01_c],
            "o",
            color=color_f0,
            ms=marker_size,
            label=r"$f_0$",
        )
        ax[1].plot(
            T_fit[m_f02_c],
            f02_c[m_f02_c],
            "o",
            color=color_f1,
            ms=marker_size,
            label=r"$f_1$",
        )

        # Plot fitted resonance points on zoomed insets
        axins0.plot(T_fit[m_f01_d], f01_d[m_f01_d], "o", color=color_f0, ms=marker_size)
        axins0.plot(T_fit[m_f02_d], f02_d[m_f02_d], "o", color=color_f1, ms=marker_size)
        axins1.plot(T_fit[m_f01_c], f01_c[m_f01_c], "o", color=color_f0, ms=marker_size)
        axins1.plot(T_fit[m_f02_c], f02_c[m_f02_c], "o", color=color_f1, ms=marker_size)

        if show_legend:
            for a in ax:
                a.legend(
                    loc="upper right",
                    framealpha=0.4,
                    facecolor="black",
                    edgecolor="white",
                    fontsize=6,
                    labelcolor="white",
                )

    target_filename = output_filename if output_filename is not None else cfg["output_filename"]
    if save_fig:
        out_path = get_figure_path(target_filename)
        fig.savefig(out_path, dpi=600, transparent=True)
        print(f"Saved heatmap figure to: {out_path}")

        # If saving 15nm default, also update heatmap.png for backward compatibility
        if channel_key == "15nm" and target_filename != "heatmap.png" and output_filename is None:
            compat_path = get_figure_path("heatmap.png")
            fig.savefig(compat_path, dpi=600, transparent=True)
            print(f"Saved backward-compatible heatmap figure to: {compat_path}")

    if show_plots:
        plt.show()

    return fig


def generate_all_heatmaps(
    channels: Sequence[str] = ("10nm", "15nm", "20nm"),
    save_fig: bool = True,
    save_data: bool = True,
    show_plots: bool = False,
    progress: bool = True,
    subtract_baseline: bool = True,
    use_cached_data: bool = False,
) -> Dict[str, plt.Figure]:
    """
    Generate response heatmaps with fitted frequency overlays for all specified channels.

    Parameters
    ----------
    channels : tuple or list of str, default ("10nm", "15nm", "20nm")
        Channels to generate heatmaps for.
    save_fig : bool, default True
        Whether to save figures to the standard figures directory.
    save_data : bool, default True
        Whether to save processed 2D heatmap data matrices to data/processed/.
    show_plots : bool, default False
        Whether to display figures interactively.
    progress : bool, default True
        Whether to show progress bar during processing.
    subtract_baseline : bool, default True
        Whether to subtract 10th percentile background baseline per sweep.
    use_cached_data : bool, default False
        Whether to use cached .npy data if available.

    Returns
    -------
    dict of {channel: Figure}
        Dictionary mapping channel name to created Figure.
    """
    figures = {}
    for ch in channels:
        print(f"\n==========================================")
        print(f"  Generating Heatmap for Channel: {ch}")
        print(f"==========================================")
        fig = generate_heatmap(
            channel=ch,
            save_fig=save_fig,
            save_data=save_data,
            show_plots=show_plots,
            progress=progress,
            subtract_baseline=subtract_baseline,
            use_cached_data=use_cached_data,
        )
        figures[ch] = fig
    return figures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate 2D acoustic response frequency vs temperature heatmaps."
    )
    parser.add_argument(
        "--channel",
        choices=["10nm", "15nm", "20nm", "all"],
        default="all",
        help="Channel to generate (default: all)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Show plots interactively",
    )
    parser.add_argument(
        "--no-baseline-sub",
        action="store_true",
        help="Disable per-sweep baseline subtraction",
    )
    parser.add_argument(
        "--no-save-data",
        action="store_true",
        help="Do not save processed heatmap data in .npy format",
    )
    parser.add_argument(
        "--cached",
        action="store_true",
        help="Use preprocessed .npy heatmap data if available",
    )
    args = parser.parse_args()

    if args.channel == "all":
        generate_all_heatmaps(
            save_fig=True,
            save_data=not args.no_save_data,
            show_plots=args.show,
            subtract_baseline=not args.no_baseline_sub,
            use_cached_data=args.cached,
        )
    else:
        generate_heatmap(
            channel=args.channel,
            save_fig=True,
            save_data=not args.no_save_data,
            show_plots=args.show,
            subtract_baseline=not args.no_baseline_sub,
            use_cached_data=args.cached,
        )

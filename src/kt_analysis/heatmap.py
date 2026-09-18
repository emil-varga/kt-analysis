"""
Heatmap generation for 15 nm channel acoustic response sweeps.

Constructs 2D frequency-temperature response amplitude color meshes
for direct and cross acoustic modes across the lambda transition.
"""

import os
from glob import glob
from pathlib import Path
from typing import Optional, Union

import matplotlib

if os.environ.get("DISPLAY") is None:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from tqdm import tqdm
except ImportError:

    def tqdm(iterable, *args, **kwargs):
        return iterable


from kt_analysis.config import get_figure_path, get_processed_data_path, get_raw_data_path
from kt_analysis.fitting import FitResult, RtoT, discover_and_sort_sweeps


def generate_heatmap(
    folder: Optional[Union[str, Path]] = None,
    fit_data: Optional[Union[FitResult, dict, str, Path]] = None,
    overlay_fits: bool = True,
    save_fig: bool = True,
    show_plots: bool = False,
    output_filename: str = "heatmap.png",
    progress: bool = True,
    color_f0: str = "cyan",
    color_f1: str = "red",
    marker_size: float = 0.25,
    show_legend: bool = True,
    filter_superfluid: bool = True,
    recalT: bool = True,
) -> plt.Figure:
    """
    Generate 2D acoustic response frequency vs temperature heatmaps with optional fitted frequencies overlay.

    Parameters
    ----------
    folder : str or Path, optional
        Folder containing raw sweep .npy files or confinement name. Defaults to "15nm_cooldown".
    fit_data : FitResult, dict, str, or Path, optional
        Fitted resonance frequencies to plot on top of the heatmap. If None and overlay_fits is True,
        loads from data/processed/15nm_meas6_cool.npy (or fits via channel_15nm if missing).
    overlay_fits : bool, default True
        Whether to overlay fitted resonance frequency modes on top of the heatmap.
    save_fig : bool, default True
        Whether to save figure to the figures folder.
    show_plots : bool, default False
        Whether to call plt.show().
    output_filename : str, default "heatmap.png"
        Filename to save within the standard figures directory.
    progress : bool, default True
        Whether to display a progress bar when processing raw sweeps.
    color_f0 : str, default "cyan"
        Marker color for mode 0 ($f_0$).
    color_f1 : str, default "red"
        Marker color for mode 1 ($f_1$).
    marker_size : float, default 1.2
        Point marker size for overlaid frequencies.
    show_legend : bool, default True
        Whether to display a legend for the overlaid modes in each panel.
    filter_superfluid : bool, default True
        Whether to filter out high-temperature post-transition fitting artifacts near and above T_lambda.
    recalT : bool, default True
        Whether to recalibrate temperature from thermometer resistance using RtoT().

    Returns
    -------
    matplotlib.figure.Figure
        The constructed matplotlib figure object.
    """
    plt.close("all")

    target = "15nm_cooldown" if folder is None else folder
    files, _ = discover_and_sort_sweeps(target, recalT=recalT, ascending=True)
    if not files:
        raise FileNotFoundError(f"No .npy files found for {target}")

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
            default_processed = get_processed_data_path("15nm_meas6_cool.npy")
            if default_processed.exists():
                fit_res = FitResult.load(default_processed)
            else:
                try:
                    from kt_analysis.channel_15nm import run_15nm_analysis

                    data_dict = run_15nm_analysis(save=True)
                    fit_res = FitResult.from_dict(data_dict)
                except Exception as exc:
                    print(f"Warning: Could not compute or load default fit data: {exc}")
                    fit_res = None

    num = 1
    N = 15

    Ts = []
    Ps = []
    xdir_xs = xdir_ys = ydir_xs = ydir_ys = 0.0
    xcr_xs = xcr_ys = ycr_xs = ycr_ys = 0.0
    Tss = Pss = 0.0

    xdir_rs = []
    xcr_rs = []
    fcut = 1500

    for file in tqdm(
        files,
        desc="Generating heatmap",
        unit="sweep",
        disable=not progress,
    ):
        d = np.load(file, allow_pickle=True).item()
        f = np.array(d["f (Hz)"])
        mask = f <= fcut

        xdir_x = np.array(d["xdir_x (V)"])[mask]
        xdir_y = np.array(d["xdir_y (V)"])[mask]
        ydir_x = np.array(d["ydir_x (V)"])[mask]
        ydir_y = np.array(d["ydir_y (V)"])[mask]

        xcross_x = np.array(d["xcross_x (V)"])[mask]
        xcross_y = np.array(d["xcross_y (V)"])[mask]
        ycross_x = np.array(d["ycross_x (V)"])[mask]
        ycross_y = np.array(d["ycross_y (V)"])[mask]

        R = d.get("TTRG_B (ohm)", 0.0)
        T = RtoT(R) if (recalT and R > 0) else d.get("TTRG_B (K)", 0.0)
        P = d.get("pressure (Torr)", 0.0)
        N = 5 if T <= 2.0 else 15

        xdir_xs += xdir_x
        xdir_ys += xdir_y
        ydir_xs += ydir_x
        ydir_ys += ydir_y
        xcr_xs += xcross_x
        xcr_ys += xcross_y
        ycr_xs += ycross_x
        ycr_ys += ycross_y
        Tss += T
        Pss += P

        if num % N == 0:
            xdir_x = xdir_xs / N
            xdir_y = xdir_ys / N
            ydir_x = ydir_xs / N
            ydir_y = ydir_ys / N
            xcross_x = xcr_xs / N
            xcross_y = xcr_ys / N
            ycross_x = ycr_xs / N
            ycross_y = ycr_ys / N

            T = Tss / N
            P = Pss / N

            xdir_xs = xdir_ys = ydir_xs = ydir_ys = 0.0
            xcr_xs = xcr_ys = ycr_xs = ycr_ys = 0.0
            Tss = Pss = 0.0

            ydir_r = np.abs(ydir_x + 1j * ydir_y)
            xcross_r = np.abs(xcross_x + 1j * xcross_y)

            f_masked = f[mask]
            Ts.append(T)
            Ps.append(P)

            xdir_rs.append(ydir_r)
            xcr_rs.append(xcross_r)

        num += 1

    xdir_rs = np.array(xdir_rs)
    xcr_rs = np.array(xcr_rs)

    Tsarg = np.argsort(Ts)
    Ts = np.sort(Ts)
    xdir_rs = xdir_rs[Tsarg]
    xcr_rs = xcr_rs[Tsarg]

    X, Y = np.meshgrid(Ts, f_masked)

    fig, ax = plt.subplots(1, 2, figsize=(5.14 * 2 / 3, 2), constrained_layout=True)
    ax[0].pcolormesh(X, Y, xdir_rs.T, vmin=0, vmax=0.2, cmap="inferno")
    ax[1].pcolormesh(X, Y, xcr_rs.T, vmin=0, vmax=0.3, cmap="inferno")

    ax[0].tick_params(top=True, right=True, direction="in", color="white", width=2, labelsize=7)
    ax[1].tick_params(top=True, right=True, direction="in", color="white", width=2, labelsize=7)

    Tl = 2.1713
    ax[0].axvline(Tl, ls="--", color="white", lw=1)
    ax[1].axvline(Tl, ls="--", color="white", lw=1)

    ax[0].set_xlim([1.25, 2.18])
    ax[1].set_xlim([1.25, 2.18])
    ax[0].set_ylim([f_masked.min(), fcut])
    ax[1].set_ylim([f_masked.min(), fcut])

    ax[0].set_title("Direct", fontsize=7)
    ax[1].set_title("Cross", fontsize=7)
    ax[0].set_ylabel("Frequency (Hz)", fontsize=7)
    ax[0].set_xlabel("$T$ (K)", fontsize=7)
    ax[1].set_xlabel("$T$ (K)", fontsize=7)

    # Insets
    x1, x2, y1, y2 = 2.12, 2.18, 50, 500
    axins0 = ax[0].inset_axes([0.05, 0.05, 0.47, 0.47], xlim=(x1, x2), ylim=(y1, y2), xticklabels=[], yticklabels=[])
    axins0.pcolormesh(X, Y, xdir_rs.T, vmin=0, vmax=0.15, cmap="inferno")
    axins0.tick_params(top=True, right=True, direction="in", color="white")
    axins0.axvline(Tl, ls="--", color="white", lw=1)
    axins0.text(2.16, 400, r"$T_{\lambda}$", color="white", fontsize=7)
    ax[0].indicate_inset_zoom(axins0, edgecolor="white", lw=2)

    axins1 = ax[1].inset_axes([0.05, 0.05, 0.47, 0.47], xlim=(x1, x2), ylim=(y1, y2), xticklabels=[], yticklabels=[])
    axins1.pcolormesh(X, Y, xcr_rs.T, vmin=0, vmax=0.1, cmap="inferno")
    axins1.tick_params(top=True, right=True, direction="in", color="white")
    axins1.axvline(Tl, ls="--", color="white", lw=1)
    axins1.text(2.16, 400, r"$T_{\lambda}$", color="white", fontsize=7)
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
            # Mask post-transition baseline / fitting artifacts near and above T_lambda
            # f01 persists smoothly up to ~2.1755 K near T_lambda
            # f02 drops and vanishes at ~2.1666 K; spurious fit locks to baseline ~1208 Hz above 2.17 K
            m_f01_d = (T_fit <= 2.1755) & ~np.isnan(f01_d)
            m_f02_d = (T_fit <= 2.1666) & ~np.isnan(f02_d)
            m_f01_c = (T_fit <= 2.1755) & ~np.isnan(f01_c)
            m_f02_c = (T_fit <= 2.1666) & ~np.isnan(f02_c)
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

    if save_fig:
        out_path = get_figure_path(output_filename)
        fig.savefig(out_path, dpi=600, transparent=True)
        print(f"Saved heatmap figure to: {out_path}")

    if show_plots:
        plt.show()

    return fig


if __name__ == "__main__":
    generate_heatmap(save_fig=True, show_plots=False)

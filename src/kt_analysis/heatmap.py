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


from kt_analysis.config import get_figure_path, get_raw_data_path


def generate_heatmap(
    folder: Optional[Union[str, Path]] = None,
    save_fig: bool = True,
    show_plots: bool = False,
    output_filename: str = "heatmap.png",
    progress: bool = True,
):
    """Generate 2D acoustic response frequency vs temperature heatmaps."""
    plt.close("all")

    if folder is None:
        folder_path = get_raw_data_path("15nm_cooldown", "meas_6")
    else:
        folder_path = Path(folder)

    files = sorted(glob(os.path.join(str(folder_path), "*.npy")))
    if not files:
        raise FileNotFoundError(f"No .npy files found in {folder_path}")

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

        T = d.get("TTRG_B (K)", 0.0)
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

    if save_fig:
        out_path = get_figure_path(output_filename)
        fig.savefig(out_path, dpi=600, transparent=True)
        print(f"Saved heatmap figure to: {out_path}")

    if show_plots:
        plt.show()

    return fig


if __name__ == "__main__":
    generate_heatmap(save_fig=True, show_plots=False)

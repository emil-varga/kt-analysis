"""
Processing pipeline for 15 nm nanochannel acoustic resonance measurements.

Loads raw lock-in data for 15 nm cooldown sweeps (meas_6),
fits resonance frequencies and Q-factors for direct and cross modes,
and optionally saves the result to data/processed/15nm_meas6_cool.npy.
"""

import os
from pathlib import Path
import matplotlib

if os.environ.get("DISPLAY") is None:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kt_analysis.config import get_figure_path, get_processed_data_path, get_raw_data_path
from kt_analysis.fitting import FitResult, process


def run_15nm_analysis(save: bool = False, show_plots: bool = False):
    """Run processing for 15 nm channel cooldown measurements."""
    plt.close("all")
    N = 15

    fig3, ax3 = plt.subplots(2, 1, sharex=True, sharey=True)
    fig4, ax4 = plt.subplots(2, 1, sharex=True, sharey=True)

    folder = get_raw_data_path("15nm_cooldown", "meas_6")

    res1 = process(
        folder,
        750,
        8900,
        f01_dir=1039,
        f02_dir=1232,
        f01_cr=1039,
        f02_cr=1232,
        fcut=1500,
        reverse=True,
        dir_single=False,
        recalT=True,
        N=N,
        desc="15nm meas_6 (double, 750:8900)",
    )

    ax3[0].plot(res1.T, res1.f01_dir, "bo", ms=2)
    ax3[0].plot(res1.T, res1.f02_dir, "ro", ms=2)
    ax3[1].plot(res1.T, res1.f01_cr, "bo", ms=2)
    ax3[1].plot(res1.T, res1.f02_cr, "ro", ms=2)

    ax4[0].plot(res1.T, 1 / res1.Q1_dir, "bo", ms=2)
    ax4[0].plot(res1.T, 1 / res1.Q2_dir, "ro", ms=2)
    ax4[1].plot(res1.T, 1 / res1.Q1_cr, "bo", ms=2)
    ax4[1].plot(res1.T, 1 / res1.Q2_cr, "ro", ms=2)

    res2 = process(
        folder,
        600,
        750,
        f01_dir=float(res1.f01_dir[-1]),
        f02_dir=float(res1.f02_dir[-1]),
        f01_cr=float(res1.f01_cr[-1]),
        f02_cr=float(res1.f02_cr[-1]),
        fcut=1500,
        reverse=True,
        dir_single=True,
        recalT=True,
        N=N,
        desc="15nm meas_6 (single, 600:750)",
    )

    ax3[0].plot(res2.T, res2.f01_dir, "bo", ms=2)
    ax3[0].plot(res2.T, res2.f02_dir, "ro", ms=2)
    ax3[1].plot(res2.T, res2.f01_cr, "bo", ms=2)
    ax3[1].plot(res2.T, res2.f02_cr, "ro", ms=2)

    ax4[0].plot(res2.T, 1 / res2.Q1_dir, "bo", ms=2)
    ax4[0].plot(res2.T, 1 / res2.Q2_dir, "ro", ms=2)
    ax4[1].plot(res2.T, 1 / res2.Q1_cr, "bo", ms=2)
    ax4[1].plot(res2.T, 1 / res2.Q2_cr, "ro", ms=2)

    res3 = process(
        folder,
        0,
        600,
        f01_dir=259,
        f02_dir=259,
        f01_cr=0,
        f02_cr=0,
        fcut=1500,
        reverse=True,
        dir_single=True,
        fit_cross=False,
        recalT=True,
        N=N,
        desc="15nm meas_6 (single, 0:600)",
    )

    ax3[0].plot(res3.T, res3.f01_dir, "bo", ms=2)
    ax3[0].plot(res3.T, res3.f02_dir, "ro", ms=2)
    ax3[1].plot(res3.T, res3.f01_cr, "bo", ms=2)
    ax3[1].plot(res3.T, res3.f02_cr, "ro", ms=2)

    ax4[0].plot(res3.T, 1 / res3.Q1_dir, "bo", ms=2)
    ax4[0].plot(res3.T, 1 / res3.Q2_dir, "ro", ms=2)
    ax4[1].plot(res3.T, 1 / res3.Q1_cr, "bo", ms=2)
    ax4[1].plot(res3.T, 1 / res3.Q2_cr, "ro", ms=2)

    # Concatenate fitted slices
    combined = FitResult.concat([res1, res2, res3])
    data_to_save = combined.to_dict()

    ax3[0].set_title("Direct")
    ax3[1].set_title("Cross")
    ax4[0].set_title("Direct")
    ax4[1].set_title("Cross")

    ax3[1].set_xlabel("T (K)")
    ax3[0].set_ylabel("Frequency (Hz)")
    ax3[1].set_ylabel("Frequency (Hz)")

    ax4[1].set_xlabel("T (K)")
    ax4[0].set_ylabel("1/Q")
    ax4[1].set_ylabel("1/Q")

    if save:
        out_file = get_processed_data_path("15nm_meas6_cool.npy")
        combined.save(out_file)
        print(f"Saved fitted data to: {out_file}")

    if show_plots:
        plt.show()

    return data_to_save


if __name__ == "__main__":
    run_15nm_analysis(save=True, show_plots=True)

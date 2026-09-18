"""
Processing pipeline for 10 nm nanochannel acoustic resonance measurements.

Loads raw lock-in data for 10 nm cooldown sweeps (meas_3 and meas_1),
fits resonance frequencies and Q-factors for direct and cross modes,
and optionally saves the result to data/processed/10nm_meas31_cool.npy.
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


def run_10nm_analysis(save: bool = False, show_plots: bool = False):
    """Run processing for 10 nm channel cooldown measurements."""
    plt.close("all")
    N = 5

    fig3, ax3 = plt.subplots(2, 1, sharex=True, sharey=True)
    fig4, ax4 = plt.subplots(2, 1, sharex=True, sharey=True)

    # Meas 3 cooldown
    folder_m3 = get_raw_data_path("10nm_cooldown", "meas_3")
    res1 = process(
        folder_m3,
        337,
        4675,
        f01_dir=682,
        f02_dir=909,
        f01_cr=682,
        f02_cr=910,
        fcut=1000,
        N=N,
        reverse=True,
        dir_single=False,
        recalT=True,
        desc="10nm meas_3 (double, 337:4675)",
    )

    ax3[0].plot(res1.T, res1.f01_dir, "bo", ms=2)
    ax3[0].plot(res1.T, res1.f02_dir, "ro", ms=2)
    ax3[1].plot(res1.T, res1.f01_cr, "bo", ms=2)
    ax3[1].plot(res1.T, res1.f02_cr, "ro", ms=2)

    ax4[0].plot(res1.T, 1 / res1.Q1_dir, "bo", ms=2)
    ax4[0].plot(res1.T, 1 / res1.Q2_dir, "ro", ms=2)
    ax4[1].plot(res1.T, 1 / res1.Q1_cr, "bo", ms=2)
    ax4[1].plot(res1.T, 1 / res1.Q2_cr, "ro", ms=2)

    res4 = process(
        folder_m3,
        235,
        337,
        f01_dir=float(res1.f01_dir[-1]),
        f02_dir=float(res1.f02_dir[-1]),
        f01_cr=float(res1.f01_cr[-1]),
        f02_cr=float(res1.f02_cr[-1]),
        fcut=1000,
        N=N,
        reverse=True,
        dir_single=True,
        recalT=True,
        desc="10nm meas_3 (single, 235:337)",
    )

    ax3[0].plot(res4.T, res4.f01_dir, "bo", ms=2)
    ax3[0].plot(res4.T, res4.f02_dir, "ro", ms=2)
    ax3[1].plot(res4.T, res4.f01_cr, "bo", ms=2)
    ax3[1].plot(res4.T, res4.f02_cr, "ro", ms=2)

    ax4[0].plot(res4.T, 1 / res4.Q1_dir, "bo", ms=2)
    ax4[0].plot(res4.T, 1 / res4.Q2_dir, "ro", ms=2)
    ax4[1].plot(res4.T, 1 / res4.Q1_cr, "bo", ms=2)
    ax4[1].plot(res4.T, 1 / res4.Q2_cr, "ro", ms=2)

    res2 = process(
        folder_m3,
        0,
        235,
        f01_dir=float(res4.f01_dir[-1]),
        f02_dir=float(res4.f02_dir[-1]),
        f01_cr=float(res4.f01_cr[-1]),
        f02_cr=float(res4.f02_cr[-1]),
        fcut=1000,
        N=N,
        reverse=True,
        dir_single=True,
        fit_cross=False,
        recalT=True,
        desc="10nm meas_3 (single, 0:235)",
    )

    ax3[0].plot(res2.T, res2.f01_dir, "bo", ms=2)
    ax3[0].plot(res2.T, res2.f02_dir, "ro", ms=2)
    ax3[1].plot(res2.T, res2.f01_cr, "bo", ms=2)
    ax3[1].plot(res2.T, res2.f02_cr, "ro", ms=2)

    ax4[0].plot(res2.T, 1 / res2.Q1_dir, "bo", ms=2)
    ax4[0].plot(res2.T, 1 / res2.Q2_dir, "ro", ms=2)
    ax4[1].plot(res2.T, 1 / res2.Q1_cr, "bo", ms=2)
    ax4[1].plot(res2.T, 1 / res2.Q2_cr, "ro", ms=2)

    # Meas 1 cooldown
    folder_m1 = get_raw_data_path("10nm_cooldown", "meas_1")
    res3 = process(
        folder_m1,
        0,
        850,
        f01_dir=float(res2.f01_dir[-1]),
        f02_dir=float(res2.f02_dir[-1]),
        f01_cr=float(res2.f01_cr[-1]),
        f02_cr=float(res2.f02_cr[-1]),
        fcut=1500,
        N=N,
        reverse=True,
        dir_single=False,
        recalT=True,
        desc="10nm meas_1 (double, 0:850)",
    )

    ax3[0].plot(res3.T, res3.f01_dir, "bo", ms=2)
    ax3[0].plot(res3.T, res3.f02_dir, "ro", ms=2)
    ax3[1].plot(res3.T, res3.f01_cr, "bo", ms=2)
    ax3[1].plot(res3.T, res3.f02_cr, "ro", ms=2)

    ax4[0].plot(res3.T, 1 / res3.Q1_dir, "bo", ms=2)
    ax4[0].plot(res3.T, 1 / res3.Q2_dir, "ro", ms=2)
    ax4[1].plot(res3.T, 1 / res3.Q1_cr, "bo", ms=2)
    ax4[1].plot(res3.T, 1 / res3.Q2_cr, "ro", ms=2)

    # Concatenate fitted slices (meas_3 double, meas_3 single, meas_1 double minus 3 overlap points, meas_3 single)
    combined = FitResult.concat([res1, res2, res3[:-3], res4])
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
        out_file = get_processed_data_path("10nm_meas31_cool.npy")
        combined.save(out_file)
        print(f"Saved fitted data to: {out_file}")

    if show_plots:
        plt.show()

    return data_to_save


if __name__ == "__main__":
    run_10nm_analysis(save=True, show_plots=True)

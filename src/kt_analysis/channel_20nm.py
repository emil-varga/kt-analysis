"""
Processing pipeline for 20 nm nanochannel acoustic resonance measurements.

Loads raw lock-in data for 20 nm cooldown sweeps (meas_7, meas_8, and meas_2),
fits resonance frequencies and Q-factors for direct and cross modes,
and optionally saves the result to data/processed/20nm_meas782_cool.npy.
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


def run_20nm_analysis(save: bool = False, show_plots: bool = False):
    """Run processing for 20 nm channel cooldown measurements."""
    plt.close("all")
    N = 3

    fig3, ax3 = plt.subplots(2, 1, sharex=True, sharey=True)
    fig4, ax4 = plt.subplots(2, 1, sharex=True, sharey=True)

    # Meas 7
    folder_m7 = get_raw_data_path("20nm_cooldown", "meas_7")
    res1 = process(
        folder_m7,
        389,
        4400,
        f01_dir=768,
        f02_dir=914,
        f01_cr=770,
        f02_cr=920,
        fcut=1000,
        reverse=True,
        recalT=True,
        N=N,
        desc="20nm meas_7 (double, 389:4400)",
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
        folder_m7,
        260,
        389,
        f01_dir=float(res1.f01_dir[-1]),
        f02_dir=float(res1.f02_dir[-1]),
        f01_cr=float(res1.f01_cr[-1]),
        f02_cr=float(res1.f02_cr[-1]),
        fcut=1000,
        reverse=True,
        dir_single=True,
        recalT=True,
        N=N,
        desc="20nm meas_7 (single, 260:389)",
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
        folder_m7,
        0,
        260,
        f01_dir=float(res2.f01_dir[-1]),
        f02_dir=float(res2.f02_dir[-1]),
        f01_cr=float(res2.f01_cr[-1]),
        f02_cr=float(res2.f02_cr[-1]),
        fcut=1000,
        reverse=True,
        dir_single=True,
        fit_cross=False,
        recalT=True,
        N=N,
        desc="20nm meas_7 (single, 0:260)",
    )

    ax3[0].plot(res3.T, res3.f01_dir, "bo", ms=2)
    ax3[0].plot(res3.T, res3.f02_dir, "ro", ms=2)
    ax3[1].plot(res3.T, res3.f01_cr, "bo", ms=2)
    ax3[1].plot(res3.T, res3.f02_cr, "ro", ms=2)

    ax4[0].plot(res3.T, 1 / res3.Q1_dir, "bo", ms=2)
    ax4[0].plot(res3.T, 1 / res3.Q2_dir, "ro", ms=2)
    ax4[1].plot(res3.T, 1 / res3.Q1_cr, "bo", ms=2)
    ax4[1].plot(res3.T, 1 / res3.Q2_cr, "ro", ms=2)

    # Meas 8
    folder_m8 = get_raw_data_path("20nm_cooldown", "meas_8")
    res4 = process(
        folder_m8,
        None,
        None,
        f01_dir=1120,
        f02_dir=1345,
        f01_cr=1120,
        f02_cr=1345,
        fcut=1500,
        reverse=True,
        dir_single=False,
        recalT=True,
        N=N,
        desc="20nm meas_8 (double)",
    )

    ax3[0].plot(res4.T, res4.f01_dir, "bo", ms=2)
    ax3[0].plot(res4.T, res4.f02_dir, "ro", ms=2)
    ax3[1].plot(res4.T, res4.f01_cr, "bo", ms=2)
    ax3[1].plot(res4.T, res4.f02_cr, "ro", ms=2)

    ax4[0].plot(res4.T, 1 / res4.Q1_dir, "bo", ms=2)
    ax4[0].plot(res4.T, 1 / res4.Q2_dir, "ro", ms=2)
    ax4[1].plot(res4.T, 1 / res4.Q1_cr, "bo", ms=2)
    ax4[1].plot(res4.T, 1 / res4.Q2_cr, "ro", ms=2)

    # Meas 2
    folder_m2 = get_raw_data_path("20nm_cooldown", "meas_2")
    res5 = process(
        folder_m2,
        0,
        1400,
        f01_dir=1026,
        f02_dir=1230,
        f01_cr=1026,
        f02_cr=1230,
        fcut=1500,
        reverse=False,
        dir_single=False,
        recalT=True,
        N=N,
        desc="20nm meas_2 (double, 0:1400)",
    )

    ax3[0].plot(res5.T, res5.f01_dir, "bo", ms=2)
    ax3[0].plot(res5.T, res5.f02_dir, "ro", ms=2)
    ax3[1].plot(res5.T, res5.f01_cr, "bo", ms=2)
    ax3[1].plot(res5.T, res5.f02_cr, "ro", ms=2)

    ax4[0].plot(res5.T, 1 / res5.Q1_dir, "bo", ms=2)
    ax4[0].plot(res5.T, 1 / res5.Q2_dir, "ro", ms=2)
    ax4[1].plot(res5.T, 1 / res5.Q1_cr, "bo", ms=2)
    ax4[1].plot(res5.T, 1 / res5.Q2_cr, "ro", ms=2)

    # Concatenate fitted slices
    combined = FitResult.concat([res1, res2, res3, res4, res5])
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
        out_file = get_processed_data_path("20nm_meas782_cool.npy")
        combined.save(out_file)
        print(f"Saved fitted data to: {out_file}")

    if show_plots:
        plt.show()

    return data_to_save


if __name__ == "__main__":
    run_20nm_analysis(save=True, show_plots=True)

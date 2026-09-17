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
from kt_analysis.fitting import process


def run_20nm_analysis(save: bool = False, show_plots: bool = False):
    """Run processing for 20 nm channel cooldown measurements."""
    plt.close("all")
    N = 3

    fig3, ax3 = plt.subplots(2, 1)
    fig4, ax4 = plt.subplots(2, 1)

    # Meas 7
    folder_m7 = get_raw_data_path("20nm_cooldown", "meas_7")
    Ts1, Ps1, f01_dirs1, f02_dirs1, f01_crs1, f02_crs1, Q1_dirs1, Q2_dirs1, Q1_crs1, Q2_crs1 = process(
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
    )

    ax3[0].plot(Ts1, f01_dirs1, "bo", ms=2)
    ax3[0].plot(Ts1, f02_dirs1, "ro", ms=2)
    ax3[1].plot(Ts1, f01_crs1, "bo", ms=2)
    ax3[1].plot(Ts1, f02_crs1, "ro", ms=2)

    ax4[0].plot(Ts1, 1 / np.array(Q1_dirs1), "bo", ms=2)
    ax4[0].plot(Ts1, 1 / np.array(Q2_dirs1), "ro", ms=2)
    ax4[1].plot(Ts1, 1 / np.array(Q1_crs1), "bo", ms=2)
    ax4[1].plot(Ts1, 1 / np.array(Q2_crs1), "ro", ms=2)

    Ts2, Ps2, f01_dirs2, f02_dirs2, f01_crs2, f02_crs2, Q1_dirs2, Q2_dirs2, Q1_crs2, Q2_crs2 = process(
        folder_m7,
        260,
        389,
        f01_dir=293,
        f02_dir=293,
        f01_cr=283,
        f02_cr=300,
        fcut=1000,
        reverse=True,
        dir_single=True,
        recalT=True,
        N=N,
    )

    ax3[0].plot(Ts2, f01_dirs2, "bo", ms=2)
    ax3[0].plot(Ts2, f02_dirs2, "ro", ms=2)
    ax3[1].plot(Ts2, f01_crs2, "bo", ms=2)
    ax3[1].plot(Ts2, f02_crs2, "ro", ms=2)

    ax4[0].plot(Ts2, 1 / np.array(Q1_dirs2), "bo", ms=2)
    ax4[0].plot(Ts2, 1 / np.array(Q2_dirs2), "ro", ms=2)
    ax4[1].plot(Ts2, 1 / np.array(Q1_crs2), "bo", ms=2)
    ax4[1].plot(Ts2, 1 / np.array(Q2_crs2), "ro", ms=2)

    Ts3, Ps3, f01_dirs3, f02_dirs3, f01_crs3, f02_crs3, Q1_dirs3, Q2_dirs3, Q1_crs3, Q2_crs3 = process(
        folder_m7,
        0,
        260,
        f01_dir=254,
        f02_dir=254,
        f01_cr=283,
        f02_cr=300,
        fcut=1000,
        reverse=True,
        dir_single=True,
        fit_cross=False,
        recalT=True,
        N=N,
    )

    ax3[0].plot(Ts3, f01_dirs3, "bo", ms=2)
    ax3[0].plot(Ts3, f02_dirs3, "ro", ms=2)
    ax3[1].plot(Ts3, f01_crs3, "bo", ms=2)
    ax3[1].plot(Ts3, f02_crs3, "ro", ms=2)

    ax4[0].plot(Ts3, 1 / np.array(Q1_dirs3), "bo", ms=2)
    ax4[0].plot(Ts3, 1 / np.array(Q2_dirs3), "ro", ms=2)
    ax4[1].plot(Ts3, 1 / np.array(Q1_crs3), "bo", ms=2)
    ax4[1].plot(Ts3, 1 / np.array(Q2_crs3), "ro", ms=2)

    # Meas 8
    folder_m8 = get_raw_data_path("20nm_cooldown", "meas_8")
    Ts4, Ps4, f01_dirs4, f02_dirs4, f01_crs4, f02_crs4, Q1_dirs4, Q2_dirs4, Q1_crs4, Q2_crs4 = process(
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
    )

    ax3[0].plot(Ts4, f01_dirs4, "bo", ms=2)
    ax3[0].plot(Ts4, f02_dirs4, "ro", ms=2)
    ax3[1].plot(Ts4, f01_crs4, "bo", ms=2)
    ax3[1].plot(Ts4, f02_crs4, "ro", ms=2)

    ax4[0].plot(Ts4, 1 / np.array(Q1_dirs4), "bo", ms=2)
    ax4[0].plot(Ts4, 1 / np.array(Q2_dirs4), "ro", ms=2)
    ax4[1].plot(Ts4, 1 / np.array(Q1_crs4), "bo", ms=2)
    ax4[1].plot(Ts4, 1 / np.array(Q2_crs4), "ro", ms=2)

    # Meas 2
    folder_m2 = get_raw_data_path("20nm_cooldown", "meas_2")
    Ts5, Ps5, f01_dirs5, f02_dirs5, f01_crs5, f02_crs5, Q1_dirs5, Q2_dirs5, Q1_crs5, Q2_crs5 = process(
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
    )

    ax3[0].plot(Ts5, f01_dirs5, "bo", ms=2)
    ax3[0].plot(Ts5, f02_dirs5, "ro", ms=2)
    ax3[1].plot(Ts5, f01_crs5, "bo", ms=2)
    ax3[1].plot(Ts5, f02_crs5, "ro", ms=2)

    ax4[0].plot(Ts5, 1 / np.array(Q1_dirs5), "bo", ms=2)
    ax4[0].plot(Ts5, 1 / np.array(Q2_dirs5), "ro", ms=2)
    ax4[1].plot(Ts5, 1 / np.array(Q1_crs5), "bo", ms=2)
    ax4[1].plot(Ts5, 1 / np.array(Q2_crs5), "ro", ms=2)

    Tss = np.concatenate((Ts1, Ts2, Ts3, Ts4, Ts5))
    f01d = np.concatenate((f01_dirs1, f01_dirs2, f01_dirs3, f01_dirs4, f01_dirs5))
    f02d = np.concatenate((f02_dirs1, f02_dirs2, f02_dirs3, f02_dirs4, f02_dirs5))
    f01c = np.concatenate((f01_crs1, f01_crs2, f01_crs3, f01_crs4, f01_crs5))
    f02c = np.concatenate((f02_crs1, f02_crs2, f02_crs3, f02_crs4, f02_crs5))
    Q1d = np.concatenate((Q1_dirs1, Q1_dirs2, Q1_dirs3, Q1_dirs4, Q1_dirs5))
    Q2d = np.concatenate((Q2_dirs1, Q2_dirs2, Q2_dirs3, Q2_dirs4, Q2_dirs5))
    Q1c = np.concatenate((Q1_crs1, Q1_crs2, Q1_crs3, Q1_crs4, Q1_crs5))
    Q2c = np.concatenate((Q2_crs1, Q2_crs2, Q2_crs3, Q2_crs4, Q2_crs5))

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

    data_to_save = {
        "T (K)": Tss,
        "f01_dir (Hz)": f01d,
        "f02_dir (Hz)": f02d,
        "f01_cr (Hz)": f01c,
        "f02_cr (Hz)": f02c,
        "Q1_dir": Q1d,
        "Q2_dir": Q2d,
        "Q1_cr": Q1c,
        "Q2_cr": Q2c,
    }

    if save:
        out_file = get_processed_data_path("20nm_meas782_cool.npy")
        np.save(out_file, data_to_save)
        print(f"Saved fitted data to: {out_file}")

    if show_plots:
        plt.show()

    return data_to_save


if __name__ == "__main__":
    run_20nm_analysis(save=False, show_plots=False)

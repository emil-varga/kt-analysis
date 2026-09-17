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
from kt_analysis.fitting import process


def run_10nm_analysis(save: bool = False, show_plots: bool = False):
    """Run processing for 10 nm channel cooldown measurements."""
    plt.close("all")
    N = 5

    fig3, ax3 = plt.subplots(2, 1)
    fig4, ax4 = plt.subplots(2, 1)

    # Meas 3 cooldown
    folder_m3 = get_raw_data_path("10nm_cooldown", "meas_3")
    Ts1, Ps1, f01_dirs1, f02_dirs1, f01_crs1, f02_crs1, Q1_dirs1, Q2_dirs1, Q1_crs1, Q2_crs1 = process(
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
    )

    ax3[0].plot(Ts1, f01_dirs1, "bo", ms=2)
    ax3[0].plot(Ts1, f02_dirs1, "ro", ms=2)
    ax3[1].plot(Ts1, f01_crs1, "bo", ms=2)
    ax3[1].plot(Ts1, f02_crs1, "ro", ms=2)

    ax4[0].plot(Ts1, 1 / np.array(Q1_dirs1), "bo", ms=2)
    ax4[0].plot(Ts1, 1 / np.array(Q2_dirs1), "ro", ms=2)
    ax4[1].plot(Ts1, 1 / np.array(Q1_crs1), "bo", ms=2)
    ax4[1].plot(Ts1, 1 / np.array(Q2_crs1), "ro", ms=2)

    Ts4, Ps4, f01_dirs4, f02_dirs4, f01_crs4, f02_crs4, Q1_dirs4, Q2_dirs4, Q1_crs4, Q2_crs4 = process(
        folder_m3,
        235,
        337,
        f01_dir=232,
        f02_dir=232,
        f01_cr=231,
        f02_cr=257,
        fcut=1000,
        N=N,
        reverse=True,
        dir_single=True,
        recalT=True,
    )

    ax3[0].plot(Ts4, f01_dirs4, "bo", ms=2)
    ax3[0].plot(Ts4, f02_dirs4, "ro", ms=2)
    ax3[1].plot(Ts4, f01_crs4, "bo", ms=2)
    ax3[1].plot(Ts4, f02_crs4, "ro", ms=2)

    ax4[0].plot(Ts4, 1 / np.array(Q1_dirs4), "bo", ms=2)
    ax4[0].plot(Ts4, 1 / np.array(Q2_dirs4), "ro", ms=2)
    ax4[1].plot(Ts4, 1 / np.array(Q1_crs4), "bo", ms=2)
    ax4[1].plot(Ts4, 1 / np.array(Q2_crs4), "ro", ms=2)

    Ts2, Ps2, f01_dirs2, f02_dirs2, f01_crs2, f02_crs2, Q1_dirs2, Q2_dirs2, Q1_crs2, Q2_crs2 = process(
        folder_m3,
        0,
        235,
        f01_dir=218,
        f02_dir=218,
        f01_cr=220,
        f02_cr=233,
        fcut=1000,
        N=N,
        reverse=True,
        dir_single=True,
        fit_cross=False,
        recalT=True,
    )

    ax3[0].plot(Ts2, f01_dirs2, "bo", ms=2)
    ax3[0].plot(Ts2, f02_dirs2, "ro", ms=2)
    ax3[1].plot(Ts2, f01_crs2, "bo", ms=2)
    ax3[1].plot(Ts2, f02_crs2, "ro", ms=2)

    ax4[0].plot(Ts2, 1 / np.array(Q1_dirs2), "bo", ms=2)
    ax4[0].plot(Ts2, 1 / np.array(Q2_dirs2), "ro", ms=2)
    ax4[1].plot(Ts2, 1 / np.array(Q1_crs2), "bo", ms=2)
    ax4[1].plot(Ts2, 1 / np.array(Q2_crs2), "ro", ms=2)

    # Meas 1 cooldown
    folder_m1 = get_raw_data_path("10nm_cooldown", "meas_1")
    Ts3, Ps3, f01_dirs3, f02_dirs3, f01_crs3, f02_crs3, Q1_dirs3, Q2_dirs3, Q1_crs3, Q2_crs3 = process(
        folder_m1,
        0,
        850,
        f01_dir=736,
        f02_dir=986,
        f01_cr=736,
        f02_cr=987,
        fcut=1500,
        N=N,
        reverse=True,
        dir_single=False,
        recalT=True,
    )

    ax3[0].plot(Ts3, f01_dirs3, "bo", ms=2)
    ax3[0].plot(Ts3, f02_dirs3, "ro", ms=2)
    ax3[1].plot(Ts3, f01_crs3, "bo", ms=2)
    ax3[1].plot(Ts3, f02_crs3, "ro", ms=2)

    ax4[0].plot(Ts3, 1 / np.array(Q1_dirs3), "bo", ms=2)
    ax4[0].plot(Ts3, 1 / np.array(Q2_dirs3), "ro", ms=2)
    ax4[1].plot(Ts3, 1 / np.array(Q1_crs3), "bo", ms=2)
    ax4[1].plot(Ts3, 1 / np.array(Q2_crs3), "ro", ms=2)

    # Concatenate fitted arrays
    Tss = np.concatenate((Ts1, Ts2, Ts3[:-3], Ts4))
    f01d = np.concatenate((f01_dirs1, f01_dirs2, f01_dirs3[:-3], f01_dirs4))
    f02d = np.concatenate((f02_dirs1, f02_dirs2, f02_dirs3[:-3], f02_dirs4))
    f01c = np.concatenate((f01_crs1, f01_crs2, f01_crs3[:-3], f01_crs4))
    f02c = np.concatenate((f02_crs1, f02_crs2, f02_crs3[:-3], f02_crs4))
    Q1d = np.concatenate((Q1_dirs1, Q1_dirs2, Q1_dirs3[:-3], Q1_dirs4))
    Q2d = np.concatenate((Q2_dirs1, Q2_dirs2, Q2_dirs3[:-3], Q2_dirs4))
    Q1c = np.concatenate((Q1_crs1, Q1_crs2, Q1_crs3[:-3], Q1_crs4))
    Q2c = np.concatenate((Q2_crs1, Q2_crs2, Q2_crs3[:-3], Q2_crs4))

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
        out_file = get_processed_data_path("10nm_meas31_cool.npy")
        np.save(out_file, data_to_save)
        print(f"Saved fitted data to: {out_file}")

    if show_plots:
        plt.show()

    return data_to_save


if __name__ == "__main__":
    run_10nm_analysis(save=False, show_plots=False)

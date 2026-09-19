"""
Processing pipeline for 20 nm nanochannel acoustic resonance measurements.

Loads raw lock-in data for 20 nm cooldown sweeps (meas_7, meas_8, and meas_2),
fits resonance frequencies and Q-factors for direct and cross modes,
and optionally saves the result to data/processed/20nm_meas782_cool.npy.
"""

import os
from pathlib import Path
import sys
import matplotlib

if os.environ.get("DISPLAY") is None and "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kt_analysis.config import get_figure_path, get_processed_data_path, get_raw_data_path
from kt_analysis.fitting import FitResult, process, process_confinement


def run_20nm_analysis(save: bool = False, show_plots: bool = False):
    """Run unified joint processing for 20 nm channel cooldown measurements."""
    plt.close("all")
    N = 3

    # Unified joint Direct-Cross processing combining all cooldown measurements (meas_8, meas_2, meas_7)
    result = process_confinement(
        "20nm_cooldown",
        f01_init=1120.1,
        f02_init=1345.5,
        N=N,
        fcut=1500,
        recalT=True,
        ascending=True,
        desc="20nm cooldown (joint)",
    )

    fig3, ax3 = plt.subplots(2, 1, sharex=True, sharey=True)
    fig4, ax4 = plt.subplots(2, 1, sharex=True, sharey=True)

    ax3[0].plot(result.T, result.f01_dir, "bo", ms=2, label="$f_0$")
    ax3[0].plot(result.T, result.f02_dir, "ro", ms=2, label="$f_1$")
    ax3[1].plot(result.T, result.f01_cr, "bo", ms=2, label="$f_0$")
    ax3[1].plot(result.T, result.f02_cr, "ro", ms=2, label="$f_1$")

    ax4[0].plot(result.T, 1 / result.Q1_dir, "bo", ms=2, label="$1/Q_1$")
    ax4[0].plot(result.T, 1 / result.Q2_dir, "ro", ms=2, label="$1/Q_2$")
    ax4[1].plot(result.T, 1 / result.Q1_cr, "bo", ms=2, label="$1/Q_1$")
    ax4[1].plot(result.T, 1 / result.Q2_cr, "ro", ms=2, label="$1/Q_2$")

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

    for ax in [ax3[0], ax3[1], ax4[0], ax4[1]]:
        ax.legend(loc="upper right", framealpha=0.5, fontsize=7)

    data_to_save = result.to_dict()

    if save:
        out_file = get_processed_data_path("20nm_meas782_cool.npy")
        result.save(out_file)
        print(f"Saved fitted data to: {out_file}")

    if show_plots:
        plt.show()

    return data_to_save


if __name__ == "__main__":
    run_20nm_analysis(save=True, show_plots=True)

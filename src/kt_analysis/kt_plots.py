"""
Diagnostic plotting for acoustic resonance fits, zero-temperature extrapolations,
superfluid transition temperatures (T_lambda), and background dissipation subtractions.

Publication-ready figures (Figures 2, 3, 4 and SI equilibrium) are located in
`notebooks/publication_plots.ipynb`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union, Dict, Any, List
import sys
import matplotlib

if os.environ.get("DISPLAY") is None and "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kt_analysis.config import get_figure_path, get_processed_data_path
from kt_analysis.superfluid_density import (
    ChannelDensityResult,
    f0_theo,
    f1_theo,
    process_channel_density,
)
from kt_analysis.ahns import (
    power_law,
    subtract_background_dissipation,
)


def plot_frequency_extrapolation(
    result: ChannelDensityResult,
    save_fig: bool = False,
    show_fig: bool = False,
    output_filename: Optional[str] = None,
) -> plt.Figure:
    """
    Diagnostic plot of acoustic resonance frequencies vs temperature with low-T extrapolation fits.

    Displays both Direct and Cross resonance modes with extrapolated T=0 limit frequencies.
    """
    fig, axes = plt.subplots(2, 1, figsize=(5.14 / 2, 3.2), constrained_layout=True)

    T = result.T
    d = result.direct
    c = result.cross

    # Direct mode
    axes[0].plot(T, result.direct.rhosb ** 0.5 * (d.f01_0 / np.sqrt(result.direct.rhosb.max())), "o", ms=3, c="tab:blue", label="$f_0$")
    axes[0].plot(T, result.direct.rhosc ** 0.5 * (d.f02_0 / np.sqrt(result.direct.rhosc.max())), "o", ms=3, c="tab:orange", label="$f_1$")
    axes[0].axhline(d.f01_0, ls="--", c="tab:blue", alpha=0.5, lw=1)
    axes[0].axhline(d.f02_0, ls="--", c="tab:orange", alpha=0.5, lw=1)
    axes[0].set_title(f"{result.channel} Direct Mode", fontsize=8)
    axes[0].set_ylabel("Frequency (Hz)", fontsize=7)
    axes[0].legend(loc="lower left", framealpha=0, fontsize=7)
    axes[0].tick_params(direction="in", top=True, right=True, labelsize=7)

    # Cross mode
    axes[1].plot(T, result.cross.rhosb ** 0.5 * (c.f01_0 / np.sqrt(result.cross.rhosb.max())), "o", ms=3, c="tab:blue", label="$f_0$")
    axes[1].plot(T, result.cross.rhosc ** 0.5 * (c.f02_0 / np.sqrt(result.cross.rhosc.max())), "o", ms=3, c="tab:orange", label="$f_1$")
    axes[1].axhline(c.f01_0, ls="--", c="tab:blue", alpha=0.5, lw=1)
    axes[1].axhline(c.f02_0, ls="--", c="tab:orange", alpha=0.5, lw=1)
    axes[1].set_title(f"{result.channel} Cross Mode", fontsize=8)
    axes[1].set_xlabel("Temperature (K)", fontsize=7)
    axes[1].set_ylabel("Frequency (Hz)", fontsize=7)
    axes[1].legend(loc="lower left", framealpha=0, fontsize=7)
    axes[1].tick_params(direction="in", top=True, right=True, labelsize=7)

    if save_fig:
        out_name = output_filename or f"diagnostic_freq_{result.channel}.pdf"
        out_path = get_figure_path(out_name)
        fig.savefig(out_path, transparent=True)
        print(f"Saved frequency diagnostic: {out_path}")

    if show_fig:
        plt.show()

    return fig


def plot_t_lambda_fit(
    result: ChannelDensityResult,
    save_fig: bool = False,
    show_fig: bool = False,
    output_filename: Optional[str] = None,
) -> plt.Figure:
    """
    Diagnostic plot of bare superfluid fraction rhosb/rho vs temperature near T_lambda,
    showing the scaling fit and transition temperature extraction.
    """
    fig, ax = plt.subplots(1, 1, figsize=(5.14 / 2, 2.8), constrained_layout=True)
    ax_ins = ax.inset_axes([0.20, 0.12, 0.4, 0.4], xlim=(2.16, 2.180), ylim=(0, 0.125))
    ax_ins.tick_params(direction="in", top=True, right=True, labelsize=6)

    T = result.T
    fraction = (result.direct.rhosb / np.max(result.direct.rhosb)) * (result.direct.rhosb.max() / result.direct.rhosb.max())

    ax.plot(T, fraction, "o", ms=2, label=f"{result.channel} (Tc = {result.Tc:.4f} K)")
    ax.axvline(result.Tc, ls="--", c="black", lw=0.8, label=r"$T_\lambda$")

    ax_ins.plot(T, fraction, "o", ms=2)
    ax_ins.axvline(result.Tc, ls="--", c="black", lw=0.8)

    ax.set_xlabel("Temperature (K)", fontsize=7)
    ax.set_ylabel(r"$\rho_{sb} / \rho$", fontsize=7)
    ax.tick_params(direction="in", top=True, right=True, labelsize=7)
    ax.legend(loc="lower left", framealpha=0, fontsize=7)
    ax.set_xlim([1.3, 2.2])
    ax.set_ylim([0, 1.05])

    if save_fig:
        out_name = output_filename or f"diagnostic_t_lambda_{result.channel}.pdf"
        out_path = get_figure_path(out_name)
        fig.savefig(out_path, transparent=True)
        print(f"Saved T_lambda diagnostic: {out_path}")

    if show_fig:
        plt.show()

    return fig


def plot_dissipation_subtraction(
    result: ChannelDensityResult,
    T_cut_low: float,
    T_cut_high: float,
    save_fig: bool = False,
    show_fig: bool = False,
    output_filename: Optional[str] = None,
) -> Tuple[plt.Figure, np.ndarray]:
    """
    Diagnostic plot of background dissipation subtraction from Q^-1.
    """
    if result.Q1_dir is None or result.Q2_cr is None:
        raise ValueError("Quality factor data (Q1_dir, Q2_cr) not available in result.")

    # Reconstruct mode frequencies
    ref_f01 = result.direct.rhosb ** 0.5 * (result.direct.f01_0 / np.sqrt(result.direct.rhosb.max()))
    ref_f02 = result.cross.rhosc ** 0.5 * (result.cross.f02_0 / np.sqrt(result.cross.rhosc.max()))

    invQdiff, invQ1d_fit, popt = subtract_background_dissipation(
        result.T,
        ref_f01,
        ref_f02,
        result.Q1_dir,
        result.Q2_cr,
        T_cut_low=T_cut_low,
        T_cut_high=T_cut_high,
    )

    fig, ax = plt.subplots(1, 1, figsize=(5.14 / 2, 2.8), constrained_layout=True)

    ax.plot(result.T, 1.0 / result.Q2_cr, "x", ms=3, label=r"$Q_{1c}^{-1}$ (raw)", color="tab:blue")
    ax.plot(result.T, invQ1d_fit, "-", lw=1, label=r"$Q_{0d}^{-1}$ (background fit)", color="tab:gray")
    ax.plot(result.T, invQdiff, "o", ms=2, label=r"$\Delta Q^{-1}$ (subtracted)", color="tab:red")

    ax.axvspan(T_cut_low, T_cut_high, color="gray", alpha=0.15, label="Excluded region")
    ax.set_xlabel("Temperature (K)", fontsize=7)
    ax.set_ylabel(r"$Q^{-1}$", fontsize=7)
    ax.set_title(f"{result.channel} Dissipation Subtraction", fontsize=8)
    ax.legend(loc="upper left", framealpha=0, fontsize=6)
    ax.tick_params(direction="in", top=True, right=True, labelsize=7)

    if save_fig:
        out_name = output_filename or f"diagnostic_dissipation_{result.channel}.pdf"
        out_path = get_figure_path(out_name)
        fig.savefig(out_path, transparent=True)
        print(f"Saved dissipation diagnostic: {out_path}")

    if show_fig:
        plt.show()

    return fig, invQdiff


def run_diagnostics(
    channels: Tuple[str, ...] = ("10nm", "15nm", "20nm"),
    save_figs: bool = False,
    show_figs: bool = False,
) -> Dict[str, ChannelDensityResult]:
    """
    Run diagnostic pipeline for all specified nanochannels.
    """
    print("=" * 60)
    print("Running Superfluid Transition Diagnostic Pipeline")
    print("=" * 60)

    cut_ranges = {
        "10nm": (2.15, 2.17),
        "15nm": (2.162, 2.171),
        "20nm": (2.167, 2.175),
    }

    results = {}
    for ch in channels:
        print(f"\nProcessing {ch} channel...")
        res = process_channel_density(ch, zero_k_method="tune")
        results[ch] = res

        print(f"  Fitted T_lambda: {res.Tc:.5f} K")
        print(f"  Direct 0K frequencies: f01_0 = {res.direct.f01_0:.2f} Hz, f02_0 = {res.direct.f02_0:.2f} Hz")
        print(f"  Cross  0K frequencies: f01_0 = {res.cross.f01_0:.2f} Hz, f02_0 = {res.cross.f02_0:.2f} Hz")

        plot_frequency_extrapolation(res, save_fig=save_figs, show_fig=show_figs)
        plot_t_lambda_fit(res, save_fig=save_figs, show_fig=show_figs)

        t_low, t_high = cut_ranges.get(ch, (2.15, 2.17))
        if res.Q1_dir is not None and res.Q2_cr is not None:
            plot_dissipation_subtraction(res, t_low, t_high, save_fig=save_figs, show_fig=show_figs)

    print("\nDiagnostic pipeline completed successfully.")
    return results


if __name__ == "__main__":
    run_diagnostics(save_figs=False, show_figs=False)

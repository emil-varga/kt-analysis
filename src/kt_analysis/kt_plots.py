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
    AHNSFitResult,
    DielectricResult,
    calculate_dielectric_constant,
    fit_ahns,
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
    """
    fig, ax = plt.subplots(1, 1, figsize=(5.14 / 2, 2.5), constrained_layout=True)

    T = result.T
    f01 = result.f01 if result.f01 is not None else result.rhosb**0.5 * (result.f01_0 / np.sqrt(np.nanmax(result.rhosb)))
    f02 = result.f02 if result.f02 is not None else result.rhosc**0.5 * (result.f02_0 / np.sqrt(np.nanmax(result.rhosc)))

    ax.plot(T, f01, "o", ms=3, c="tab:blue", label="$f_0$")
    ax.plot(T, f02, "o", ms=3, c="tab:orange", label="$f_1$")
    ax.axhline(result.f01_0, ls="--", c="tab:blue", alpha=0.5, lw=1)
    ax.axhline(result.f02_0, ls="--", c="tab:orange", alpha=0.5, lw=1)
    ax.set_title(f"{result.channel} Acoustic Modes", fontsize=8)
    ax.set_xlabel("Temperature (K)", fontsize=7)
    ax.set_ylabel("Frequency (Hz)", fontsize=7)
    ax.legend(loc="lower left", framealpha=0, fontsize=7)
    ax.tick_params(direction="in", top=True, right=True, labelsize=7)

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
    if result.f01 is not None:
        fraction = (result.f01 / result.f01_0) ** 2
    else:
        fraction = result.rhosb / np.nanmax(result.rhosb)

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

    f01 = result.f01 if result.f01 is not None else result.rhosb**0.5 * (result.f01_0 / np.sqrt(np.nanmax(result.rhosb)))
    f02 = result.f02 if result.f02 is not None else result.rhosc**0.5 * (result.f02_0 / np.sqrt(np.nanmax(result.rhosc)))

    invQdiff, invQ1d_fit, popt = subtract_background_dissipation(
        result.T,
        f01,
        f02,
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
        print(f"  0K frequencies: f01_0 = {res.f01_0:.2f} Hz, f02_0 = {res.f02_0:.2f} Hz")

        plot_frequency_extrapolation(res, save_fig=save_figs, show_fig=show_figs)
        plot_t_lambda_fit(res, save_fig=save_figs, show_fig=show_figs)

        t_low, t_high = cut_ranges.get(ch, (2.15, 2.17))
        if res.Q1_dir is not None and res.Q2_cr is not None:
            plot_dissipation_subtraction(res, t_low, t_high, save_fig=save_figs, show_fig=show_figs)

    print("\nDiagnostic pipeline completed successfully.")
    return results


def plot_dielectric_constant(
    dielectric: DielectricResult,
    fit_res: Optional[AHNSFitResult] = None,
    save_fig: bool = False,
    show_fig: bool = False,
    output_filename: Optional[str] = None,
) -> plt.Figure:
    """
    Plot the real and imaginary parts of the complex dielectric constant vs (T_lambda - T),
    together with AHNS dynamic scaling theory fits.

    Parameters
    ----------
    dielectric : DielectricResult
        Calculated dielectric result containing real and imaginary components.
    fit_res : AHNSFitResult, optional
        Fitted AHNS model result to overlay.
    save_fig : bool
        Whether to save figure to disk.
    show_fig : bool
        Whether to display figure interactively.
    output_filename : str, optional
        Custom filename for saving figure.

    Returns
    -------
    plt.Figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.5), constrained_layout=True)

    dT = (dielectric.Tc - dielectric.T) * 1e3  # in mK
    # Filter physical superfluid region
    mask = (dielectric.rhosc0 > 0) & (dielectric.rhosc > 0) & (dT >= -2) & (dT <= 40)

    dT_plot = dT[mask]
    re_eps_plot = dielectric.re_eps[mask]
    im_eps_plot = dielectric.im_eps[mask]

    # Panel 0: Real part of normalized response rhosc / rhosc0
    axes[0].plot(dT_plot, re_eps_plot, "o", ms=2.5, c="tab:blue", mfc="none", label="Data")
    if fit_res is not None:
        dT_fit = (dielectric.Tc - fit_res.T) * 1e3
        axes[0].plot(dT_fit, fit_res.eps_re_theo, "k-", lw=1.5, label="AHNS Fit")
        if np.isfinite(fit_res.TKT_fit):
            axes[0].axvline(
                (dielectric.Tc - fit_res.TKT_fit) * 1e3,
                ls="--",
                c="deeppink",
                lw=1,
                label=r"$T_{\text{KT}}^{\text{fit}}$",
            )
    axes[0].set_xlabel(r"$(T_\lambda - T)$ (mK)", fontsize=8)
    axes[0].set_ylabel(r"$\text{Re}(\epsilon^{-1}) = \rho_{sc}/\rho_{sc}^0$", fontsize=8)
    axes[0].set_title(f"{dielectric.channel} Real Response", fontsize=8)
    axes[0].legend(loc="lower right", framealpha=0, fontsize=7)
    axes[0].tick_params(direction="in", top=True, right=True, labelsize=7)
    axes[0].set_xlim([-2, 40])
    axes[0].set_ylim([0, 1.2])

    # Panel 1: Imaginary part from higher mode dissipation
    axes[1].plot(dT_plot, im_eps_plot, "o", ms=2.5, c="tab:red", mfc="none", label="Data")
    if fit_res is not None:
        dT_fit = (dielectric.Tc - fit_res.T) * 1e3
        axes[1].plot(dT_fit, fit_res.q_inv_theo, "k-", lw=1.5, label="AHNS Fit")
        if np.isfinite(fit_res.TKT_fit):
            axes[1].axvline(
                (dielectric.Tc - fit_res.TKT_fit) * 1e3,
                ls="--",
                c="deeppink",
                lw=1,
                label=r"$T_{\text{KT}}^{\text{fit}}$",
            )
    axes[1].set_xlabel(r"$(T_\lambda - T)$ (mK)", fontsize=8)
    axes[1].set_ylabel(r"$\text{Im}(\epsilon) = \Delta Q^{-1}$", fontsize=8)
    axes[1].set_title(f"{dielectric.channel} Dissipation", fontsize=8)
    axes[1].legend(loc="upper right", framealpha=0, fontsize=7)
    axes[1].tick_params(direction="in", top=True, right=True, labelsize=7)
    axes[1].set_xlim([-2, 40])
    axes[1].set_ylim([0, max(0.2, float(np.nanmax(im_eps_plot)) * 1.2)])

    # Panel 2: Argand diagram in complex plane (Im vs Re)
    axes[2].plot(re_eps_plot, im_eps_plot, "o", ms=2.5, c="tab:purple", mfc="none", label="Data")
    if fit_res is not None:
        axes[2].plot(fit_res.eps_re_theo, fit_res.q_inv_theo, "k-", lw=1.5, label="AHNS Fit")
    axes[2].set_xlabel(r"$\text{Re}(\epsilon^{-1})$", fontsize=8)
    axes[2].set_ylabel(r"$\text{Im}(\epsilon) = \Delta Q^{-1}$", fontsize=8)
    axes[2].set_title(f"{dielectric.channel} Complex Response", fontsize=8)
    axes[2].legend(loc="upper left", framealpha=0, fontsize=7)
    axes[2].tick_params(direction="in", top=True, right=True, labelsize=7)

    if save_fig:
        out_name = output_filename or f"dielectric_{dielectric.channel}.pdf"
        out_path = get_figure_path(out_name)
        fig.savefig(out_path, transparent=True)
        print(f"Saved dielectric plot: {out_path}")

    if show_fig:
        plt.show()

    return fig


def plot_dielectric_summary(
    results: Optional[Dict[str, DielectricResult]] = None,
    fits: Optional[Dict[str, AHNSFitResult]] = None,
    save_fig: bool = False,
    show_fig: bool = False,
    output_filename: Optional[str] = None,
) -> plt.Figure:
    """
    Summary plot comparing real and imaginary parts of dielectric constant across all channels.
    """
    if results is None:
        results = {ch: calculate_dielectric_constant(ch) for ch in ("10nm", "15nm", "20nm")}

    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.7), constrained_layout=True)
    colors = {"10nm": "tab:blue", "15nm": "tab:orange", "20nm": "tab:green"}
    labels = {"10nm": "10 nm", "15nm": "15 nm", "20nm": "20 nm"}

    for ch, dres in results.items():
        col = colors.get(ch, "tab:blue")
        lbl = labels.get(ch, ch)
        dT = (dres.Tc - dres.T) * 1e3
        mask = (dres.rhosc0 > 0) & (dres.rhosc > 0) & (dT >= -2) & (dT <= 45)

        axes[0].plot(dT[mask], dres.re_eps[mask], "o", ms=2, color=col, mfc="none", label=lbl)
        axes[1].plot(dT[mask], dres.im_eps[mask], "o", ms=2, color=col, mfc="none", label=lbl)

        if fits is not None and ch in fits:
            fres = fits[ch]
            dT_fit = (dres.Tc - fres.T) * 1e3
            axes[0].plot(dT_fit, fres.eps_re_theo, "-", color=col, lw=1.2)
            axes[1].plot(dT_fit, fres.q_inv_theo, "-", color=col, lw=1.2)

    axes[0].set_xlabel(r"$(T_\lambda - T)$ (mK)", fontsize=8)
    axes[0].set_ylabel(r"$\text{Re}(\epsilon^{-1}) = \rho_{sc}/\rho_{sc}^0$", fontsize=8)
    axes[0].set_xlim([-2, 45])
    axes[0].set_ylim([0, 1.2])
    axes[0].legend(loc="lower right", framealpha=0, fontsize=7)
    axes[0].tick_params(direction="in", top=True, right=True, labelsize=7)

    axes[1].set_xlabel(r"$(T_\lambda - T)$ (mK)", fontsize=8)
    axes[1].set_ylabel(r"$\text{Im}(\epsilon) = \Delta Q^{-1}$", fontsize=8)
    axes[1].set_xlim([-2, 45])
    axes[1].set_ylim([0, 0.4])
    axes[1].legend(loc="upper right", framealpha=0, fontsize=7)
    axes[1].tick_params(direction="in", top=True, right=True, labelsize=7)

    if save_fig:
        out_name = output_filename or "dielectric_summary.pdf"
        out_path = get_figure_path(out_name)
        fig.savefig(out_path, transparent=True)
        print(f"Saved dielectric summary plot: {out_path}")

    if show_fig:
        plt.show()

    return fig


if __name__ == "__main__":
    run_diagnostics(save_figs=True, show_figs=False)
    plot_dielectric_summary()


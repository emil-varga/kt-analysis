"""
Diagnostic plotting for acoustic resonance fits, T_lambda scaling, dissipation subtraction,
and complex dielectric constant / AHNS theory comparisons.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from kt_analysis.ahns import (
    AHNSFitResult,
    DielectricResult,
    calculate_dielectric_constant,
    subtract_background_dissipation,
)
from kt_analysis.config import CHANNEL_NAMES, CHANNELS, get_figure_path
from kt_analysis.superfluid_density import ChannelDensityResult, process_channel_density


def _finalize_fig(fig: plt.Figure, save_fig: bool, show_fig: bool, filename: str) -> plt.Figure:
    if save_fig:
        out_path = get_figure_path(filename)
        fig.savefig(out_path, transparent=True)
        print(f"Saved figure: {out_path}")
    if show_fig:
        plt.show()
    return fig


def plot_frequency_extrapolation(
    result: ChannelDensityResult,
    save_fig: bool = False,
    show_fig: bool = False,
    output_filename: str | None = None,
) -> plt.Figure:
    """Plot acoustic resonance frequencies vs temperature with 0 K limit lines."""
    if result.f01 is None or result.f02 is None:
        raise ValueError("ChannelDensityResult must include f01 and f02 arrays.")

    fig, ax = plt.subplots(1, 1, figsize=(5.14 / 2, 2.5), constrained_layout=True)
    ax.plot(result.T, result.f01, "o", ms=3, c="tab:blue", label="$f_0$")
    ax.plot(result.T, result.f02, "o", ms=3, c="tab:orange", label="$f_1$")
    ax.axhline(result.f01_0, ls="--", c="tab:blue", alpha=0.5, lw=1)
    ax.axhline(result.f02_0, ls="--", c="tab:orange", alpha=0.5, lw=1)
    ax.set(title=f"{result.channel} Acoustic Modes", xlabel="Temperature (K)", ylabel="Frequency (Hz)")
    ax.legend(loc="lower left", framealpha=0, fontsize=7)
    ax.tick_params(direction="in", top=True, right=True, labelsize=7)
    return _finalize_fig(fig, save_fig, show_fig, output_filename or f"diagnostic_freq_{result.channel}.pdf")


def plot_t_lambda_fit(
    result: ChannelDensityResult,
    save_fig: bool = False,
    show_fig: bool = False,
    output_filename: str | None = None,
) -> plt.Figure:
    """Plot bare superfluid fraction rhosb/rho near T_lambda with zoomed inset."""
    if result.f01 is None:
        raise ValueError("ChannelDensityResult must include f01 array.")
    fraction = (result.f01 / result.f01_0) ** 2

    fig, ax = plt.subplots(1, 1, figsize=(5.14 / 2, 2.8), constrained_layout=True)
    ax_ins = ax.inset_axes([0.20, 0.12, 0.4, 0.4], xlim=(2.16, 2.180), ylim=(0, 0.125))
    ax_ins.tick_params(direction="in", top=True, right=True, labelsize=6)

    ax.plot(result.T, fraction, "o", ms=2, label=f"{result.channel} (Tc = {result.Tc:.4f} K)")
    ax.axvline(result.Tc, ls="--", c="black", lw=0.8, label=r"$T_\lambda$")
    ax_ins.plot(result.T, fraction, "o", ms=2)
    ax_ins.axvline(result.Tc, ls="--", c="black", lw=0.8)

    ax.set(xlabel="Temperature (K)", ylabel=r"$\rho_{sb} / \rho$", xlim=(1.3, 2.2), ylim=(0, 1.05))
    ax.tick_params(direction="in", top=True, right=True, labelsize=7)
    ax.legend(loc="lower left", framealpha=0, fontsize=7)
    return _finalize_fig(fig, save_fig, show_fig, output_filename or f"diagnostic_t_lambda_{result.channel}.pdf")


def plot_dissipation_subtraction(
    result: ChannelDensityResult,
    T_cut_low: float,
    T_cut_high: float,
    save_fig: bool = False,
    show_fig: bool = False,
    output_filename: str | None = None,
) -> tuple[plt.Figure, np.ndarray]:
    """Plot raw Q^-1, fitted background dissipation, and subtracted dissipation peak."""
    if result.Q1_dir is None or result.Q2_cr is None or result.f01 is None or result.f02 is None:
        raise ValueError("Result must contain f01, f02, Q1_dir, and Q2_cr arrays.")

    invQdiff, invQ1d_fit, _ = subtract_background_dissipation(
        result.T, result.f01, result.f02, result.Q1_dir, result.Q2_cr, T_cut_low, T_cut_high
    )
    fig, ax = plt.subplots(1, 1, figsize=(5.14 / 2, 2.8), constrained_layout=True)
    ax.plot(result.T, 1.0 / result.Q2_cr, "x", ms=3, label=r"$Q_{1c}^{-1}$ (raw)", color="tab:blue")
    ax.plot(result.T, invQ1d_fit, "-", lw=1, label=r"$Q_{0d}^{-1}$ (background fit)", color="tab:gray")
    ax.plot(result.T, invQdiff, "o", ms=2, label=r"$\Delta Q^{-1}$ (subtracted)", color="tab:red")
    ax.axvspan(T_cut_low, T_cut_high, color="gray", alpha=0.15, label="Excluded region")
    ax.set(title=f"{result.channel} Dissipation Subtraction", xlabel="Temperature (K)", ylabel=r"$Q^{-1}$")
    ax.legend(loc="upper left", framealpha=0, fontsize=6)
    ax.tick_params(direction="in", top=True, right=True, labelsize=7)
    _finalize_fig(fig, save_fig, show_fig, output_filename or f"diagnostic_dissipation_{result.channel}.pdf")
    return fig, invQdiff


def run_diagnostics(
    channels: tuple[str, ...] = CHANNEL_NAMES,
    save_figs: bool = False,
    show_figs: bool = False,
) -> dict[str, ChannelDensityResult]:
    """Run diagnostic pipeline equally across all specified nanochannels."""
    results = {}
    for ch in channels:
        res = process_channel_density(ch, zero_k_method="tune")
        results[ch] = res
        print(f"{ch}: T_lambda = {res.Tc:.5f} K, f01_0 = {res.f01_0:.2f} Hz, f02_0 = {res.f02_0:.2f} Hz")
        plot_frequency_extrapolation(res, save_fig=save_figs, show_fig=show_figs)
        plot_t_lambda_fit(res, save_fig=save_figs, show_fig=show_figs)
        t_low, t_high = CHANNELS[ch]["dissipation_cut"]
        if res.Q1_dir is not None and res.Q2_cr is not None:
            plot_dissipation_subtraction(res, t_low, t_high, save_fig=save_figs, show_fig=show_figs)
    return results


def plot_dielectric_constant(
    dielectric: DielectricResult,
    fit_res: AHNSFitResult | None = None,
    save_fig: bool = False,
    show_fig: bool = False,
    output_filename: str | None = None,
) -> plt.Figure:
    """Plot Re[1/eps], dissipation Delta Q^-1, and Argand complex-plane trajectory."""
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.5), constrained_layout=True)
    dT = (dielectric.Tc - dielectric.T) * 1e3
    mask = (dielectric.rhosc0 > 0) & (dielectric.rhosc > 0) & (dT >= -2) & (dT <= 40)
    dT_p, re_p, im_p = dT[mask], dielectric.re_eps[mask], dielectric.im_eps[mask]

    axes[0].plot(dT_p, re_p, "o", ms=2.5, c="tab:blue", mfc="none", label="Data")
    axes[1].plot(dT_p, im_p, "o", ms=2.5, c="tab:red", mfc="none", label="Data")
    axes[2].plot(re_p, im_p, "o", ms=2.5, c="tab:purple", mfc="none", label="Data")

    if fit_res is not None:
        dT_fit = (dielectric.Tc - fit_res.T) * 1e3
        axes[0].plot(dT_fit, fit_res.eps_re_theo, "k-", lw=1.5, label="AHNS Fit")
        axes[1].plot(dT_fit, fit_res.q_inv_theo, "k-", lw=1.5, label="AHNS Fit")
        axes[2].plot(fit_res.eps_re_theo, fit_res.q_inv_theo, "k-", lw=1.5, label="AHNS Fit")
        if np.isfinite(fit_res.TKT_fit):
            dT_kt = (dielectric.Tc - fit_res.TKT_fit) * 1e3
            for a in (axes[0], axes[1]):
                a.axvline(dT_kt, ls="--", c="deeppink", lw=1, label=r"$T_{\text{KT}}^{\text{fit}}$")

    axes[0].set(title=f"{dielectric.channel} Real Response", xlabel=r"$(T_\lambda - T)$ (mK)", ylabel=r"$\text{Re}(\epsilon^{-1}) = \rho_{sc}/\rho_{sc}^0$", xlim=(-2, 40), ylim=(0, 1.2))
    axes[1].set(title=f"{dielectric.channel} Dissipation", xlabel=r"$(T_\lambda - T)$ (mK)", ylabel=r"$\text{Im}(\epsilon) = \Delta Q^{-1}$", xlim=(-2, 40), ylim=(0, max(0.2, float(np.nanmax(im_p)) * 1.2)))
    axes[2].set(title=f"{dielectric.channel} Complex Response", xlabel=r"$\text{Re}(\epsilon^{-1})$", ylabel=r"$\text{Im}(\epsilon) = \Delta Q^{-1}$")
    for a, loc in zip(axes, ("lower right", "upper right", "upper left")):
        a.legend(loc=loc, framealpha=0, fontsize=7)
        a.tick_params(direction="in", top=True, right=True, labelsize=7)

    return _finalize_fig(fig, save_fig, show_fig, output_filename or f"dielectric_{dielectric.channel}.pdf")


def plot_dielectric_summary(
    results: dict[str, DielectricResult] | None = None,
    fits: dict[str, AHNSFitResult] | None = None,
    save_fig: bool = False,
    show_fig: bool = False,
    output_filename: str | None = None,
) -> plt.Figure:
    """Compare real and imaginary dielectric components across 10 nm, 15 nm, and 20 nm channels."""
    if results is None:
        results = {ch: calculate_dielectric_constant(ch) for ch in CHANNEL_NAMES}

    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.7), constrained_layout=True)
    for ch, dres in results.items():
        cfg = CHANNELS.get(ch, {"color": "tab:blue", "label": ch})
        col, lbl = cfg["color"], cfg["label"]
        dT = (dres.Tc - dres.T) * 1e3
        mask = (dres.rhosc0 > 0) & (dres.rhosc > 0) & (dT >= -2) & (dT <= 45)
        axes[0].plot(dT[mask], dres.re_eps[mask], "o", ms=2, color=col, mfc="none", label=lbl)
        axes[1].plot(dT[mask], dres.im_eps[mask], "o", ms=2, color=col, mfc="none", label=lbl)
        if fits and ch in fits:
            dT_fit = (dres.Tc - fits[ch].T) * 1e3
            axes[0].plot(dT_fit, fits[ch].eps_re_theo, "-", color=col, lw=1.2)
            axes[1].plot(dT_fit, fits[ch].q_inv_theo, "-", color=col, lw=1.2)

    axes[0].set(xlabel=r"$(T_\lambda - T)$ (mK)", ylabel=r"$\text{Re}(\epsilon^{-1}) = \rho_{sc}/\rho_{sc}^0$", xlim=(-2, 45), ylim=(0, 1.2))
    axes[1].set(xlabel=r"$(T_\lambda - T)$ (mK)", ylabel=r"$\text{Im}(\epsilon) = \Delta Q^{-1}$", xlim=(-2, 45), ylim=(0, 0.4))
    for a, loc in zip(axes, ("lower right", "upper right")):
        a.legend(loc=loc, framealpha=0, fontsize=7)
        a.tick_params(direction="in", top=True, right=True, labelsize=7)
    return _finalize_fig(fig, save_fig, show_fig, output_filename or "dielectric_summary.pdf")


if __name__ == "__main__":
    run_diagnostics(save_figs=True, show_figs=False)
    plot_dielectric_summary()

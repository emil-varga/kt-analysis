"""
Kosterlitz-Thouless Renormalization Group (KT-RG) Theoretical Modeling.

Solves the Kosterlitz-Thouless-Nelson RG differential equations for thin superfluid
helium-4 films confined in nanochannels (10 nm, 15 nm, and 20 nm) with and without
roton corrections, and compares theoretical results with measured superfluid density.
"""

import os
from pathlib import Path
from typing import Optional, Tuple, Union

import sys
import matplotlib

if os.environ.get("DISPLAY") is None and "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from kt_analysis.config import get_figure_path, get_processed_data_path


def rhon_ch(T: np.ndarray, gap: float) -> np.ndarray:
    """
    Calculate 2D roton normal fluid contribution for a given excitation gap.

    Parameters
    ----------
    T : np.ndarray or float
        Temperature in Kelvin.
    gap : float
        Roton energy gap in Kelvin.

    Returns
    -------
    np.ndarray
        2D roton density in kg/m^2.
    """
    h = 6.62607e-34
    kB = 1.3806e-23
    k0 = 1.8 * 1e10

    m = 6.65e-27
    mstar = 0.2 * m
    hbar = h / (2 * np.pi)
    rhon = (hbar * k0**3 * mstar ** (1 / 2)) / (2 * np.sqrt(2 * np.pi * kB * T)) * np.exp(-gap / T)
    return rhon


def RG_solution(file: Union[str, Path], Dc_eff: float):
    """
    Solve the KT Renormalization Group equations including roton corrections.

    Parameters
    ----------
    file : str or Path
        Path or filename of processed .npy channel dataset (e.g. '10nm.npy').
    Dc_eff : float
        Effective channel height in meters.
    """
    kB = 1.380649e-23
    hbar = 1.054571817e-34
    m4 = 6.646476e-27

    file_path = Path(file)
    if not file_path.exists():
        file_path = get_processed_data_path(file)

    d = np.load(file_path, allow_pickle=True).item()

    Tl = d["T_lambda (K)"]
    Ts = d["T (K)"]
    rhosb = d["rhosb"]
    rhosc = d["rhosc"]
    rhosb_c = d["rhosb_c"]
    rhosc_c = d["rhosc_c"]

    Ta = np.linspace(1.2, 2.1768, 1_000_000)
    roton_a = rhon_ch(Ta, 5.000)[::-1]  # array of roton contributions for tabulated temperature
    T_shift = Tl - Ts[::-1]
    Ta_shift = 2.1768 - Ta[::-1]
    rhon2D_d = np.interp(T_shift, Ta_shift, roton_a)[::-1]

    def K0_of_T(T, rhos, rhon2D):
        sigma_s = rhos * Dc_eff - rhon2D
        return sigma_s * hbar**2 / (m4**2 * kB * T)

    def y0_of_T(T, rhos, rhon2D):
        y0 = 0.05
        C = 1
        return y0 * np.exp(-C * K0_of_T(T, rhos, rhon2D) / 2)

    def rg_rhs(K0):
        def rhs(l, u):
            K, z = u
            z = max(z, 0.0)
            dKdl = -4 * np.pi**3 * K**2 * z * (2.0 - K / K0)
            dzdl = (4.0 - 2 * np.pi * K) * z - 4 * np.pi**2 * z**2
            return [dKdl, dzdl]

        return rhs

    lmax = 15

    def solve_rg(T, rhos, rhon2D):
        K0 = K0_of_T(T, rhos, rhon2D)
        y0 = y0_of_T(T, rhos, rhon2D)

        if K0 <= 0:
            return None, None

        sol = solve_ivp(
            rg_rhs(K0),
            [0, lmax],
            [K0, y0**2],
            method="Radau",
            rtol=1e-9,
            atol=1e-12,
            dense_output=True,
        )
        return sol, T

    eps_inf = []
    rho_ren = []
    rho_bare = []
    Tf = []

    for T, rhos, rhon2D in zip(Ts, rhosb, rhon2D_d):
        sol, T = solve_rg(T, rhos, rhon2D)
        if sol is None:
            continue

        K_end = sol.y[0, -1]
        K0 = K0_of_T(T, rhos, rhon2D)

        epsilon = K0 / K_end
        rho0 = rhos - rhon2D / Dc_eff
        rhoR = rho0 / epsilon

        eps_inf.append(epsilon)
        rho_bare.append(rho0)
        rho_ren.append(rhoR)
        Tf.append(T)

    eps_inf = np.array(eps_inf)
    rho_bare = np.array(rho_bare)
    rho_ren = np.array(rho_ren)
    Tf = np.array(Tf)

    return eps_inf, rho_bare, rho_ren, Tf, rhosb, rhosc, rhosc_c, Tl, Ts


def RG_solution_no_rot(file: Union[str, Path], Dc_eff: float):
    """
    Solve the KT Renormalization Group equations without roton corrections.
    """
    kB = 1.380649e-23
    hbar = 1.054571817e-34
    m4 = 6.646476e-27

    file_path = Path(file)
    if not file_path.exists():
        file_path = get_processed_data_path(file)

    d = np.load(file_path, allow_pickle=True).item()

    Tl = d["T_lambda (K)"]
    Ts = d["T (K)"]
    rhosb = d["rhosb"]
    rhosc = d["rhosc"]
    rhosb_c = d["rhosb_c"]
    rhosc_c = d["rhosc_c"]

    def K0_of_T(T, rhos):
        sigma_s = rhos * Dc_eff
        return sigma_s * hbar**2 / (m4**2 * kB * T)

    def y0_of_T(T, rhos):
        y0 = 0.05
        C = 1
        return y0 * np.exp(-C * K0_of_T(T, rhos) / 2)

    def rg_rhs(K0):
        def rhs(l, u):
            K, z = u
            z = max(z, 0.0)
            dKdl = -4 * np.pi**3 * K**2 * z * (2.0 - K / K0)
            dzdl = (4.0 - 2 * np.pi * K) * z - 4 * np.pi**2 * z**2
            return [dKdl, dzdl]

        return rhs

    lmax = 15

    def solve_rg(T, rhos):
        K0 = K0_of_T(T, rhos)
        y0 = y0_of_T(T, rhos)

        if K0 <= 0:
            return None, None

        sol = solve_ivp(
            rg_rhs(K0),
            [0, lmax],
            [K0, y0**2],
            method="Radau",
            rtol=1e-9,
            atol=1e-12,
            dense_output=True,
        )
        return sol, T

    eps_inf = []
    rho_ren = []
    rho_bare = []
    Tf = []

    for T, rhos in zip(Ts, rhosb):
        sol, T = solve_rg(T, rhos)
        if sol is None:
            continue

        K_end = sol.y[0, -1]
        K0 = K0_of_T(T, rhos)

        epsilon = K0 / K_end
        rho0 = rhos
        rhoR = rho0 / epsilon

        eps_inf.append(epsilon)
        rho_bare.append(rho0)
        rho_ren.append(rhoR)
        Tf.append(T)

    eps_inf = np.array(eps_inf)
    rho_bare = np.array(rho_bare)
    rho_ren = np.array(rho_ren)
    Tf = np.array(Tf)

    return eps_inf, rho_bare, rho_ren, Tf, rhosb, rhosc, rhosc_c, Tl, Ts


def TKT_cal(Dc: float, rhosb: np.ndarray, T: np.ndarray, Tl: float, corr: bool = False) -> Tuple[float, float]:
    """Calculate the theoretical Kosterlitz-Thouless transition temperature and jump."""
    m = 6.65e-27
    h = 6.62607e-34
    kB = 1.3806e-23
    gap = 5.0

    Ta = np.linspace(1.2, 2.1768, 1_000_000)
    roton_a = rhon_ch(Ta, gap)[::-1]
    T_shift = Tl - T[::-1]
    Ta_shift = 2.1768 - Ta[::-1]
    rhon2D_d = np.interp(T_shift, Ta_shift, roton_a)[::-1]

    if not corr:
        rhos_con_interp = rhosb * Dc * 0.9
    else:
        rhos_con_interp = (rhosb * Dc - rhon2D_d) * 0.9

    tkt_val = np.nan
    rhos_tkt = np.nan
    for ix in range(len(T) - 1):
        RS = 8 * np.pi * kB * (m / h) ** 2 * T[ix]
        if rhos_con_interp[ix] >= RS >= rhos_con_interp[ix + 1]:
            tkt_val = T[ix]
            rhos_tkt = RS / Dc

    return tkt_val, rhos_tkt


def run_rg_analysis(save_fig: bool = True, show_fig: bool = False, output_filename: str = "rhos_theo.pdf"):
    """
    Run the complete Renormalization Group theoretical analysis for 10nm, 15nm, and 20nm channels.
    Plots renormalized superfluid density vs (T_lambda - T) and saves the figure.
    """
    plt.close("all")
    fig, ax = plt.subplots(1, 2, constrained_layout=True)
    fig1, ax1 = plt.subplots(3, 1, figsize=(5.5, 4), constrained_layout=True)
    cmap = plt.get_cmap("tab20")

    # 10 nm
    file_10 = get_processed_data_path("10nm.npy")
    Dc_eff_10 = 11.3745 * 1e-9

    eps_inf, rho_bare, rho_ren, Tf, rhosb, rhosc, rhosc_c, Tl, Ts = RG_solution(file_10, Dc_eff_10)

    ax[0].plot(Tf, 1 / eps_inf, "-")
    ax[1].plot((Tl - Tf) * 1e3, rho_ren, "k-")

    ax[1].plot((Tl - Ts) * 1e3, rhosb, "o", ms=2, c="tab:blue", alpha=0.5, zorder=3)
    ax[1].plot((Tl - Ts[Ts <= 2.1613]) * 1e3, rhosc[Ts <= 2.1613], "x", ms=4, c="tab:blue", zorder=1)
    ax[1].plot((Tl - Ts[Ts <= 2.1633]) * 1e3, rhosc_c[Ts <= 2.1633], "x", ms=4, c="tab:blue", zorder=1)

    ax1[0].plot((Tl - Ts) * 1e3, rhosb, "o", ms=3, c=cmap(1), alpha=1, zorder=3, label=r"$\rho_{\text{sb}}$")
    ax1[0].plot(
        (Tl - Ts[Ts <= 2.1613]) * 1e3,
        rhosc[Ts <= 2.1613],
        "x",
        ms=3,
        c="tab:blue",
        zorder=1,
        label=r"$\rho_{\text{sc}}$",
    )
    ax1[0].plot((Tl - Ts[Ts <= 2.1633]) * 1e3, rhosc_c[Ts <= 2.1633], "x", ms=3, c="tab:blue", zorder=1)
    ax1[0].plot((Tl - Tf) * 1e3, rho_ren, "k-", label=r"$\rho_{\text{sc}}^{\text{ren}}$")

    _, _, rho_ren, Tf, _, _, _, _, _ = RG_solution_no_rot(file_10, Dc_eff_10)
    ax1[0].plot((Tl - Tf) * 1e3, rho_ren, "k--", label=r"$\rho_{\text{sb}}^{\text{ren}}$", zorder=3)

    TKT_noC, rhos_jump_noC = TKT_cal(Dc_eff_10, rhosb[:-10], Ts[:-10], Tl, corr=False)
    TKT_C, rhos_jump_C = TKT_cal(Dc_eff_10, rhosb, Ts, Tl, corr=True)

    ax1[0].axvline((Tl - TKT_noC) * 1e3, ls="--", color="grey", zorder=10, label=r"$T_{\text{KT}}$")
    ax1[0].axvline((Tl - TKT_C) * 1e3, ls="--", color="deeppink", zorder=11, label=r"$T_{\text{KT}}^{\text{corr}}$")

    # 15 nm
    file_15 = get_processed_data_path("15nm.npy")
    Dc_eff_15 = 15.1722 * 1e-9

    eps_inf, rho_bare, rho_ren, Tf, rhosb, rhosc, rhosc_c, Tl, Ts = RG_solution(file_15, Dc_eff_15)

    ax[0].plot(Tf, 1 / eps_inf, "-")
    ax[1].plot((Tl - Tf) * 1e3, rho_ren, "k-")

    ax[1].plot((Tl - Ts) * 1e3, rhosb, "o", ms=2, c="tab:orange", alpha=0.5, zorder=3)
    ax[1].plot((Tl - Ts[Ts <= 2.1667]) * 1e3, rhosc[Ts <= 2.1667], "x", ms=4, c="tab:orange", zorder=1)
    ax[1].plot((Tl - Ts[Ts <= 2.167]) * 1e3, rhosc_c[Ts <= 2.167], "x", ms=4, c="tab:orange", zorder=1)

    ax1[1].plot(
        (Tl - Ts[:-10]) * 1e3, rhosb[:-10], "o", ms=3, c=cmap(3), alpha=1, zorder=3, label=r"$\rho_{\text{sb}}$"
    )
    ax1[1].plot(
        (Tl - Ts[Ts <= 2.1667]) * 1e3,
        rhosc[Ts <= 2.1667],
        "x",
        ms=3,
        c="tab:orange",
        zorder=1,
        label=r"$\rho_{\text{sc}}$",
    )
    ax1[1].plot((Tl - Ts[Ts <= 2.167]) * 1e3, rhosc_c[Ts <= 2.167], "x", ms=3, c="tab:orange", zorder=1)
    ax1[1].plot((Tl - Tf) * 1e3, rho_ren, "k-", label=r"$\rho_{\text{sc}}^{\text{ren}}$")

    _, _, rho_ren, Tf, _, _, _, _, _ = RG_solution_no_rot(file_15, Dc_eff_15)
    ax1[1].plot((Tl - Tf) * 1e3, rho_ren, "k--", label=r"$\rho_{\text{sb}}^{\text{ren}}$", zorder=3)

    TKT_noC, rhos_jump_noC = TKT_cal(Dc_eff_15, rhosb[:-10], Ts[:-10], Tl, corr=False)
    TKT_C, rhos_jump_C = TKT_cal(Dc_eff_15, rhosb, Ts, Tl, corr=True)

    ax1[1].axvline((Tl - TKT_noC) * 1e3, ls="--", color="grey", zorder=10, label=r"$T_{\text{KT}}$")
    ax1[1].axvline((Tl - TKT_C) * 1e3, ls="--", color="deeppink", zorder=11, label=r"$T_{\text{KT}}^{\text{corr}}$")

    # 20 nm
    file_20 = get_processed_data_path("20nm.npy")
    Dc_eff_20 = 21.0531 * 1e-9

    eps_inf, rho_bare, rho_ren, Tf, rhosb, rhosc, rhosc_c, Tl, Ts = RG_solution(file_20, Dc_eff_20)

    ax[0].plot(Tf, 1 / eps_inf, "-")
    ax[1].plot((Tl - Tf) * 1e3, rho_ren, "k-")

    ax[1].plot((Tl - Ts) * 1e3, rhosb, "o", ms=2, c="tab:green", alpha=0.5, zorder=3)
    ax[1].plot((Tl - Ts[Ts <= 2.1711]) * 1e3, rhosc[Ts <= 2.1711], "x", ms=4, c="tab:green", zorder=1)
    ax[1].plot((Tl - Ts[Ts <= 2.1732]) * 1e3, rhosc_c[Ts <= 2.1732], "x", ms=4, c="tab:green", zorder=1)

    ax1[2].plot((Tl - Ts) * 1e3, rhosb, "o", ms=3, c=cmap(5), alpha=1, zorder=3, label=r"$\rho_{\text{sb}}$")
    ax1[2].plot(
        (Tl - Ts[Ts <= 2.1711]) * 1e3,
        rhosc[Ts <= 2.1711],
        "x",
        ms=3,
        c="tab:green",
        zorder=1,
        label=r"$\rho_{\text{sc}}$",
    )
    ax1[2].plot((Tl - Ts[Ts <= 2.1732]) * 1e3, rhosc_c[Ts <= 2.1732], "x", ms=3, c="tab:green", zorder=1)
    ax1[2].plot((Tl - Tf) * 1e3, rho_ren, "k-", label=r"$\rho_{\text{sc}}^{\text{ren}}$")

    _, _, rho_ren, Tf, _, _, _, _, _ = RG_solution_no_rot(file_20, Dc_eff_20)
    ax1[2].plot((Tl - Tf) * 1e3, rho_ren, "k--", label=r"$\rho_{\text{sb}}^{\text{ren}}$", zorder=3)

    TKT_noC, rhos_jump_noC = TKT_cal(Dc_eff_20, rhosb[:-10], Ts[:-10], Tl, corr=False)
    TKT_C, rhos_jump_C = TKT_cal(Dc_eff_20, rhosb, Ts, Tl, corr=True)

    ax1[2].axvline((Tl - TKT_noC) * 1e3, ls="--", color="grey", zorder=10, label=r"$T_{\text{KT}}$")
    ax1[2].axvline((Tl - TKT_C) * 1e3, ls="--", color="deeppink", zorder=11, label=r"$T_{\text{KT}}^{\text{corr}}$")

    # Figure styling
    ax[1].set_xlim([-5, 40])
    ax[1].set_ylim([0, 30])

    heights = ["10 nm", "15 nm", "20 nm"]
    for i in range(3):
        ax1[i].tick_params(direction="in", top=True, right=True, labelsize=8, which="both")
        ax1[i].set_xlim([-5, 80])
        ax1[i].set_ylim([0, 40])
        ax1[i].legend(loc="best", framealpha=0, fontsize=8, markerscale=2, labelspacing=0.2, ncols=2)
        ax1[i].text(-2.5, 33, rf"{heights[i]}", fontsize=8, weight="bold")

    ax1[1].set_ylabel(r"$\rho_{\text{s}}$ (kg m$^{-3}$)", fontsize=8)
    ax1[2].set_xlabel(r"($T_{\lambda} - T$) (mK)", fontsize=8)

    if save_fig:
        out_path = get_figure_path(output_filename)
        fig1.savefig(out_path, transparent=True)
        print(f"Saved figure to: {out_path}")

    if show_fig:
        plt.show()

    return fig, fig1


if __name__ == "__main__":
    run_rg_analysis(save_fig=True, show_fig=False)

"""
Kosterlitz-Thouless Renormalization Group (KT-RG) theoretical modeling.

Solves the coupled KT-Nelson RG differential equations for 10 nm, 15 nm, and 20 nm
confined superfluid 4He films with and without 2D roton depletion.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

from kt_analysis.ahns import interpolate_roton_2d, rhon_ch
from kt_analysis.config import (
    CHANNEL_NAMES,
    CHANNELS,
    HBAR,
    H_PLANCK,
    KB,
    M_HE4,
    get_figure_path,
    get_processed_data_path,
    load_npy_dict,
)


def RG_solution(file: str | Path, Dc_eff: float, include_rotons: bool = True):
    """Solve the 2D KT-RG equations for a processed channel dataset with or without 2D rotons."""
    file_path = Path(file)
    if not file_path.exists():
        file_path = get_processed_data_path(file)
    d = load_npy_dict(file_path)

    Tl = float(d["T_lambda (K)"])
    Ts = np.asarray(d["T (K)"], dtype=float)
    rhosb = np.asarray(d["rhosb"], dtype=float)
    rhosc = np.asarray(d["rhosc"], dtype=float)
    rhosc_c = np.asarray(d["rhosc_c"], dtype=float)

    rhon2D_arr = interpolate_roton_2d(Ts, Tl, gap=5.0) if include_rotons else np.zeros_like(Ts)

    def rg_rhs(K0: float):
        def rhs(_l, u):
            K, z = u[0], max(u[1], 0.0)
            return [
                -4 * np.pi**3 * K**2 * z * (2.0 - K / K0),
                (4.0 - 2 * np.pi * K) * z - 4 * np.pi**2 * z**2,
            ]
        return rhs

    eps_inf, rho_bare, rho_ren, Tf = [], [], [], []
    for T, rhos, rhon2D in zip(Ts, rhosb, rhon2D_arr):
        sigma_s = rhos * Dc_eff - rhon2D
        K0 = sigma_s * HBAR**2 / (M_HE4**2 * KB * T)
        if K0 <= 0:
            continue
        y0 = 0.05 * np.exp(-0.5 * K0)
        sol = solve_ivp(rg_rhs(K0), [0, 15], [K0, y0**2], method="Radau", rtol=1e-9, atol=1e-12)
        epsilon = K0 / sol.y[0, -1]
        rho0 = rhos - rhon2D / Dc_eff
        eps_inf.append(epsilon)
        rho_bare.append(rho0)
        rho_ren.append(rho0 / epsilon)
        Tf.append(T)

    return (
        np.array(eps_inf), np.array(rho_bare), np.array(rho_ren), np.array(Tf),
        rhosb, rhosc, rhosc_c, Tl, Ts,
    )


def RG_solution_no_rot(file: str | Path, Dc_eff: float):
    """Solve the 2D KT-RG equations without 2D roton corrections."""
    return RG_solution(file, Dc_eff, include_rotons=False)


def TKT_cal(Dc: float, rhosb: np.ndarray, T: np.ndarray, Tl: float, corr: bool = False) -> tuple[float, float]:
    """Compute theoretical KT transition temperature and universal jump with 0.9 geometric factor."""
    rhon2D = interpolate_roton_2d(T, Tl, gap=5.0) if corr else 0.0
    sigma_s = (rhosb * Dc - rhon2D) * 0.9
    RS = 8 * np.pi * KB * (M_HE4 / H_PLANCK) ** 2 * T

    idx = np.where((sigma_s[:-1] >= RS[:-1]) & (RS[:-1] >= sigma_s[1:]))[0]
    if len(idx) > 0:
        ix = idx[-1]
        return float(T[ix]), float(RS[ix] / Dc)
    return np.nan, np.nan


def run_rg_analysis(save_fig: bool = True, show_fig: bool = False, output_filename: str = "rhos_theo.pdf"):
    """Run 2D KT-RG analysis across 10 nm, 15 nm, and 20 nm channels and plot comparison."""
    plt.close("all")
    fig, ax = plt.subplots(1, 2, constrained_layout=True)
    fig1, ax1 = plt.subplots(3, 1, figsize=(5.5, 4), constrained_layout=True)
    cmap = plt.get_cmap("tab20")
    light_colors = {"10nm": cmap(1), "15nm": cmap(3), "20nm": cmap(5)}

    for idx, ch in enumerate(CHANNEL_NAMES):
        cfg = CHANNELS[ch]
        file_ch = get_processed_data_path(f"{ch}.npy")
        Dc_eff = cfg["Dc_eff_nm"] * 1e-9
        col = cfg["color"]

        eps_inf, _, rho_ren, Tf, rhosb, rhosc, rhosc_c, Tl, Ts = RG_solution(file_ch, Dc_eff, include_rotons=True)
        _, _, rho_ren_no, Tf_no, _, _, _, _, _ = RG_solution(file_ch, Dc_eff, include_rotons=False)

        m_dir = Ts <= cfg["T_cutoff"]
        m_cr = Ts <= cfg["T_cutoff_cr"]

        ax[0].plot(Tf, 1 / eps_inf, "-")
        ax[1].plot((Tl - Tf) * 1e3, rho_ren, "k-")
        ax[1].plot((Tl - Ts) * 1e3, rhosb, "o", ms=2, c=col, alpha=0.5, zorder=3)
        ax[1].plot((Tl - Ts[m_dir]) * 1e3, rhosc[m_dir], "x", ms=4, c=col, zorder=1)
        ax[1].plot((Tl - Ts[m_cr]) * 1e3, rhosc_c[m_cr], "x", ms=4, c=col, zorder=1)

        sl = slice(None, -10) if ch == "15nm" else slice(None)
        ax1[idx].plot((Tl - Ts[sl]) * 1e3, rhosb[sl], "o", ms=3, c=light_colors[ch], zorder=3, label=r"$\rho_{\text{sb}}$")
        ax1[idx].plot((Tl - Ts[m_dir]) * 1e3, rhosc[m_dir], "x", ms=3, c=col, zorder=1, label=r"$\rho_{\text{sc}}$")
        ax1[idx].plot((Tl - Ts[m_cr]) * 1e3, rhosc_c[m_cr], "x", ms=3, c=col, zorder=1)
        ax1[idx].plot((Tl - Tf) * 1e3, rho_ren, "k-", label=r"$\rho_{\text{sc}}^{\text{ren}}$")
        ax1[idx].plot((Tl - Tf_no) * 1e3, rho_ren_no, "k--", label=r"$\rho_{\text{sb}}^{\text{ren}}$", zorder=3)

        TKT_noC, _ = TKT_cal(Dc_eff, rhosb[:-10], Ts[:-10], Tl, corr=False)
        TKT_C, _ = TKT_cal(Dc_eff, rhosb, Ts, Tl, corr=True)
        ax1[idx].axvline((Tl - TKT_noC) * 1e3, ls="--", color="grey", zorder=10, label=r"$T_{\text{KT}}$")
        ax1[idx].axvline((Tl - TKT_C) * 1e3, ls="--", color="deeppink", zorder=11, label=r"$T_{\text{KT}}^{\text{corr}}$")

        ax1[idx].tick_params(direction="in", top=True, right=True, labelsize=8, which="both")
        ax1[idx].set_xlim([-5, 80])
        ax1[idx].set_ylim([0, 40])
        ax1[idx].legend(loc="best", framealpha=0, fontsize=8, markerscale=2, labelspacing=0.2, ncols=2)
        ax1[idx].text(-2.5, 33, cfg["label"], fontsize=8, weight="bold")

    ax[1].set_xlim([-5, 40])
    ax[1].set_ylim([0, 30])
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

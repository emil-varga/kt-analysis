"""
AHNS dynamic scaling and Kosterlitz-Thouless (KT) transition calculations.

Provides:
- 2D roton normal-fluid density correction (rhon_ch).
- Background dissipation subtraction (power-law fitting).
- AHNS dynamic scaling differential equations solver (ahns_2) via solve_ivp.
- Universal Nelson-Kosterlitz jump calculation (TKT_cal).
- Roton gap enhancement bootstrap analysis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit
from scipy.special import i0e, i1e

try:
    from lmfit import Model
except ImportError:
    Model = None


# Physical Constants (SI)
KB = 1.380649e-23        # Boltzmann constant (J/K)
H_PLANCK = 6.62607015e-34  # Planck constant (J s)
HBAR = H_PLANCK / (2 * np.pi)
M_HE4 = 6.6464764e-27    # Mass of 4He atom (kg)
M_STAR = 0.2 * M_HE4     # Roton effective mass (kg)
K0_ROTON = 1.8e10        # Roton wavevector (m^-1)


def rhon_ch(T: Union[float, np.ndarray], gap: float = 5.0) -> Union[float, np.ndarray]:
    """
    Compute 2D roton normal fluid density (kg / m^2) from roton excitation gap.

    rho_n,2D(T) = [hbar * k0^3 * sqrt(m*)] / [2 * sqrt(2 * pi * kB * T)] * exp(-gap / T)

    Parameters
    ----------
    T : float or np.ndarray
        Temperature in Kelvin.
    gap : float
        Roton energy gap Delta/kB in Kelvin (default 5.0 K).

    Returns
    -------
    float or np.ndarray
        2D roton density in kg/m^2.
    """
    factor = (HBAR * (K0_ROTON**3) * np.sqrt(M_STAR)) / (2.0 * np.sqrt(2.0 * np.pi * KB * T))
    return factor * np.exp(-gap / T)


def interpolate_roton_2d(
    T: np.ndarray,
    Tc: float,
    gap: float = 5.0,
    T_ref_max: float = 2.1768,
    n_points: int = 1_000_000,
) -> np.ndarray:
    """
    Interpolate 2D roton contribution to real measured temperatures,
    shifting relative to Tc and T_lambda.

    Parameters
    ----------
    T : np.ndarray
        Measured temperatures (ascending order).
    Tc : float
        Measured channel transition temperature T_lambda.
    gap : float
        Roton gap in Kelvin (default 5.0 K).
    T_ref_max : float
        Bulk T_lambda reference (default 2.1768 K).
    n_points : int
        Grid points for fine interpolation.

    Returns
    -------
    np.ndarray
        Interpolated 2D roton density matching length and order of T.
    """
    Ta = np.linspace(1.2, T_ref_max, n_points)
    roton_a = rhon_ch(Ta, gap)[::-1]
    T_shift = Tc - T[::-1]
    Ta_shift = T_ref_max - Ta[::-1]
    rhon2D = np.interp(T_shift, Ta_shift, roton_a)[::-1]
    return rhon2D


def power_law(T: np.ndarray, T0: float, A: float, B: float, nu: float = -0.67) -> np.ndarray:
    """Power law function A * |T - T0|^nu + B."""
    return A * np.abs(T - T0) ** nu + B


def subtract_background_dissipation(
    T: np.ndarray,
    f01d: np.ndarray,
    f02c: np.ndarray,
    Q1d: np.ndarray,
    Q2c: np.ndarray,
    T_cut_low: float,
    T_cut_high: float,
    p0: Tuple[float, float, float] = (2.1768, 1e-2, 0.02),
    tail_cut: int = 0,
) -> Tuple[np.ndarray, np.ndarray, Tuple[float, float, float]]:
    """
    Subtract background dissipation from Q2c using a power-law fit of Q1d outside the transition.

    invQdiff = 1/Q2c - invQ1d_final * (f01d / f02c)

    Parameters
    ----------
    T : np.ndarray
        Temperature array.
    f01d, f02c : np.ndarray
        Mode frequencies for direct mode 0 and cross mode 1.
    Q1d, Q2c : np.ndarray
        Quality factors.
    T_cut_low, T_cut_high : float
        Temperature interval containing the dissipation peak to exclude from background fit.
    p0 : tuple
        Initial guess (T0, A, B) for power law.
    tail_cut : int
        Number of points to trim from high-T fit.

    Returns
    -------
    invQdiff : np.ndarray
        Net dissipation peak after background subtraction.
    invQ1d_final : np.ndarray
        Constructed background dissipation curve.
    fit_params : tuple
        Fitted (T0, A, B) parameters.
    """
    mask_outside = (T <= T_cut_low) | (T >= T_cut_high)
    T_cut = T[mask_outside]
    invQ1d_cut = 1.0 / Q1d[mask_outside]

    valid = np.isfinite(invQ1d_cut)
    T_cut = T_cut[valid]
    invQ1d_cut = invQ1d_cut[valid]

    if tail_cut > 0:
        T_cut = T_cut[:-tail_cut]
        invQ1d_cut = invQ1d_cut[:-tail_cut]

    def fit_func(temp, t0, a, b):
        return power_law(temp, t0, a, b, nu=-0.67)

    popt, _ = curve_fit(fit_func, T_cut, invQ1d_cut, p0=p0, maxfev=10000)

    # Reconstruct continuous background
    invQ1d_fit = fit_func(T[T > T_cut_low], *popt)
    invQ1d_final = np.concat((1.0 / Q1d[T <= T_cut_low], invQ1d_fit))

    invQdiff = 1.0 / Q2c - invQ1d_final * (f01d / f02c)
    return invQdiff, invQ1d_final, tuple(popt)


def ahns_2(
    T: np.ndarray,
    rhosc2D: np.ndarray,
    omega: float,
    D: float,
    a0: float,
    y0: float,
    scale_factor: float,
    v: float = 0.0,
    C: float = 0.1,
    return_full: bool = False,
    jacobian: bool = True,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray, float]]:
    """
    Ambegaokar-Halperin-Nelson-Siggia (AHNS) dynamic scaling solver for 2D superfluid dissipation.

    Solves the coupled Kosterlitz-Thouless-Nelson flow equations:
        dK/dl = -4 * pi^3 * K^2 * y^2
        dy/dl = y * (2 - pi * K + 0.5 * z * (I1(z)/I0(z)))
    where z = 2 * pi * K0 * exp(l) * v.

    Parameters
    ----------
    T : np.ndarray
        Temperature array in Kelvin.
    rhosc2D : np.ndarray
        2D confined superfluid density (kg/m^2).
    omega : float
        Acoustic angular frequency (rad/s), e.g. 2 * pi * f.
    D : float
        Vortex diffusion coefficient (m^2/s).
    a0 : float
        Vortex core radius (m).
    y0 : float
        Initial vortex fugacity.
    scale_factor : float
        Amplitude scaling factor for Q^-1.
    v : float
        Drift velocity parameter (dimensionless).
    C : float
        Vortex core energy coupling parameter.
    return_full : bool
        If True, returns (Q_inv, Re_epsilon, TKT). Otherwise returns Q_inv.
    jacobian : bool
        Whether to use the analytical Jacobian in solve_ivp (BDF).

    Returns
    -------
    Q_inv or (Q_inv, Re_epsilon, TKT)
    """
    def recursion_derivs(l, state, K0=0, v_val=0):
        K, y = state
        z = 2 * np.pi * K0 * np.exp(l) * v_val
        dK_dl = -4 * (np.pi**3) * (K**2) * (y**2)
        dy_dl = y * (2 - np.pi * K + 0.5 * z * (i1e(z) / i0e(z)))
        return [dK_dl, dy_dl]

    def recursion_jac(l, state, K0=0, v_val=0):
        K, y = state
        z = v_val * np.exp(l * np.log(max(2 * np.pi * K0, 1e-12)))
        J00 = -8 * (np.pi**3) * K * (y**2)
        J01 = -8 * (np.pi**3) * (K**2) * y
        J10 = -np.pi * y
        J11 = 2 - np.pi * K + 0.5 * z * (i1e(z) / i0e(z))
        return [[J00, J01], [J10, J11]]

    Q_inv_list = []
    eps_re = []
    K_finals = []
    TKTs = []

    r_D = np.sqrt(14.0 * D / omega)
    l_max = np.log(r_D / a0) if r_D > a0 else 0.0

    for temp, rho2D in zip(T, rhosc2D):
        K_start = (1.0 / (4.0 * np.pi**2 * KB)) * ((H_PLANCK / M_HE4) ** 2) * (rho2D / temp)
        y_start = y0 * np.exp(-C * K_start / 2.0)

        if l_max > 0:
            kwargs = {
                "t_span": (0, l_max),
                "y0": [K_start, y_start],
                "method": "BDF",
                "args": (K_start, v),
            }
            if jacobian:
                kwargs["jac"] = recursion_jac
                kwargs["max_step"] = 0.01

            sol = solve_ivp(recursion_derivs, **kwargs)
            K_final = sol.y[0, -1]
            y_final = sol.y[1, -1]
        else:
            K_final = K_start
            y_final = y_start

        Re_epsilon = K_start / K_final if K_final > 0 else np.nan
        Im_epsilon = (np.pi**4) * K_start * (y_final**2)
        epsilon = Re_epsilon + 1j * Im_epsilon

        dissipation = epsilon.imag / (np.abs(epsilon) ** 2)
        Q_inv = scale_factor * np.abs(dissipation)

        Q_inv_list.append(Q_inv)
        eps_re.append(Re_epsilon)

        if return_full:
            if (2.0 / np.pi) * 0.90 <= K_final <= (2.0 / np.pi) * 1.1:
                K_finals.append(K_final)
                TKTs.append(temp)

    Q_inv_arr = np.array(Q_inv_list)
    eps_re_arr = np.array(eps_re)

    if return_full:
        if len(TKTs) > 0:
            TKT = float(TKTs[np.argmin(np.abs(np.array(K_finals) - 2.0 / np.pi))])
        else:
            TKT = np.nan
        return Q_inv_arr, eps_re_arr, TKT

    return Q_inv_arr


def TKT_cal(
    Dc_nm: float,
    rhosb: np.ndarray,
    T: np.ndarray,
    corr: bool = False,
    gap: float = 5.0,
    factor: float = 1.0,
) -> Tuple[float, float]:
    """
    Calculate the theoretical Kosterlitz-Thouless transition temperature T_KT and universal jump.

    Finds the intersection of the 2D superfluid density sigma_s(T) with the Nelson-Kosterlitz line:
        R_S(T) = (8 * pi * kB * m^2 / h^2) * T

    Parameters
    ----------
    Dc_nm : float
        Channel confinement height in nanometers.
    rhosb : np.ndarray
        Bare 3D superfluid density (kg/m^3).
    T : np.ndarray
        Temperature array in Kelvin (ascending order).
    corr : bool
        If True, subtracts surface roton normal fluid density rho_n,2D.
    gap : float
        Roton gap in Kelvin (default 5.0 K).
    factor : float
        Geometric factor (default 1.0).

    Returns
    -------
    TKT : float
        Transition temperature in Kelvin (or np.nan if no crossing).
    rhos_TKT : float
        Discontinuous superfluid density jump at T_KT in kg/m^3.
    """
    Dc = Dc_nm * 1e-9

    if not corr:
        rhos_con_interp = rhosb * Dc * factor
    else:
        rhon_2d = rhon_ch(T, gap)
        rhos_con_interp = (rhosb * Dc - rhon_2d) * factor

    RS = 8.0 * np.pi * KB * ((M_HE4 / H_PLANCK) ** 2) * T

    # Vectorized crossing check: rhos_con_interp[ix] >= RS[ix] >= rhos_con_interp[ix + 1]
    cond = (rhos_con_interp[:-1] >= RS[:-1]) & (RS[:-1] >= rhos_con_interp[1:])
    idx = np.where(cond)[0]

    if len(idx) > 0:
        ix = idx[-1]
        tkt = float(T[ix])
        rhos_tkt = float(RS[ix] / Dc)
        return tkt, rhos_tkt

    return np.nan, np.nan


def fit_roton_gap_enhancement(
    T: np.ndarray,
    rhon: np.ndarray,
    inv_T_min: float = 0.6,
    inv_T_max: float = 0.7,
    n_boot: int = 100,
) -> Tuple[float, float, float]:
    """
    Extract roton activation gap Delta from excess normal fluid density via Arrhenius bootstrap.

    Fits ln(Delta_rhon * sqrt(T)) = a * (1/T) + b, where Delta = |a|.

    Parameters
    ----------
    T : np.ndarray
        Temperature array.
    rhon : np.ndarray
        Excess normal fluid density rhosb - rhosc (kg/m^3).
    inv_T_min, inv_T_max : float
        Inverse temperature fit window in K^-1.
    n_boot : int
        Bootstrap iterations.

    Returns
    -------
    gap_mean : float
        Mean roton gap in Kelvin.
    gap_err : float
        Standard deviation of roton gap.
    intercept_mean : float
        Mean intercept.
    """
    from kt_analysis.superfluid_density import bootstrap_linear

    inv_T = 1.0 / T
    mask = (inv_T >= inv_T_min) & (inv_T <= inv_T_max) & (rhon > 0) & np.isfinite(rhon)

    T_fit = T[mask]
    rhon_fit = rhon[mask]

    x = 1.0 / T_fit
    y = np.log(rhon_fit * np.sqrt(T_fit))

    slopes, intercepts, _ = bootstrap_linear(x, y, n_boot=n_boot)
    gap_mean = float(np.mean(np.abs(slopes)))
    gap_err = float(np.std(slopes))
    intercept_mean = float(np.mean(intercepts))

    return gap_mean, gap_err, intercept_mean


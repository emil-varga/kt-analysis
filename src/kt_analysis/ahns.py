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

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit, least_squares
from scipy.special import i0e, i1e

from kt_analysis.config import get_processed_data_path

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


def rhon_ch(T: float | np.ndarray, gap: float = 5.0) -> float | np.ndarray:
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
    method: str = "LSODA",
    rtol: float = 1e-8,
    atol: float = 1e-12,
    z_max: float = 50.0,
    y_max: float = 1e6,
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
        Whether to pass the analytical Jacobian to solve_ivp.
    method : str
        solve_ivp integrator (default 'LSODA').
    rtol, atol : float
        Integrator tolerances. These set the noise floor of the returned curve
        and therefore the smallest usable finite-difference step when this
        function is wrapped in an optimizer; the defaults are tight enough that
        scipy's default step is safe.
    z_max : float
        Numerical cap on the drift argument z = 2 * pi * K0 * exp(l) * v.
        Because z grows exponentially in l, dy/dl ~ y * z / 2 makes y grow like
        a double exponential, which overflows and stalls the integrator for any
        appreciable v. Capping z saturates I1(z)/I0(z) -> 1 and keeps the solve
        finite. This is a numerical guard only: the physically correct treatment
        is the AHNS velocity cutoff, terminating the flow at the pair-breaking
        scale where z ~ 1. Irrelevant when v = 0.
    y_max : float
        Fugacity at which the integration is terminated. The flow is deep in the
        unbound-vortex phase long before y reaches this, and Im[-1/eps] ~ 1/Im[eps]
        is already negligible there, so stopping only avoids an overflow and a
        stalled solve. Never reached for v = 0 at these temperatures.

    Returns
    -------
    Q_inv or (Q_inv, Re_epsilon, TKT)
    """
    def _z(l, K0, v_val):
        return min(2 * np.pi * K0 * np.exp(l) * v_val, z_max)

    def recursion_derivs(l, state, K0=0, v_val=0):
        K, y = state
        z = _z(l, K0, v_val)
        dK_dl = -4 * (np.pi**3) * (K**2) * (y**2)
        dy_dl = y * (2 - np.pi * K + 0.5 * z * (i1e(z) / i0e(z)))
        return [dK_dl, dy_dl]

    def runaway_event(l, state, K0=0, v_val=0):
        return state[1] - y_max
    runaway_event.terminal = True
    runaway_event.direction = 1

    def recursion_jac(l, state, K0=0, v_val=0):
        K, y = state
        z = _z(l, K0, v_val)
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
                "method": method,
                "args": (K_start, v),
                "rtol": rtol,
                "atol": atol,
                "events": runaway_event,
            }
            if jacobian:
                kwargs["jac"] = recursion_jac

            sol = solve_ivp(recursion_derivs, **kwargs)
            K_final = sol.y[0, -1]
            y_final = sol.y[1, -1]
        else:
            K_final = K_start
            y_final = y_start

        if K_final > 1e-12:
            Re_epsilon = K_start / K_final
        else:
            Re_epsilon = 1e12  # Fully screened / unbound vortex phase: 1/Re_eps -> 0

        Im_epsilon = (np.pi**4) * K_start * (y_final**2)
        epsilon = Re_epsilon + 1j * Im_epsilon

        denom = np.abs(epsilon) ** 2
        dissipation = epsilon.imag / denom if denom > 0 else 0.0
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


@dataclass
class DielectricResult:
    """
    Complex dielectric constant and response functions for nanoconfined superfluid 4He.

    In the AHNS dynamic scaling theory, the acoustic response of the vortex gas is described
    by an effective complex dielectric function:
        - Real part of normalized response: Re[1/eps] = rhosc / rhosc0,
          where rhosc is the confined superfluid density and rhosc0 is the bulk superfluid
          density reduced by 2D roton excitations: rhosc0 = rhosb - rhon_2d / Dc.
        - Imaginary part: from the higher-mode dissipation peak Delta(1/Q) = Q_1c^-1 - Q_0d^-1 * (f0d / f1c).
          In AHNS theory, Delta(1/Q) = C_scale * Im[-1/eps] = C_scale * Im[eps] / |eps|^2.

    Attributes
    ----------
    channel : str
        Nanochannel identifier ('10nm', '15nm', '20nm').
    Dc_nm : float
        Confinement height in nanometers.
    T : np.ndarray
        Temperature array in Kelvin.
    Tc : float
        Superfluid lambda transition temperature T_lambda in Kelvin.
    rhosb : np.ndarray
        Bare 3D bulk superfluid density (kg/m^3).
    rhosc : np.ndarray
        Confined 3D superfluid density (kg/m^3).
    rhosc0 : np.ndarray
        Bulk 3D superfluid density reduced by 2D roton excitations (kg/m^3).
    rhon_2d : np.ndarray
        2D roton normal fluid density (kg/m^2).
    re_eps : np.ndarray
        Real part of normalized response: rhosc / rhosc0.
    im_eps : np.ndarray
        Imaginary part from higher-mode dissipation: Delta(1/Q).
    invQdiff : np.ndarray
        Alias for im_eps.
    scale_factor : float
        Geometric coupling prefactor relating Delta(1/Q) to Im[-1/eps].
    f02 : np.ndarray, optional
        Measured frequency (Hz) of the dissipating higher mode, used to set the
        AHNS drive frequency omega = 2 * pi * f02 instead of a hard-coded value.
    """

    channel: str
    Dc_nm: float
    T: np.ndarray
    Tc: float
    rhosb: np.ndarray
    rhosc: np.ndarray
    rhosc0: np.ndarray
    rhon_2d: np.ndarray
    re_eps: np.ndarray
    im_eps: np.ndarray
    scale_factor: float = 1.0
    f02: Optional[np.ndarray] = None

    @property
    def invQdiff(self) -> np.ndarray:
        """Alias for higher-mode dissipation im_eps."""
        return self.im_eps

    @property
    def eps_inv(self) -> np.ndarray:
        """
        Complex normalized response function:
        eps^-1 = Re[1/eps] - i * (Delta Q^-1 / scale_factor).
        """
        return self.re_eps - 1j * (self.im_eps / self.scale_factor)

    @property
    def eps(self) -> np.ndarray:
        """
        Complex screening dielectric constant:
        eps = 1 / eps^-1.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            return 1.0 / self.eps_inv

    @property
    def re_screening(self) -> np.ndarray:
        """Real part of screening dielectric constant Re[eps] ~ rhosc0 / rhosc."""
        return np.real(self.eps)

    @property
    def im_screening(self) -> np.ndarray:
        """Imaginary part of screening dielectric constant Im[eps]."""
        return np.imag(self.eps)

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary for export or serialization."""
        return {
            "channel": self.channel,
            "Dc_nm": self.Dc_nm,
            "T (K)": self.T,
            "T_lambda (K)": self.Tc,
            "rhosb": self.rhosb,
            "rhosc": self.rhosc,
            "rhosc0": self.rhosc0,
            "rhon_2d": self.rhon_2d,
            "re_eps": self.re_eps,
            "im_eps": self.im_eps,
            "invQdiff": self.im_eps,
            "scale_factor": self.scale_factor,
            "f02 (Hz)": self.f02,
        }


def calculate_dielectric_constant(
    data_or_channel: Union[str, Path, Dict[str, Any], Any],
    Dc_nm: Optional[float] = None,
    gap: float = 5.0,
    scale_factor: float = 1.0,
    T_cut_low: Optional[float] = None,
    T_cut_high: Optional[float] = None,
) -> DielectricResult:
    """
    Calculate both real and imaginary parts of the complex "dielectric" constant epsilon.

    - Real part: Re[1/eps] = rhosc / rhosc0, where rhosc is the confined superfluid density
      and rhosc0 = rhosb - rhon_2d / Dc is the bulk superfluid density reduced by roton excitations.
    - Imaginary part: Im[-1/eps] = Delta(1/Q) / scale_factor, where Delta(1/Q) is the net acoustic
      dissipation of the higher (antisymmetric) resonance mode after background subtraction.

    Parameters
    ----------
    data_or_channel : str, Path, dict, or ChannelDensityResult
        Channel name ('10nm', '15nm', '20nm'), file path, or pre-loaded data dictionary.
    Dc_nm : float, optional
        Confinement height in nanometers. Inferred from channel name if not provided.
    gap : float
        Roton energy gap in Kelvin (default 5.0 K).
    scale_factor : float
        Geometric amplitude prefactor relating Q^-1 to Im[-1/eps] (default 1.0).
    T_cut_low, T_cut_high : float, optional
        Temperature cutoffs for background dissipation subtraction if invQdiff is not precomputed.

    Returns
    -------
    DielectricResult
        Structured dataclass containing real/imaginary parts and thermodynamic variables.
    """
    channel = "custom"
    d = None

    if isinstance(data_or_channel, (str, Path)):
        s = str(data_or_channel).lower()
        if "10nm" in s:
            channel = "10nm"
            if Dc_nm is None:
                Dc_nm = 10.0
        elif "15nm" in s:
            channel = "15nm"
            if Dc_nm is None:
                Dc_nm = 15.0
        elif "20nm" in s:
            channel = "20nm"
            if Dc_nm is None:
                Dc_nm = 20.0

        p = Path(data_or_channel)
        if not p.exists():
            # Try loading processed data summary (e.g. 10nm.npy)
            p = get_processed_data_path(f"{channel}.npy")
        if p.exists():
            d = np.load(p, allow_pickle=True).item()
    elif isinstance(data_or_channel, dict):
        d = data_or_channel
        channel = str(d.get("channel", "custom"))
        if Dc_nm is None:
            Dc_nm = float(d.get("Dc_nm", 20.0))
    elif hasattr(data_or_channel, "to_dict"):
        d = data_or_channel.to_dict()
        channel = getattr(data_or_channel, "channel", "custom")
        if Dc_nm is None:
            Dc_nm = float(getattr(data_or_channel, "Dc_nm", 20.0))

    if d is None or "rhosb" not in d or "rhosc" not in d:
        # Fall back to process_channel_density
        from kt_analysis.superfluid_density import process_channel_density
        res = process_channel_density(data_or_channel, Dc_nm=Dc_nm)
        d = res.to_dict()
        channel = res.channel
        Dc_nm = res.Dc_nm

    if Dc_nm is None:
        Dc_nm = float(d.get("Dc_nm", 20.0))

    T = np.array(d["T (K)"])
    Tc = float(d.get("T_lambda (K)", 2.1768))
    rhosb = np.array(d["rhosb"])
    rhosc = np.array(d["rhosc"])

    # 2D roton normal-fluid density
    rhon_2d = interpolate_roton_2d(T, Tc, gap=gap)
    Dc_m = Dc_nm * 1e-9

    # Bulk superfluid density reduced by rotons
    rhosc0 = rhosb - rhon_2d / Dc_m

    # Real part of normalized response: rhosc / rhosc0
    with np.errstate(divide="ignore", invalid="ignore"):
        re_eps = rhosc / rhosc0

    # Frequency of the dissipating higher mode (sets the AHNS drive frequency)
    f02_raw = d.get("f02_cr (Hz)")
    if f02_raw is None:
        f02_raw = d.get("f02 (Hz)")
    if f02_raw is None:
        f02_raw = d.get("f02")
    f02 = np.array(f02_raw, dtype=float) if f02_raw is not None else None

    # Imaginary part: dissipation of the higher mode (invQdiff)
    if "invQdiff" in d:
        invQdiff = np.array(d["invQdiff"])
    else:
        # Compute dissipation subtraction from quality factors if available
        if "Q1_dir" in d and "Q2_cr" in d:
            f01_raw = d.get("f01_dir (Hz)")
            if f01_raw is None:
                f01_raw = d.get("f01 (Hz)")
            if f01_raw is None:
                f01_raw = d.get("f01")

            f01d = np.array(f01_raw, dtype=float)
            f02c = np.array(f02, dtype=float)
            Q1d = np.array(d["Q1_dir"], dtype=float)
            Q2c = np.array(d["Q2_cr"], dtype=float)

            default_cuts = {
                "10nm": (2.15, 2.17),
                "15nm": (2.162, 2.171),
                "20nm": (2.167, 2.175),
            }
            cut_low, cut_high = default_cuts.get(channel, (2.15, 2.17))
            if T_cut_low is not None:
                cut_low = T_cut_low
            if T_cut_high is not None:
                cut_high = T_cut_high

            invQdiff, _, _ = subtract_background_dissipation(
                T, f01d, f02c, Q1d, Q2c, cut_low, cut_high
            )
        else:
            invQdiff = np.zeros_like(T)

    return DielectricResult(
        channel=channel,
        Dc_nm=Dc_nm,
        T=T,
        Tc=Tc,
        rhosb=rhosb,
        rhosc=rhosc,
        rhosc0=rhosc0,
        rhon_2d=rhon_2d,
        re_eps=re_eps,
        im_eps=invQdiff,
        scale_factor=scale_factor,
        f02=f02,
    )


@dataclass
class AHNSFitResult:
    """
    Results of fitting the AHNS dynamic scaling theory to dielectric constant data.

    Attributes
    ----------
    channel : str
        Nanochannel identifier ('10nm', '15nm', '20nm').
    mode : str
        Fitting objective ('joint', 'dissipation', 'real').
    D : float
        Fitted vortex diffusion coefficient (m^2/s).
    y0 : float
        Fitted initial vortex fugacity.
    v : float
        Fitted drift velocity parameter Vs/V0.
    scale_factor : float
        Fitted dissipation amplitude coupling factor.
    D_err, y0_err, v_err, scale_factor_err : float
        Estimated standard errors for fitted parameters.
    TKT_fit : float
        Transition temperature in Kelvin determined from K(l_max) = 2/pi.
    T : np.ndarray
        Temperature array in fit window (Kelvin).
    q_inv_exp : np.ndarray
        Experimental dissipation in fit window.
    q_inv_theo : np.ndarray
        Theoretical AHNS dissipation in fit window.
    eps_re_exp : np.ndarray
        Experimental real ratio rhosc / rhosc0 in fit window.
    eps_re_theo : np.ndarray
        Theoretical real ratio 1 / Re[eps] in fit window.
    chisq : float
        Sum of squared residuals.
    redchi : float
        Reduced chi-squared (chisq / degrees of freedom).
    r_squared : float
        Coefficient of determination R^2.
    success : bool
        Whether optimizer converged successfully.
    message : str
        Optimizer termination message.
    cov : np.ndarray, optional
        Estimated parameter covariance matrix.
    """

    channel: str
    mode: str
    D: float
    y0: float
    v: float
    scale_factor: float
    D_err: float
    y0_err: float
    v_err: float
    scale_factor_err: float
    TKT_fit: float
    T: np.ndarray
    q_inv_exp: np.ndarray
    q_inv_theo: np.ndarray
    eps_re_exp: np.ndarray
    eps_re_theo: np.ndarray
    chisq: float
    redchi: float
    r_squared: float
    success: bool
    message: str
    cov: Optional[np.ndarray] = None
    source_Tc: float = np.nan
    source_n: int = -1

    def summary(self) -> str:
        """Return formatted summary table of AHNS fit results."""
        lines = [
            f"===========================================================",
            f"AHNS Dynamic Scaling Fit Results: {self.channel} ({self.mode} mode)",
            f"===========================================================",
            f"  Diffusion coeff (D):     {self.D:.3e} ± {self.D_err:.3e} m^2/s",
            f"  Initial fugacity (y0):   {self.y0:.4f} ± {self.y0_err:.4f}",
            f"  Velocity ratio (v):      {self.v:.4e} ± {self.v_err:.4e}",
            f"  Scale factor (C_scale):  {self.scale_factor:.4f} ± {self.scale_factor_err:.4f}",
            f"  Fitted T_KT:             {self.TKT_fit:.5f} K",
            f"-----------------------------------------------------------",
            f"  Reduced Chi^2:           {self.redchi:.4e}",
            f"  R^2 (goodness-of-fit):   {self.r_squared:.4f}",
            f"  Convergence:             {self.success} ({self.message})",
            f"===========================================================",
        ]
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        """Convert fit result to dictionary for serialization."""
        return {
            "channel": self.channel,
            "mode": self.mode,
            "D": self.D,
            "y0": self.y0,
            "v": self.v,
            "scale_factor": self.scale_factor,
            "D_err": self.D_err,
            "y0_err": self.y0_err,
            "v_err": self.v_err,
            "scale_factor_err": self.scale_factor_err,
            "TKT_fit": self.TKT_fit,
            "T": self.T,
            "q_inv_exp": self.q_inv_exp,
            "q_inv_theo": self.q_inv_theo,
            "eps_re_exp": self.eps_re_exp,
            "eps_re_theo": self.eps_re_theo,
            "chisq": self.chisq,
            "redchi": self.redchi,
            "r_squared": self.r_squared,
            "success": self.success,
            "message": self.message,
            "cov": self.cov,
            "source_Tc": getattr(self, "source_Tc", np.nan),
            "source_n": getattr(self, "source_n", -1),
        }

    def save(self, filepath: Union[str, Path]):
        """Save fit result to file (.sav or .npy)."""
        p = Path(filepath)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            pickle.dump(self.to_dict(), f)

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> "AHNSFitResult":
        """Load saved AHNS fit result from file."""
        p = Path(filepath)
        if not p.exists():
            p = get_processed_data_path(p.name)
        with open(p, "rb") as f:
            d = pickle.load(f)
        return cls(
            channel=d["channel"],
            mode=d["mode"],
            D=d["D"],
            y0=d["y0"],
            v=d["v"],
            scale_factor=d["scale_factor"],
            D_err=d.get("D_err", np.nan),
            y0_err=d.get("y0_err", np.nan),
            v_err=d.get("v_err", np.nan),
            scale_factor_err=d.get("scale_factor_err", np.nan),
            TKT_fit=d["TKT_fit"],
            T=d["T"],
            q_inv_exp=d["q_inv_exp"],
            q_inv_theo=d["q_inv_theo"],
            eps_re_exp=d["eps_re_exp"],
            eps_re_theo=d["eps_re_theo"],
            chisq=d["chisq"],
            redchi=d["redchi"],
            r_squared=d["r_squared"],
            success=d["success"],
            message=d["message"],
            cov=d.get("cov", None),
            source_Tc=d.get("source_Tc", np.nan),
            source_n=d.get("source_n", -1),
        )


def fit_ahns(
    dielectric: DielectricResult,
    mode: str = "joint",
    T_min: Optional[float] = None,
    T_max: Optional[float] = None,
    p0: Optional[Dict[str, float]] = None,
    bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    omega: Optional[float] = None,
    a0: float = 1.5e-10,
    C: float = 0.1,
    weight_re: float = 1.0,
    weight_im: float = 10.0,
    max_nfev: int = 400,
    ftol: float = 1e-8,
    xtol: float = 1e-8,
    diff_step: float = 1e-3,
    re_eps_max: float = 1.0,
    window_frac: float = 0.15,
    fit_v: bool = False,
    multistart: bool = True,
    starts: Optional[Tuple[Tuple[float, float], ...]] = None,
    verbose: bool = False,
) -> AHNSFitResult:
    """
    Fit the AHNS dynamic scaling theory to experimental dielectric constant / dissipation data.

    Parameters
    ----------
    dielectric : DielectricResult
        Dielectric result containing real/imaginary parts and bare superfluid density.
    mode : {'joint', 'dissipation', 'real'}
        Fitting objective:
        - 'joint' (default): Simultaneously fits real ratio (rhosc/rhosc0) and dissipation (Delta Q^-1).
        - 'dissipation': Fits dissipation peak Delta Q^-1 alone.
        - 'real': Fits real ratio rhosc / rhosc0 alone.
    T_min, T_max : float, optional
        Temperature bounds for fitting. If omitted, the window is taken from the
        dissipation peak itself: it extends on each side until Delta Q^-1 has
        fallen below ``window_frac`` of its peak value (see ``window_frac``).
    p0 : dict, optional
        Initial guesses for parameters: log10_D, y0, scale_factor, v.
    bounds : dict, optional
        Parameter bounds: (lower, upper) for each parameter.
    omega : float, optional
        Acoustic angular frequency in rad/s. If omitted it is taken from the
        measured higher-mode frequency ``dielectric.f02`` at the dissipation
        peak, falling back to 2 * pi * 300 rad/s if that is unavailable.
    a0 : float
        Vortex core radius in meters (default 1.5e-10 m).
    C : float
        Vortex core energy coupling parameter (default 0.1).
    weight_re : float
        Relative weight for real part residuals in joint mode (default 1.0).
    weight_im : float
        Relative weight for dissipation residuals in joint mode (default 10.0).
    max_nfev : int
        Maximum number of function evaluations per start (default 400).
    ftol, xtol : float
        Tolerance for termination (default 1e-8).
    diff_step : float
        Relative step for the finite-difference Jacobian (default 1e-3).
        ``ahns_2`` integrates an ODE per temperature point and is therefore only
        smooth at the ~1e-5 level; scipy's default step (~1.5e-8) samples pure
        solver noise and leaves the optimizer stranded at its initial guess.
    re_eps_max : float
        Physical upper bound on Re(eps^-1). Since eps >= 1, Re(eps^-1) cannot
        exceed 1; points violating this (a sign that the rhosc0 normalisation is
        off) are dropped from the real-part residual and counted in the warning.
    window_frac : float
        Fraction of the peak height defining the automatic fit window.
    fit_v : bool
        Whether to treat the drift parameter v as free (default False, i.e. held
        at ``p0['v']``, normally 0). The drift term enters the flow as
        0.5 * z * I1(z)/I0(z) with z growing exponentially in l, so any
        appreciable v makes y grow like a double exponential; it is only usable
        together with a proper AHNS velocity cutoff, which is not implemented
        here. Every fit on this data drives v to ~0 with an uncertainty larger
        than the value, so it is held fixed by default.
    multistart : bool
        If True, repeat the fit from several (log10_D, y0) starting points and
        keep the best. The AHNS cost surface has a broad D-independent plateau,
        so a single start is unreliable.
    starts : tuple of (log10_D, y0), optional
        Explicit multistart grid. Defaults to a spread over the useful range.
    verbose : bool
        Print per-start convergence information.

    Returns
    -------
    AHNSFitResult
        Fitted parameters, uncertainties, evaluated theoretical curves, and goodness-of-fit metrics.
    """
    T = dielectric.T
    Tc = dielectric.Tc
    rhosc2D_0 = dielectric.rhosc0 * (dielectric.Dc_nm * 1e-9)
    re_eps = dielectric.re_eps
    im_eps = dielectric.im_eps

    valid_q = np.isfinite(im_eps) & (rhosc2D_0 > 0) & (im_eps > 0)
    T_peak = None
    if np.any(valid_q):
        T_valid = T[valid_q]
        q_valid = im_eps[valid_q]
        order = np.argsort(T_valid)
        T_valid, q_valid = T_valid[order], q_valid[order]
        peak_idx = int(np.nanargmax(q_valid))
        T_peak = float(T_valid[peak_idx])

    # Drive frequency from the measured higher-mode resonance
    if omega is None:
        f02 = getattr(dielectric, "f02", None)
        f_drive = None
        if f02 is not None:
            f02 = np.asarray(f02, dtype=float)
            near = np.isfinite(f02) & (f02 > 0)
            if T_peak is not None:
                near &= np.abs(T - T_peak) <= 0.005
            if np.any(near):
                f_drive = float(np.median(f02[near]))
        omega = 2 * np.pi * (f_drive if f_drive else 300.0)

    # Auto-detect fit window from the width of the dissipation peak itself
    if (T_min is None or T_max is None) and T_peak is not None:
        thresh = window_frac * q_valid[peak_idx]
        lo = peak_idx
        while lo > 0 and q_valid[lo] >= thresh:
            lo -= 1
        hi = peak_idx
        while hi < len(q_valid) - 1 and q_valid[hi] >= thresh:
            hi += 1
        if T_min is None:
            T_min = float(T_valid[lo])
        if T_max is None:
            T_max = float(T_valid[hi])
    if T_min is None:
        T_min = Tc - 0.020
    if T_max is None:
        T_max = Tc - 0.003

    mask = (
        (T >= T_min)
        & (T <= T_max)
        & (rhosc2D_0 > 0)
        & np.isfinite(re_eps)
        & np.isfinite(im_eps)
    )

    order = np.argsort(T[mask])
    T_fit = T[mask][order]
    rho_fit = rhosc2D_0[mask][order]
    re_fit = re_eps[mask][order]
    im_fit = im_eps[mask][order]

    if len(T_fit) < 4:
        raise ValueError(
            f"Not enough valid data points in temperature range [{T_min:.4f}, {T_max:.4f}] K (found {len(T_fit)})."
        )

    # Physical sanity guard: eps >= 1 implies Re(eps^-1) <= 1. Points above that
    # bound indicate a mis-normalised rhosc0 and cannot be described by the model,
    # so they are excluded from the real-part residual.
    re_ok = (re_fit > 0.0) & (re_fit <= re_eps_max)
    n_bad = int(np.sum(~re_ok))
    if n_bad:
        import warnings

        warnings.warn(
            f"{dielectric.channel}: {n_bad}/{len(re_fit)} points have unphysical "
            f"Re(eps^-1) outside (0, {re_eps_max}] (max {np.nanmax(re_fit):.3f}); "
            "excluded from the real-part residual. Check the rhosc0 normalisation.",
            RuntimeWarning,
            stacklevel=2,
        )
    if mode == "real" and not np.any(re_ok):
        raise ValueError(
            f"{dielectric.channel}: no physical Re(eps^-1) points in "
            f"[{T_min:.4f}, {T_max:.4f}] K; cannot fit in 'real' mode."
        )

    # Initial guesses
    init_p = {
        "log10_D": -13.0,
        "y0": 0.05,
        "scale_factor": float(np.clip(np.nanmax(im_fit) / 0.15, 0.05, 1.0)),
        "v": 0.0,
    }
    if p0 is not None:
        init_p.update(p0)

    # Parameter bounds
    default_bounds = {
        "log10_D": (-18.0, -6.0),
        "y0": (0.001, 1.0),
        "scale_factor": (0.001, 5.0),
        # v is held fixed unless fit_v=True; the upper bound is deliberately small
        # because the flow has no velocity cutoff (see fit_v and ahns_2's z_max).
        "v": (0.0, 1e-3),
    }
    if bounds is not None:
        default_bounds.update(bounds)

    param_names = ["log10_D", "y0", "scale_factor"] + (["v"] if fit_v else [])
    v_fixed = float(np.clip(init_p["v"], *default_bounds["v"]))
    lower_b = [default_bounds[k][0] for k in param_names]
    upper_b = [default_bounds[k][1] for k in param_names]

    def unpack(p):
        logD, y0_val, scale_val = p[0], p[1], p[2]
        v_val = p[3] if fit_v else v_fixed
        return logD, y0_val, scale_val, v_val

    def model(p):
        logD, y0_val, scale_val, v_val = unpack(p)
        q_inv, eps_re_arr, tkt = ahns_2(
            T_fit,
            rho_fit,
            omega=omega,
            D=10.0**logD,
            a0=a0,
            y0=y0_val,
            scale_factor=scale_val,
            v=v_val,
            C=C,
            return_full=True,
        )
        eps_re_inv = np.where(np.isfinite(eps_re_arr) & (eps_re_arr > 0), 1.0 / eps_re_arr, 0.0)
        return q_inv, eps_re_inv, tkt

    def residuals(p):
        q_inv, eps_re_inv, _ = model(p)
        res_im = (q_inv - im_fit) * weight_im
        res_re = np.where(re_ok, (eps_re_inv - re_fit) * weight_re, 0.0)

        res_im = np.nan_to_num(res_im, nan=1e2, posinf=1e2, neginf=-1e2)
        res_re = np.nan_to_num(res_re, nan=1e2, posinf=1e2, neginf=-1e2)

        if mode == "joint":
            return np.concatenate([res_im, res_re])
        elif mode == "dissipation":
            return res_im
        elif mode == "real":
            return res_re
        else:
            raise ValueError(f"Unknown mode: {mode}. Choose 'joint', 'dissipation', or 'real'.")

    if starts is not None:
        start_grid = [(float(a), float(b)) for a, b in starts]
    elif multistart:
        start_grid = [
            (logD, y0v)
            for logD in (-17.0, -14.0, -11.0)
            for y0v in (0.02, 0.10)
        ]
    else:
        start_grid = [(init_p["log10_D"], init_p["y0"])]

    opt_res = None
    for logD0, y00 in start_grid:
        p_start = [
            float(np.clip(logD0, lower_b[0], upper_b[0])),
            float(np.clip(y00, lower_b[1], upper_b[1])),
            float(np.clip(init_p["scale_factor"], lower_b[2], upper_b[2])),
        ]
        if fit_v:
            p_start.append(float(np.clip(init_p["v"], lower_b[3], upper_b[3])))
        try:
            trial = least_squares(
                residuals,
                p_start,
                bounds=(lower_b, upper_b),
                max_nfev=max_nfev,
                ftol=ftol,
                xtol=xtol,
                diff_step=diff_step,
                method="trf",
            )
        except Exception as exc:  # pragma: no cover - defensive
            if verbose:
                print(f"  start (log10_D={logD0}, y0={y00}) failed: {exc}")
            continue
        if verbose:
            print(
                f"  start (log10_D={logD0:.1f}, y0={y00:.3f}) -> cost={trial.cost:.6g} "
                f"log10_D={trial.x[0]:.2f} y0={trial.x[1]:.4f}"
            )
        if opt_res is None or trial.cost < opt_res.cost:
            opt_res = trial

    if opt_res is None:
        raise RuntimeError(f"{dielectric.channel}: all AHNS fit starts failed.")

    opt_logD, opt_y0, opt_scale, opt_v = unpack(opt_res.x)
    opt_D = float(10.0**opt_logD)

    # Calculate parameter uncertainties from Jacobian covariance
    n_pts = len(opt_res.fun)
    n_pars = len(opt_res.x)
    dof = max(n_pts - n_pars, 1)
    s_sq = 2.0 * opt_res.cost / dof

    cov = None
    errors = np.full(n_pars, np.nan)
    try:
        J = opt_res.jac
        cov = np.linalg.pinv(J.T @ J) * s_sq
        errors = np.sqrt(np.diag(cov))
    except Exception:
        pass

    logD_err = float(errors[0]) if np.isfinite(errors[0]) else np.nan
    D_err = float(opt_D * np.log(10.0) * logD_err) if np.isfinite(logD_err) else np.nan
    y0_err = float(errors[1]) if np.isfinite(errors[1]) else np.nan
    scale_err = float(errors[2]) if np.isfinite(errors[2]) else np.nan
    v_err = float(errors[3]) if (fit_v and np.isfinite(errors[3])) else np.nan

    # Evaluate best fit on data grid
    q_inv_theo, eps_re_theo, tkt_val = model(opt_res.x)

    # Goodness of fit
    chisq = float(2.0 * opt_res.cost)
    redchi = float(chisq / dof)

    # R^2 against whichever observable the fit actually targeted
    if mode == "real":
        y_obs, y_mod = re_fit[re_ok], eps_re_theo[re_ok]
    elif mode == "joint":
        y_obs = np.concatenate([im_fit, re_fit[re_ok]])
        y_mod = np.concatenate([q_inv_theo, eps_re_theo[re_ok]])
    else:
        y_obs, y_mod = im_fit, q_inv_theo
    total_var = float(np.sum((y_obs - np.mean(y_obs)) ** 2))
    residual_var = float(np.sum((y_mod - y_obs) ** 2))
    r_squared = float(1.0 - residual_var / total_var) if total_var > 0 else np.nan

    return AHNSFitResult(
        channel=dielectric.channel,
        mode=mode,
        D=opt_D,
        y0=float(opt_y0),
        v=float(opt_v),
        scale_factor=float(opt_scale),
        D_err=D_err,
        y0_err=y0_err,
        v_err=v_err,
        scale_factor_err=scale_err,
        TKT_fit=tkt_val,
        T=T_fit,
        q_inv_exp=im_fit,
        q_inv_theo=q_inv_theo,
        eps_re_exp=re_fit,
        eps_re_theo=eps_re_theo,
        chisq=chisq,
        redchi=redchi,
        r_squared=r_squared,
        success=bool(opt_res.success),
        message=str(opt_res.message),
        cov=cov,
        source_Tc=float(Tc),
        source_n=int(len(T)),
    )


def load_or_fit_ahns(
    dielectric: DielectricResult,
    save_path: Union[str, Path],
    mode: str = "joint",
    refit: bool = False,
    save: bool = True,
    **fit_kwargs: Any,
) -> AHNSFitResult:
    """
    Load a cached AHNS fit, but only if it was produced from *this* dielectric data.

    A cached ``.sav`` produced from a differently processed dataset (a different
    ``zero_k_method``, a different T_lambda, a different number of points) is a
    fit to data other than what will be plotted, so it is silently refitted
    instead of being trusted.

    Parameters
    ----------
    dielectric : DielectricResult
        The data to fit / validate the cache against.
    save_path : str or Path
        Cache location.
    mode : {'joint', 'dissipation', 'real'}
        Fitting objective.
    refit : bool
        Force a refit even if a matching cache exists.
    save : bool
        Write the result back to ``save_path``.
    **fit_kwargs
        Forwarded to :func:`fit_ahns`.

    Returns
    -------
    AHNSFitResult
    """
    p = Path(save_path)
    if not refit and p.exists():
        try:
            cached = AHNSFitResult.load(p)
        except Exception:
            cached = None
        if cached is not None:
            stale = (
                cached.mode != mode
                or not np.isfinite(cached.source_Tc)
                or abs(cached.source_Tc - dielectric.Tc) > 1e-9
                or cached.source_n != len(dielectric.T)
            )
            if not stale:
                return cached
            print(
                f"{dielectric.channel}: cached AHNS fit does not match the current data "
                f"(cached T_lambda={cached.source_Tc:.5f} K / n={cached.source_n} vs "
                f"{dielectric.Tc:.5f} K / n={len(dielectric.T)}); refitting."
            )

    fit_res = fit_ahns(dielectric, mode=mode, **fit_kwargs)
    if save:
        fit_res.save(p)
    return fit_res


def run_ahns_fits(
    channels: Tuple[str, ...] = ("10nm", "15nm", "20nm"),
    mode: str = "joint",
    save_fits: bool = True,
    print_summaries: bool = True,
    dielectrics: Optional[Dict[str, DielectricResult]] = None,
    **fit_kwargs: Any,
) -> Dict[str, AHNSFitResult]:
    """
    Run AHNS dynamic scaling fits for specified nanochannels and optionally save results.

    Parameters
    ----------
    channels : tuple of str
        Nanochannel identifiers (default: '10nm', '15nm', '20nm').
    mode : {'joint', 'dissipation', 'real'}
        Fitting objective (default: 'joint').
    save_fits : bool
        If True, saves fitted parameters to data/processed/AHNS_fit_{ch}.sav.
    print_summaries : bool
        If True, prints fit summary tables.
    dielectrics : dict of {channel: DielectricResult}, optional
        Pre-computed dielectric results to fit. Pass the same objects that will
        be plotted; otherwise the fit is built from the cached ``.npy`` summary,
        which may have been processed differently from the plotted data.
    **fit_kwargs
        Extra keyword arguments forwarded to :func:`fit_ahns`.

    Returns
    -------
    dict of {channel: AHNSFitResult}
    """
    results = {}
    for ch in channels:
        if dielectrics is not None and ch in dielectrics:
            dielectric = dielectrics[ch]
        else:
            dielectric = calculate_dielectric_constant(ch)
        fit_res = fit_ahns(dielectric, mode=mode, **fit_kwargs)
        results[ch] = fit_res

        if print_summaries:
            print(fit_res.summary())
            print()

        if save_fits:
            save_path = get_processed_data_path(f"AHNS_fit_{ch}.sav")
            fit_res.save(save_path)
            if print_summaries:
                print(f"Saved fit result to: {save_path}\n")

    return results




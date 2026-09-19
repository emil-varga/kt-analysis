"""
Superfluid density calculations from acoustic resonance frequencies.

Provides theoretical acoustic resonance models (f0_theo, f1_theo),
zero-temperature frequency determination (extrapolation, roton-gap tuning, or manual),
bare (rhosb) and confined (rhosc) superfluid density calculations, and
transition temperature (T_lambda) extraction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Union

import numpy as np
from scipy.optimize import curve_fit

try:
    from lmfit import Model
except ImportError:
    Model = None

from kt_analysis.config import get_processed_data_path, get_reference_data_path


# Physical Constants (SI)
KB = 1.380649e-23       # Boltzmann constant (J/K)
H_PLANCK = 6.62607015e-34 # Planck constant (J s)
HBAR = H_PLANCK / (2 * np.pi)
M_HE4 = 6.6464764e-27   # Mass of 4He atom (kg)


class ReferenceThermodynamics:
    """Lazy loader and interpolator for reference bulk helium-4 thermodynamic properties."""

    _instance: Optional["ReferenceThermodynamics"] = None

    def __init__(self):
        self._load()

    @classmethod
    def get_instance(cls) -> "ReferenceThermodynamics":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _load(self):
        density_data = np.loadtxt(get_reference_data_path("total_density.txt"))
        self.T_rho = density_data[:, 0]
        self.rho = density_data[:, 1]

        rhos_data = np.loadtxt(get_reference_data_path("Superfluid_density.txt"))
        self.T_rhos = rhos_data[:, 0]
        self.rhos = rhos_data[:, 1]

        comp_data = np.loadtxt(get_reference_data_path("compressibility.txt"))
        self.T_comp = comp_data[:, 0]
        self.comp = comp_data[:, 1]

        rhon_data = np.loadtxt(get_reference_data_path("normal_fluid_density.txt"))
        self.T_rhon = rhon_data[:, 0]
        self.rhon = rhon_data[:, 1]

        ent_data = np.loadtxt(get_reference_data_path("entropy.txt"))
        self.T_ent = ent_data[:, 0]
        self.ent = ent_data[:, 1]

        vis_data = np.loadtxt(get_reference_data_path("viscosity.txt"))
        self.T_vis = vis_data[:, 0]
        self.vis = vis_data[:, 1]

        cap_data = np.loadtxt(get_reference_data_path("heat_capacity.txt"))
        self.T_cap = cap_data[:, 0]
        self.cap = cap_data[:, 1]

    def total_density(self, T: np.ndarray) -> np.ndarray:
        return np.interp(T, self.T_rho, self.rho)

    def superfluid_density(self, T: np.ndarray) -> np.ndarray:
        return np.interp(T, self.T_rhos, self.rhos)

    def compressibility(self, T: np.ndarray) -> np.ndarray:
        return np.interp(T, self.T_comp, self.comp)


def f0_theo(T: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """
    Theoretical symmetric Helmholtz acoustic resonance mode frequency squared omega_0^2.

    Parameters
    ----------
    T : np.ndarray
        Temperature in Kelvin.
    alpha, beta : float
        Coupling and compressibility correction fit parameters.

    Returns
    -------
    np.ndarray
        omega_0^2 in (rad/s)^2.
    """
    ref = ReferenceThermodynamics.get_instance()
    w = 100e-6
    D = 460e-9
    l = 2e-3
    R = 2e-3
    kp = 1e7
    A = np.pi * R**2

    chi = ref.compressibility(T)
    rhos_int = ref.superfluid_density(T)
    rho_int = ref.total_density(T)

    w02 = alpha * 2 * w * D * kp / (2 * A**2 + beta * A * D * chi * kp) / l * rhos_int / rho_int**2
    return w02


def f1_theo(
    T: np.ndarray,
    alpha: float,
    beta: float,
    Dc: float = 20e-9,
    wc: float = 0.5e-3,
    lc: float = 1e-3,
) -> np.ndarray:
    """
    Theoretical antisymmetric acoustic resonance mode frequency squared omega_1^2.

    Parameters
    ----------
    T : np.ndarray
        Temperature in Kelvin.
    alpha, beta : float
        Fit parameters.
    Dc : float
        Channel confinement height in meters (default 20 nm).
    wc, lc : float
        Channel width and length in meters.

    Returns
    -------
    np.ndarray
        omega_1^2 in (rad/s)^2.
    """
    ref = ReferenceThermodynamics.get_instance()
    w = 100e-6
    D = 460e-9
    l = 2e-3
    R = 2e-3
    kp = 1e7
    A = np.pi * R**2

    chi = ref.compressibility(T)
    rhos_int = ref.superfluid_density(T)
    rho_int = ref.total_density(T)

    w12 = (
        alpha
        * 2
        * w
        * D
        * kp
        / (2 * A**2 + beta * A * D * chi * kp)
        / l
        * rhos_int
        / rho_int**2
        * (1 + wc / w * Dc / D * l / lc)
    )
    return w12


def den_func(T: np.ndarray, Tc: float, k0: float, k1: float, D: float) -> np.ndarray:
    """
    Empirical scaling function for bulk superfluid fraction rhos/rho near T_lambda.

    rhos/rho = k0 * (1 + k1 * |t|) * |t|^ksi * (1 + D * |t|^delta)
    where t = 1 - T/Tc, ksi = 0.6717, delta = 0.5.
    """
    ksi = 0.6717
    delta = 0.5
    t = 1.0 - T / Tc
    return k0 * (1.0 + k1 * np.abs(t)) * np.abs(t) ** ksi * (1.0 + D * np.abs(t) ** delta)


def linfunc(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """Linear function a * x + b."""
    return a * x + b


def bootstrap_linear(
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int = 100,
    seed: int | None = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Bootstrap linear regression of y vs x.

    Returns
    -------
    pars0 : np.ndarray
        Array of slope estimates.
    pars1 : np.ndarray
        Array of intercept estimates.
    errors : np.ndarray
        Fit standard errors.
    """
    rng = np.random.default_rng(seed)
    n = len(x)
    slopes = []
    intercepts = []
    errors = []

    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        xb = x[idx]
        yb = y[idx]
        try:
            popt, pcov = curve_fit(linfunc, xb, yb)
            slopes.append(popt[0])
            intercepts.append(popt[1])
            errors.append(np.sqrt(np.diag(pcov))[0])
        except Exception:
            continue

    return np.array(slopes), np.array(intercepts), np.array(errors)


def extrapolate_zero_k_frequencies(
    T: np.ndarray,
    f01: np.ndarray,
    f02: np.ndarray,
    Dc: float = 20e-9,
    T_max: float = 1.32,
    p0_alpha: float = 1.02,
    p0_beta: float = -1.91,
    p1_alpha: float = 1.96,
    p1_beta: float = -0.34,
) -> tuple[float, float, Any, Any]:
    """
    Fit theoretical acoustic resonance models f0_theo and f1_theo to low-temperature data
    to extrapolate resonance frequencies at T = 0 K.

    Parameters
    ----------
    T : np.ndarray
        Temperature in Kelvin.
    f01, f02 : np.ndarray
        Measured resonance frequencies (Hz) for mode 0 and mode 1.
    Dc : float
        Channel confinement height in meters.
    T_max : float
        Upper temperature cutoff for low-T fit (default 1.32 K).

    Returns
    -------
    f01_0 : float
        Extrapolated 0K frequency for mode 0 (Hz).
    f02_0 : float
        Extrapolated 0K frequency for mode 1 (Hz).
    res0, res1 : lmfit.model.ModelResult or None
        Fit results.
    """
    if Model is None:
        raise ImportError("lmfit is required for extrapolate_zero_k_frequencies")

    mask = T <= T_max
    T_fit = T[mask]
    f01_fit = f01[mask]
    f02_fit = f02[mask]

    model0 = Model(f0_theo, independent_vars=["T"])
    p0 = model0.make_params(alpha=p0_alpha, beta=p0_beta)
    res0 = model0.fit((f01_fit * 2 * np.pi) ** 2, p0, T=T_fit)

    def f1_model(T, alpha, beta):
        return f1_theo(T, alpha, beta, Dc=Dc)

    model1 = Model(f1_model, independent_vars=["T"])
    p1 = model1.make_params(alpha=p1_alpha, beta=p1_beta)
    res1 = model1.fit((f02_fit * 2 * np.pi) ** 2, p1, T=T_fit)

    a0 = res0.best_values["alpha"]
    b0 = res0.best_values["beta"]
    a1 = res1.best_values["alpha"]
    b1 = res1.best_values["beta"]

    f01_0 = float(np.sqrt(f0_theo(0.0, a0, b0)) / (2 * np.pi))
    f02_0 = float(np.sqrt(f1_theo(0.0, a1, b1, Dc=Dc)) / (2 * np.pi))

    return f01_0, f02_0, res0, res1


def tune_zero_k_frequencies(
    T: np.ndarray,
    f01: np.ndarray,
    f02: np.ndarray,
    f01_0_init: float,
    f02_0_init: float,
    Dc_nm: float,
    delta_f: float = 1.0,
    n_steps: int = 20,
    target_gap: float = 5.0,
    tolerance: float = 0.02,
) -> tuple[float, float, float]:
    """
    Fine-tune 0K-limit frequencies by matching the excess normal fluid roton activation gap.

    Iterates over a grid around (f01_0_init, f02_0_init) and finds the pair whose
    drhos = rhosb - rhosc yields a roton activation gap matching target_gap (e.g. 5.0 K).

    Returns
    -------
    f01_0 : float
        Tuned 0K frequency for mode 0.
    f02_0 : float
        Tuned 0K frequency for mode 1.
    gap : float
        Extracted roton gap (K).
    """
    ref = ReferenceThermodynamics.get_instance()
    rho_int = ref.total_density(T)

    f01_grid = np.linspace(f01_0_init - delta_f, f01_0_init + delta_f, n_steps)
    f02_grid = np.linspace(f02_0_init - delta_f, f02_0_init + delta_f, n_steps)

    # Temperature fit window depending on channel confinement
    inv_T_min = 0.62 if Dc_nm == 10 else 0.6
    inv_T_max = 0.7

    mask_fit = (1.0 / T >= inv_T_min) & (1.0 / T <= inv_T_max)
    T_fit = T[mask_fit]

    best_f01 = f01_0_init
    best_f02 = f02_0_init
    best_gap = np.nan
    best_diff = np.inf

    for f01_0 in f01_grid:
        for f02_0 in f02_grid:
            rhosb = (f01**2 / f01_0**2) * rho_int
            rhosc = ((f02**2 - f01**2) / (f02_0**2 - f01_0**2)) * rho_int
            drhos = rhosb - rhosc
            drhos_fit = drhos[mask_fit]

            if np.any(drhos_fit <= 0) or not np.all(np.isfinite(drhos_fit)):
                continue

            try:
                y = np.log(drhos_fit * np.sqrt(T_fit))
                x = 1.0 / T_fit
                pars0, _, _ = bootstrap_linear(x, y, n_boot=50)
                gap = abs(float(np.mean(pars0)))

                diff = abs(gap - target_gap)
                if diff < best_diff:
                    best_diff = diff
                    best_gap = gap
                    best_f01 = f01_0
                    best_f02 = f02_0

                if diff <= tolerance:
                    return f01_0, f02_0, gap
            except Exception:
                continue

    return best_f01, best_f02, best_gap


def calculate_superfluid_density(
    T: np.ndarray,
    f01: np.ndarray,
    f02: np.ndarray,
    f01_0: float,
    f02_0: float,
    rho: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calculate bare and confined 3D superfluid densities from acoustic resonance frequencies.

    Parameters
    ----------
    T : np.ndarray
        Temperature in Kelvin.
    f01 : np.ndarray
        Symmetric acoustic resonance mode frequencies (Hz).
    f02 : np.ndarray
        Antisymmetric (confined) acoustic resonance mode frequencies (Hz).
    f01_0 : float
        Extrapolated or calibrated 0 K limit frequency for mode 0 (Hz).
    f02_0 : float
        Extrapolated or calibrated 0 K limit frequency for mode 1 (Hz).
    rho : np.ndarray, optional
        Bulk total fluid density at temperature T. If None, interpolated automatically.

    Returns
    -------
    rhosb : np.ndarray
        Bare superfluid density: (f01/f01_0)^2 * rho.
    rhosc : np.ndarray
        Confined superfluid density: ((f02^2 - f01^2) / (f02_0^2 - f01_0^2)) * rho.
    drhos : np.ndarray
        Superfluid density deficit: rhosb - rhosc (equivalent to excess normal fluid).
    """
    if rho is None:
        ref = ReferenceThermodynamics.get_instance()
        rho = ref.total_density(T)

    rhosb = (f01**2 / f01_0**2) * rho
    rhosc = ((f02**2 - f01**2) / (f02_0**2 - f01_0**2)) * rho
    drhos = rhosb - rhosc

    return rhosb, rhosc, drhos


def fit_t_lambda(
    T: np.ndarray,
    f01: np.ndarray,
    f01_0: float,
    T_min: float = 2.072,
    p0: dict[str, float] | None = None,
    tail_cut: int = 0,
) -> tuple[float, Any]:
    """
    Extract the superfluid transition temperature T_lambda by fitting the bare superfluid fraction
    rhosb/rho = (f01/f01_0)^2 near the transition with the scaling model `den_func`.

    Parameters
    ----------
    T : np.ndarray
        Temperature in Kelvin.
    f01 : np.ndarray
        Symmetric mode resonance frequency in Hz.
    f01_0 : float
        0 K limit frequency for symmetric mode in Hz.
    T_min : float
        Lower temperature cutoff for fit (default 2.072 K).
    p0 : dict, optional
        Initial parameters for den_func: Tc, k0, k1, D.
    tail_cut : int
        Number of points to cut from the high-temperature end.

    Returns
    -------
    Tc : float
        Fitted transition temperature in Kelvin.
    result : lmfit.model.ModelResult
        Fit result object.
    """
    if Model is None:
        raise ImportError("lmfit is required for fit_t_lambda")

    fraction = (f01 / f01_0) ** 2
    mask = (T > T_min) & np.isfinite(fraction)

    T_fit = T[mask]
    frac_fit = fraction[mask]

    if tail_cut > 0:
        T_fit = T_fit[:-tail_cut]
        frac_fit = frac_fit[:-tail_cut]

    model = Model(den_func, independent_vars=["T"], nan_policy="omit")
    if p0 is None:
        params = model.make_params(Tc=2.165, k0=2.403, k1=-1.14, D=0.33)
    else:
        params = model.make_params(**p0)

    result = model.fit(frac_fit, params, T=T_fit)
    Tc = float(result.params["Tc"].value)
    return Tc, result


@dataclass
class ModeDensityResult:
    """Calculated superfluid density properties for a single resonance mode (direct or cross)."""

    mode: str
    f01_0: float
    f02_0: float
    rhosb: np.ndarray
    rhosc: np.ndarray
    drhos: np.ndarray
    T_cutoff: float | None = None
    gap: float | None = None
    fit_res0: Any | None = None
    fit_res1: Any | None = None


@dataclass
class ChannelDensityResult:
    """
    Superfluid density, acoustic resonance parameters, and transition temperature results for a nanochannel.

    Because direct and cross acoustic resonance modes are fitted simultaneously, their resonance frequencies
    and resulting superfluid densities are identical. Quality factors Q, however, are measured on both channels.
    """

    channel: str
    Dc_nm: float
    T: np.ndarray
    Tc: float
    f01_0: float
    f02_0: float
    rhosb: np.ndarray
    rhosc: np.ndarray
    drhos: np.ndarray
    f01: np.ndarray | None = None
    f02: np.ndarray | None = None
    T_cutoff: float | None = None
    gap: float | None = None
    fit_res0: Any | None = None
    fit_res1: Any | None = None
    Q1_dir: np.ndarray | None = None
    Q2_dir: np.ndarray | None = None
    Q1_cr: np.ndarray | None = None
    Q2_cr: np.ndarray | None = None

    @property
    def direct(self) -> ChannelDensityResult:
        """Compatibility property providing self."""
        return self

    @property
    def cross(self) -> ChannelDensityResult:
        """Compatibility property providing self."""
        return self

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary matching the cached .npy format."""
        return {
            "channel": self.channel,
            "Dc_nm": self.Dc_nm,
            "T (K)": self.T,
            "T_lambda (K)": self.Tc,
            "rhosb": self.rhosb,
            "rhosc": self.rhosc,
            "rhosb_c": self.rhosb,
            "rhosc_c": self.rhosc,
            "f01_0_dir": self.f01_0,
            "f02_0_dir": self.f02_0,
            "f01_0_cr": self.f01_0,
            "f02_0_cr": self.f02_0,
            "f01": self.f01,
            "f02": self.f02,
            "f01 (Hz)": self.f01,
            "f02 (Hz)": self.f02,
            "f01_dir (Hz)": self.f01,
            "f02_cr (Hz)": self.f02,
            "Q1_dir": self.Q1_dir,
            "Q2_dir": self.Q2_dir,
            "Q1_cr": self.Q1_cr,
            "Q2_cr": self.Q2_cr,
        }


def process_channel_density(
    data_or_channel: str | dict[str, Any],
    Dc_nm: float | None = None,
    zero_k_method: str = "tune",
    f01_0: float | None = None,
    f02_0: float | None = None,
    tail_cut_Tc: int | None = None,
    **kwargs: Any,
) -> ChannelDensityResult:
    """
    Process raw resonance fit data to compute superfluid densities.

    Because direct and cross acoustic resonance frequencies are fitted simultaneously,
    a single unified set of resonance frequencies and superfluid densities is computed.

    Parameters
    ----------
    data_or_channel : str or dict
        Channel name ('10nm', '15nm', '20nm'), path to .npy file, or pre-loaded dictionary.
    Dc_nm : float, optional
        Confinement height in nanometers. Inferred from channel name if not provided.
    zero_k_method : {'tune', 'extrapolate', 'manual'}
        Method to determine 0 K limit frequencies.
    f01_0, f02_0 : float, optional
        Explicit 0 K limit frequencies when zero_k_method='manual' or overriding.
    tail_cut_Tc : int
        Points to trim from high-T end when fitting T_lambda.
    **kwargs : Any
        Supports legacy arguments such as f01_0_dir, f02_0_dir, f01_0_cr, f02_0_cr.

    Returns
    -------
    ChannelDensityResult
        Computed densities, 0K frequencies, and transition temperature.
    """
    # Support legacy parameter names if passed
    if f01_0 is None:
        f01_0 = kwargs.get("f01_0_dir", kwargs.get("f01_0_cr"))
    if f02_0 is None:
        f02_0 = kwargs.get("f02_0_dir", kwargs.get("f02_0_cr"))

    if isinstance(data_or_channel, str):
        channel_str = data_or_channel.lower()
        if "10nm" in channel_str:
            channel = "10nm"
            if Dc_nm is None:
                Dc_nm = 10.0
            filename = "10nm_meas31_cool.npy" if not channel_str.endswith(".npy") else data_or_channel
        elif "15nm" in channel_str:
            channel = "15nm"
            if Dc_nm is None:
                Dc_nm = 15.0
            filename = "15nm_meas6_cool.npy" if not channel_str.endswith(".npy") else data_or_channel
        elif "20nm" in channel_str:
            channel = "20nm"
            if Dc_nm is None:
                Dc_nm = 20.0
            filename = "20nm_meas782_cool.npy" if not channel_str.endswith(".npy") else data_or_channel
        else:
            channel = "custom"
            if Dc_nm is None:
                Dc_nm = 20.0
            filename = data_or_channel

        path = get_processed_data_path(filename) if not filename.startswith("/") else filename
        d = np.load(path, allow_pickle=True).item()
    else:
        d = data_or_channel
        channel = d.get("channel", "unknown")
        if Dc_nm is None:
            Dc_nm = float(d.get("Dc_nm", 20.0))

    T = np.array(d["T (K)"])
    # Resonance frequencies are identical between dir and cr
    f01 = np.array(d.get("f01_dir (Hz)", d.get("f01 (Hz)", d.get("f01_cr (Hz)"))))
    f02 = np.array(d.get("f02_dir (Hz)", d.get("f02 (Hz)", d.get("f02_cr (Hz)"))))

    Q1d = np.array(d["Q1_dir"]) if "Q1_dir" in d else None
    Q2d = np.array(d["Q2_dir"]) if "Q2_dir" in d else None
    Q1c = np.array(d["Q1_cr"]) if "Q1_cr" in d else None
    Q2c = np.array(d["Q2_cr"]) if "Q2_cr" in d else None

    # Sort in ascending temperature
    sort_idx = np.argsort(T)
    T = T[sort_idx]
    f01 = f01[sort_idx]
    f02 = f02[sort_idx]
    if Q1d is not None:
        Q1d = Q1d[sort_idx]
        Q2d = Q2d[sort_idx]
        Q1c = Q1c[sort_idx]
        Q2c = Q2c[sort_idx]

    Dc_m = Dc_nm * 1e-9

    # Determine 0K frequencies
    res0, res1 = None, None
    if f01_0 is not None and f02_0 is not None:
        f01_0_val, f02_0_val = f01_0, f02_0
        gap = None
    elif zero_k_method in ("extrapolate", "tune"):
        f01_0_ext, f02_0_ext, res0, res1 = extrapolate_zero_k_frequencies(
            T, f01, f02, Dc=Dc_m
        )
        if zero_k_method == "tune":
            f01_0_val, f02_0_val, gap = tune_zero_k_frequencies(
                T, f01, f02, f01_0_ext, f02_0_ext, Dc_nm=Dc_nm
            )
        else:
            f01_0_val, f02_0_val, gap = f01_0_ext, f02_0_ext, None
    else:
        raise ValueError(f"Unknown zero_k_method: {zero_k_method}")

    if tail_cut_Tc is None:
        tail_cut_Tc = 10 if "15nm" in channel else 0

    # Mode existence cutoffs (above T_cutoff, the confined Helmholtz mode ceases to exist)
    channel_cutoffs = {
        "10nm": 2.1613,
        "15nm": 2.1667,
        "20nm": 2.1711,
    }
    t_cutoff = channel_cutoffs.get(channel, None)

    # Compute densities
    ref = ReferenceThermodynamics.get_instance()
    rho_T = ref.total_density(T)

    rhosb, rhosc, drhos = calculate_superfluid_density(T, f01, f02, f01_0_val, f02_0_val, rho=rho_T)

    # Fit T_lambda
    Tc, _ = fit_t_lambda(T, f01, f01_0_val, tail_cut=tail_cut_Tc)

    return ChannelDensityResult(
        channel=channel,
        Dc_nm=Dc_nm,
        T=T,
        Tc=Tc,
        f01_0=f01_0_val,
        f02_0=f02_0_val,
        rhosb=rhosb,
        rhosc=rhosc,
        drhos=drhos,
        f01=f01,
        f02=f02,
        T_cutoff=t_cutoff,
        gap=gap,
        fit_res0=res0,
        fit_res1=res1,
        Q1_dir=Q1d,
        Q2_dir=Q2d,
        Q1_cr=Q1c,
        Q2_cr=Q2c,
    )



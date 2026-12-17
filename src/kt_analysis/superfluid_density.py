"""
Superfluid density extraction from acoustic Helmholtz resonance frequencies.

Provides:
- Bulk 4He reference thermodynamic table loader (Brooks & Donnelly / Donnelly & Barenghi).
- Theoretical acoustic resonance models (f0_theo, f1_theo) and 0 K frequency extrapolation/tuning.
- Bare (rhosb) and confined (rhosc) superfluid density calculation and T_lambda scaling fits.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from lmfit import Model

from kt_analysis.config import (
    CHANNELS,
    HBAR,
    H_PLANCK,
    KB,
    M_HE4,
    get_processed_data_path,
    get_reference_data_path,
    load_npy_dict,
    normalize_channel,
)

# Helmholtz resonator nominal geometry (SI)
_RES_W = 100e-6
_RES_D = 460e-9
_RES_L = 2e-3
_RES_R = 2e-3
_RES_KP = 1e7
_RES_A = np.pi * _RES_R**2


class ReferenceThermodynamics:
    """Lazy loader and interpolator for bulk 4He reference thermodynamic tables."""

    _instance: ReferenceThermodynamics | None = None

    _TABLES = (
        ("rho", "total_density.txt"),
        ("rhos", "Superfluid_density.txt"),
        ("comp", "compressibility.txt"),
        ("rhon", "normal_fluid_density.txt"),
        ("ent", "entropy.txt"),
        ("vis", "viscosity.txt"),
        ("cap", "heat_capacity.txt"),
    )

    def __init__(self):
        for attr, filename in self._TABLES:
            path = get_reference_data_path(filename)
            if not path.exists():
                raise FileNotFoundError(f"Reference thermodynamic table missing: {path}")
            data = np.loadtxt(path)
            setattr(self, f"T_{attr}", data[:, 0])
            setattr(self, attr, data[:, 1])

    @classmethod
    def get_instance(cls) -> ReferenceThermodynamics:
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def total_density(self, T: np.ndarray | float) -> np.ndarray | float:
        return np.interp(T, self.T_rho, self.rho)

    def superfluid_density(self, T: np.ndarray | float) -> np.ndarray | float:
        return np.interp(T, self.T_rhos, self.rhos)

    def compressibility(self, T: np.ndarray | float) -> np.ndarray | float:
        return np.interp(T, self.T_comp, self.comp)


def f0_theo(T: np.ndarray | float, alpha: float, beta: float) -> np.ndarray | float:
    """Theoretical symmetric Helmholtz mode angular frequency squared omega_0^2 (rad/s)^2."""
    ref = ReferenceThermodynamics.get_instance()
    chi = ref.compressibility(T)
    rhos_int = ref.superfluid_density(T)
    rho_int = ref.total_density(T)
    return (
        alpha * 2 * _RES_W * _RES_D * _RES_KP
        / (2 * _RES_A**2 + beta * _RES_A * _RES_D * chi * _RES_KP)
        / _RES_L * rhos_int / rho_int**2
    )


def f1_theo(
    T: np.ndarray | float,
    alpha: float,
    beta: float,
    Dc: float,
    wc: float = 0.5e-3,
    lc: float = 1e-3,
) -> np.ndarray | float:
    """Theoretical antisymmetric confined mode angular frequency squared omega_1^2 (rad/s)^2."""
    return f0_theo(T, alpha, beta) * (1.0 + wc / _RES_W * Dc / _RES_D * _RES_L / lc)


def den_func(T: np.ndarray, Tc: float, k0: float, k1: float, D: float) -> np.ndarray:
    """Empirical critical scaling for bulk superfluid fraction rhos/rho near T_lambda."""
    t = np.abs(1.0 - T / Tc)
    return k0 * (1.0 + k1 * t) * (t**0.6717) * (1.0 + D * (t**0.5))


def linfunc(x: np.ndarray, a: float, b: float) -> np.ndarray:
    """Linear function a * x + b."""
    return a * x + b


def bootstrap_linear(
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int = 100,
    seed: int | None = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bootstrap ordinary least-squares linear regression of y vs x."""
    rng = np.random.default_rng(seed)
    x_arr, y_arr = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n = len(x_arr)
    slopes, intercepts, errors = [], [], []

    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        xb, yb = x_arr[idx], y_arr[idx]
        xm, ym = xb.mean(), yb.mean()
        dx = xb - xm
        sxx = float(np.dot(dx, dx))
        if sxx <= 0 or n <= 2:
            continue
        slope = float(np.dot(dx, yb - ym) / sxx)
        intercept = float(ym - slope * xm)
        resid = yb - (slope * xb + intercept)
        se_slope = float(np.sqrt(np.dot(resid, resid) / (n - 2) / sxx))
        slopes.append(slope)
        intercepts.append(intercept)
        errors.append(se_slope)

    return np.array(slopes), np.array(intercepts), np.array(errors)


def extrapolate_zero_k_frequencies(
    T: np.ndarray,
    f01: np.ndarray,
    f02: np.ndarray,
    Dc: float,
    T_max: float = 1.32,
    p0_alpha: float = 1.02,
    p0_beta: float = -1.91,
    p1_alpha: float = 1.96,
    p1_beta: float = -0.34,
) -> tuple[float, float, Any, Any]:
    """Fit f0_theo and f1_theo to low-temperature data to extrapolate T = 0 K frequencies."""
    mask = T <= T_max
    T_fit, f01_fit, f02_fit = T[mask], f01[mask], f02[mask]

    model0 = Model(f0_theo, independent_vars=["T"])
    res0 = model0.fit((f01_fit * 2 * np.pi) ** 2, model0.make_params(alpha=p0_alpha, beta=p0_beta), T=T_fit)

    model1 = Model(lambda T, alpha, beta: f1_theo(T, alpha, beta, Dc=Dc), independent_vars=["T"])
    res1 = model1.fit((f02_fit * 2 * np.pi) ** 2, model1.make_params(alpha=p1_alpha, beta=p1_beta), T=T_fit)

    f01_0 = float(np.sqrt(f0_theo(0.0, res0.best_values["alpha"], res0.best_values["beta"])) / (2 * np.pi))
    f02_0 = float(np.sqrt(f1_theo(0.0, res1.best_values["alpha"], res1.best_values["beta"], Dc=Dc)) / (2 * np.pi))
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
    """Fine-tune (f01_0, f02_0) around extrapolated values to match the excess-normal-fluid roton gap."""
    rho_int = ReferenceThermodynamics.get_instance().total_density(T)
    inv_T_min = 0.62 if Dc_nm == 10 else 0.6
    mask_fit = (1.0 / T >= inv_T_min) & (1.0 / T <= 0.7)
    T_fit = T[mask_fit]
    x_fit = 1.0 / T_fit

    best = (f01_0_init, f02_0_init, np.nan)
    best_diff = np.inf

    for f01_0 in np.linspace(f01_0_init - delta_f, f01_0_init + delta_f, n_steps):
        for f02_0 in np.linspace(f02_0_init - delta_f, f02_0_init + delta_f, n_steps):
            _, _, drhos = calculate_superfluid_density(T, f01, f02, f01_0, f02_0, rho=rho_int)
            drhos_fit = drhos[mask_fit]
            if np.any(drhos_fit <= 0) or not np.all(np.isfinite(drhos_fit)):
                continue
            slopes, _, _ = bootstrap_linear(x_fit, np.log(drhos_fit * np.sqrt(T_fit)), n_boot=50)
            if slopes.size == 0:
                continue
            gap = abs(float(np.mean(slopes)))
            diff = abs(gap - target_gap)
            if diff < best_diff:
                best_diff, best = diff, (float(f01_0), float(f02_0), gap)
            if diff <= tolerance:
                return float(f01_0), float(f02_0), gap

    return best


def calculate_superfluid_density(
    T: np.ndarray,
    f01: np.ndarray,
    f02: np.ndarray,
    f01_0: float,
    f02_0: float,
    rho: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute bare (rhosb), confined (rhosc), and deficit (drhos = rhosb - rhosc) superfluid densities."""
    if rho is None:
        rho = ReferenceThermodynamics.get_instance().total_density(T)
    rhosb = (f01**2 / f01_0**2) * rho
    rhosc = ((f02**2 - f01**2) / (f02_0**2 - f01_0**2)) * rho
    return rhosb, rhosc, rhosb - rhosc


def fit_t_lambda(
    T: np.ndarray,
    f01: np.ndarray,
    f01_0: float,
    T_min: float = 2.072,
    p0: dict[str, float] | None = None,
    tail_cut: int = 0,
) -> tuple[float, Any]:
    """Extract T_lambda by fitting rhosb/rho = (f01/f01_0)^2 near the lambda transition."""
    fraction = (f01 / f01_0) ** 2
    mask = (T > T_min) & np.isfinite(fraction)
    T_fit, frac_fit = T[mask], fraction[mask]
    if tail_cut > 0:
        T_fit, frac_fit = T_fit[:-tail_cut], frac_fit[:-tail_cut]

    model = Model(den_func, independent_vars=["T"], nan_policy="omit")
    params = model.make_params(**(p0 or {"Tc": 2.165, "k0": 2.403, "k1": -1.14, "D": 0.33}))
    result = model.fit(frac_fit, params, T=T_fit)
    return float(result.params["Tc"].value), result


@dataclass
class ChannelDensityResult:
    """Superfluid density, 0 K resonance limits, and T_lambda results for a nanochannel."""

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "Dc_nm": self.Dc_nm,
            "T (K)": self.T,
            "T_lambda (K)": self.Tc,
            "rhosb": self.rhosb,
            "rhosc": self.rhosc,
            "f01_0": self.f01_0,
            "f02_0": self.f02_0,
            "f01 (Hz)": self.f01,
            "f02 (Hz)": self.f02,
            "Q1_dir": self.Q1_dir,
            "Q2_dir": self.Q2_dir,
            "Q1_cr": self.Q1_cr,
            "Q2_cr": self.Q2_cr,
        }


def process_channel_density(
    data_or_channel: str | Path | dict[str, Any],
    Dc_nm: float | None = None,
    zero_k_method: str = "tune",
    f01_0: float | None = None,
    f02_0: float | None = None,
    tail_cut_Tc: int | None = None,
) -> ChannelDensityResult:
    """Compute bare and confined superfluid densities and T_lambda for an explicit nanochannel."""
    if isinstance(data_or_channel, (str, Path)):
        raw = str(data_or_channel)
        p = Path(raw)
        if p.exists():
            d = load_npy_dict(p)
            channel = d.get("channel") or normalize_channel(raw)
        else:
            channel = normalize_channel(raw)
            filename = raw if raw.endswith(".npy") else CHANNELS[channel]["default_fit"]
            path = get_processed_data_path(filename)
            if not path.exists():
                raise FileNotFoundError(
                    f"Processed resonance fit file not found: {path}. "
                    f"Run `python -m kt_analysis.fitting --channel {channel}` first."
                )
            d = load_npy_dict(path)
    elif isinstance(data_or_channel, dict):
        d = data_or_channel
        channel = str(d["channel"]) if "channel" in d else "custom"
    else:
        raise TypeError(f"Expected channel name, path, or dict, got {type(data_or_channel).__name__}")

    cfg = CHANNELS.get(channel)
    if Dc_nm is None:
        if cfg is not None:
            Dc_nm = float(cfg["Dc_nm"])
        elif "Dc_nm" in d:
            Dc_nm = float(d["Dc_nm"])
        else:
            raise ValueError("Confinement height Dc_nm must be specified explicitly (no default confinement).")

    T = np.asarray(d["T (K)"], dtype=float)
    f01_raw = d.get("f01_dir (Hz)", d.get("f01 (Hz)", d.get("f01_cr (Hz)")))
    f02_raw = d.get("f02_dir (Hz)", d.get("f02 (Hz)", d.get("f02_cr (Hz)")))
    if f01_raw is None or f02_raw is None:
        raise KeyError("Input data must contain mode frequencies ('f01_dir (Hz)'/'f01 (Hz)' and 'f02_dir (Hz)'/'f02 (Hz)').")
    f01, f02 = np.asarray(f01_raw, dtype=float), np.asarray(f02_raw, dtype=float)

    order = np.argsort(T)
    T, f01, f02 = T[order], f01[order], f02[order]
    Q1d = np.asarray(d["Q1_dir"], dtype=float)[order] if "Q1_dir" in d else None
    Q2d = np.asarray(d["Q2_dir"], dtype=float)[order] if "Q2_dir" in d else None
    Q1c = np.asarray(d["Q1_cr"], dtype=float)[order] if "Q1_cr" in d else None
    Q2c = np.asarray(d["Q2_cr"], dtype=float)[order] if "Q2_cr" in d else None

    res0 = res1 = gap = None
    if f01_0 is not None and f02_0 is not None:
        f01_0_val, f02_0_val = float(f01_0), float(f02_0)
    elif zero_k_method in ("extrapolate", "tune"):
        f01_0_ext, f02_0_ext, res0, res1 = extrapolate_zero_k_frequencies(T, f01, f02, Dc=Dc_nm * 1e-9)
        if zero_k_method == "tune":
            f01_0_val, f02_0_val, gap = tune_zero_k_frequencies(T, f01, f02, f01_0_ext, f02_0_ext, Dc_nm=Dc_nm)
        else:
            f01_0_val, f02_0_val = f01_0_ext, f02_0_ext
    else:
        raise ValueError(f"Unknown zero_k_method={zero_k_method!r}. Use 'tune', 'extrapolate', or 'manual'.")

    if tail_cut_Tc is None:
        tail_cut_Tc = int(cfg["tail_cut_Tc"]) if cfg is not None else 0

    rhosb, rhosc, drhos = calculate_superfluid_density(T, f01, f02, f01_0_val, f02_0_val)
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
        T_cutoff=float(cfg["T_cutoff"]) if cfg is not None else None,
        gap=gap,
        fit_res0=res0,
        fit_res1=res1,
        Q1_dir=Q1d,
        Q2_dir=Q2d,
        Q1_cr=Q1c,
        Q2_cr=Q2c,
    )

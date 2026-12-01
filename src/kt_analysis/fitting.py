"""
Resonance fitting and temperature calibration for kt-analysis.

Includes:
- Thermometer calibration curves T(R) and R(T) from SVP calibration.
- Complex single and double Lorentzian response models with polynomial background.
- Batch processing of raw lock-in measurement sweeps from KT_data/.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from warnings import warn

import numpy as np
from lmfit import Model
from tqdm import tqdm

from kt_analysis.config import get_raw_data_path, get_reference_data_path

# --- Thermometer calibrations ---


def TtoR(T: float | np.ndarray) -> float | np.ndarray:
    """Convert temperature (K) to thermometer resistance (Ohm)."""
    a1, a2, a3, a4, a5 = [-0.37775526, 0.78216594, -0.27579828, -1.31237828, 9.57037999]
    log_t = np.log(T)
    pol = a1 * log_t**4 + a2 * log_t**3 + a3 * log_t**2 + a4 * log_t + a5
    return np.exp(pol)


def RtoT(R: float | np.ndarray) -> float | np.ndarray:
    """Convert thermometer resistance (Ohm) to temperature (K)."""
    a1, a2, a3, a4, a5 = [
        -5.59225577e-02,
        1.92573982e00,
        -2.46429907e01,
        1.37877209e02,
        -2.81335699e02,
    ]
    log_r = np.log(R)
    pol = a1 * log_r**4 + a2 * log_r**3 + a3 * log_r**2 + a4 * log_r + a5
    return np.exp(pol)


# --- Saturated Vapour Pressure (SVP) calibration ---

_SVP_TABLE: tuple[np.ndarray, np.ndarray] | None = None


def load_svp_data() -> tuple[np.ndarray, np.ndarray]:
    """
    Load saturated vapour pressure reference data (T in K, P in Pa).

    Returns
    -------
    tuple of (T_table, P_table)
        Temperatures in K and saturated vapour pressures in Pa.
    """
    global _SVP_TABLE
    if _SVP_TABLE is None:
        for fname in [
            "Saturdated_vapour_pressure.txt",
            "saturated_vapour_pressure.txt",
            "saturated_vapor_pressure.txt",
        ]:
            p = get_reference_data_path(fname)
            if p.exists():
                data = np.loadtxt(p)
                _SVP_TABLE = (data[:, 0], data[:, 1])
                return _SVP_TABLE

        target = get_reference_data_path("Saturdated_vapour_pressure.txt")
        raise FileNotFoundError(
            f"Saturated vapour pressure reference table not found at {target}. "
            "Please provide data/reference/Saturdated_vapour_pressure.txt."
        )
    return _SVP_TABLE


def PtoT(P_torr: float | np.ndarray) -> float | np.ndarray:
    """
    Convert saturated vapour pressure (Torr) to temperature (K) using reference data.

    Parameters
    ----------
    P_torr : float or np.ndarray
        Pressure in Torr.

    Returns
    -------
    float or np.ndarray
        Temperature in Kelvin.
    """
    T_table, P_table = load_svp_data()
    P_pa = np.asarray(P_torr) * (101325.0 / 760.0)
    T = np.interp(P_pa, P_table, T_table)
    if isinstance(P_torr, (int, float, np.floating, np.integer)):
        return float(T)
    return T


def TtoP(T: float | np.ndarray) -> float | np.ndarray:
    """
    Convert temperature (K) to saturated vapour pressure (Torr) using reference data.

    Parameters
    ----------
    T : float or np.ndarray
        Temperature in Kelvin.

    Returns
    -------
    float or np.ndarray
        Saturated vapour pressure in Torr.
    """
    T_table, P_table = load_svp_data()
    P_pa = np.interp(np.asarray(T), T_table, P_table)
    P_torr = P_pa * (760.0 / 101325.0)
    if isinstance(T, (int, float, np.floating, np.integer)):
        return float(P_torr)
    return P_torr


def extract_temperature(d: dict[str, Any], temp_source: str = "recalibrated") -> float:
    """
    Extract temperature (K) from a measurement dictionary according to the chosen source.

    Parameters
    ----------
    d : dict
        Measurement dictionary loaded from a raw .npy file.
    temp_source : {"recalibrated", "readout", "pressure"}
        Source of temperature measurement:
        - "recalibrated" (or "resistance"): calibrated from thermometer resistance via RtoT().
        - "readout" (or "raw", "thermometer"): thermometer readout in K saved in raw data ("TTRG_B (K)").
        - "pressure" (or "svp"): saturated vapour pressure from "pressure (Torr)" via PtoT().

    Returns
    -------
    float
        Temperature in Kelvin.
    """
    src = temp_source.lower().strip()
    if src in ("recalibrated", "resistance", "recalibrated_resistance"):
        R = d["TTRG_B (ohm)"]
        if R <= 0:
            raise ValueError(f"Thermometer resistance must be positive to calibrate T, got {R}")
        return float(RtoT(R))
    elif src in ("readout", "raw", "thermometer", "raw_t"):
        return float(d["TTRG_B (K)"])
    elif src in ("pressure", "svp", "saturated_vapour_pressure", "vapour_pressure"):
        P = d["pressure (Torr)"]
        return float(PtoT(P))
    else:
        raise ValueError(
            f"Unknown temperature source: {temp_source!r}. "
            "Supported sources are 'recalibrated', 'readout', or 'pressure'."
        )


# --- Lorentzian line shapes ---


def lorentzFit_nobg(f, f0, A, gamma, phi):
    """Single complex Lorentzian response without background."""
    z = f0 * A * gamma / (f0**2 - f**2 + 1j * f * gamma) * np.exp(1j * phi)
    return z


def double_lorentzFit_bg(
    f,
    f01,
    f02,
    gamma1,
    gamma2,
    A1,
    A2,
    A3,
    A4,
    phi1,
    phi2,
    phi3,
    phi4,
    a1,
    b1,
    c1,
    a2,
    b2,
    c2,
    a3,
    b3,
    c3,
    a4,
    b4,
    c4,
):
    """
    Double Lorentzian complex response with 2nd-order polynomial complex background.
    Returns (X, Y) response components as a tuple of complex arrays.
    """
    bg1 = (a1 * f**2 + b1 * f + c1) * 1j + (a2 * f**2 + b2 * f + c2)
    bg2 = (a3 * f**2 + b3 * f + c3) * 1j + (a4 * f**2 + b4 * f + c4)
    X = lorentzFit_nobg(f, f01, A1, gamma1, phi1) + lorentzFit_nobg(f, f02, A2, gamma2, phi2) + bg1
    Y = lorentzFit_nobg(f, f01, A3, gamma1, phi3) + lorentzFit_nobg(f, f02, A4, gamma2, phi4) + bg2
    return X, Y


def single_lorentzFit_bg(
    f,
    f01,
    gamma1,
    A1,
    A3,
    phi1,
    phi3,
    a1,
    b1,
    c1,
    a2,
    b2,
    c2,
    a3,
    b3,
    c3,
    a4,
    b4,
    c4,
):
    """
    Single Lorentzian complex response with 2nd-order polynomial complex background.
    Returns (X, Y) response components as a tuple of complex arrays.
    """
    bg1 = (a1 * f**2 + b1 * f + c1) * 1j + (a2 * f**2 + b2 * f + c2)
    bg2 = (a3 * f**2 + b3 * f + c3) * 1j + (a4 * f**2 + b4 * f + c4)
    X = lorentzFit_nobg(f, f01, A1, gamma1, phi1) + bg1
    Y = lorentzFit_nobg(f, f01, A3, gamma1, phi3) + bg2
    return X, Y


def joint_double_lorentzFit_bg(
    f,
    f01,
    f02,
    gamma1,
    gamma2,
    A1_d,
    A2_d,
    phi1_d,
    phi2_d,
    A3_d,
    A4_d,
    phi3_d,
    phi4_d,
    a1_d,
    b1_d,
    c1_d,
    a2_d,
    b2_d,
    c2_d,
    a3_d,
    b3_d,
    c3_d,
    a4_d,
    b4_d,
    c4_d,
    A1_c,
    A2_c,
    phi1_c,
    phi2_c,
    A3_c,
    A4_c,
    phi3_c,
    phi4_c,
    a1_c,
    b1_c,
    c1_c,
    a2_c,
    b2_c,
    c2_c,
    a3_c,
    b3_c,
    c3_c,
    a4_c,
    b4_c,
    c4_c,
):
    """
    Joint 4-channel response model for Direct (X, Y) and Cross (X, Y).
    Shares resonance frequencies (f01, f02) and damping linewidths (gamma1, gamma2),
    while allowing independent complex amplitudes and 2nd-order polynomial backgrounds.
    Returns (Xd*0.1, Yd*0.1, Xc, Yc) scaled to equalize Direct and Cross residual variance.
    """
    bg1_d = (a1_d * f**2 + b1_d * f + c1_d) * 1j + (a2_d * f**2 + b2_d * f + c2_d)
    bg2_d = (a3_d * f**2 + b3_d * f + c3_d) * 1j + (a4_d * f**2 + b4_d * f + c4_d)
    bg1_c = (a1_c * f**2 + b1_c * f + c1_c) * 1j + (a2_c * f**2 + b2_c * f + c2_c)
    bg2_c = (a3_c * f**2 + b3_c * f + c3_c) * 1j + (a4_c * f**2 + b4_c * f + c4_c)

    Xd = lorentzFit_nobg(f, f01, A1_d, gamma1, phi1_d) + lorentzFit_nobg(f, f02, A2_d, gamma2, phi2_d) + bg1_d
    Yd = lorentzFit_nobg(f, f01, A3_d, gamma1, phi3_d) + lorentzFit_nobg(f, f02, A4_d, gamma2, phi4_d) + bg2_d
    Xc = lorentzFit_nobg(f, f01, A1_c, gamma1, phi1_c) + lorentzFit_nobg(f, f02, A2_c, gamma2, phi2_c) + bg1_c
    Yc = lorentzFit_nobg(f, f01, A3_c, gamma1, phi3_c) + lorentzFit_nobg(f, f02, A4_c, gamma2, phi4_c) + bg2_c

    return Xd * 0.1, Yd * 0.1, Xc, Yc


def joint_single_lorentzFit_bg(
    f,
    f01,
    gamma1,
    A1_d,
    phi1_d,
    A3_d,
    phi3_d,
    a1_d,
    b1_d,
    c1_d,
    a2_d,
    b2_d,
    c2_d,
    a3_d,
    b3_d,
    c3_d,
    a4_d,
    b4_d,
    c4_d,
    A1_c,
    phi1_c,
    A3_c,
    phi3_c,
    a1_c,
    b1_c,
    c1_c,
    a2_c,
    b2_c,
    c2_c,
    a3_c,
    b3_c,
    c3_c,
    a4_c,
    b4_c,
    c4_c,
):
    """
    Joint 4-channel single-Lorentzian response model for Direct (X, Y) and Cross (X, Y).
    Shares resonance frequency (f01) and damping linewidth (gamma1).
    Returns (Xd*0.1, Yd*0.1, Xc, Yc) scaled to equalize Direct and Cross residual variance.
    """
    bg1_d = (a1_d * f**2 + b1_d * f + c1_d) * 1j + (a2_d * f**2 + b2_d * f + c2_d)
    bg2_d = (a3_d * f**2 + b3_d * f + c3_d) * 1j + (a4_d * f**2 + b4_d * f + c4_d)
    bg1_c = (a1_c * f**2 + b1_c * f + c1_c) * 1j + (a2_c * f**2 + b2_c * f + c2_c)
    bg2_c = (a3_c * f**2 + b3_c * f + c3_c) * 1j + (a4_c * f**2 + b4_c * f + c4_c)

    Xd = lorentzFit_nobg(f, f01, A1_d, gamma1, phi1_d) + bg1_d
    Yd = lorentzFit_nobg(f, f01, A3_d, gamma1, phi3_d) + bg2_d
    Xc = lorentzFit_nobg(f, f01, A1_c, gamma1, phi1_c) + bg1_c
    Yc = lorentzFit_nobg(f, f01, A3_c, gamma1, phi3_c) + bg2_c

    return Xd * 0.1, Yd * 0.1, Xc, Yc


# --- Fitting Results Container ---


@dataclass
class FitResult:
    """
    Container for resonance fitting results from a series of lock-in sweeps.

    Attributes
    ----------
    T : np.ndarray
        Temperatures (K) for each fitted step.
    P : np.ndarray
        Pressures (Torr) for each fitted step.
    f01_dir : np.ndarray
        Direct acoustic mode 1 resonance frequency (Hz).
    f02_dir : np.ndarray
        Direct acoustic mode 2 resonance frequency (Hz).
    f01_cr : np.ndarray
        Cross acoustic mode 1 resonance frequency (Hz).
    f02_cr : np.ndarray
        Cross acoustic mode 2 resonance frequency (Hz).
    Q1_dir : np.ndarray
        Direct acoustic mode 1 quality factor.
    Q2_dir : np.ndarray
        Direct acoustic mode 2 quality factor.
    Q1_cr : np.ndarray
        Cross acoustic mode 1 quality factor.
    Q2_cr : np.ndarray
        Cross acoustic mode 2 quality factor.
    """

    T: np.ndarray
    P: np.ndarray
    f01_dir: np.ndarray
    f02_dir: np.ndarray
    f01_cr: np.ndarray
    f02_cr: np.ndarray
    Q1_dir: np.ndarray
    Q2_dir: np.ndarray
    Q1_cr: np.ndarray
    Q2_cr: np.ndarray

    # Plural aliases for convenience
    @property
    def Ts(self) -> np.ndarray:
        return self.T

    @property
    def Ps(self) -> np.ndarray:
        return self.P

    @property
    def f01_dirs(self) -> np.ndarray:
        return self.f01_dir

    @property
    def f02_dirs(self) -> np.ndarray:
        return self.f02_dir

    @property
    def f01_crs(self) -> np.ndarray:
        return self.f01_cr

    @property
    def f02_crs(self) -> np.ndarray:
        return self.f02_cr

    @property
    def Q1_dirs(self) -> np.ndarray:
        return self.Q1_dir

    @property
    def Q2_dirs(self) -> np.ndarray:
        return self.Q2_dir

    @property
    def Q1_crs(self) -> np.ndarray:
        return self.Q1_cr

    @property
    def Q2_crs(self) -> np.ndarray:
        return self.Q2_cr

    def __len__(self) -> int:
        return len(self.T)

    def __repr__(self) -> str:
        n = len(self.T)
        t_min = f"{self.T.min():.3f}K" if n > 0 else "N/A"
        t_max = f"{self.T.max():.3f}K" if n > 0 else "N/A"
        return f"FitResult(points={n}, T_range=[{t_min}, {t_max}])"

    def __iter__(self):
        """Allows legacy tuple unpacking: Ts, Ps, f01_d, ... = result."""
        yield self.T
        yield self.P
        yield self.f01_dir
        yield self.f02_dir
        yield self.f01_cr
        yield self.f02_cr
        yield self.Q1_dir
        yield self.Q2_dir
        yield self.Q1_cr
        yield self.Q2_cr

    def __getitem__(self, item: int | slice | np.ndarray | str) -> Any:
        """Support slicing (e.g. res[:-3]), indexing, or dictionary key access."""
        if isinstance(item, str):
            if hasattr(self, item):
                return getattr(self, item)
            d = self.to_dict(include_pressure=True)
            if item in d:
                return d[item]
            raise KeyError(f"Key {item!r} not found in FitResult")
        return FitResult(
            T=np.atleast_1d(self.T[item]),
            P=np.atleast_1d(self.P[item]),
            f01_dir=np.atleast_1d(self.f01_dir[item]),
            f02_dir=np.atleast_1d(self.f02_dir[item]),
            f01_cr=np.atleast_1d(self.f01_cr[item]),
            f02_cr=np.atleast_1d(self.f02_cr[item]),
            Q1_dir=np.atleast_1d(self.Q1_dir[item]),
            Q2_dir=np.atleast_1d(self.Q2_dir[item]),
            Q1_cr=np.atleast_1d(self.Q1_cr[item]),
            Q2_cr=np.atleast_1d(self.Q2_cr[item]),
        )

    @classmethod
    def concat(cls, results: Sequence[FitResult]) -> FitResult:
        """Concatenate multiple FitResult objects along the sweep/temperature axis."""
        res_list = list(results)
        if not res_list:
            raise ValueError("Cannot concatenate empty sequence of FitResult objects")
        return cls(
            T=np.concatenate([r.T for r in res_list]),
            P=np.concatenate([r.P for r in res_list]),
            f01_dir=np.concatenate([r.f01_dir for r in res_list]),
            f02_dir=np.concatenate([r.f02_dir for r in res_list]),
            f01_cr=np.concatenate([r.f01_cr for r in res_list]),
            f02_cr=np.concatenate([r.f02_cr for r in res_list]),
            Q1_dir=np.concatenate([r.Q1_dir for r in res_list]),
            Q2_dir=np.concatenate([r.Q2_dir for r in res_list]),
            Q1_cr=np.concatenate([r.Q1_cr for r in res_list]),
            Q2_cr=np.concatenate([r.Q2_cr for r in res_list]),
        )

    def to_dict(self, include_pressure: bool = True) -> dict[str, np.ndarray]:
        """Convert to publication-standard dictionary format for .npy storage."""
        d = {
            "T (K)": self.T,
            "f01_dir (Hz)": self.f01_dir,
            "f02_dir (Hz)": self.f02_dir,
            "f01_cr (Hz)": self.f01_cr,
            "f02_cr (Hz)": self.f02_cr,
            "Q1_dir": self.Q1_dir,
            "Q2_dir": self.Q2_dir,
            "Q1_cr": self.Q1_cr,
            "Q2_cr": self.Q2_cr,
        }
        if include_pressure:
            d["pressure (Torr)"] = self.P
        return d

    @classmethod
    def from_dict(cls, d: dict) -> FitResult:
        """Construct a FitResult from a dictionary of processed arrays."""

        return cls(
            T=np.asarray(d["T (K)"]),
            P=np.asarray(d["pressure (Torr)"]),
            f01_dir=np.asarray(d["f01_dir (Hz)"]),
            f02_dir=np.asarray(d["f02_dir (Hz)"]),
            f01_cr=np.asarray(d["f01_cr (Hz)"]),
            f02_cr=np.asarray(d["f02_cr (Hz)"]),
            Q1_dir=np.asarray(d["Q1_dir"]),
            Q2_dir=np.asarray(d["Q2_dir"]),
            Q1_cr=np.asarray(d["Q1_cr"]),
            Q2_cr=np.asarray(d["Q2_cr"]),
        )

    def save(self, path: str | Path, include_pressure: bool = True) -> None:
        """Save results dictionary to a .npy file."""
        np.save(path, [self.to_dict(include_pressure=include_pressure)])

    @classmethod
    def load(cls, path: str | Path) -> FitResult:
        """Load a FitResult from a processed .npy file."""
        d = np.load(path, allow_pickle=True).item()
        return cls.from_dict(d)


# Alias for backwards compatibility
FitResults = FitResult


# --- Data-Driven Mode Selection & Unified Confinement Processing ---


def evaluate_mode_selection(
    res_double: Any,
    res_single: Any,
    fmax: float = 2000.0,
    fmin: float = 10.0,
    bic_threshold: float = -10.0,
    q_min: float = 1,
    check_rayleigh: bool = False,
    check_separation: bool = False,
) -> tuple[int, Any]:
    """
    Determine whether data supports a double-peak vs single-peak resonance
    based on Bayesian Information Criterion and physical validity constraints.

    Parameters
    ----------
    res_double : ModelResult
        Fit result from joint_double_lorentzFit_bg.
    res_single : ModelResult
        Fit result from joint_single_lorentzFit_bg.
    fmax : float
        Maximum allowed frequency. Default is 2000.0 Hz.
    fmin : float
        Minimum allowed frequency cutoff. Default is 10.0 Hz.
    bic_threshold : float
        Delta BIC threshold (BIC_double - BIC_single). Default is -10.0 (decisive evidence).
    q_min : float
        Minimum allowed quality factor for an acoustic resonance. Default is 1.0.
    check_rayleigh : bool
        If True, requires peak separation |f02 - f01| >= 0.5 * (gamma1 + gamma2).
        Default is False, allowing modes with differing Q-factors to overlap.
    check_separation : bool
        If True, requires peak separation |f02 - f01| >= 2.0.
        Default is False.

    Returns
    -------
    tuple of (n_modes, best_result)
        n_modes is 2 or 1. best_result is res_double or res_single.
    """
    if res_double is None:
        return 1, res_single

    f1 = res_double.params["f01"].value
    f2 = res_double.params["f02"].value
    g1 = res_double.params["gamma1"].value
    g2 = res_double.params["gamma2"].value

    if f1 > f2:
        warn("Incorrectly ordered frequencies in double-Lorentzian fit; swapping f01 and f02.")
        f1, f2 = f2, f1
        g1, g2 = g2, g1

    in_bounds = (fmin <= f1 <= fmax) and (fmin <= f2 <= fmax)
    positive_linewidth = (g1 > 0.1) and (g2 > 0.1)
    q1 = f1 / max(1e-3, g1)
    q2 = f2 / max(1e-3, g2)
    underdamped = (q1 >= q_min) and (q2 >= q_min)
    if check_separation:
        separated = abs(f2 - f1) > 2.0
    else:
        separated = True

    if check_rayleigh:
        rayleigh_ok = abs(f2 - f1) >= 0.5 * (g1 + g2)
    else:
        rayleigh_ok = True

    delta_bic = res_double.bic - res_single.bic
    statistically_supported = delta_bic <= bic_threshold

    if in_bounds and positive_linewidth and underdamped and separated and rayleigh_ok and statistically_supported:
        return 2, res_double

    return 1, res_single


def discover_and_sort_sweeps(
    confinement_or_paths: str | Path | Sequence[str | Path],
    temp_source: str = "recalibrated",
    recalT: bool | None = None,
    ascending: bool = True,
) -> tuple[list[Path], np.ndarray]:
    """
    Discover all .npy lock-in measurement files under a confinement or folder(s),
    extract temperatures according to temp_source, and sort all files monotonically by temperature.

    Parameters
    ----------
    confinement_or_paths : str, Path, or Sequence
        Confinement name (e.g. "20nm_cooldown"), directory Path, or list of files/paths.
    temp_source : {"recalibrated", "readout", "pressure"}
        Source of temperature: "recalibrated" (default, from RtoT), "readout" (from TTRG_B (K)),
        or "pressure" (from saturated vapour pressure PtoT).
    recalT : bool, optional
        Legacy flag for recalibration. If False, overrides temp_source to "readout".
    ascending : bool
        If True, sorts from coldest to hottest (recommended for resonance tracking).

    Returns
    -------
    tuple of (sorted_files, sorted_temperatures)
    """
    if recalT is not None:
        if not recalT and temp_source == "recalibrated":
            temp_source = "readout"
        elif recalT and temp_source == "readout":
            temp_source = "recalibrated"

    files: list[Path] = []

    if isinstance(confinement_or_paths, (str, Path)):
        p = Path(confinement_or_paths)
        if not p.exists():
            p = get_raw_data_path(str(confinement_or_paths))
        if p.is_dir():
            files = sorted(p.rglob("*.npy"))
        elif p.is_file():
            files = [p]
    else:
        for item in confinement_or_paths:
            p = Path(item)
            if not p.exists():
                p = get_raw_data_path(str(item))
            if p.is_dir():
                files.extend(sorted(p.rglob("*.npy")))
            elif p.is_file():
                files.append(p)

    if not files:
        raise FileNotFoundError(f"No .npy files found for {confinement_or_paths}")

    unique_files = list(set(files))

    t_files: list[tuple[float, Path]] = []
    for f in unique_files:
        d = np.load(f, allow_pickle=True).item()
        T = extract_temperature(d, temp_source=temp_source)
        t_files.append((T, f))

    t_files.sort(key=lambda x: x[0], reverse=not ascending)

    sorted_files = [f for t, f in t_files]
    sorted_Ts = np.array([t for t, f in t_files])

    return sorted_files, sorted_Ts


def process_confinement(
    confinement: str | Path | Sequence[str | Path],
    f01_init: float,
    f02_init: float,
    bin_size: float = 0.5e-3,
    temp_source: str = "recalibrated",
    fmax: float = 2000.0,
    fmin: float = 10.0,
    bic_threshold: float = -10.0,
    q_min: float = 1.0,
    check_rayleigh: bool = False,
    non_reentrant: bool = True,
    recalT: bool | None = None,
    ascending: bool = True,
    desc: str | None = None,
    progress: bool = True,
) -> FitResult:
    """
    Unified processing of nanochannel cooldown sweeps using joint Direct-Cross
    Lorentzian response fitting and automated data-driven mode selection.

    Combines all measurement sweeps across subfolders for a confinement,
    sorts them monotonically by temperature, bins sweeps into temperature bins
    (default 0.5 mK), averages spectra in the individual bins, and tracks resonance modes.

    Parameters
    ----------
    confinement : str, Path, or Sequence
        Confinement directory or name (e.g. '20nm_cooldown', '10nm_cooldown', '15nm_cooldown').
    f01_init : float
        Initial resonance frequency estimate (Hz) for mode 1 at the lowest temperature.
    f02_init : float
        Initial resonance frequency estimate (Hz) for mode 2 at the lowest temperature.
    bin_size : float, default 0.5e-3
        Temperature bin width in Kelvin (default is 0.5 mK = 0.5e-3 K).
        Sweeps are partitioned into temperature bins of this width
        and spectra in each individual bin are averaged.
    temp_source : {"recalibrated", "readout", "pressure"}, default "recalibrated"
        Source of temperature measurement:
        - "recalibrated": calibrated resistance using RtoT()
        - "readout": raw thermometer readout in K saved in raw data ("TTRG_B (K)")
        - "pressure": temperature inferred from saturated vapour pressure using PtoT()
    fmax : float, default 2000.0
        Maximum allowed frequency (Hz).
    fmin : float, default 10.0
        Minimum frequency cutoff (Hz). Default is 10.0 Hz.
    bic_threshold : float, default -10.0
        Delta BIC threshold for selecting 2 modes over 1 mode. Default is -10.0.
    q_min : float, default 1.0
        Minimum physical quality factor for an acoustic resonance. Default is 1.0.
    check_rayleigh : bool, default False
        Whether to enforce Rayleigh criterion (|f02-f01| >= 0.5*(w1+w2)). Default is False.
    non_reentrant : bool, default True
        Whether to enforce non-reentrant superfluidity. When True and temperature
        is increasing (ascending=True), once mode selection determines that a
        single peak is a better fit, all subsequent temperatures are treated
        as a single-peak fit. Default is True.
    recalT : bool or None, optional
        Legacy flag for recalibrating temperature. If False, overrides temp_source to "readout".
    ascending : bool, default True
        Whether to process from coldest to hottest. Default is True.
    desc : str or None, optional
        Description for the progress bar.
    progress : bool, default True
        Whether to show progress bar.

    Returns
    -------
    FitResult
        Fitted resonance frequencies, Q-factors, temperatures, and pressures across sweeps.
    """
    if recalT is not None:
        if not recalT and temp_source == "recalibrated":
            temp_source = "readout"
        elif recalT and temp_source == "readout":
            temp_source = "recalibrated"

    if bin_size <= 0:
        raise ValueError(f"bin_size must be positive, got {bin_size}")

    files, Ts_all = discover_and_sort_sweeps(
        confinement, temp_source=temp_source, recalT=recalT, ascending=ascending
    )

    model_double = Model(joint_double_lorentzFit_bg, independent_vars=["f"])
    model_single = Model(joint_single_lorentzFit_bg, independent_vars=["f"])

    Ts = []
    Ps = []
    f01_arr = []
    f02_arr = []
    Q1_arr = []
    Q2_arr = []

    if f01_init > f02_init:
        f01_init, f02_init = f02_init, f01_init

    p_double = model_double.make_params(
        f01={"value": f01_init, "min": fmin, "max": fmax},
        f02={"value": f02_init, "min": fmin, "max": fmax},
        gamma1={"value": 1.5, "min": 0.1, "max": 500.0},
        gamma2={"value": 1.5, "min": 0.1, "max": 500.0},
        A1_d=0.01,
        A2_d=0.01,
        phi1_d=0,
        phi2_d=0,
        a1_d=0,
        b1_d=0,
        c1_d=0,
        a2_d=0,
        b2_d=0,
        c2_d=0,
        A3_d=0.01,
        A4_d=0.01,
        phi3_d=0,
        phi4_d=0,
        a3_d=0,
        b3_d=0,
        c3_d=0,
        a4_d=0,
        b4_d=0,
        c4_d=0,
        A1_c=0.03,
        A2_c=0.03,
        phi1_c=0,
        phi2_c=0,
        a1_c=0,
        b1_c=0,
        c1_c=0,
        a2_c=0,
        b2_c=0,
        c2_c=0,
        A3_c=0.02,
        A4_c=-0.02,
        phi3_c=0,
        phi4_c=0,
        a3_c=0,
        b3_c=0,
        c3_c=0,
        a4_c=0,
        b4_c=0,
        c4_c=0,
    )

    f1_tracked = float(f01_init)
    f2_tracked = float(f02_init)
    g1_tracked = 1.5
    g2_tracked = 1.5

    # Determine common frequency grid matching across all measurement sweeps
    sample_d = np.load(files[0], allow_pickle=True).item()
    f_sample = np.array(sample_d["f (Hz)"])
    df = float(f_sample[1] - f_sample[0])
    f_start = float(f_sample[0]) if fmin is None or fmin < f_sample[0] else float(fmin)
    f_end = float(fmax) if fmax is not None else float(f_sample[-1])
    for sample_file in [files[0], files[len(files) // 2], files[-1]]:
        f_check = np.load(sample_file, allow_pickle=True).item()["f (Hz)"]
        f_end = min(f_end, float(f_check[-1]))
    f_common = np.arange(f_start, f_end + 1e-6, df)

    T_min = float(np.min(Ts_all))
    bin_indices = np.floor((Ts_all - T_min) / bin_size).astype(int)
    unique_bins, first_indices = np.unique(bin_indices, return_index=True)
    order = np.argsort(first_indices)
    ordered_bins = unique_bins[order]

    batches = []
    for b in ordered_bins:
        idx = np.where(bin_indices == b)[0]
        batches.append([files[i] for i in idx])

    label = desc or f"Joint fitting {Path(confinement).name if isinstance(confinement, (str, Path)) else 'confinement'}"
    pbar = tqdm(batches, desc=label, unit="bin", disable=not progress)

    force_single_peak = False

    for batch_files in pbar:
        xdir_xs = np.zeros_like(f_common)
        xdir_ys = np.zeros_like(f_common)
        ydir_xs = np.zeros_like(f_common)
        ydir_ys = np.zeros_like(f_common)
        xcr_xs = np.zeros_like(f_common)
        xcr_ys = np.zeros_like(f_common)
        ycr_xs = np.zeros_like(f_common)
        ycr_ys = np.zeros_like(f_common)
        Tss = 0.0
        Pss = 0.0

        for file in batch_files:
            d = np.load(file, allow_pickle=True).item()
            f_raw = np.array(d["f (Hz)"])

            if len(f_raw) == len(f_common) and f_raw[0] == f_common[0] and f_raw[-1] == f_common[-1]:
                xdir_xs += d["xdir_x (V)"]
                xdir_ys += d["xdir_y (V)"]
                ydir_xs += d["ydir_x (V)"]
                ydir_ys += d["ydir_y (V)"]
                xcr_xs += d["xcross_x (V)"]
                xcr_ys += d["xcross_y (V)"]
                ycr_xs += d["ycross_x (V)"]
                ycr_ys += d["ycross_y (V)"]
            else:
                xdir_xs += np.interp(f_common, f_raw, np.array(d["xdir_x (V)"]))
                xdir_ys += np.interp(f_common, f_raw, np.array(d["xdir_y (V)"]))
                ydir_xs += np.interp(f_common, f_raw, np.array(d["ydir_x (V)"]))
                ydir_ys += np.interp(f_common, f_raw, np.array(d["ydir_y (V)"]))
                xcr_xs += np.interp(f_common, f_raw, np.array(d["xcross_x (V)"]))
                xcr_ys += np.interp(f_common, f_raw, np.array(d["xcross_y (V)"]))
                ycr_xs += np.interp(f_common, f_raw, np.array(d["ycross_x (V)"]))
                ycr_ys += np.interp(f_common, f_raw, np.array(d["ycross_y (V)"]))

            T_val = extract_temperature(d, temp_source=temp_source)
            P_val = float(d["pressure (Torr)"])
            Tss += T_val
            Pss += P_val

        M = len(batch_files)
        xdir_x = xdir_xs / M
        xdir_y = xdir_ys / M
        ydir_x = ydir_xs / M
        ydir_y = ydir_ys / M
        xcross_x = xcr_xs / M
        xcross_y = xcr_ys / M
        ycross_x = ycr_xs / M
        ycross_y = ycr_ys / M
        T_mean = Tss / M
        P_mean = Pss / M

        f_sub = f_common
        Xd = (xdir_x + 1j * xdir_y) * 0.1
        Yd = (ydir_x + 1j * ydir_y) * 0.1
        Xc = xcross_x + 1j * xcross_y
        Yc = ycross_x + 1j * ycross_y

        # 1. Fit double Lorentzian model
        res_double = model_double.fit((Xd, Yd, Xc, Yc), p_double, f=f_sub)
        p_d = res_double.params.copy()
        if p_d["f01"].value > p_d["f02"].value:
            for p1, p2 in [
                ("f01", "f02"),
                ("gamma1", "gamma2"),
                ("A1_d", "A2_d"),
                ("A3_d", "A4_d"),
                ("phi1_d", "phi2_d"),
                ("phi3_d", "phi4_d"),
                ("A1_c", "A2_c"),
                ("A3_c", "A4_c"),
                ("phi1_c", "phi2_c"),
                ("phi3_c", "phi4_c"),
            ]:
                p_d[p1].value, p_d[p2].value = p_d[p2].value, p_d[p1].value

        f1_d = p_d["f01"].value
        g1_d = p_d["gamma1"].value

        # Select candidate for single Lorentzian initial guess:
        # Pick mode from res_double closest to f1_tracked, falling back to f1_tracked
        cands = [
            (
                p_d["f01"].value,
                p_d["gamma1"].value,
                p_d["A1_d"].value,
                p_d["phi1_d"].value,
                p_d["A1_c"].value,
                p_d["phi1_c"].value,
            ),
            (
                p_d["f02"].value,
                p_d["gamma2"].value,
                p_d["A2_d"].value,
                p_d["phi2_d"].value,
                p_d["A2_c"].value,
                p_d["phi2_c"].value,
            ),
        ]
        valid_cands = [c for c in cands if (fmin < c[0] <= fmax and c[1] > 0.1)]
        if valid_cands:
            best_c = min(valid_cands, key=lambda c: abs(c[0] - f1_tracked))
            f1_guess, g1_guess, a1_d_guess, phi1_d_guess, a1_c_guess, phi1_c_guess = best_c
        else:
            f1_guess = f1_tracked
            g1_guess = g1_tracked
            a1_d_guess = p_d["A1_d"].value
            phi1_d_guess = p_d["phi1_d"].value
            a1_c_guess = p_d["A1_c"].value
            phi1_c_guess = p_d["phi1_c"].value

        # 2. Fit single Lorentzian model
        p_single = model_single.make_params(
            f01=dict(value=f1_guess, min=fmin, max=fmax),
            gamma1=dict(value=g1_guess, min=0.1, max=500.0),
            A1_d=a1_d_guess,
            phi1_d=phi1_d_guess,
            a1_d=p_d["a1_d"].value,
            b1_d=p_d["b1_d"].value,
            c1_d=p_d["c1_d"].value,
            a2_d=p_d["a2_d"].value,
            b2_d=p_d["b2_d"].value,
            c2_d=p_d["c2_d"].value,
            A3_d=p_d["A3_d"].value,
            phi3_d=p_d["phi3_d"].value,
            a3_d=p_d["a3_d"].value,
            b3_d=p_d["b3_d"].value,
            c3_d=p_d["c3_d"].value,
            a4_d=p_d["a4_d"].value,
            b4_d=p_d["b4_d"].value,
            c4_d=p_d["c4_d"].value,
            A1_c=a1_c_guess,
            phi1_c=phi1_c_guess,
            a1_c=p_d["a1_c"].value,
            b1_c=p_d["b1_c"].value,
            c1_c=p_d["c1_c"].value,
            a2_c=p_d["a2_c"].value,
            b2_c=p_d["b2_c"].value,
            c2_c=p_d["c2_c"].value,
            A3_c=p_d["A3_c"].value,
            phi3_c=p_d["phi3_c"].value,
            a3_c=p_d["a3_c"].value,
            b3_c=p_d["b3_c"].value,
            c3_c=p_d["c3_c"].value,
            a4_c=p_d["a4_c"].value,
            b4_c=p_d["b4_c"].value,
            c4_c=p_d["c4_c"].value,
        )
        res_single = model_single.fit((Xd, Yd, Xc, Yc), p_single, f=f_sub)

        # 3. Mode selection
        if force_single_peak:
            n_modes = 1
            best_res = res_single
        else:
            n_modes, best_res = evaluate_mode_selection(
                res_double,
                res_single,
                fmax=fmax,
                fmin=fmin,
                bic_threshold=bic_threshold,
                q_min=q_min,
                check_rayleigh=check_rayleigh,
            )
            if ascending and non_reentrant and n_modes == 1:
                force_single_peak = True

        if n_modes == 2:
            f1 = min(p_d["f01"].value, p_d["f02"].value)
            f2 = max(p_d["f01"].value, p_d["f02"].value)
            if p_d["f01"].value > p_d["f02"].value:
                g1 = p_d["gamma2"].value
                g2 = p_d["gamma1"].value
            else:
                g1 = p_d["gamma1"].value
                g2 = p_d["gamma2"].value
            q1 = f1 / max(1e-3, g1)
            q2 = f2 / max(1e-3, g2)
            f1_tracked = f1
            f2_tracked = f2
            g1_tracked = g1
            g2_tracked = g2
            p_double = p_d.copy()
        else:
            f1 = res_single.params["f01"].value
            g1 = res_single.params["gamma1"].value
            q1 = f1 / max(1e-3, g1)
            if q1 < 1.0 or f1 <= fmin or f1 > fmax:
                # Overdamped / dissolved into baseline above critical temperature
                f1 = np.nan
                q1 = np.nan
            else:
                f1_tracked = f1
                g1_tracked = g1
                p_double["f01"].value = f1
                p_double["gamma1"].value = g1
                if p_double["f02"].value <= f1:
                    p_double["f02"].value = f1 * 1.15
            f2 = np.nan
            q2 = np.nan

        Ts.append(T_mean)
        Ps.append(P_mean)
        f01_arr.append(f1)
        f02_arr.append(f2)
        Q1_arr.append(q1)
        Q2_arr.append(q2)

        if progress and hasattr(pbar, "set_postfix"):
            f2_str = f"{f2:.1f}" if not np.isnan(f2) else "---"
            f1_str = f"{f1:.1f}" if not np.isnan(f1) else "---"
            pbar.set_postfix(
                T=f"{T_mean:.3f}K",
                f01=f"{f1_str}Hz",
                f02=f"{f2_str}Hz",
                modes=f"{n_modes}M",
            )

    if progress and hasattr(pbar, "close"):
        pbar.close()

    f01_np = np.array(f01_arr)
    f02_np = np.array(f02_arr)
    Q1_np = np.array(Q1_arr)
    Q2_np = np.array(Q2_arr)

    return FitResult(
        T=np.array(Ts),
        P=np.array(Ps),
        f01_dir=f01_np,
        f02_dir=f02_np,
        f01_cr=f01_np.copy(),
        f02_cr=f02_np.copy(),
        Q1_dir=Q1_np,
        Q2_dir=Q2_np,
        Q1_cr=Q1_np.copy(),
        Q2_cr=Q2_np.copy(),
    )

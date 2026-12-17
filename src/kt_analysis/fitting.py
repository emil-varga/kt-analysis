"""
Resonance fitting and temperature calibration for kt-analysis.

Includes:
- Thermometer resistance calibrations T(R), R(T) and SVP pressure calibrations P(T), T(P).
- Joint 4-channel complex Lorentzian response models with 2nd-order polynomial background.
- Temperature-binned sweep averaging, BIC mode selection, and unified channel fitting.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from warnings import warn

import matplotlib.pyplot as plt
import numpy as np
from lmfit import Model
from tqdm import tqdm

from kt_analysis.config import (
    CHANNEL_NAMES,
    CHANNELS,
    get_processed_data_path,
    get_raw_data_path,
    get_reference_data_path,
    load_npy_dict,
    normalize_channel,
)

# --- Temperature & pressure calibrations ---

_T_TO_R_COEFFS = (-0.37775526, 0.78216594, -0.27579828, -1.31237828, 9.57037999)
_R_TO_T_COEFFS = (-5.59225577e-02, 1.92573982e00, -2.46429907e01, 1.37877209e02, -2.81335699e02)
_PA_PER_TORR = 101325.0 / 760.0
_SVP_TABLE: tuple[np.ndarray, np.ndarray] | None = None

_TEMP_SOURCE_MAP = {
    "recalibrated": "recalibrated",
    "resistance": "recalibrated",
    "readout": "readout",
    "raw": "readout",
    "thermometer": "readout",
    "pressure": "pressure",
    "svp": "pressure",
}

_SIGNAL_KEYS = (
    "xdir_x (V)",
    "xdir_y (V)",
    "ydir_x (V)",
    "ydir_y (V)",
    "xcross_x (V)",
    "xcross_y (V)",
    "ycross_x (V)",
    "ycross_y (V)",
)

_BG_PREFIXES = ("a1", "b1", "c1", "a2", "b2", "c2", "a3", "b3", "c3", "a4", "b4", "c4")


def TtoR(T: float | np.ndarray) -> float | np.ndarray:
    """Convert temperature (K) to thermometer resistance (Ohm)."""
    return np.exp(np.polyval(_T_TO_R_COEFFS, np.log(T)))


def RtoT(R: float | np.ndarray) -> float | np.ndarray:
    """Convert thermometer resistance (Ohm) to temperature (K)."""
    return np.exp(np.polyval(_R_TO_T_COEFFS, np.log(R)))


def load_svp_data() -> tuple[np.ndarray, np.ndarray]:
    """Load saturated vapour pressure reference table (T in K, P in Pa)."""
    global _SVP_TABLE
    if _SVP_TABLE is None:
        path = get_reference_data_path("Saturdated_vapour_pressure.txt")
        if not path.exists():
            raise FileNotFoundError(
                f"Saturated vapour pressure table not found at {path}. "
                "Provide data/reference/Saturdated_vapour_pressure.txt first."
            )
        data = np.loadtxt(path)
        _SVP_TABLE = (data[:, 0], data[:, 1])
    return _SVP_TABLE


def PtoT(P_torr: float | np.ndarray) -> float | np.ndarray:
    """Convert saturated vapour pressure (Torr) to temperature (K)."""
    T_table, P_table = load_svp_data()
    T = np.interp(np.asarray(P_torr) * _PA_PER_TORR, P_table, T_table)
    return float(T) if np.ndim(P_torr) == 0 else T


def TtoP(T: float | np.ndarray) -> float | np.ndarray:
    """Convert temperature (K) to saturated vapour pressure (Torr)."""
    T_table, P_table = load_svp_data()
    P_torr = np.interp(np.asarray(T), T_table, P_table) / _PA_PER_TORR
    return float(P_torr) if np.ndim(T) == 0 else P_torr


def _resolve_temp_source(temp_source: str, recalT: bool | None) -> str:
    src = _TEMP_SOURCE_MAP.get(temp_source.lower().strip())
    if src is None:
        raise ValueError(
            f"Unknown temp_source={temp_source!r}. Use 'recalibrated', 'readout', or 'pressure'."
        )
    if recalT is not None:
        if not recalT and src == "recalibrated":
            return "readout"
        if recalT and src == "readout":
            return "recalibrated"
    return src


def extract_temperature(d: dict[str, Any], temp_source: str = "recalibrated") -> float:
    """Extract temperature (K) from a raw sweep dictionary."""
    src = _resolve_temp_source(temp_source, None)
    if src == "recalibrated":
        R = d["TTRG_B (ohm)"]
        if R <= 0:
            raise ValueError(f"Thermometer resistance must be positive, got {R}")
        return float(RtoT(R))
    if src == "readout":
        return float(d["TTRG_B (K)"])
    return float(PtoT(d["pressure (Torr)"]))


# --- Complex Lorentzian response models ---


def lorentzFit_nobg(f, f0, A, gamma, phi):
    """Single complex Lorentzian response without background."""
    return f0 * A * gamma / (f0**2 - f**2 + 1j * f * gamma) * np.exp(1j * phi)


def _poly_bg(f, a1, b1, c1, a2, b2, c2):
    return (a1 * f**2 + b1 * f + c1) * 1j + (a2 * f**2 + b2 * f + c2)


def joint_double_lorentzFit_bg(
    f,
    f01, f02, gamma1, gamma2,
    A1_d, A2_d, phi1_d, phi2_d, A3_d, A4_d, phi3_d, phi4_d,
    a1_d, b1_d, c1_d, a2_d, b2_d, c2_d, a3_d, b3_d, c3_d, a4_d, b4_d, c4_d,
    A1_c, A2_c, phi1_c, phi2_c, A3_c, A4_c, phi3_c, phi4_c,
    a1_c, b1_c, c1_c, a2_c, b2_c, c2_c, a3_c, b3_c, c3_c, a4_c, b4_c, c4_c,
):
    """Joint 4-channel double-Lorentzian model for Direct (X, Y) and Cross (X, Y)."""
    Xd = lorentzFit_nobg(f, f01, A1_d, gamma1, phi1_d) + lorentzFit_nobg(f, f02, A2_d, gamma2, phi2_d) + _poly_bg(f, a1_d, b1_d, c1_d, a2_d, b2_d, c2_d)
    Yd = lorentzFit_nobg(f, f01, A3_d, gamma1, phi3_d) + lorentzFit_nobg(f, f02, A4_d, gamma2, phi4_d) + _poly_bg(f, a3_d, b3_d, c3_d, a4_d, b4_d, c4_d)
    Xc = lorentzFit_nobg(f, f01, A1_c, gamma1, phi1_c) + lorentzFit_nobg(f, f02, A2_c, gamma2, phi2_c) + _poly_bg(f, a1_c, b1_c, c1_c, a2_c, b2_c, c2_c)
    Yc = lorentzFit_nobg(f, f01, A3_c, gamma1, phi3_c) + lorentzFit_nobg(f, f02, A4_c, gamma2, phi4_c) + _poly_bg(f, a3_c, b3_c, c3_c, a4_c, b4_c, c4_c)
    return Xd * 0.1, Yd * 0.1, Xc, Yc


def joint_single_lorentzFit_bg(
    f,
    f01, gamma1,
    A1_d, phi1_d, A3_d, phi3_d,
    a1_d, b1_d, c1_d, a2_d, b2_d, c2_d, a3_d, b3_d, c3_d, a4_d, b4_d, c4_d,
    A1_c, phi1_c, A3_c, phi3_c,
    a1_c, b1_c, c1_c, a2_c, b2_c, c2_c, a3_c, b3_c, c3_c, a4_c, b4_c, c4_c,
):
    """Joint 4-channel single-Lorentzian model for Direct (X, Y) and Cross (X, Y)."""
    Xd = lorentzFit_nobg(f, f01, A1_d, gamma1, phi1_d) + _poly_bg(f, a1_d, b1_d, c1_d, a2_d, b2_d, c2_d)
    Yd = lorentzFit_nobg(f, f01, A3_d, gamma1, phi3_d) + _poly_bg(f, a3_d, b3_d, c3_d, a4_d, b4_d, c4_d)
    Xc = lorentzFit_nobg(f, f01, A1_c, gamma1, phi1_c) + _poly_bg(f, a1_c, b1_c, c1_c, a2_c, b2_c, c2_c)
    Yc = lorentzFit_nobg(f, f01, A3_c, gamma1, phi3_c) + _poly_bg(f, a3_c, b3_c, c3_c, a4_c, b4_c, c4_c)
    return Xd * 0.1, Yd * 0.1, Xc, Yc


# --- Results container ---


@dataclass
class FitResult:
    """Container for fitted resonance frequencies, Q-factors, temperatures, and pressures."""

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

    _FIELD_KEYS = (
        ("T", "T (K)"),
        ("P", "pressure (Torr)"),
        ("f01_dir", "f01_dir (Hz)"),
        ("f02_dir", "f02_dir (Hz)"),
        ("f01_cr", "f01_cr (Hz)"),
        ("f02_cr", "f02_cr (Hz)"),
        ("Q1_dir", "Q1_dir"),
        ("Q2_dir", "Q2_dir"),
        ("Q1_cr", "Q1_cr"),
        ("Q2_cr", "Q2_cr"),
    )

    def __len__(self) -> int:
        return len(self.T)

    def __repr__(self) -> str:
        n = len(self.T)
        t_range = f"[{self.T.min():.3f}K, {self.T.max():.3f}K]" if n > 0 else "[N/A]"
        return f"FitResult(points={n}, T_range={t_range})"

    def __iter__(self):
        for field, _ in self._FIELD_KEYS:
            yield getattr(self, field)

    def __getitem__(self, item: int | slice | np.ndarray | str) -> Any:
        if isinstance(item, str):
            if hasattr(self, item):
                return getattr(self, item)
            d = self.to_dict(include_pressure=True)
            if item in d:
                return d[item]
            raise KeyError(f"Key {item!r} not found in FitResult")
        return FitResult(**{f: np.atleast_1d(getattr(self, f)[item]) for f, _ in self._FIELD_KEYS})

    @classmethod
    def concat(cls, results: Sequence[FitResult]) -> FitResult:
        res_list = list(results)
        if not res_list:
            raise ValueError("Cannot concatenate empty sequence of FitResult objects")
        return cls(**{f: np.concatenate([getattr(r, f) for r in res_list]) for f, _ in cls._FIELD_KEYS})

    def to_dict(self, include_pressure: bool = True) -> dict[str, np.ndarray]:
        d = {key: getattr(self, field) for field, key in self._FIELD_KEYS if field != "P" or include_pressure}
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FitResult:
        return cls(**{field: np.asarray(d[key]) for field, key in cls._FIELD_KEYS})

    def save(self, path: str | Path, include_pressure: bool = True) -> None:
        np.save(path, [self.to_dict(include_pressure=include_pressure)])

    @classmethod
    def load(cls, path: str | Path) -> FitResult:
        return cls.from_dict(load_npy_dict(path))


# --- Mode selection & sweep processing ---


def evaluate_mode_selection(
    res_double: Any,
    res_single: Any,
    fmax: float = 2000.0,
    fmin: float = 10.0,
    bic_threshold: float = -10.0,
    q_min: float = 1.0,
    check_rayleigh: bool = False,
    check_separation: bool = False,
) -> tuple[int, Any]:
    """Select double-peak (2) vs single-peak (1) fit via BIC and physical validity bounds."""
    if res_double is None:
        return 1, res_single

    f1, f2 = res_double.params["f01"].value, res_double.params["f02"].value
    g1, g2 = res_double.params["gamma1"].value, res_double.params["gamma2"].value
    if f1 > f2:
        warn("Incorrectly ordered frequencies in double-Lorentzian fit; swapping f01 and f02.")
        f1, f2, g1, g2 = f2, f1, g2, g1

    in_bounds = (fmin <= f1 <= fmax) and (fmin <= f2 <= fmax)
    positive_lw = (g1 > 0.1) and (g2 > 0.1)
    underdamped = (f1 / max(1e-3, g1) >= q_min) and (f2 / max(1e-3, g2) >= q_min)
    separated = (abs(f2 - f1) > 2.0) if check_separation else True
    rayleigh_ok = (abs(f2 - f1) >= 0.5 * (g1 + g2)) if check_rayleigh else True
    supported = (res_double.bic - res_single.bic) <= bic_threshold

    if in_bounds and positive_lw and underdamped and separated and rayleigh_ok and supported:
        return 2, res_double
    return 1, res_single


def discover_and_sort_sweeps(
    confinement_or_paths: str | Path | Sequence[str | Path],
    temp_source: str = "recalibrated",
    recalT: bool | None = None,
    ascending: bool = True,
) -> tuple[list[Path], np.ndarray]:
    """Discover all .npy sweep files and sort them monotonically by extracted temperature."""
    src = _resolve_temp_source(temp_source, recalT)
    items = [confinement_or_paths] if isinstance(confinement_or_paths, (str, Path)) else list(confinement_or_paths)

    files: list[Path] = []
    for item in items:
        p = Path(item)
        if not p.exists():
            p = get_raw_data_path(str(item))
        files.extend(sorted(p.rglob("*.npy")) if p.is_dir() else [p])

    if not files:
        raise FileNotFoundError(f"No .npy files found for {confinement_or_paths}")

    t_files = [
        (extract_temperature(load_npy_dict(f), temp_source=src), f)
        for f in set(files)
    ]
    t_files.sort(key=lambda x: x[0], reverse=not ascending)
    return [f for _, f in t_files], np.array([t for t, _ in t_files])


def _make_initial_double_params(model: Model, f01_init: float, f02_init: float, fmin: float, fmax: float):
    kwargs: dict[str, Any] = {
        "f01": {"value": f01_init, "min": fmin, "max": fmax},
        "f02": {"value": f02_init, "min": fmin, "max": fmax},
        "gamma1": {"value": 1.5, "min": 0.1, "max": 500.0},
        "gamma2": {"value": 1.5, "min": 0.1, "max": 500.0},
        "A1_d": 0.01, "A2_d": 0.01, "A3_d": 0.01, "A4_d": 0.01,
        "A1_c": 0.03, "A2_c": 0.03, "A3_c": 0.02, "A4_c": -0.02,
        "phi1_d": 0, "phi2_d": 0, "phi3_d": 0, "phi4_d": 0,
        "phi1_c": 0, "phi2_c": 0, "phi3_c": 0, "phi4_c": 0,
    }
    for suffix in ("_d", "_c"):
        for bg in _BG_PREFIXES:
            kwargs[f"{bg}{suffix}"] = 0
    return model.make_params(**kwargs)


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
    Bin raw lock-in sweeps in temperature, average spectra per bin, and fit joint
    Direct-Cross double/single Lorentzian resonances with BIC mode selection.
    """
    src = _resolve_temp_source(temp_source, recalT)
    if bin_size <= 0:
        raise ValueError(f"bin_size must be positive, got {bin_size}")

    files, Ts_all = discover_and_sort_sweeps(confinement, temp_source=src, ascending=ascending)
    model_double = Model(joint_double_lorentzFit_bg, independent_vars=["f"])
    model_single = Model(joint_single_lorentzFit_bg, independent_vars=["f"])

    if f01_init > f02_init:
        f01_init, f02_init = f02_init, f01_init

    p_double = _make_initial_double_params(model_double, f01_init, f02_init, fmin, fmax)
    f1_tracked, g1_tracked = float(f01_init), 1.5

    # Build common frequency grid spanning all sweeps
    f_sample = np.asarray(load_npy_dict(files[0])["f (Hz)"])
    df = float(f_sample[1] - f_sample[0])
    f_start = float(f_sample[0]) if (fmin is None or fmin < f_sample[0]) else float(fmin)
    f_end = float(fmax) if fmax is not None else float(f_sample[-1])
    for sample_file in (files[0], files[len(files) // 2], files[-1]):
        f_end = min(f_end, float(load_npy_dict(sample_file)["f (Hz)"][-1]))
    f_common = np.arange(f_start, f_end + 1e-6, df)

    # Group files into temperature bins preserving traversal order
    bin_indices = np.floor((Ts_all - float(np.min(Ts_all))) / bin_size).astype(int)
    unique_bins, first_idx = np.unique(bin_indices, return_index=True)
    batches = [[files[i] for i in np.where(bin_indices == b)[0]] for b in unique_bins[np.argsort(first_idx)]]

    label = desc or f"Joint fitting {Path(confinement).name if isinstance(confinement, (str, Path)) else 'confinement'}"
    pbar = tqdm(batches, desc=label, unit="bin", disable=not progress)

    Ts, Ps, f01_arr, f02_arr, Q1_arr, Q2_arr = [], [], [], [], [], []
    force_single_peak = False
    swap_pairs = (
        ("f01", "f02"), ("gamma1", "gamma2"),
        ("A1_d", "A2_d"), ("A3_d", "A4_d"), ("phi1_d", "phi2_d"), ("phi3_d", "phi4_d"),
        ("A1_c", "A2_c"), ("A3_c", "A4_c"), ("phi1_c", "phi2_c"), ("phi3_c", "phi4_c"),
    )

    for batch_files in pbar:
        acc = {k: np.zeros_like(f_common) for k in _SIGNAL_KEYS}
        T_sum = P_sum = 0.0

        for file in batch_files:
            d = load_npy_dict(file)
            f_raw = np.asarray(d["f (Hz)"])
            same_grid = len(f_raw) == len(f_common) and f_raw[0] == f_common[0] and f_raw[-1] == f_common[-1]
            for k in _SIGNAL_KEYS:
                acc[k] += d[k] if same_grid else np.interp(f_common, f_raw, np.asarray(d[k]))
            T_sum += extract_temperature(d, temp_source=src)
            P_sum += float(d["pressure (Torr)"])

        M = len(batch_files)
        avg = {k: v / M for k, v in acc.items()}
        T_mean, P_mean = T_sum / M, P_sum / M

        Xd = (avg["xdir_x (V)"] + 1j * avg["xdir_y (V)"]) * 0.1
        Yd = (avg["ydir_x (V)"] + 1j * avg["ydir_y (V)"]) * 0.1
        Xc = avg["xcross_x (V)"] + 1j * avg["xcross_y (V)"]
        Yc = avg["ycross_x (V)"] + 1j * avg["ycross_y (V)"]

        # 1. Double-Lorentzian fit
        res_double = model_double.fit((Xd, Yd, Xc, Yc), p_double, f=f_common)
        p_d = res_double.params.copy()
        if p_d["f01"].value > p_d["f02"].value:
            for p1, p2 in swap_pairs:
                p_d[p1].value, p_d[p2].value = p_d[p2].value, p_d[p1].value

        # 2. Single-Lorentzian fit seeded from the mode closest to f1_tracked
        cands = [
            (p_d["f01"].value, p_d["gamma1"].value, p_d["A1_d"].value, p_d["phi1_d"].value, p_d["A1_c"].value, p_d["phi1_c"].value),
            (p_d["f02"].value, p_d["gamma2"].value, p_d["A2_d"].value, p_d["phi2_d"].value, p_d["A2_c"].value, p_d["phi2_c"].value),
        ]
        valid_cands = [c for c in cands if (fmin < c[0] <= fmax and c[1] > 0.1)]
        if valid_cands:
            f1_g, g1_g, a1d_g, p1d_g, a1c_g, p1c_g = min(valid_cands, key=lambda c: abs(c[0] - f1_tracked))
        else:
            f1_g, g1_g = f1_tracked, g1_tracked
            a1d_g, p1d_g = p_d["A1_d"].value, p_d["phi1_d"].value
            a1c_g, p1c_g = p_d["A1_c"].value, p_d["phi1_c"].value

        single_kw: dict[str, Any] = {
            "f01": {"value": f1_g, "min": fmin, "max": fmax},
            "gamma1": {"value": g1_g, "min": 0.1, "max": 500.0},
            "A1_d": a1d_g, "phi1_d": p1d_g, "A3_d": p_d["A3_d"].value, "phi3_d": p_d["phi3_d"].value,
            "A1_c": a1c_g, "phi1_c": p1c_g, "A3_c": p_d["A3_c"].value, "phi3_c": p_d["phi3_c"].value,
        }
        for suffix in ("_d", "_c"):
            for bg in _BG_PREFIXES:
                single_kw[f"{bg}{suffix}"] = p_d[f"{bg}{suffix}"].value
        res_single = model_single.fit((Xd, Yd, Xc, Yc), model_single.make_params(**single_kw), f=f_common)

        # 3. Mode selection
        if force_single_peak:
            n_modes = 1
        else:
            n_modes, _ = evaluate_mode_selection(
                res_double, res_single, fmax=fmax, fmin=fmin,
                bic_threshold=bic_threshold, q_min=q_min, check_rayleigh=check_rayleigh,
            )
            if ascending and non_reentrant and n_modes == 1:
                force_single_peak = True

        if n_modes == 2:
            f1, f2 = p_d["f01"].value, p_d["f02"].value
            g1, g2 = p_d["gamma1"].value, p_d["gamma2"].value
            q1, q2 = f1 / max(1e-3, g1), f2 / max(1e-3, g2)
            f1_tracked, g1_tracked = f1, g1
            p_double = p_d.copy()
        else:
            f1, g1 = res_single.params["f01"].value, res_single.params["gamma1"].value
            q1 = f1 / max(1e-3, g1)
            if q1 < 1.0 or f1 <= fmin or f1 > fmax:
                f1, q1 = np.nan, np.nan
            else:
                f1_tracked, g1_tracked = f1, g1
                p_double["f01"].value = f1
                p_double["gamma1"].value = g1
                if p_double["f02"].value <= f1:
                    p_double["f02"].value = f1 * 1.15
            f2, q2 = np.nan, np.nan

        Ts.append(T_mean)
        Ps.append(P_mean)
        f01_arr.append(f1)
        f02_arr.append(f2)
        Q1_arr.append(q1)
        Q2_arr.append(q2)

        if progress and hasattr(pbar, "set_postfix"):
            pbar.set_postfix(
                T=f"{T_mean:.3f}K",
                f01=f"{f1:.1f}Hz" if np.isfinite(f1) else "---",
                f02=f"{f2:.1f}Hz" if np.isfinite(f2) else "---",
                modes=f"{n_modes}M",
            )

    f01_np, f02_np = np.array(f01_arr), np.array(f02_arr)
    Q1_np, Q2_np = np.array(Q1_arr), np.array(Q2_arr)
    return FitResult(
        T=np.array(Ts), P=np.array(Ps),
        f01_dir=f01_np, f02_dir=f02_np, f01_cr=f01_np.copy(), f02_cr=f02_np.copy(),
        Q1_dir=Q1_np, Q2_dir=Q2_np, Q1_cr=Q1_np.copy(), Q2_cr=Q2_np.copy(),
    )


def run_channel_fit(channel: str, save: bool = False, show_plots: bool = False) -> dict[str, np.ndarray]:
    """Run unified cooldown resonance fitting for an explicit nanochannel ('10nm', '15nm', or '20nm')."""
    ch = normalize_channel(channel)
    cfg = CHANNELS[ch]
    result = process_confinement(
        cfg["folder"],
        f01_init=cfg["f01_init"],
        f02_init=cfg["f02_init"],
        fmax=cfg["fmax"],
        temp_source="recalibrated",
        ascending=True,
        desc=f"{ch} cooldown (joint)",
    )

    if save:
        out_file = get_processed_data_path(cfg["default_fit"])
        result.save(out_file)
        print(f"Saved fitted data to: {out_file}")

    if show_plots:
        fig_f, ax_f = plt.subplots(2, 1, sharex=True, sharey=True)
        fig_q, ax_q = plt.subplots(2, 1, sharex=True, sharey=True)
        for ax, (f1, f2, title) in zip(ax_f, ((result.f01_dir, result.f02_dir, "Direct"), (result.f01_cr, result.f02_cr, "Cross"))):
            ax.plot(result.T, f1, "bo", ms=2, label="$f_0$")
            ax.plot(result.T, f2, "ro", ms=2, label="$f_1$")
            ax.set_title(title)
            ax.set_ylabel("Frequency (Hz)")
            ax.legend(loc="upper right", framealpha=0.5, fontsize=7)
        for ax, (q1, q2, title) in zip(ax_q, ((result.Q1_dir, result.Q2_dir, "Direct"), (result.Q1_cr, result.Q2_cr, "Cross"))):
            ax.plot(result.T, 1 / q1, "bo", ms=2, label="$1/Q_1$")
            ax.plot(result.T, 1 / q2, "ro", ms=2, label="$1/Q_2$")
            ax.set_title(title)
            ax.set_ylabel("1/Q")
            ax.legend(loc="upper right", framealpha=0.5, fontsize=7)
        ax_f[1].set_xlabel("T (K)")
        ax_q[1].set_xlabel("T (K)")
        plt.show()

    return result.to_dict()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit acoustic resonances for nanochannel cooldown sweeps.")
    parser.add_argument("--channel", choices=[*CHANNEL_NAMES, "all"], required=True)
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    targets = CHANNEL_NAMES if args.channel == "all" else (args.channel,)
    for ch in targets:
        run_channel_fit(ch, save=not args.no_save, show_plots=args.show)

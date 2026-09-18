"""
Resonance fitting and temperature calibration for kt-analysis.

Includes:
- Thermometer calibration curves T(R) and R(T) from SVP calibration.
- Complex single and double Lorentzian response models with polynomial background.
- Batch processing of raw lock-in measurement sweeps from KT_data/.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from glob import glob
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np

try:
    from lmfit import Model, Parameters
except ImportError:
    Model = None
    Parameters = None

try:
    from tqdm import tqdm
except ImportError:

    def tqdm(iterable, *args, **kwargs):
        return iterable


from kt_analysis.config import get_figure_path, get_raw_data_path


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

    def to_dict(self, include_pressure: bool = False) -> dict[str, np.ndarray]:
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
        T = np.asarray(d.get("T (K)", d.get("T", [])))
        P = np.asarray(d.get("pressure (Torr)", d.get("P", np.zeros_like(T))))
        return cls(
            T=T,
            P=P,
            f01_dir=np.asarray(d.get("f01_dir (Hz)", d.get("f01_dir", []))),
            f02_dir=np.asarray(d.get("f02_dir (Hz)", d.get("f02_dir", []))),
            f01_cr=np.asarray(d.get("f01_cr (Hz)", d.get("f01_cr", []))),
            f02_cr=np.asarray(d.get("f02_cr (Hz)", d.get("f02_cr", []))),
            Q1_dir=np.asarray(d.get("Q1_dir", [])),
            Q2_dir=np.asarray(d.get("Q2_dir", [])),
            Q1_cr=np.asarray(d.get("Q1_cr", [])),
            Q2_cr=np.asarray(d.get("Q2_cr", [])),
        )

    def save(self, path: str | Path, include_pressure: bool = False) -> None:
        """Save results dictionary to a .npy file."""
        np.save(path, self.to_dict(include_pressure=include_pressure))

    @classmethod
    def load(cls, path: str | Path) -> FitResult:
        """Load a FitResult from a processed .npy file."""
        d = np.load(path, allow_pickle=True).item()
        return cls.from_dict(d)


# Alias for convenience
FitResults = FitResult


# --- Batch processing of raw lock-in measurements ---


def process(
    folder: str | Path,
    bot: int | None,
    top: int | None,
    f01_dir: float,
    f02_dir: float,
    f01_cr: float,
    f02_cr: float,
    N: int = 1,
    fcut: float | None = None,
    reverse: bool = False,
    dir_single: bool = False,
    fit_cross: bool = True,
    recalT: bool = False,
    show_plots: bool = False,
    desc: str | None = None,
    progress: bool = True,
) -> FitResult:
    """
    Process raw lock-in measurement sweeps from a folder.

    Parameters
    ----------
    folder : str or Path
        Path to folder containing raw .npy measurement files.
    bot : int or None
        Start index of file slice.
    top : int or None
        End index of file slice.
    f01_dir, f02_dir, f01_cr, f02_cr : float
        Initial estimates of resonance frequencies for direct and cross modes.
    N : int
        Number of sweeps to average together.
    fcut : float or None
        Frequency cutoff filter.
    reverse : bool
        Whether to process files in reverse chronological order.
    dir_single : bool
        If True, fit single Lorentzian to direct mode instead of double.
    fit_cross : bool
        Whether to fit cross mode.
    recalT : bool
        Whether to recalculate temperature from resistance using RtoT().
    show_plots : bool
        Whether to display diagnostic fitting plots.
    desc : str or None
        Description for the progress bar.
    progress : bool
        Whether to display a progress bar (using tqdm).

    Returns
    -------
    FitResult
        Structured results containing fitted resonance frequencies, quality
        factors, temperatures, and pressures across sweeps.
    """
    if Model is None or Parameters is None:
        raise ImportError(
            "The 'lmfit' package is required for resonance fitting. "
            "Please install it using 'uv add lmfit' or 'pip install lmfit'."
        )

    folder_path = Path(folder)
    if not folder_path.exists():
        folder_path = get_raw_data_path(str(folder))

    files = sorted(glob(os.path.join(str(folder_path), "*.npy")))
    if not files:
        raise FileNotFoundError(f"No .npy files found in {folder_path}")

    files = files[bot:top]
    if reverse:
        files = files[::-1]

    if show_plots:
        fig1, ax1 = plt.subplots(3, 2)
        fig2, ax2 = plt.subplots(3, 2)
    else:
        fig1 = fig2 = ax1 = ax2 = None

    Ts = []
    Ps = []
    f01_dirs = []
    f02_dirs = []
    f01_crs = []
    f02_crs = []
    Q1_dirs = []
    Q2_dirs = []
    Q1_crs = []
    Q2_crs = []

    xdir_xs = 0.0
    xdir_ys = 0.0
    ydir_xs = 0.0
    ydir_ys = 0.0
    xcr_xs = 0.0
    xcr_ys = 0.0
    ycr_xs = 0.0
    ycr_ys = 0.0
    Tss = 0.0
    Pss = 0.0

    par_dir = None
    par_cr = None

    model = Model(double_lorentzFit_bg, independent_vars=["f"])

    num = 1
    num_fit = 0
    total_fits = len(files) // N

    pbar = tqdm(
        files,
        desc=desc or f"Fitting {folder_path.name}",
        unit="sweep",
        disable=not progress,
    )

    for cal, file in enumerate(pbar):
        d = np.load(file, allow_pickle=True).item()
        f_arr = np.array(d["f (Hz)"])

        if fcut is not None:
            mask = f_arr <= fcut
        else:
            mask = np.ones(len(f_arr), dtype=bool)

        xdir_x = np.array(d["xdir_x (V)"])[mask]
        xdir_y = np.array(d["xdir_y (V)"])[mask]
        ydir_x = np.array(d["ydir_x (V)"])[mask]
        ydir_y = np.array(d["ydir_y (V)"])[mask]
        xcross_x = np.array(d["xcross_x (V)"])[mask]
        xcross_y = np.array(d["xcross_y (V)"])[mask]
        ycross_x = np.array(d["ycross_x (V)"])[mask]
        ycross_y = np.array(d["ycross_y (V)"])[mask]

        R = d.get("TTRG_B (ohm)", 0.0)
        T = d.get("TTRG_B (K)", 0.0)
        P = d.get("pressure (Torr)", 0.0)

        if recalT and R > 0:
            T = RtoT(R)

        xdir_xs += xdir_x
        xdir_ys += xdir_y
        ydir_xs += ydir_x
        ydir_ys += ydir_y
        xcr_xs += xcross_x
        xcr_ys += xcross_y
        ycr_xs += ycross_x
        ycr_ys += ycross_y
        Tss += T
        Pss += P

        if num % N == 0:
            xdir_x = xdir_xs / N
            xdir_y = xdir_ys / N
            ydir_x = ydir_xs / N
            ydir_y = ydir_ys / N
            xcross_x = xcr_xs / N
            xcross_y = xcr_ys / N
            ycross_x = ycr_xs / N
            ycross_y = ycr_ys / N
            T = Tss / N
            P = Pss / N

            xdir_xs = xdir_ys = ydir_xs = ydir_ys = 0.0
            xcr_xs = xcr_ys = ycr_xs = ycr_ys = 0.0
            Tss = Pss = 0.0

            xdir_r = np.abs(xdir_x + 1j * xdir_y)
            xdir_z = xdir_x + 1j * xdir_y

            ydir_r = np.abs(ydir_x + 1j * ydir_y)
            ydir_z = ydir_x + 1j * ydir_y

            xcross_r = np.abs(xcross_x + 1j * xcross_y)
            xcross_z = xcross_x + 1j * xcross_y

            ycross_r = np.abs(ycross_x + 1j * ycross_y)
            ycross_z = ycross_x + 1j * ycross_y

            f = f_arr[mask]
            Ts.append(T)
            Ps.append(P)

            if show_plots:
                ax1[0, 0].plot(f, xdir_x, "o-", lw=1, ms=1)
                ax1[1, 0].plot(f, xdir_y, "o-", lw=1, ms=1)
                ax1[2, 0].plot(f, xdir_r, "o-", lw=1, ms=1)
                ax1[0, 1].plot(f, ydir_x, "o-", lw=1, ms=1)
                ax1[1, 1].plot(f, ydir_y, "o-", lw=1, ms=1)
                ax1[2, 1].plot(f, ydir_r, "o-", lw=1, ms=1)

                ax2[0, 0].plot(f, xcross_x, "o-", lw=1, ms=1)
                ax2[1, 0].plot(f, xcross_y, "o-", lw=1, ms=1)
                ax2[2, 0].plot(f, xcross_r, "o-", lw=1, ms=1)
                ax2[0, 1].plot(f, ycross_x, "o-", lw=1, ms=1)
                ax2[1, 1].plot(f, ycross_y, "o-", lw=1, ms=1)
                ax2[2, 1].plot(f, ycross_r, "o-", lw=1, ms=1)

            # --- Direct fitting ---
            if dir_single:
                model_dir = Model(single_lorentzFit_bg, independent_vars=["f"])
                if num_fit == 0:
                    p0 = model_dir.make_params(
                        f01=f01_dir,
                        A1=0.2,
                        A3=0.2,
                        gamma1=10,
                        phi1=0,
                        phi3=0,
                        a1=0,
                        b1=0,
                        c1=0,
                        a2=0,
                        b2=0,
                        c2=0,
                        a3=0,
                        b3=0,
                        c3=0,
                        a4=0,
                        b4=0,
                        c4=0,
                    )
                else:
                    p0 = model_dir.make_params(
                        f01=par_dir["f01"].value,
                        A1=par_dir["A1"].value,
                        A3=par_dir["A3"].value,
                        gamma1=par_dir["gamma1"].value,
                        phi1=par_dir["phi1"].value,
                        phi3=par_dir["phi3"].value,
                        a1=par_dir["a1"].value,
                        b1=par_dir["b1"].value,
                        c1=par_dir["c1"].value,
                        a2=par_dir["a2"].value,
                        b2=par_dir["b2"].value,
                        c2=par_dir["c2"].value,
                        a3=par_dir["a3"].value,
                        b3=par_dir["b3"].value,
                        c3=par_dir["c3"].value,
                        a4=par_dir["a4"].value,
                        b4=par_dir["b4"].value,
                        c4=par_dir["c4"].value,
                    )

                result = model_dir.fit((xdir_z, ydir_z), p0, f=f)
            else:
                if num_fit == 0:
                    if f01_dir > f02_dir:
                        f01_dir, f02_dir = f02_dir, f01_dir
                    p0 = model.make_params(
                        f01=f01_dir,
                        f02=f02_dir,
                        A1=0.2,
                        A2=0.2,
                        A3=0.2,
                        A4=0.2,
                        gamma1=10,
                        gamma2=10,
                        phi1=0,
                        phi2=0,
                        phi3=0,
                        phi4=0,
                        a1=0,
                        b1=0,
                        c1=0,
                        a2=0,
                        b2=0,
                        c2=0,
                        a3=0,
                        b3=0,
                        c3=0,
                        a4=0,
                        b4=0,
                        c4=0,
                    )
                else:
                    p0 = model.make_params(
                        f01=par_dir["f01"].value,
                        f02=par_dir["f02"].value,
                        A1=par_dir["A1"].value,
                        A2=par_dir["A2"].value,
                        A3=par_dir["A3"].value,
                        A4=par_dir["A4"].value,
                        gamma1=par_dir["gamma1"].value,
                        gamma2=par_dir["gamma2"].value,
                        phi1=par_dir["phi1"].value,
                        phi2=par_dir["phi2"].value,
                        phi3=par_dir["phi3"].value,
                        phi4=par_dir["phi4"].value,
                        a1=par_dir["a1"].value,
                        b1=par_dir["b1"].value,
                        c1=par_dir["c1"].value,
                        a2=par_dir["a2"].value,
                        b2=par_dir["b2"].value,
                        c2=par_dir["c2"].value,
                        a3=par_dir["a3"].value,
                        b3=par_dir["b3"].value,
                        c3=par_dir["c3"].value,
                        a4=par_dir["a4"].value,
                        b4=par_dir["b4"].value,
                        c4=par_dir["c4"].value,
                    )

                result = model.fit((xdir_z, ydir_z), p0, f=f)

            par_dir = result.params
            if not dir_single and par_dir["f01"].value > par_dir["f02"].value:
                for p1, p2 in [
                    ("f01", "f02"),
                    ("gamma1", "gamma2"),
                    ("A1", "A2"),
                    ("A3", "A4"),
                    ("phi1", "phi2"),
                    ("phi3", "phi4"),
                ]:
                    par_dir[p1].value, par_dir[p2].value = par_dir[p2].value, par_dir[p1].value

            fit_best_0 = result.best_fit[0]
            fit_best_1 = result.best_fit[1]

            if show_plots:
                ax1[0, 0].plot(f, np.real(fit_best_0), "--", c="r", lw=1)
                ax1[1, 0].plot(f, np.imag(fit_best_0), "--", c="b", lw=1)
                ax1[2, 0].plot(f, np.abs(fit_best_0), "--", c="k", lw=1)

                ax1[0, 1].plot(f, np.real(fit_best_1), "--", c="r", lw=1)
                ax1[1, 1].plot(f, np.imag(fit_best_1), "--", c="b", lw=1)
                ax1[2, 1].plot(f, np.abs(fit_best_1), "--", c="k", lw=1)

            # --- Cross fitting ---
            if fit_cross:
                if num_fit == 0:
                    if f01_cr > f02_cr:
                        f01_cr, f02_cr = f02_cr, f01_cr
                    p0_cr = model.make_params(
                        f01=f01_cr,
                        f02=f02_cr,
                        A1=0.1,
                        A2=0.1,
                        A3=0.2,
                        A4=-0.2,
                        gamma1=10,
                        gamma2=10,
                        phi1=0,
                        phi2=0,
                        phi3=0,
                        phi4=0,
                        a1=0,
                        b1=0,
                        c1=0,
                        a2=0,
                        b2=0,
                        c2=0,
                        a3=0,
                        b3=0,
                        c3=0,
                        a4=0,
                        b4=0,
                        c4=0,
                    )
                else:
                    p0_cr = model.make_params(
                        f01=par_cr["f01"].value,
                        f02=par_cr["f02"].value,
                        A1=par_cr["A1"].value,
                        A2=par_cr["A2"].value,
                        A3=par_cr["A3"].value,
                        A4=par_cr["A4"].value,
                        gamma1=par_cr["gamma1"].value,
                        gamma2=par_cr["gamma2"].value,
                        phi1=par_cr["phi1"].value,
                        phi2=par_cr["phi2"].value,
                        phi3=par_cr["phi3"].value,
                        phi4=par_cr["phi4"].value,
                        a1=par_cr["a1"].value,
                        b1=par_cr["b1"].value,
                        c1=par_cr["c1"].value,
                        a2=par_cr["a2"].value,
                        b2=par_cr["b2"].value,
                        c2=par_cr["c2"].value,
                        a3=par_cr["a3"].value,
                        b3=par_cr["b3"].value,
                        c3=par_cr["c3"].value,
                        a4=par_cr["a4"].value,
                        b4=par_cr["b4"].value,
                        c4=par_cr["c4"].value,
                    )

                result_cr = model.fit((xcross_z, ycross_z), p0_cr, f=f)
                par_cr = result_cr.params
                if par_cr["f01"].value > par_cr["f02"].value:
                    for p1, p2 in [
                        ("f01", "f02"),
                        ("gamma1", "gamma2"),
                        ("A1", "A2"),
                        ("A3", "A4"),
                        ("phi1", "phi2"),
                        ("phi3", "phi4"),
                    ]:
                        par_cr[p1].value, par_cr[p2].value = par_cr[p2].value, par_cr[p1].value
                fit_best_cr0 = result_cr.best_fit[0]
                fit_best_cr1 = result_cr.best_fit[1]

                if show_plots:
                    ax2[0, 0].plot(f, np.real(fit_best_cr0), "--", c="r", lw=1)
                    ax2[1, 0].plot(f, np.imag(fit_best_cr0), "--", c="b", lw=1)
                    ax2[2, 0].plot(f, np.abs(fit_best_cr0), "--", c="k", lw=1)

                    ax2[0, 1].plot(f, np.real(fit_best_cr1), "--", c="r", lw=1)
                    ax2[1, 1].plot(f, np.imag(fit_best_cr1), "--", c="b", lw=1)
                    ax2[2, 1].plot(f, np.abs(fit_best_cr1), "--", c="k", lw=1)

            # --- Extract frequencies and Q-factors ---
            if dir_single:
                f01_d = par_dir["f01"].value
                f02_d = 0.0
                w1_d = par_dir["gamma1"].value
                w2_d = 1.0
            else:
                f01_d = par_dir["f01"].value
                f02_d = par_dir["f02"].value
                w1_d = par_dir["gamma1"].value
                w2_d = par_dir["gamma2"].value

            if fit_cross:
                f01_c = par_cr["f01"].value
                f02_c = par_cr["f02"].value
                w1_c = par_cr["gamma1"].value
                w2_c = par_cr["gamma2"].value
            else:
                f01_c = 0.0
                f02_c = 0.0
                w1_c = 1.0
                w2_c = 1.0

            Q1_d = f01_d / w1_d
            Q2_d = f02_d / w2_d

            Q1_c = f01_c / w1_c
            Q2_c = f02_c / w2_c

            Q1_dirs.append(Q1_d)
            Q2_dirs.append(Q2_d)
            Q1_crs.append(Q1_c)
            Q2_crs.append(Q2_c)

            f01_dirs.append(f01_d)
            f02_dirs.append(f02_d)
            f01_crs.append(f01_c)
            f02_crs.append(f02_c)

            num_fit += 1

            if progress and hasattr(pbar, "set_postfix"):
                pbar.set_postfix(
                    T=f"{T:.3f}K",
                    f01=f"{f01_d:.1f}Hz",
                    Q1=f"{Q1_d:.1f}",
                    fits=f"{num_fit}/{total_fits}",
                )

        num += 1

    if progress and hasattr(pbar, "close"):
        pbar.close()

    if fig1 is not None:
        plt.close(fig1)
    if fig2 is not None:
        plt.close(fig2)

    return FitResult(
        T=np.array(Ts),
        P=np.array(Ps),
        f01_dir=np.array(f01_dirs),
        f02_dir=np.array(f02_dirs),
        f01_cr=np.array(f01_crs),
        f02_cr=np.array(f02_crs),
        Q1_dir=np.array(Q1_dirs),
        Q2_dir=np.array(Q2_dirs),
        Q1_cr=np.array(Q1_crs),
        Q2_cr=np.array(Q2_crs),
    )


# --- Data-Driven Mode Selection & Unified Confinement Processing ---


def evaluate_mode_selection(
    res_double: Any,
    res_single: Any,
    fcut: float | None = None,
    fmin: float = 10.0,
    bic_threshold: float = -10.0,
    q_min: float = 1.5,
    check_rayleigh: bool = False,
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
    fcut : float or None
        Maximum allowed frequency cutoff.
    fmin : float
        Minimum allowed frequency cutoff. Default is 10.0 Hz.
    bic_threshold : float
        Delta BIC threshold (BIC_double - BIC_single). Default is -10.0 (decisive evidence).
    q_min : float
        Minimum allowed quality factor for an acoustic resonance. Default is 1.5.
    check_rayleigh : bool
        If True, requires peak separation |f02 - f01| >= 0.5 * (gamma1 + gamma2).
        Default is False, allowing modes with differing Q-factors to overlap.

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
        f1, f2 = f2, f1
        g1, g2 = g2, g1

    f_max = fcut if fcut is not None else 2000.0

    in_bounds = (fmin <= f1 <= f_max) and (fmin <= f2 <= f_max)
    positive_linewidth = (g1 > 0.1) and (g2 > 0.1)
    q1 = f1 / max(1e-3, g1)
    q2 = f2 / max(1e-3, g2)
    underdamped = (q1 >= q_min) and (q2 >= q_min)
    separated = abs(f2 - f1) > 2.0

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
    recalT: bool = True,
    ascending: bool = True,
) -> tuple[list[Path], np.ndarray]:
    """
    Discover all .npy lock-in measurement files under a confinement or folder(s),
    extract calibrated temperatures, and sort all files monotonically by temperature.

    Parameters
    ----------
    confinement_or_paths : str, Path, or Sequence
        Confinement name (e.g. "20nm_cooldown"), directory Path, or list of files/paths.
    recalT : bool
        Whether to recalculate temperature from thermometer resistance using RtoT().
    ascending : bool
        If True, sorts from coldest to hottest (recommended for resonance tracking).

    Returns
    -------
    tuple of (sorted_files, sorted_temperatures)
    """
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

    unique_files = list(dict.fromkeys(files))

    t_files: list[tuple[float, Path]] = []
    for f in unique_files:
        d = np.load(f, allow_pickle=True).item()
        R = d.get("TTRG_B (ohm)", 0.0)
        T = RtoT(R) if (recalT and R > 0) else d.get("TTRG_B (K)", 0.0)
        t_files.append((float(T), f))

    t_files.sort(key=lambda x: x[0], reverse=not ascending)

    sorted_files = [f for t, f in t_files]
    sorted_Ts = np.array([t for t, f in t_files])

    return sorted_files, sorted_Ts


def process_confinement(
    confinement: str | Path | Sequence[str | Path],
    f01_init: float,
    f02_init: float,
    N: int = 1,
    fcut: float | None = None,
    fmin: float = 10.0,
    bic_threshold: float = -10.0,
    q_min: float = 1.5,
    check_rayleigh: bool = False,
    recalT: bool = True,
    ascending: bool = True,
    desc: str | None = None,
    progress: bool = True,
) -> FitResult:
    """
    Unified processing of nanochannel cooldown sweeps using joint Direct-Cross
    Lorentzian response fitting and automated data-driven mode selection.

    Combines all measurement sweeps across subfolders for a confinement,
    sorts them monotonically by calibrated temperature, averages blocks of N
    sweeps, and tracks resonance modes continuously.

    Parameters
    ----------
    confinement : str, Path, or Sequence
        Confinement directory or name (e.g. '20nm_cooldown', '10nm_cooldown', '15nm_cooldown').
    f01_init : float
        Initial resonance frequency estimate (Hz) for mode 1 at the lowest temperature.
    f02_init : float
        Initial resonance frequency estimate (Hz) for mode 2 at the lowest temperature.
    N : int
        Number of sweeps to average together.
    fcut : float or None
        Frequency cutoff filter (Hz).
    fmin : float
        Minimum frequency cutoff (Hz). Default is 10.0 Hz.
    bic_threshold : float
        Delta BIC threshold for selecting 2 modes over 1 mode. Default is -10.0.
    q_min : float
        Minimum physical quality factor for an acoustic resonance. Default is 1.5.
    check_rayleigh : bool
        Whether to enforce Rayleigh criterion (|f02-f01| >= 0.5*(w1+w2)). Default is False.
    recalT : bool
        Whether to recalculate temperature from resistance using RtoT().
    ascending : bool
        Whether to process from coldest to hottest. Default is True.
    desc : str or None
        Description for the progress bar.
    progress : bool
        Whether to show progress bar.

    Returns
    -------
    FitResult
        Fitted resonance frequencies, Q-factors, temperatures, and pressures across sweeps.
    """
    if Model is None or Parameters is None:
        raise ImportError(
            "The 'lmfit' package is required for resonance fitting. "
            "Please install it using 'uv add lmfit' or 'pip install lmfit'."
        )

    files, _ = discover_and_sort_sweeps(confinement, recalT=recalT, ascending=ascending)

    model_double = Model(joint_double_lorentzFit_bg, independent_vars=["f"])
    model_single = Model(joint_single_lorentzFit_bg, independent_vars=["f"])

    Ts = []
    Ps = []
    f01_arr = []
    f02_arr = []
    Q1_arr = []
    Q2_arr = []

    f_max = fcut if fcut is not None else 2000.0

    if f01_init > f02_init:
        f01_init, f02_init = f02_init, f01_init

    p_double = model_double.make_params(
        f01=dict(value=f01_init, min=fmin, max=f_max),
        f02=dict(value=f02_init, min=fmin, max=f_max),
        gamma1=dict(value=1.5, min=0.1, max=500.0),
        gamma2=dict(value=1.5, min=0.1, max=500.0),
        A1_d=0.01, A2_d=0.01, phi1_d=0, phi2_d=0, a1_d=0, b1_d=0, c1_d=0, a2_d=0, b2_d=0, c2_d=0,
        A3_d=0.01, A4_d=0.01, phi3_d=0, phi4_d=0, a3_d=0, b3_d=0, c3_d=0, a4_d=0, b4_d=0, c4_d=0,
        A1_c=0.03, A2_c=0.03, phi1_c=0, phi2_c=0, a1_c=0, b1_c=0, c1_c=0, a2_c=0, b2_c=0, c2_c=0,
        A3_c=0.02, A4_c=-0.02, phi3_c=0, phi4_c=0, a3_c=0, b3_c=0, c3_c=0, a4_c=0, b4_c=0, c4_c=0,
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
    f_end = float(fcut) if fcut is not None else float(f_sample[-1])
    for sample_file in [files[0], files[len(files) // 2], files[-1]]:
        f_check = np.load(sample_file, allow_pickle=True).item()["f (Hz)"]
        f_end = min(f_end, float(f_check[-1]))
    f_common = np.arange(f_start, f_end + 1e-6, df)

    total_batches = len(files) // N
    label = desc or f"Joint fitting {Path(confinement).name if isinstance(confinement, (str, Path)) else 'confinement'}"
    pbar = tqdm(range(total_batches), desc=label, unit="step", disable=not progress)

    for b in pbar:
        batch_files = files[b * N : (b + 1) * N]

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

            xdir_xs += np.interp(f_common, f_raw, np.array(d["xdir_x (V)"]))
            xdir_ys += np.interp(f_common, f_raw, np.array(d["xdir_y (V)"]))
            ydir_xs += np.interp(f_common, f_raw, np.array(d["ydir_x (V)"]))
            ydir_ys += np.interp(f_common, f_raw, np.array(d["ydir_y (V)"]))
            xcr_xs += np.interp(f_common, f_raw, np.array(d["xcross_x (V)"]))
            xcr_ys += np.interp(f_common, f_raw, np.array(d["xcross_y (V)"]))
            ycr_xs += np.interp(f_common, f_raw, np.array(d["ycross_x (V)"]))
            ycr_ys += np.interp(f_common, f_raw, np.array(d["ycross_y (V)"]))

            R = d.get("TTRG_B (ohm)", 0.0)
            T_val = RtoT(R) if (recalT and R > 0) else d.get("TTRG_B (K)", 0.0)
            P_val = d.get("pressure (Torr)", 0.0)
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
            (p_d["f01"].value, p_d["gamma1"].value, p_d["A1_d"].value, p_d["phi1_d"].value, p_d["A1_c"].value, p_d["phi1_c"].value),
            (p_d["f02"].value, p_d["gamma2"].value, p_d["A2_d"].value, p_d["phi2_d"].value, p_d["A2_c"].value, p_d["phi2_c"].value),
        ]
        valid_cands = [c for c in cands if (fmin < c[0] <= f_max and c[1] > 0.1)]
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
            f01=dict(value=f1_guess, min=fmin, max=f_max),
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
        n_modes, best_res = evaluate_mode_selection(
            res_double,
            res_single,
            fcut=fcut,
            fmin=fmin,
            bic_threshold=bic_threshold,
            q_min=q_min,
            check_rayleigh=check_rayleigh,
        )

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
            if q1 < 1.0 or f1 <= fmin or f1 > f_max:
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


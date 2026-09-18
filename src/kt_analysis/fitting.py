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

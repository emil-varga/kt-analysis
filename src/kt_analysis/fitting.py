"""
Resonance fitting and temperature calibration for kt-analysis.

Includes:
- Thermometer calibration curves T(R) and R(T) from SVP calibration.
- Complex single and double Lorentzian response models with polynomial background.
- Batch processing of raw lock-in measurement sweeps from KT_data/.
"""

import os
from glob import glob
from pathlib import Path
from typing import List, Optional, Tuple, Union

import matplotlib

if os.environ.get("DISPLAY") is None:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from lmfit import Model, Parameters
except ImportError:
    Model = None
    Parameters = None

from kt_analysis.config import get_figure_path, get_raw_data_path


# --- Thermometer calibrations ---


def TtoR(T: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    """Convert temperature (K) to thermometer resistance (Ohm)."""
    a1, a2, a3, a4, a5 = [-0.37775526, 0.78216594, -0.27579828, -1.31237828, 9.57037999]
    log_t = np.log(T)
    pol = a1 * log_t**4 + a2 * log_t**3 + a3 * log_t**2 + a4 * log_t + a5
    return np.exp(pol)


def RtoT(R: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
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
    a2,
    b2,
    a3,
    b3,
    a4,
    b4,
    c1,
    c2,
    c3,
    c4,
    d1,
    d2,
    d3,
    d4,
    e1,
    e2,
    e3,
    e4,
):
    """
    Double Lorentzian complex response with 4th-order polynomial complex background.
    Returns (X, Y) response components.
    """
    bg1 = (a1 * f**4 + b1 * f**3 + c1 * f**2 + d1 * f + e1) * 1j + (a2 * f**4 + b2 * f**3 + c2 * f**2 + d2 * f + e2)
    bg2 = (a3 * f**4 + b3 * f**3 + c3 * f**2 + d3 * f + e3) * 1j + (a4 * f**4 + b4 * f**3 + c4 * f**2 + d4 * f + e4)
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
    a2,
    b2,
    a3,
    b3,
    a4,
    b4,
    c1,
    c2,
    c3,
    c4,
    d1,
    d2,
    d3,
    d4,
    e1,
    e2,
    e3,
    e4,
):
    """
    Single Lorentzian complex response with 4th-order polynomial complex background.
    """
    bg1 = (a1 * f**4 + b1 * f**3 + c1 * f**2 + d1 * f + e1) * 1j + (a2 * f**4 + b2 * f**3 + c2 * f**2 + d2 * f + e2)
    bg2 = (a3 * f**4 + b3 * f**3 + c3 * f**2 + d3 * f + e3) * 1j + (a4 * f**4 + b4 * f**3 + c4 * f**2 + d4 * f + e4)
    X = lorentzFit_nobg(f, f01, A1, gamma1, phi1) + bg1
    Y = lorentzFit_nobg(f, f01, A3, gamma1, phi3) + bg2
    return X, Y


# --- Batch processing of raw lock-in measurements ---


def process(
    folder: Union[str, Path],
    bot: Optional[int],
    top: Optional[int],
    f01_dir: float,
    f02_dir: float,
    f01_cr: float,
    f02_cr: float,
    N: int = 1,
    fcut: Optional[float] = None,
    reverse: bool = False,
    dir_single: bool = False,
    fit_cross: bool = True,
    recalT: bool = False,
    show_plots: bool = False,
):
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
    """
    if Model is None or Parameters is None:
        raise ImportError(
            "The 'lmfit' package is required for resonance fitting. "
            "Please install it using 'uv add lmfit' or 'pip install lmfit'."
        )

    folder_path = Path(folder)
    if not folder_path.exists():
        # Fall back to resolving relative to RAW_DATA_DIR
        folder_path = get_raw_data_path(str(folder))

    files = sorted(glob(os.path.join(str(folder_path), "*.npy")))
    if not files:
        raise FileNotFoundError(f"No .npy files found in {folder_path}")

    files = files[bot:top]
    if reverse:
        files = files[::-1]

    fig1, ax1 = plt.subplots(3, 2)
    fig2, ax2 = plt.subplots(3, 2)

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

    num = 1
    num_fit = 0

    for cal, file in enumerate(files):
        d = np.load(file, allow_pickle=True).item()
        f = np.array(d["f (Hz)"])

        if fcut is not None:
            mask = f <= fcut
        else:
            mask = np.ones(len(f), dtype=bool)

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
            ydir_r = np.abs(ydir_x + 1j * ydir_y)
            xcross_r = np.abs(xcross_x + 1j * xcross_y)
            ycross_r = np.abs(ycross_x + 1j * ycross_y)

            f_masked = f[mask]
            Ts.append(T)
            Ps.append(P)

            if show_plots:
                ax1[0, 0].plot(f_masked, xdir_x, "o-", lw=1, ms=1)
                ax1[1, 0].plot(f_masked, xdir_y, "o-", lw=1, ms=1)
                ax1[2, 0].plot(f_masked, xdir_r, "o-", lw=1, ms=1)
                ax1[0, 1].plot(f_masked, ydir_x, "o-", lw=1, ms=1)
                ax1[1, 1].plot(f_masked, ydir_y, "o-", lw=1, ms=1)
                ax1[2, 1].plot(f_masked, ydir_r, "o-", lw=1, ms=1)

                ax2[0, 0].plot(f_masked, xcross_x, "o-", lw=1, ms=1)
                ax2[1, 0].plot(f_masked, xcross_y, "o-", lw=1, ms=1)
                ax2[2, 0].plot(f_masked, xcross_r, "o-", lw=1, ms=1)
                ax2[0, 1].plot(f_masked, ycross_x, "o-", lw=1, ms=1)
                ax2[1, 1].plot(f_masked, ycross_y, "o-", lw=1, ms=1)
                ax2[2, 1].plot(f_masked, ycross_r, "o-", lw=1, ms=1)

            # Fit setup using lmfit
            if dir_single:
                model_dir = Model(single_lorentzFit_bg, independent_vars=["f"])
                p_dir = Parameters()
                p_dir.add("f01", value=f01_dir, min=f01_dir - 50, max=f01_dir + 50)
                p_dir.add("gamma1", value=10, min=0.1, max=100)
                p_dir.add("A1", value=1e-3, min=0)
                p_dir.add("A3", value=1e-3, min=0)
                p_dir.add("phi1", value=0, min=-np.pi, max=np.pi)
                p_dir.add("phi3", value=0, min=-np.pi, max=np.pi)
                for poly_c in [
                    "a1",
                    "b1",
                    "a2",
                    "b2",
                    "a3",
                    "b3",
                    "a4",
                    "b4",
                    "c1",
                    "c2",
                    "c3",
                    "c4",
                    "d1",
                    "d2",
                    "d3",
                    "d4",
                    "e1",
                    "e2",
                    "e3",
                    "e4",
                ]:
                    p_dir.add(poly_c, value=0)

                try:
                    res_dir = model_dir.fit(
                        np.concatenate((xdir_x, ydir_x)),
                        p_dir,
                        f=f_masked,
                    )
                    f01_d_val = res_dir.params["f01"].value
                    w1_d_val = res_dir.params["gamma1"].value
                except Exception:
                    f01_d_val = f01_dir
                    w1_d_val = 1.0

                f02_d_val = 0.0
                w2_d_val = 1.0
            else:
                model_dir = Model(double_lorentzFit_bg, independent_vars=["f"])
                p_dir = Parameters()
                p_dir.add("f01", value=f01_dir, min=f01_dir - 50, max=f01_dir + 50)
                p_dir.add("f02", value=f02_dir, min=f02_dir - 50, max=f02_dir + 50)
                p_dir.add("gamma1", value=10, min=0.1, max=100)
                p_dir.add("gamma2", value=10, min=0.1, max=100)
                p_dir.add("A1", value=1e-3, min=0)
                p_dir.add("A2", value=1e-3, min=0)
                p_dir.add("A3", value=1e-3, min=0)
                p_dir.add("A4", value=1e-3, min=0)
                p_dir.add("phi1", value=0, min=-np.pi, max=np.pi)
                p_dir.add("phi2", value=0, min=-np.pi, max=np.pi)
                p_dir.add("phi3", value=0, min=-np.pi, max=np.pi)
                p_dir.add("phi4", value=0, min=-np.pi, max=np.pi)
                for poly_c in [
                    "a1",
                    "b1",
                    "a2",
                    "b2",
                    "a3",
                    "b3",
                    "a4",
                    "b4",
                    "c1",
                    "c2",
                    "c3",
                    "c4",
                    "d1",
                    "d2",
                    "d3",
                    "d4",
                    "e1",
                    "e2",
                    "e3",
                    "e4",
                ]:
                    p_dir.add(poly_c, value=0)

                try:
                    res_dir = model_dir.fit(
                        np.concatenate((xdir_x, ydir_x)),
                        p_dir,
                        f=f_masked,
                    )
                    f01_d_val = res_dir.params["f01"].value
                    f02_d_val = res_dir.params["f02"].value
                    w1_d_val = res_dir.params["gamma1"].value
                    w2_d_val = res_dir.params["gamma2"].value
                except Exception:
                    f01_d_val, f02_d_val = f01_dir, f02_dir
                    w1_d_val, w2_d_val = 1.0, 1.0

            if fit_cross:
                model_cr = Model(double_lorentzFit_bg, independent_vars=["f"])
                p_cr = Parameters()
                p_cr.add("f01", value=f01_cr, min=f01_cr - 50, max=f01_cr + 50)
                p_cr.add("f02", value=f02_cr, min=f02_cr - 50, max=f02_cr + 50)
                p_cr.add("gamma1", value=10, min=0.1, max=100)
                p_cr.add("gamma2", value=10, min=0.1, max=100)
                p_cr.add("A1", value=1e-3, min=0)
                p_cr.add("A2", value=1e-3, min=0)
                p_cr.add("A3", value=1e-3, min=0)
                p_cr.add("A4", value=1e-3, min=0)
                p_cr.add("phi1", value=0, min=-np.pi, max=np.pi)
                p_cr.add("phi2", value=0, min=-np.pi, max=np.pi)
                p_cr.add("phi3", value=0, min=-np.pi, max=np.pi)
                p_cr.add("phi4", value=0, min=-np.pi, max=np.pi)
                for poly_c in [
                    "a1",
                    "b1",
                    "a2",
                    "b2",
                    "a3",
                    "b3",
                    "a4",
                    "b4",
                    "c1",
                    "c2",
                    "c3",
                    "c4",
                    "d1",
                    "d2",
                    "d3",
                    "d4",
                    "e1",
                    "e2",
                    "e3",
                    "e4",
                ]:
                    p_cr.add(poly_c, value=0)

                try:
                    res_cr = model_cr.fit(
                        np.concatenate((xcross_x, ycross_x)),
                        p_cr,
                        f=f_masked,
                    )
                    f01_c_val = res_cr.params["f01"].value
                    f02_c_val = res_cr.params["f02"].value
                    w1_c_val = res_cr.params["gamma1"].value
                    w2_c_val = res_cr.params["gamma2"].value
                except Exception:
                    f01_c_val, f02_c_val = f01_cr, f02_cr
                    w1_c_val, w2_c_val = 1.0, 1.0
            else:
                f01_c_val = 0.0
                f02_c_val = 0.0
                w1_c_val = 1.0
                w2_c_val = 1.0

            Q1_d = f01_d_val / w1_d_val if w1_d_val > 0 else 0.0
            Q2_d = f02_d_val / w2_d_val if w2_d_val > 0 else 0.0
            Q1_c = f01_c_val / w1_c_val if w1_c_val > 0 else 0.0
            Q2_c = f02_c_val / w2_c_val if w2_c_val > 0 else 0.0

            f01_dirs.append(f01_d_val)
            f02_dirs.append(f02_d_val)
            f01_crs.append(f01_c_val)
            f02_crs.append(f02_c_val)
            Q1_dirs.append(Q1_d)
            Q2_dirs.append(Q2_d)
            Q1_crs.append(Q1_c)
            Q2_crs.append(Q2_c)

            # Update tracking guesses for next step
            f01_dir, f02_dir = f01_d_val, f02_d_val
            if fit_cross:
                f01_cr, f02_cr = f01_c_val, f02_c_val

            num_fit += 1

        num += 1

    plt.close(fig1)
    plt.close(fig2)

    return (
        np.array(Ts),
        np.array(Ps),
        np.array(f01_dirs),
        np.array(f02_dirs),
        np.array(f01_crs),
        np.array(f02_crs),
        np.array(Q1_dirs),
        np.array(Q2_dirs),
        np.array(Q1_crs),
        np.array(Q2_crs),
    )

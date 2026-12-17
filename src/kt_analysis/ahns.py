"""
AHNS dynamic scaling, complex dielectric response, and KT universal jump calculations.
"""

from __future__ import annotations

import pickle
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import curve_fit, least_squares
from scipy.special import i0e, i1e

from kt_analysis.config import (
    A_ROT_THEO,
    CHANNEL_NAMES,
    CHANNELS,
    HBAR,
    H_PLANCK,
    K0_ROTON,
    KB,
    M_HE4,
    M_STAR,
    T_LAMBDA_BULK_REF,
    get_processed_data_path,
    load_npy_dict,
    normalize_channel,
)


def rhon_ch(T: float | np.ndarray, gap: float = 5.0, prefactor: float = 1.0) -> float | np.ndarray:
    """2D roton normal fluid areal density (kg/m^2): prefactor * (A_ROT_THEO / sqrt(T)) * exp(-gap / T)."""
    return prefactor * (A_ROT_THEO / np.sqrt(T)) * np.exp(-gap / T)


def interpolate_roton_2d(
    T: np.ndarray,
    Tc: float,
    gap: float = 5.0,
    T_ref_max: float = T_LAMBDA_BULK_REF,
) -> np.ndarray:
    """Evaluate 2D roton areal density shifted relative to channel Tc vs bulk T_ref_max."""
    T_eff = np.clip(np.asarray(T, dtype=float) + (T_ref_max - Tc), 1.2, T_ref_max)
    return np.asarray(rhon_ch(T_eff, gap), dtype=float)


def power_law(T: np.ndarray, T0: float, A: float, B: float, nu: float = -0.67) -> np.ndarray:
    """Background dissipation power law A * |T - T0|^nu + B."""
    return A * np.abs(T - T0) ** nu + B


def subtract_background_dissipation(
    T: np.ndarray,
    f01d: np.ndarray,
    f02c: np.ndarray,
    Q1d: np.ndarray,
    Q2c: np.ndarray,
    T_cut_low: float,
    T_cut_high: float,
    p0: tuple[float, float, float] = (T_LAMBDA_BULK_REF, 1e-2, 0.02),
    tail_cut: int = 0,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Subtract power-law background dissipation fitted to 1/Q1d outside [T_cut_low, T_cut_high]."""
    mask_out = (T <= T_cut_low) | (T >= T_cut_high)
    invQ1d_out = 1.0 / Q1d[mask_out]
    valid = np.isfinite(invQ1d_out)
    T_cut, invQ1d_cut = T[mask_out][valid], invQ1d_out[valid]
    if tail_cut > 0:
        T_cut, invQ1d_cut = T_cut[:-tail_cut], invQ1d_cut[:-tail_cut]

    def fit_func(temp, t0, a, b):
        return power_law(temp, t0, a, b, nu=-0.67)

    popt, _ = curve_fit(fit_func, T_cut, invQ1d_cut, p0=p0, maxfev=10000)
    invQ1d_final = np.concat((1.0 / Q1d[T <= T_cut_low], fit_func(T[T > T_cut_low], *popt)))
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
) -> np.ndarray | tuple[np.ndarray, np.ndarray, float]:
    """Solve AHNS dynamic scaling RG flow for 2D superfluid dissipation and Re[epsilon]."""
    def _z(l, K0, v_val):
        return min(2 * np.pi * K0 * np.exp(l) * v_val, z_max)

    def derivs(l, state, K0, v_val):
        K, y = state
        z = _z(l, K0, v_val)
        return [
            -4 * (np.pi**3) * (K**2) * (y**2),
            y * (2 - np.pi * K + 0.5 * z * (i1e(z) / i0e(z))),
        ]

    def jac(l, state, K0, v_val):
        K, y = state
        z = _z(l, K0, v_val)
        return [
            [-8 * (np.pi**3) * K * (y**2), -8 * (np.pi**3) * (K**2) * y],
            [-np.pi * y, 2 - np.pi * K + 0.5 * z * (i1e(z) / i0e(z))],
        ]

    def runaway(l, state, K0, v_val):
        return state[1] - y_max
    runaway.terminal = True
    runaway.direction = 1

    r_D = np.sqrt(14.0 * D / omega)
    l_max = np.log(r_D / a0) if r_D > a0 else 0.0
    k_pref = (1.0 / (4.0 * np.pi**2 * KB)) * ((H_PLANCK / M_HE4) ** 2)

    Q_inv_list, eps_re, K_finals, TKTs = [], [], [], []
    for temp, rho2D in zip(T, rhosc2D):
        K_start = k_pref * (rho2D / temp)
        y_start = y0 * np.exp(-C * K_start / 2.0)

        if l_max > 0:
            sol = solve_ivp(
                derivs, (0, l_max), [K_start, y_start],
                method=method, args=(K_start, v), rtol=rtol, atol=atol,
                events=runaway, jac=jac if jacobian else None,
            )
            K_final, y_final = sol.y[0, -1], sol.y[1, -1]
        else:
            K_final, y_final = K_start, y_start

        Re_eps = K_start / K_final if K_final > 1e-12 else 1e12
        Im_eps = (np.pi**4) * K_start * (y_final**2)
        denom = Re_eps**2 + Im_eps**2
        Q_inv_list.append(scale_factor * abs(Im_eps / denom) if denom > 0 else 0.0)
        eps_re.append(Re_eps)

        if return_full and (2.0 / np.pi) * 0.90 <= K_final <= (2.0 / np.pi) * 1.1:
            K_finals.append(K_final)
            TKTs.append(temp)

    Q_inv_arr, eps_re_arr = np.array(Q_inv_list), np.array(eps_re)
    if return_full:
        TKT = float(TKTs[np.argmin(np.abs(np.array(K_finals) - 2.0 / np.pi))]) if TKTs else np.nan
        return Q_inv_arr, eps_re_arr, TKT
    return Q_inv_arr


def TKT_cal(
    Dc_nm: float,
    rhosb: np.ndarray,
    T: np.ndarray,
    corr: bool = False,
    gap: float = 5.0,
    factor: float = 1.0,
) -> tuple[float, float]:
    """Compute static Nelson-Kosterlitz universal jump T_KT and jump magnitude rho_s(T_KT)."""
    Dc = Dc_nm * 1e-9
    sigma_s = (rhosb * Dc - rhon_ch(T, gap)) * factor if corr else rhosb * Dc * factor
    RS = 8.0 * np.pi * KB * ((M_HE4 / H_PLANCK) ** 2) * T

    idx = np.where((sigma_s[:-1] >= RS[:-1]) & (RS[:-1] >= sigma_s[1:]))[0]
    if len(idx) > 0:
        ix = idx[-1]
        return float(T[ix]), float(RS[ix] / Dc)
    return np.nan, np.nan


@dataclass
class DielectricResult:
    """Complex dynamic dielectric response Re[1/eps] = rhosc / rhosc0 and Delta Q^-1."""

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
    f02: np.ndarray | None = None

    @property
    def invQdiff(self) -> np.ndarray:
        return self.im_eps

    @property
    def eps_inv(self) -> np.ndarray:
        return self.re_eps - 1j * (self.im_eps / self.scale_factor)

    @property
    def eps(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return 1.0 / self.eps_inv

    @property
    def re_screening(self) -> np.ndarray:
        return np.real(self.eps)

    @property
    def im_screening(self) -> np.ndarray:
        return np.imag(self.eps)

    def to_dict(self) -> dict[str, Any]:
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
    data_or_channel: str | Path | dict[str, Any] | Any,
    Dc_nm: float | None = None,
    gap: float = 5.0,
    scale_factor: float = 1.0,
    T_cut_low: float | None = None,
    T_cut_high: float | None = None,
) -> DielectricResult:
    """Compute Re[1/eps] = rhosc / rhosc0 and dissipation Delta(1/Q) for an explicit channel."""
    if isinstance(data_or_channel, (str, Path)):
        p = Path(data_or_channel)
        channel = normalize_channel(str(data_or_channel))
        if not p.exists():
            p = get_processed_data_path(f"{channel}.npy")
        if not p.exists():
            raise FileNotFoundError(
                f"Processed superfluid density file not found: {p}. "
                "Create it or pass a ChannelDensityResult explicitly."
            )
        d = load_npy_dict(p)
    elif isinstance(data_or_channel, dict):
        d = data_or_channel
        channel = str(d.get("channel", "custom"))
    elif hasattr(data_or_channel, "to_dict"):
        d = data_or_channel.to_dict()
        channel = str(getattr(data_or_channel, "channel", d.get("channel", "custom")))
    else:
        raise TypeError(f"Unsupported input type: {type(data_or_channel).__name__}")

    cfg = CHANNELS.get(channel)
    if Dc_nm is None:
        if cfg is not None:
            Dc_nm = float(cfg["Dc_nm"])
        elif "Dc_nm" in d:
            Dc_nm = float(d["Dc_nm"])
        else:
            raise ValueError("Confinement height Dc_nm must be specified explicitly (no default confinement).")

    if "rhosb" not in d or "rhosc" not in d:
        raise KeyError("Input data must contain 'rhosb' and 'rhosc'. Run process_channel_density first.")

    T = np.asarray(d["T (K)"], dtype=float)
    Tc = float(d.get("T_lambda (K)", T_LAMBDA_BULK_REF))
    rhosb = np.asarray(d["rhosb"], dtype=float)
    rhosc = np.asarray(d["rhosc"], dtype=float)

    rhon_2d = interpolate_roton_2d(T, Tc, gap=gap)
    rhosc0 = rhosb - rhon_2d / (Dc_nm * 1e-9)
    with np.errstate(divide="ignore", invalid="ignore"):
        re_eps = rhosc / rhosc0

    f02_raw = d.get("f02_cr (Hz)", d.get("f02 (Hz)", d.get("f02")))
    f02 = np.asarray(f02_raw, dtype=float) if f02_raw is not None else None

    if "invQdiff" in d:
        invQdiff = np.asarray(d["invQdiff"], dtype=float)
    elif "Q1_dir" in d and "Q2_cr" in d and d["Q1_dir"] is not None and d["Q2_cr"] is not None:
        f01_raw = d.get("f01_dir (Hz)", d.get("f01 (Hz)", d.get("f01")))
        if f01_raw is None or f02 is None:
            raise KeyError("Mode frequencies f01 and f02 are required to subtract background dissipation.")
        if T_cut_low is None or T_cut_high is None:
            if cfg is None:
                raise ValueError("T_cut_low and T_cut_high must be provided for custom channels.")
            default_low, default_high = cfg["dissipation_cut"]
            T_cut_low = default_low if T_cut_low is None else T_cut_low
            T_cut_high = default_high if T_cut_high is None else T_cut_high
        invQdiff, _, _ = subtract_background_dissipation(
            T, np.asarray(f01_raw, dtype=float), f02,
            np.asarray(d["Q1_dir"], dtype=float), np.asarray(d["Q2_cr"], dtype=float),
            T_cut_low, T_cut_high,
        )
    else:
        raise ValueError("Input data must provide either 'invQdiff' or ('Q1_dir', 'Q2_cr') for dissipation.")

    return DielectricResult(
        channel=channel, Dc_nm=Dc_nm, T=T, Tc=Tc,
        rhosb=rhosb, rhosc=rhosc, rhosc0=rhosc0, rhon_2d=rhon_2d,
        re_eps=re_eps, im_eps=invQdiff, scale_factor=scale_factor, f02=f02,
    )


@dataclass
class AHNSFitResult:
    """Results of fitting the AHNS dynamic scaling model to dielectric/dissipation data."""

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
    cov: np.ndarray | None = None
    source_Tc: float = np.nan
    source_n: int = -1

    def summary(self) -> str:
        return "\n".join([
            "===========================================================",
            f"AHNS Dynamic Scaling Fit Results: {self.channel} ({self.mode} mode)",
            "===========================================================",
            f"  Diffusion coeff (D):     {self.D:.3e} ± {self.D_err:.3e} m^2/s",
            f"  Initial fugacity (y0):   {self.y0:.4f} ± {self.y0_err:.4f}",
            f"  Velocity ratio (v):      {self.v:.4e} ± {self.v_err:.4e}",
            f"  Scale factor (C_scale):  {self.scale_factor:.4f} ± {self.scale_factor_err:.4f}",
            f"  Fitted T_KT:             {self.TKT_fit:.5f} K",
            "-----------------------------------------------------------",
            f"  Reduced Chi^2:           {self.redchi:.4e}",
            f"  R^2 (goodness-of-fit):   {self.r_squared:.4f}",
            f"  Convergence:             {self.success} ({self.message})",
            "===========================================================",
        ])

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    def save(self, filepath: str | Path) -> None:
        p = Path(filepath)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "wb") as f:
            pickle.dump(self.to_dict(), f)

    @classmethod
    def load(cls, filepath: str | Path) -> AHNSFitResult:
        p = Path(filepath)
        if not p.exists():
            p = get_processed_data_path(p.name)
        if not p.exists():
            raise FileNotFoundError(f"Saved AHNS fit not found: {p}")
        with open(p, "rb") as f:
            d = pickle.load(f)
        defaults = {"D_err": np.nan, "y0_err": np.nan, "v_err": np.nan, "scale_factor_err": np.nan, "cov": None, "source_Tc": np.nan, "source_n": -1}
        return cls(**{k: d.get(k, defaults[k]) if k in defaults else d[k] for k in cls.__dataclass_fields__})


def fit_ahns(
    dielectric: DielectricResult,
    mode: str = "joint",
    T_min: float | None = None,
    T_max: float | None = None,
    p0: dict[str, float] | None = None,
    bounds: dict[str, tuple[float, float]] | None = None,
    omega: float | None = None,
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
    starts: tuple[tuple[float, float], ...] | None = None,
    verbose: bool = False,
) -> AHNSFitResult:
    """Fit AHNS dynamic scaling theory to experimental complex dielectric constant / dissipation."""
    T, Tc = dielectric.T, dielectric.Tc
    rhosc2D_0 = dielectric.rhosc0 * (dielectric.Dc_nm * 1e-9)
    re_eps, im_eps = dielectric.re_eps, dielectric.im_eps

    valid_q = np.isfinite(im_eps) & (rhosc2D_0 > 0) & (im_eps > 0)
    T_peak = None
    if np.any(valid_q):
        order_q = np.argsort(T[valid_q])
        T_valid, q_valid = T[valid_q][order_q], im_eps[valid_q][order_q]
        peak_idx = int(np.nanargmax(q_valid))
        T_peak = float(T_valid[peak_idx])

    if omega is None:
        f_drive = None
        if dielectric.f02 is not None:
            f02 = np.asarray(dielectric.f02, dtype=float)
            near = np.isfinite(f02) & (f02 > 0)
            if T_peak is not None:
                near &= np.abs(T - T_peak) <= 0.005
            if np.any(near):
                f_drive = float(np.median(f02[near]))
        omega = 2 * np.pi * (f_drive if f_drive else 300.0)

    if (T_min is None or T_max is None) and T_peak is not None:
        thresh = window_frac * q_valid[peak_idx]
        lo = hi = peak_idx
        while lo > 0 and q_valid[lo] >= thresh:
            lo -= 1
        while hi < len(q_valid) - 1 and q_valid[hi] >= thresh:
            hi += 1
        T_min = float(T_valid[lo]) if T_min is None else T_min
        T_max = float(T_valid[hi]) if T_max is None else T_max
    T_min = Tc - 0.020 if T_min is None else T_min
    T_max = Tc - 0.003 if T_max is None else T_max

    mask = (T >= T_min) & (T <= T_max) & (rhosc2D_0 > 0) & np.isfinite(re_eps) & np.isfinite(im_eps)
    order = np.argsort(T[mask])
    T_fit, rho_fit = T[mask][order], rhosc2D_0[mask][order]
    re_fit, im_fit = re_eps[mask][order], im_eps[mask][order]
    if len(T_fit) < 4:
        raise ValueError(f"Not enough valid points in [{T_min:.4f}, {T_max:.4f}] K (found {len(T_fit)}).")

    re_ok = (re_fit > 0.0) & (re_fit <= re_eps_max)
    n_bad = int(np.sum(~re_ok))
    if n_bad:
        warnings.warn(
            f"{dielectric.channel}: {n_bad}/{len(re_fit)} points have unphysical "
            f"Re(eps^-1) outside (0, {re_eps_max}] (max {np.nanmax(re_fit):.3f}); "
            "excluded from the real-part residual. Check the rhosc0 normalisation.",
            RuntimeWarning, stacklevel=2,
        )
    if mode == "real" and not np.any(re_ok):
        raise ValueError(f"{dielectric.channel}: no physical Re(eps^-1) points in [{T_min:.4f}, {T_max:.4f}] K.")

    init_p = {
        "log10_D": -13.0,
        "y0": 0.05,
        "scale_factor": float(np.clip(np.nanmax(im_fit) / 0.15, 0.05, 1.0)),
        "v": 0.0,
        **(p0 or {}),
    }
    param_bounds = {
        "log10_D": (-18.0, -6.0),
        "y0": (0.001, 1.0),
        "scale_factor": (0.001, 5.0),
        "v": (0.0, 1e-3),
        **(bounds or {}),
    }
    param_names = ["log10_D", "y0", "scale_factor"] + (["v"] if fit_v else [])
    v_fixed = float(np.clip(init_p["v"], *param_bounds["v"]))
    lower_b = [param_bounds[k][0] for k in param_names]
    upper_b = [param_bounds[k][1] for k in param_names]

    def unpack(p):
        return p[0], p[1], p[2], (p[3] if fit_v else v_fixed)

    def eval_model(p):
        logD, y0_val, scale_val, v_val = unpack(p)
        q_inv, eps_re_arr, tkt = ahns_2(
            T_fit, rho_fit, omega=omega, D=10.0**logD, a0=a0,
            y0=y0_val, scale_factor=scale_val, v=v_val, C=C, return_full=True,
        )
        eps_re_inv = np.where(np.isfinite(eps_re_arr) & (eps_re_arr > 0), 1.0 / eps_re_arr, 0.0)
        return q_inv, eps_re_inv, tkt

    def residuals(p):
        q_inv, eps_re_inv, _ = eval_model(p)
        res_im = np.nan_to_num((q_inv - im_fit) * weight_im, nan=1e2, posinf=1e2, neginf=-1e2)
        res_re = np.nan_to_num(np.where(re_ok, (eps_re_inv - re_fit) * weight_re, 0.0), nan=1e2, posinf=1e2, neginf=-1e2)
        if mode == "joint":
            return np.concatenate([res_im, res_re])
        if mode == "dissipation":
            return res_im
        if mode == "real":
            return res_re
        raise ValueError(f"Unknown mode={mode!r}. Choose 'joint', 'dissipation', or 'real'.")

    if starts is not None:
        start_grid = [(float(a), float(b)) for a, b in starts]
    elif multistart:
        start_grid = [(logD, y0v) for logD in (-17.0, -14.0, -11.0) for y0v in (0.02, 0.10)]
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
                residuals, p_start, bounds=(lower_b, upper_b),
                max_nfev=max_nfev, ftol=ftol, xtol=xtol, diff_step=diff_step, method="trf",
            )
        except Exception as exc:
            if verbose:
                print(f"  start (log10_D={logD0}, y0={y00}) failed: {exc}")
            continue
        if verbose:
            print(f"  start (log10_D={logD0:.1f}, y0={y00:.3f}) -> cost={trial.cost:.6g} log10_D={trial.x[0]:.2f} y0={trial.x[1]:.4f}")
        if opt_res is None or trial.cost < opt_res.cost:
            opt_res = trial

    if opt_res is None:
        raise RuntimeError(f"{dielectric.channel}: all AHNS fit starts failed.")

    opt_logD, opt_y0, opt_scale, opt_v = unpack(opt_res.x)
    opt_D = float(10.0**opt_logD)
    dof = max(len(opt_res.fun) - len(opt_res.x), 1)
    chisq = float(2.0 * opt_res.cost)
    redchi = chisq / dof

    cov, errors = None, np.full(len(opt_res.x), np.nan)
    try:
        cov = np.linalg.pinv(opt_res.jac.T @ opt_res.jac) * redchi
        errors = np.sqrt(np.diag(cov))
    except Exception:
        pass

    D_err = float(opt_D * np.log(10.0) * errors[0]) if np.isfinite(errors[0]) else np.nan
    y0_err = float(errors[1]) if np.isfinite(errors[1]) else np.nan
    scale_err = float(errors[2]) if np.isfinite(errors[2]) else np.nan
    v_err = float(errors[3]) if (fit_v and np.isfinite(errors[3])) else np.nan

    q_inv_theo, eps_re_theo, tkt_val = eval_model(opt_res.x)
    if mode == "real":
        y_obs, y_mod = re_fit[re_ok], eps_re_theo[re_ok]
    elif mode == "joint":
        y_obs, y_mod = np.concatenate([im_fit, re_fit[re_ok]]), np.concatenate([q_inv_theo, eps_re_theo[re_ok]])
    else:
        y_obs, y_mod = im_fit, q_inv_theo
    tot_var = float(np.sum((y_obs - np.mean(y_obs)) ** 2))
    r_squared = float(1.0 - np.sum((y_mod - y_obs) ** 2) / tot_var) if tot_var > 0 else np.nan

    return AHNSFitResult(
        channel=dielectric.channel, mode=mode,
        D=opt_D, y0=float(opt_y0), v=float(opt_v), scale_factor=float(opt_scale),
        D_err=D_err, y0_err=y0_err, v_err=v_err, scale_factor_err=scale_err,
        TKT_fit=tkt_val, T=T_fit,
        q_inv_exp=im_fit, q_inv_theo=q_inv_theo, eps_re_exp=re_fit, eps_re_theo=eps_re_theo,
        chisq=chisq, redchi=redchi, r_squared=r_squared,
        success=bool(opt_res.success), message=str(opt_res.message),
        cov=cov, source_Tc=float(Tc), source_n=int(len(T)),
    )


def load_or_fit_ahns(
    dielectric: DielectricResult,
    save_path: str | Path,
    mode: str = "joint",
    refit: bool = False,
    save: bool = True,
    **fit_kwargs: Any,
) -> AHNSFitResult:
    """Load a cached AHNS fit if it matches this dielectric data, otherwise refit and save."""
    p = Path(save_path)
    if not refit and p.exists():
        cached = AHNSFitResult.load(p)
        matches = (
            cached.mode == mode
            and np.isfinite(cached.source_Tc)
            and abs(cached.source_Tc - dielectric.Tc) <= 1e-9
            and cached.source_n == len(dielectric.T)
        )
        if matches:
            return cached
        print(
            f"{dielectric.channel}: cached AHNS fit does not match current data "
            f"(cached T_lambda={cached.source_Tc:.5f} K / n={cached.source_n} vs "
            f"{dielectric.Tc:.5f} K / n={len(dielectric.T)}); refitting."
        )

    fit_res = fit_ahns(dielectric, mode=mode, **fit_kwargs)
    if save:
        fit_res.save(p)
    return fit_res


def run_ahns_fits(
    channels: tuple[str, ...] = CHANNEL_NAMES,
    mode: str = "joint",
    save_fits: bool = True,
    print_summaries: bool = True,
    dielectrics: dict[str, DielectricResult] | None = None,
    **fit_kwargs: Any,
) -> dict[str, AHNSFitResult]:
    """Run AHNS dynamic scaling fits across all specified channels."""
    results = {}
    for ch in channels:
        dielectric = dielectrics[ch] if (dielectrics and ch in dielectrics) else calculate_dielectric_constant(ch)
        fit_res = fit_ahns(dielectric, mode=mode, **fit_kwargs)
        results[ch] = fit_res
        if print_summaries:
            print(fit_res.summary(), "\n")
        if save_fits:
            save_path = get_processed_data_path(f"AHNS_fit_{ch}.sav")
            fit_res.save(save_path)
            if print_summaries:
                print(f"Saved fit result to: {save_path}\n")
    return results

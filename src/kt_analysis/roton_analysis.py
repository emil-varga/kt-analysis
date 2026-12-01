"""
Acoustic frequency-to-temperature calibration, bulk superfluid density matching,
and 2D roton activation gap systematic optimization.

Processes all channels (10 nm, 15 nm, 20 nm) equally and without bias.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator

from kt_analysis.config import (
    FIGURES_DIR,
    PROCESSED_DATA_DIR,
    get_figure_path,
    get_processed_data_path,
)
from kt_analysis.process_all_data import load_channel_runs
from kt_analysis.superfluid_density import ReferenceThermodynamics

# Physical Constants (SI)
KB: float = 1.380649e-23        # Boltzmann constant (J/K)
HBAR: float = 1.054571817e-34    # Reduced Planck constant (J s)
M4: float = 6.646476e-27        # 4He atomic mass (kg)
MSTAR: float = 0.2 * M4         # Roton effective mass (kg)
K0: float = 1.8e10              # Roton wavevector (m^-1)

# Theoretical 2D roton density constant:
# rho_n^2D(T) = (A_rot / sqrt(T)) * exp(-Delta / T)  [kg m^-2]
A_ROT_THEO: float = (HBAR * (K0**3) * np.sqrt(MSTAR)) / (2.0 * np.sqrt(2.0 * np.pi * KB))


def roton_2d_density(T: np.ndarray | float, gap_K: float, prefactor: float = 1.0) -> np.ndarray | float:
    """
    Theoretical 2D roton normal fluid areal density (kg/m^2).

    rho_n^2D(T) = prefactor * (A_ROT_THEO / sqrt(T)) * exp(-gap_K / T)
    """
    T_arr = np.asarray(T, dtype=float)
    rhon = prefactor * (A_ROT_THEO / np.sqrt(np.maximum(T_arr, 1e-4))) * np.exp(-gap_K / np.maximum(T_arr, 1e-4))
    if isinstance(T, (int, float, np.floating)):
        return float(rhon)
    return rhon


def roton_channel_density(
    T: np.ndarray | float,
    gap_K: float,
    Dc_nm: float,
    prefactor: float = 1.0,
) -> np.ndarray | float:
    """
    Theoretical 2D roton normal fluid volumetric density enhancement in channel of height Dc (kg/m^3).

    Delta rho_n(T) = rho_n^2D(T) / Dc
    """
    Dc_m = Dc_nm * 1e-9
    return roton_2d_density(T, gap_K, prefactor=prefactor) / Dc_m


@dataclass
class FrequencyCalibrationResult:
    """Result of monotonic fundamental frequency f01 -> T calibration."""

    channel: str
    f01_ref: np.ndarray
    T_ref: np.ndarray
    f01_min: float
    f01_max: float
    interpolator: PchipInterpolator

    def __call__(self, f01: np.ndarray | float) -> np.ndarray:
        """Evaluate calibrated temperature T (K) from fundamental frequency f01 (Hz)."""
        f_arr = np.asarray(f01, dtype=float)
        # Monotonic cubic interpolation clamped at boundaries
        f_clamped = np.clip(f_arr, self.f01_min, self.f01_max)
        T_out = self.interpolator(f_clamped)
        # NaN for unphysical negative or zero frequencies
        if isinstance(f01, (int, float, np.floating)):
            return float(T_out) if f_arr > 10.0 else np.nan
        T_out[f_arr <= 10.0] = np.nan
        return T_out


from scipy.optimize import least_squares
from scipy.interpolate import interp1d, PchipInterpolator


def filter_valid_superfluid_points(
    f01: np.ndarray,
    f02: np.ndarray,
    P: np.ndarray,
    channel: str,
) -> np.ndarray:
    """
    Filter valid acoustic resonance data in the superfluid regime.
    
    Excludes points above T_lambda, normal-state lock-on around 377 Hz at high P,
    and unphysical frequency points.
    """
    from kt_analysis.fitting import PtoT

    T_svp = np.array([PtoT(p) if np.isfinite(p) and p > 0 else np.nan for p in P])
    valid = (
        np.isfinite(T_svp)
        & np.isfinite(f01)
        & np.isfinite(f02)
        & (T_svp >= 1.15)
        & (T_svp < 2.172)
        & (f01 > 20.0)
        & (f02 > f01 * 1.02)
    )
    # Filter normal-state acoustic lock-on near 377 Hz at high pressure
    valid &= ~((T_svp > 2.14) & (f01 > 350.0))
    if channel == "10nm":
        valid &= (f01 < 745.0)

    return valid


@dataclass
class FrequencyCalibrationResult:
    """Result of self-consistent fundamental frequency f01 -> T calibration."""

    channel: str
    f01_ref: np.ndarray
    T_ref: np.ndarray
    f01_min: float
    f01_max: float
    f01_0: float
    dataset_offsets: Dict[str, float]
    rmse_bulk: float
    rel_err_bulk: float
    critical_exponent: float
    interpolator: PchipInterpolator

    def __call__(self, f01: np.ndarray | float) -> np.ndarray:
        """Evaluate calibrated temperature T (K) from fundamental frequency f01 (Hz)."""
        f_arr = np.asarray(f01, dtype=float)
        # Monotonic cubic interpolation clamped at boundaries
        f_clamped = np.clip(f_arr, self.f01_min, self.f01_max)
        T_out = self.interpolator(f_clamped)
        # NaN for unphysical negative or zero frequencies
        if isinstance(f01, (int, float, np.floating)):
            return float(T_out) if f_arr > 10.0 else np.nan
        T_out[f_arr <= 10.0] = np.nan
        return T_out


def optimize_self_consistent_calibration(channel: str) -> FrequencyCalibrationResult:
    """
    Self-consistent joint optimization of dataset-dependent T_SVP offsets and f01_0.
    
    Treats all valid runs of a channel equally without prioritizing any master dataset.
    Jointly optimizes:
      theta = (f01_0, Delta T_1, Delta T_2, ..., Delta T_K)
    to minimize discrepancy between bare superfluid density rho_sb(T_k) = rho(T_k)*(f01/f01_0)^2
    and the bulk reference rho_s,ref(T_k) from data/reference/Superfluid_density.txt,
    where T_k = T_SVP,k + Delta T_k.
    """
    runs = load_channel_runs(channel)
    ref = ReferenceThermodynamics.get_instance()
    from kt_analysis.fitting import PtoT

    clean_runs = []
    for r in runs:
        f01 = np.array(r.get("f01_dir (Hz)", r.get("f01 (Hz)")))
        f02 = np.array(r.get("f02_dir (Hz)", r.get("f02 (Hz)")))
        P = np.array(r.get("pressure (Torr)"))
        valid = filter_valid_superfluid_points(f01, f02, P, channel)
        if np.sum(valid) >= 8:
            T_svp = np.array([PtoT(p) for p in P[valid]])
            clean_runs.append({
                "run_id": r["run_id"],
                "mod": r.get("mod", 10),
                "f01": f01[valid],
                "f02": f02[valid],
                "P": P[valid],
                "T_svp": T_svp,
            })

    if not clean_runs:
        raise ValueError(f"No valid runs found for channel {channel}.")

    # Parameter vector: [f01_0, dT_1, ..., dT_K]
    def residuals(params):
        f01_0 = params[0]
        dTs = params[1:]
        res_list = []
        for cr, dT in zip(clean_runs, dTs):
            T_c = np.clip(cr["T_svp"] + dT, 1.15, 2.1765)
            rhosb = ref.total_density(T_c) * (cr["f01"] / f01_0)**2
            rhos_r = ref.superfluid_density(T_c)
            res_list.append(rhosb - rhos_r)
        return np.concatenate(res_list)

    f0_init = 745.0 if channel == "10nm" else (1045.0 if channel == "15nm" else 1125.0)
    x0 = [f0_init] + [0.0] * len(clean_runs)
    bounds_l = [500.0] + [-0.08] * len(clean_runs)
    bounds_u = [1400.0] + [0.08] * len(clean_runs)

    sol = least_squares(
        residuals,
        x0,
        bounds=(bounds_l, bounds_u),
        loss="soft_l1",
        f_scale=0.5,
    )

    f01_0_opt = float(sol.x[0])
    dTs_opt = sol.x[1:]
    dataset_offsets = {
        cr["run_id"]: float(dT) for cr, dT in zip(clean_runs, dTs_opt)
    }

    # Pool offset-corrected data
    all_f01 = np.concatenate([cr["f01"] for cr in clean_runs])
    all_T_corr = np.concatenate([cr["T_svp"] + dT for cr, dT in zip(clean_runs, dTs_opt)])

    # Construct consensus monotonic PCHIP curve T_cal(f01) from binned medians
    n_bins = 80
    f_bins = np.linspace(np.min(all_f01), np.max(all_f01), n_bins + 1)
    f_centers, T_medians = [], []
    for b0, b1 in zip(f_bins[:-1], f_bins[1:]):
        m = (all_f01 >= b0) & (all_f01 <= b1)
        if np.sum(m) >= 2:
            f_centers.append(float(np.median(all_f01[m])))
            T_medians.append(float(np.median(all_T_corr[m])))

    f_centers = np.array(f_centers)
    # Mode 0 frequency strictly decreases as temperature increases
    # As f01 increases, T must strictly decrease
    T_mono = np.maximum.accumulate(np.array(T_medians)[::-1])[::-1]
    interpolator = PchipInterpolator(f_centers, T_mono, extrapolate=True)

    # Calculate bulk agreement metrics on calibrated consensus
    T_cal_all = interpolator(all_f01)
    rhosb_all = ref.total_density(T_cal_all) * (all_f01 / f01_0_opt)**2
    rhos_ref_all = ref.superfluid_density(T_cal_all)

    mask_bulk = (T_cal_all >= 1.25) & (T_cal_all <= 2.05) & (rhos_ref_all > 0)
    diff = rhosb_all[mask_bulk] - rhos_ref_all[mask_bulk]
    rmse_bulk = float(np.sqrt(np.mean(diff**2)))
    rel_err_bulk = float(np.median(np.abs(diff) / rhos_ref_all[mask_bulk]))

    # Compute critical scaling exponent zeta in critical region t in [1e-4, 0.05]
    T_lambda = 2.1768
    # Map f01 directly through bulk reference curve
    frac_grid = ref.rhos / ref.rho
    sort_i = np.argsort(frac_grid)
    T_from_frac = interp1d(frac_grid[sort_i], ref.T_rhos[sort_i], bounds_error=False, fill_value=np.nan)
    T_bulk_all = T_from_frac((all_f01 / f01_0_opt)**2)
    t_red = (T_lambda - T_bulk_all) / T_lambda
    m_crit = (t_red > 1e-4) & (t_red < 0.05) & np.isfinite(rhosb_all) & (rhosb_all > 0)
    if np.sum(m_crit) >= 10:
        p_crit = np.polyfit(np.log(t_red[m_crit]), np.log(rhosb_all[m_crit]), 1)
        critical_exponent = float(p_crit[0])
    else:
        critical_exponent = np.nan

    return FrequencyCalibrationResult(
        channel=channel,
        f01_ref=f_centers,
        T_ref=T_mono,
        f01_min=float(f_centers[0]),
        f01_max=float(f_centers[-1]),
        f01_0=f01_0_opt,
        dataset_offsets=dataset_offsets,
        rmse_bulk=rmse_bulk,
        rel_err_bulk=rel_err_bulk,
        critical_exponent=critical_exponent,
        interpolator=interpolator,
    )


# Backward compatibility alias
build_frequency_calibration = optimize_self_consistent_calibration


def align_channel_runs(
    channel: str,
    calibrator: FrequencyCalibrationResult,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Apply self-consistent calibration to all runs of a channel, align them on a unified temperature axis,
    and compute pressure-to-temperature drift for each run.

    Returns
    -------
    combined_data : dict
        Merged arrays: T, f01, f02, P, mod, run_id, drift, etc.
    run_summaries : list of dict
        Per-run drift statistics and parameters.
    """
    runs = load_channel_runs(channel)
    ref = ReferenceThermodynamics.get_instance()
    from kt_analysis.fitting import PtoT

    all_T = []
    all_f01 = []
    all_f02 = []
    all_P = []
    all_mod = []
    all_run_ids = []
    all_drift = []
    all_T_corr = []

    run_summaries = []

    for r in runs:
        run_id = r.get("run_id", "unknown")
        mod = r.get("mod", 10)
        f01 = np.array(r.get("f01_dir (Hz)", r.get("f01 (Hz)")))
        f02 = np.array(r.get("f02_dir (Hz)", r.get("f02 (Hz)")))
        P = np.array(r.get("pressure (Torr)"))

        valid = filter_valid_superfluid_points(f01, f02, P, channel)
        if np.sum(valid) < 8:
            continue

        f01_val = f01[valid]
        f02_val = f02[valid]
        P_val = P[valid]
        T_svp_val = np.array([PtoT(p) for p in P_val])

        # Calibrated temperature from fundamental resonance frequency
        T_cal_val = calibrator(f01_val)

        # Offset-corrected temperature from per-run offset
        dT_opt = calibrator.dataset_offsets.get(run_id, 0.0)
        T_corr_val = T_svp_val + dT_opt

        # Drift between calibrated helium temperature and raw SVP temperature
        drift_val = T_cal_val - T_svp_val

        all_T.extend(T_cal_val)
        all_f01.extend(f01_val)
        all_f02.extend(f02_val)
        all_P.extend(P_val)
        all_mod.extend([mod] * len(T_cal_val))
        all_run_ids.extend([run_id] * len(T_cal_val))
        all_drift.extend(drift_val)
        all_T_corr.extend(T_corr_val)

        run_summaries.append({
            "run_id": run_id,
            "mod": mod,
            "n_points": len(T_cal_val),
            "T_min": float(np.min(T_cal_val)),
            "T_max": float(np.max(T_cal_val)),
            "dT_opt_mK": float(dT_opt * 1e3),
            "mean_drift_mK": float(np.nanmean(drift_val) * 1e3),
            "std_drift_mK": float(np.nanstd(drift_val) * 1e3),
            "f01": f01_val,
            "f02": f02_val,
            "T_cal": T_cal_val,
            "T_corr": T_corr_val,
            "T_svp": T_svp_val,
            "P": P_val,
        })

    sort_idx = np.argsort(all_T)
    combined = {
        "channel": channel,
        "T": np.array(all_T)[sort_idx],
        "T_corr": np.array(all_T_corr)[sort_idx],
        "f01": np.array(all_f01)[sort_idx],
        "f02": np.array(all_f02)[sort_idx],
        "P": np.array(all_P)[sort_idx],
        "mod": np.array(all_mod)[sort_idx],
        "run_id": np.array(all_run_ids)[sort_idx],
        "drift": np.array(all_drift)[sort_idx],
    }

    return combined, run_summaries


def calibrate_f01_0_bulk(
    T: np.ndarray,
    f01: np.ndarray,
    T_min: float = 1.25,
    T_max: float = 1.85,
) -> Tuple[float, float, float]:
    """
    Adjust T=0 limit frequency f01_0 to reproduce the expected bulk superfluid density
    from data/reference/Superfluid_density.txt.

    Objective:
      Minimize sum_i [ rho(T_i) * (f01_i / f01_0)^2 - rho_s,ref(T_i) ]^2

    Setting u = 1 / (f01_0^2), the exact analytical global minimum is:
      u* = sum(rho * f01^2 * rhos_ref) / sum((rho * f01^2)^2)
      f01_0 = 1 / sqrt(u*)

    Returns
    -------
    f01_0 : float
        Optimal 0 K limit frequency for mode 0 (Hz).
    rmse : float
        Root-mean-square error in kg/m^3.
    mean_rel_err : float
        Mean relative error |rhosb - rhos_ref| / rhos_ref.
    """
    ref = ReferenceThermodynamics.get_instance()
    mask = (T >= T_min) & (T <= T_max) & np.isfinite(f01) & (f01 > 0)
    T_fit = T[mask]
    f01_fit = f01[mask]

    rho_fit = ref.total_density(T_fit)
    rhos_ref_fit = ref.superfluid_density(T_fit)

    X = rho_fit * (f01_fit**2)
    Y = rhos_ref_fit

    # Exact global linear least-squares
    u_star = np.sum(X * Y) / np.sum(X**2)
    f01_0 = float(1.0 / np.sqrt(u_star))

    # Evaluate residuals
    rhosb_fit = rho_fit * (f01_fit**2) / (f01_0**2)
    residuals = rhosb_fit - rhos_ref_fit
    rmse = float(np.sqrt(np.mean(residuals**2)))
    mean_rel_err = float(np.mean(np.abs(residuals) / rhos_ref_fit))

    return f01_0, rmse, mean_rel_err


@dataclass
class RotonOptimizationResult:
    """Detailed results for a fixed 2D roton activation gap optimization."""

    gap_K: float
    f02_0: float
    lambda_val: float
    prefactor: float
    rmse_linear: float
    rmse_arrhenius: float
    r2_linear: float
    r2_arrhenius: float
    n_points: int


def optimize_f02_0_for_roton_gap(
    T: np.ndarray,
    f01: np.ndarray,
    f02: np.ndarray,
    f01_0: float,
    Dc_nm: float,
    gap_K: float,
    fit_prefactor: bool = False,
    T_min: float = 1.30,
    T_max: float = 1.70,
) -> RotonOptimizationResult:
    """
    Adjust T=0 limit frequency of antisymmetric mode (f02_0) to find best fit to 2D roton model.

    Measured deficit:
      Delta rho_s(T; lambda) = rhosb(T) - lambda * rho(T) * (f02^2 - f01^2)
      where lambda = 1 / (f02_0^2 - f01_0^2).

    Theoretical model:
      M(T; Delta) = prefactor * (A_rot / (Dc * sqrt(T))) * exp(-Delta / T)

    When fit_prefactor=False: prefactor is fixed to 1.0 (exact 1-parameter analytical solution for lambda).
    When fit_prefactor=True: jointly fits (lambda, prefactor) using 2-variable linear least squares.
    """
    ref = ReferenceThermodynamics.get_instance()
    mask = (T >= T_min) & (T <= T_max) & np.isfinite(f01) & np.isfinite(f02) & (f02 > f01)
    T_fit = T[mask]
    f01_fit = f01[mask]
    f02_fit = f02[mask]

    rho_fit = ref.total_density(T_fit)
    rhosb_fit = rho_fit * (f01_fit**2) / (f01_0**2)

    # Independent variable X: rho * (f02^2 - f01^2)
    X = rho_fit * (f02_fit**2 - f01_fit**2)
    # Roton model with unit prefactor:
    M = roton_channel_density(T_fit, gap_K, Dc_nm, prefactor=1.0)

    if not fit_prefactor:
        prefactor = 1.0
        # Minimize sum_i [ rhosb_i - lambda * X_i - M_i ]^2
        # => lambda* = sum(X_i * (rhosb_i - M_i)) / sum(X_i^2)
        Y = rhosb_fit - M
        lambda_star = float(np.sum(X * Y) / np.sum(X**2))
    else:
        # Joint 2-parameter linear fit: rhosb_i = lambda * X_i + prefactor * M_i
        # Design matrix A_mat = [X, M]
        A_mat = np.column_stack([X, M])
        pars, _, _, _ = np.linalg.lstsq(A_mat, rhosb_fit, rcond=None)
        lambda_star = float(pars[0])
        prefactor = float(pars[1])

    # Convert lambda to f02_0
    if lambda_star <= 0:
        f02_0 = np.nan
        lambda_star = np.nan
    else:
        f02_0 = float(np.sqrt(f01_0**2 + 1.0 / lambda_star))

    # Evaluate fitted excess normal fluid density
    drhos_fit = rhosb_fit - lambda_star * X
    model_pred = prefactor * M

    # Linear-space metrics
    res_lin = drhos_fit - model_pred
    rmse_linear = float(np.sqrt(np.mean(res_lin**2)))
    ss_tot_lin = np.sum((drhos_fit - np.mean(drhos_fit))**2)
    r2_linear = float(1.0 - np.sum(res_lin**2) / max(ss_tot_lin, 1e-12))

    # Arrhenius space metrics: ln(Delta rho_n * sqrt(T)) vs 1/T
    pos_mask = (drhos_fit > 0) & (model_pred > 0)
    if np.sum(pos_mask) >= 5:
        y_arr = np.log(drhos_fit[pos_mask] * np.sqrt(T_fit[pos_mask]))
        y_model = np.log(model_pred[pos_mask] * np.sqrt(T_fit[pos_mask]))
        res_arr = y_arr - y_model
        rmse_arrhenius = float(np.sqrt(np.mean(res_arr**2)))
        ss_tot_arr = np.sum((y_arr - np.mean(y_arr))**2)
        r2_arrhenius = float(1.0 - np.sum(res_arr**2) / max(ss_tot_arr, 1e-12))
    else:
        rmse_arrhenius = np.nan
        r2_arrhenius = np.nan

    return RotonOptimizationResult(
        gap_K=gap_K,
        f02_0=f02_0,
        lambda_val=lambda_star,
        prefactor=prefactor,
        rmse_linear=rmse_linear,
        rmse_arrhenius=rmse_arrhenius,
        r2_linear=r2_linear,
        r2_arrhenius=r2_arrhenius,
        n_points=len(T_fit),
    )


def scan_roton_gaps(
    T: np.ndarray,
    f01: np.ndarray,
    f02: np.ndarray,
    f01_0: float,
    Dc_nm: float,
    gaps: Optional[np.ndarray] = None,
    fit_prefactor: bool = False,
    T_min: float = 1.30,
    T_max: float = 1.70,
) -> List[RotonOptimizationResult]:
    """
    Scan a grid of 2D roton activation gaps from ~4.8 K to 6.8 K.
    """
    if gaps is None:
        gaps = np.linspace(4.8, 6.8, 81)

    results = []
    for g in gaps:
        res = optimize_f02_0_for_roton_gap(
            T, f01, f02, f01_0, Dc_nm, gap_K=float(g),
            fit_prefactor=fit_prefactor, T_min=T_min, T_max=T_max,
        )
        results.append(res)
    return results


def run_complete_roton_analysis(save_figures: bool = True) -> Dict[str, Any]:
    """
    Execute full multi-channel self-consistent calibration, critical scaling,
    bulk matching, and roton gap selection across 10 nm, 15 nm, and 20 nm channels.
    """
    channels = ["10nm", "15nm", "20nm"]
    dc_map = {"10nm": 10.0, "15nm": 15.0, "20nm": 20.0}

    channel_results = {}

    print("=" * 75)
    print("STARTING SELF-CONSISTENT ROTON & MULTI-DATASET ANALYSIS (10nm, 15nm, 20nm)")
    print("=" * 75)

    for ch in channels:
        Dc_nm = dc_map[ch]
        print(f"\n[{ch}] Step 1: Jointly optimizing f01_0 and per-dataset T_SVP offsets...")
        calibrator = optimize_self_consistent_calibration(ch)
        f01_0 = calibrator.f01_0
        print(f"[{ch}] Optimal f01_0 = {f01_0:.2f} Hz (RMSE = {calibrator.rmse_bulk:.3f} kg/m^3, median rel err = {calibrator.rel_err_bulk*100:.2f}%)")
        print(f"[{ch}] Superfluid critical scaling exponent: zeta = {calibrator.critical_exponent:.4f} (expected ~0.67)")

        print(f"[{ch}] Step 2: Merging all runs and aligning to self-consistent T_cal(f01)...")
        combined, run_summaries = align_channel_runs(ch, calibrator)
        print(f"[{ch}] Merged {len(run_summaries)} runs, total points: {len(combined['T'])}")
        for r in run_summaries:
            print(f"  Run {r['run_id']} (mod={r['mod']}): N={r['n_points']}, offset dT = {r['dT_opt_mK']:+6.2f} mK, mean drift = {r['mean_drift_mK']:+6.2f} mK")

        print(f"[{ch}] Step 3: Scanning 2D roton activation gaps [4.8 to 6.8 K]...")
        # Mode 1: Fixed theoretical prefactor (A = 1)
        scan_fixed = scan_roton_gaps(
            combined["T"], combined["f01"], combined["f02"], f01_0, Dc_nm,
            fit_prefactor=False, T_min=1.35, T_max=1.70,
        )
        # Mode 2: Free prefactor (float A)
        scan_free = scan_roton_gaps(
            combined["T"], combined["f01"], combined["f02"], f01_0, Dc_nm,
            fit_prefactor=True, T_min=1.35, T_max=1.70,
        )

        # Find best gaps
        rmses_fixed = [r.rmse_linear for r in scan_fixed]
        best_idx_fixed = int(np.argmin(rmses_fixed))
        best_fixed = scan_fixed[best_idx_fixed]

        rmses_free = [r.rmse_linear for r in scan_free]
        best_idx_free = int(np.argmin(rmses_free))
        best_free = scan_free[best_idx_free]

        # Gap where free prefactor A is closest to 1.0 (exact physical correspondence)
        pref_diffs = [abs(r.prefactor - 1.0) for r in scan_free]
        best_idx_pref = int(np.argmin(pref_diffs))
        best_pref = scan_free[best_idx_pref]

        print(f"[{ch}] Best roton gap (Fixed prefactor A=1): Delta = {best_fixed.gap_K:.2f} K, f02_0 = {best_fixed.f02_0:.2f} Hz, RMSE = {best_fixed.rmse_linear:.4f} kg/m^3, R^2 = {best_fixed.r2_linear:.4f}")
        print(f"[{ch}] Best roton gap (Free prefactor A):   Delta = {best_free.gap_K:.2f} K, A = {best_free.prefactor:.3f}, f02_0 = {best_free.f02_0:.2f} Hz, RMSE = {best_free.rmse_linear:.4f} kg/m^3, R^2 = {best_free.r2_linear:.4f}")
        print(f"[{ch}] Roton gap where A = 1.0:              Delta = {best_pref.gap_K:.2f} K, A = {best_pref.prefactor:.3f}, RMSE = {best_pref.rmse_linear:.4f} kg/m^3")

        # Specific highlighted gap comparisons
        specific_gaps = [5.0, 5.25, 5.5, 5.75, 6.0, 6.25, 6.5]
        highlighted_fixed = [
            optimize_f02_0_for_roton_gap(combined["T"], combined["f01"], combined["f02"], f01_0, Dc_nm, g, fit_prefactor=False)
            for g in specific_gaps
        ]
        highlighted_free = [
            optimize_f02_0_for_roton_gap(combined["T"], combined["f01"], combined["f02"], f01_0, Dc_nm, g, fit_prefactor=True)
            for g in specific_gaps
        ]

        print(f"\n[{ch}] Table of Fixed-Gap Evaluations (Fixed A=1 vs Free A):")
        print(f"  {'Gap (K)':<8} | {'f02_0 (Hz)':<10} | {'RMSE_fix':<10} | {'R2_fix':<8} | {'A_free':<8} | {'RMSE_free':<10} | {'R2_free':<8}")
        print("  " + "-" * 72)
        for h_fix, h_free in zip(highlighted_fixed, highlighted_free):
            print(
                f"  {h_fix.gap_K:<8.2f} | {h_fix.f02_0:<10.2f} | {h_fix.rmse_linear:<10.4f} | {h_fix.r2_linear:<8.4f} | "
                f"{h_free.prefactor:<8.3f} | {h_free.rmse_linear:<10.4f} | {h_free.r2_linear:<8.4f}"
            )

        channel_results[ch] = {
            "Dc_nm": Dc_nm,
            "calibrator": calibrator,
            "combined": combined,
            "run_summaries": run_summaries,
            "f01_0": f01_0,
            "rmse_bulk": calibrator.rmse_bulk,
            "rel_err_bulk": calibrator.rel_err_bulk,
            "critical_exponent": calibrator.critical_exponent,
            "scan_fixed": scan_fixed,
            "scan_free": scan_free,
            "best_fixed": best_fixed,
            "best_free": best_free,
            "best_pref": best_pref,
            "highlighted_fixed": highlighted_fixed,
            "highlighted_free": highlighted_free,
        }

    if save_figures:
        print("\n" + "=" * 75)
        print("GENERATING PUBLICATION DIAGNOSTIC FIGURES")
        print("=" * 75)
        plot_frequency_drift_and_collapse(channel_results)
        plot_bulk_superfluid_calibration(channel_results)
        plot_critical_scaling_suite(channel_results)
        plot_roton_gap_optimization_suite(channel_results)

    return channel_results


def plot_critical_scaling_suite(results: Dict[str, Any]) -> plt.Figure:
    """
    Generate diagnostic figure showing critical scaling of bare superfluid density near T_lambda.
    
    Verifies that rho_sb(T) scales as ((T_lambda - T)/T_lambda)^0.67 across 10 nm, 15 nm, and 20 nm channels.
    """
    ref = ReferenceThermodynamics.get_instance()
    T_lambda = 2.1768

    frac_grid = ref.rhos / ref.rho
    sort_i = np.argsort(frac_grid)
    T_from_frac = interp1d(frac_grid[sort_i], ref.T_rhos[sort_i], bounds_error=False, fill_value=np.nan)

    channels = ["10nm", "15nm", "20nm"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey="row", constrained_layout=True)

    for col, ch in enumerate(channels):
        cr = results[ch]
        comb = cr["combined"]
        f01_0 = cr["f01_0"]
        f01 = comb["f01"]
        T_corr = comb.get("T_corr", comb["T"])

        frac = (f01 / f01_0)**2
        T_bulk = T_from_frac(frac)
        rhosb_bulk = ref.total_density(T_bulk) * frac
        t_bulk = (T_lambda - T_bulk) / T_lambda

        # SVP comparison points
        rhosb_svp = ref.total_density(T_corr) * frac
        t_svp = (T_lambda - T_corr) / T_lambda

        # Row 1: Log-log scaling
        ax0 = axes[0, col]
        m0 = (t_bulk > 1e-4) & (t_bulk < 0.3) & np.isfinite(rhosb_bulk) & (rhosb_bulk > 0)
        ax0.loglog(t_bulk[m0], rhosb_bulk[m0], ".", color="tab:blue", alpha=0.35, markersize=3, label=r"Data via $T_{\mathrm{cal}}(f_{01})$")

        m_s = (t_svp > 1e-3) & (t_svp < 0.3) & np.isfinite(rhosb_svp) & (rhosb_svp > 0)
        ax0.loglog(t_svp[m_s], rhosb_svp[m_s], "x", color="tab:gray", alpha=0.15, markersize=2, label=r"Data via $T_{\mathrm{SVP}}+\Delta T_k$")

        t_ref = (T_lambda - ref.T_rhos) / T_lambda
        m_ref = (t_ref > 1e-4) & (t_ref < 0.3) & (ref.rhos > 0)
        ax0.loglog(t_ref[m_ref], ref.rhos[m_ref], "k--", lw=1.2, label="Reference")

        t_asympt = np.logspace(-4, -1, 100)
        rhos_at_1e2 = float(np.interp(0.01, t_ref[m_ref][::-1], ref.rhos[m_ref][::-1]))
        asympt = rhos_at_1e2 * (t_asympt / 0.01)**0.6717
        ax0.loglog(t_asympt, asympt, "r:", lw=2, label=r"Critical scaling $\propto t^{0.67}$")
        ax0.set_title(f"{ch} ($f_{{01,0}} = {f01_0:.1f}$ Hz, $\\zeta = {cr['critical_exponent']:.4f}$)", fontsize=11)
        ax0.grid(True, which="both", ls=":", alpha=0.5)

        # Row 2: Compensated amplitude rho_sb / t^0.6717
        ax1 = axes[1, col]
        amp_data = rhosb_bulk[m0] / (t_bulk[m0]**0.6717)
        amp_ref = ref.rhos[m_ref] / (t_ref[m_ref]**0.6717)
        ax1.semilogx(t_bulk[m0], amp_data, ".", color="tab:blue", alpha=0.35, markersize=3, label=r"Data $\rho_{sb} / t^{0.67}$")
        ax1.semilogx(t_ref[m_ref], amp_ref, "k--", lw=1.5, label="Reference amplitude")
        ax1.axhline(rhos_at_1e2 / (0.01**0.6717), color="r", ls=":", lw=2, label=r"Asymptotic constant $\rho_0$")
        ax1.set_xlabel(r"Reduced temperature $t = (T_\lambda - T)/T_\lambda$", fontsize=10)
        ax1.set_xlim(1e-4, 0.4)
        ax1.set_ylim(200, 450)
        ax1.grid(True, which="both", ls=":", alpha=0.5)

    axes[0, 0].set_ylabel(r"$\rho_{sb}$ (kg/m$^3$)", fontsize=10)
    axes[0, 0].legend(loc="lower right", frameon=True, fontsize=8)
    axes[1, 0].set_ylabel(r"$\rho_{sb} / t^{0.6717}$ (kg/m$^3$)", fontsize=10)
    axes[1, 0].legend(loc="lower left", frameon=True, fontsize=8)

    out_p = get_figure_path("critical_scaling_rhos.pdf")
    fig.savefig(out_p, dpi=300)
    png_p = out_p.with_suffix(".png")
    fig.savefig(png_p, dpi=200)
    print(f"Saved critical scaling figure: {out_p} and {png_p}")
    return fig


def plot_frequency_drift_and_collapse(results: Dict[str, Any]) -> plt.Figure:
    """Generate diagnostic figure showing pressure drift and modulation depth collapse."""
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 8.5), constrained_layout=True)

    channels = ["10nm", "15nm", "20nm"]
    colors_mod = {10: "tab:blue", 20: "tab:orange", 50: "tab:green", "N/A": "tab:purple"}

    for col, ch in enumerate(channels):
        cr = results[ch]
        combined = cr["combined"]
        summaries = cr["run_summaries"]

        # Row 1: f01 vs SVP temperature (showing raw drift)
        ax1 = axes[0, col]
        for r in summaries:
            mod = r["mod"]
            c = colors_mod.get(mod, "gray")
            ax1.plot(r["T_svp"], r["f01"], "o", ms=1.5, alpha=0.5, color=c, label=f"mod={mod} ({r['run_id']})")
        # Consensus curve
        ax1.plot(cr["calibrator"].T_ref, cr["calibrator"].f01_ref, "k-", lw=1.5, label=r"Consensus $T_{\mathrm{cal}}(f_{01})$")
        ax1.set_title(f"{ch} Frequency vs SVP $T$", fontsize=9, fontweight="bold")
        ax1.set_xlabel(r"$T_{\mathrm{svp}}$ (K)", fontsize=8)
        ax1.set_ylabel(r"$f_{01}$ (Hz)", fontsize=8)
        ax1.tick_params(labelsize=7)
        if col == 0:
            ax1.legend(loc="upper right", fontsize=6, framealpha=0.5)

        # Row 2: Inferred temperature drift Delta T vs calibrated T
        ax2 = axes[1, col]
        for r in summaries:
            mod = r["mod"]
            c = colors_mod.get(mod, "gray")
            drift_mK = (r["T_cal"] - r["T_svp"]) * 1e3
            ax2.plot(r["T_cal"], drift_mK, "o", ms=1.5, alpha=0.5, color=c, label=f"mod={mod}")
            # Show fitted constant offset dT_opt
            ax2.axhline(r["dT_opt_mK"], color=c, ls=":", lw=0.8, alpha=0.7)
        ax2.axhline(0, color="black", ls="--", lw=0.8)
        ax2.set_title(rf"{ch} Helium Volume Drift $\Delta T$", fontsize=9)
        ax2.set_xlabel(r"$T_{\mathrm{cal}}$ (K)", fontsize=8)
        ax2.set_ylabel(r"$T_{\mathrm{cal}} - T_{\mathrm{svp}}$ (mK)", fontsize=8)
        ax2.tick_params(labelsize=7)

        # Row 3: Acoustic branch collapse: (f02^2 - f01^2) vs f01^2
        ax3 = axes[2, col]
        for r in summaries:
            mod = r["mod"]
            c = colors_mod.get(mod, "gray")
            split = (r["f02"]**2 - r["f01"]**2) * 1e-6
            f01_sq = (r["f01"]**2) * 1e-6
            ax3.plot(f01_sq, split, "o", ms=1.5, alpha=0.4, color=c)
        ax3.set_title(f"{ch} Branch Collapse across Mods", fontsize=9)
        ax3.set_xlabel(r"$f_{01}^2$ ($10^6$ Hz$^2$)", fontsize=8)
        ax3.set_ylabel(r"$f_{02}^2 - f_{01}^2$ ($10^6$ Hz$^2$)", fontsize=8)
        ax3.tick_params(labelsize=7)

    out_p = get_figure_path("calibration_f01_T_all.pdf")
    fig.savefig(out_p, dpi=300)
    fig.savefig(out_p.with_suffix(".png"), dpi=200)
    print(f"Saved drift and calibration figure: {out_p}")
    return fig


def plot_bulk_superfluid_calibration(results: Dict[str, Any]) -> plt.Figure:
    """Generate figure showing fundamental mode bare superfluid density reproduction of reference."""
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.0), constrained_layout=True)
    ref = ReferenceThermodynamics.get_instance()
    channels = ["10nm", "15nm", "20nm"]

    for col, ch in enumerate(channels):
        cr = results[ch]
        comb = cr["combined"]
        f01_0 = cr["f01_0"]

        T = comb["T"]
        f01 = comb["f01"]
        rho = ref.total_density(T)
        rhos_ref = ref.superfluid_density(T)
        rhosb = rho * (f01**2) / (f01_0**2)

        # Row 1: rhosb vs T overlaid on Superfluid_density.txt
        ax1 = axes[0, col]
        # Reference curve
        T_fine = np.linspace(1.2, 2.176, 500)
        ax1.plot(T_fine, ref.superfluid_density(T_fine), "k-", lw=1.2, label=r"Bulk reference (Brooks & Donnelly)")
        ax1.plot(T, rhosb, "o", ms=1.5, alpha=0.6, color="tab:blue", label=f"{ch} data ($f_{{01,0}}={f01_0:.1f}$ Hz)")
        ax1.set_title(f"{ch} Bare Superfluid Density $\\rho_{{sb}}$", fontsize=9, fontweight="bold")
        ax1.set_xlabel("Temperature (K)", fontsize=8)
        ax1.set_ylabel(r"$\rho_s$ (kg m$^{-3}$)", fontsize=8)
        ax1.set_xlim([1.2, 2.18])
        ax1.set_ylim([0, 150])
        ax1.tick_params(labelsize=7)
        if col == 0:
            ax1.legend(loc="lower left", fontsize=7, framealpha=0.6)

        # Row 2: Relative error (rhosb - rhos_ref) / rhos_ref in %
        ax2 = axes[1, col]
        rel_diff = (rhosb - rhos_ref) / np.maximum(rhos_ref, 1.0) * 100.0
        mask_window = (T >= 1.25) & (T <= 2.10)
        ax2.plot(T[mask_window], rel_diff[mask_window], "o", ms=1.5, alpha=0.5, color="tab:blue")
        ax2.axhline(0, color="black", ls="--", lw=0.8)
        ax2.axvspan(1.25, 2.05, color="gray", alpha=0.15, label="Superfluid window")
        ax2.set_title(f"{ch} Calibration Error (Median {cr['rel_err_bulk']*100:.2f}%)", fontsize=9)
        ax2.set_xlabel("Temperature (K)", fontsize=8)
        ax2.set_ylabel(r"$(\rho_{sb} - \rho_s^{\mathrm{ref}}) / \rho_s^{\mathrm{ref}}$ (%)", fontsize=8)
        ax2.set_xlim([1.2, 2.15])
        ax2.set_ylim([-3.0, 3.0])
        ax2.tick_params(labelsize=7)
        if col == 0:
            ax2.legend(loc="lower right", fontsize=7)

    out_p = get_figure_path("bulk_rhos_calibration.pdf")
    fig.savefig(out_p, dpi=300)
    fig.savefig(out_p.with_suffix(".png"), dpi=200)
    print(f"Saved bulk calibration figure: {out_p}")
    return fig


def plot_roton_gap_optimization_suite(results: Dict[str, Any]) -> plt.Figure:
    """Generate figure comparing 2D roton activation gap goodness-of-fit and Arrhenius plots."""
    fig, axes = plt.subplots(3, 3, figsize=(11.0, 8.5), constrained_layout=True)
    channels = ["10nm", "15nm", "20nm"]

    for col, ch in enumerate(channels):
        cr = results[ch]
        comb = cr["combined"]
        f01_0 = cr["f01_0"]
        Dc_nm = cr["Dc_nm"]

        scan_fixed = cr["scan_fixed"]
        scan_free = cr["scan_free"]
        best_fixed = cr["best_fixed"]
        best_pref = cr["best_pref"]

        gaps = np.array([r.gap_K for r in scan_fixed])
        rmse_fixed = np.array([r.rmse_linear for r in scan_fixed])
        rmse_free = np.array([r.rmse_linear for r in scan_free])
        a_free = np.array([r.prefactor for r in scan_free])
        f02_0_fixed = np.array([r.f02_0 for r in scan_fixed])

        # Row 1: Goodness of fit (RMSE) vs roton gap Delta
        ax1 = axes[0, col]
        ax1.plot(gaps, rmse_fixed, "b-", lw=1.5, label="Fixed prefactor ($A=1$)")
        ax1.plot(gaps, rmse_free, "r--", lw=1.2, label="Free prefactor ($A$)")
        ax1.axvline(best_fixed.gap_K, color="blue", ls=":", lw=1.0, label=rf"Min fix: $\Delta={best_fixed.gap_K:.2f}$ K")
        ax1.axvline(best_pref.gap_K, color="black", ls="-.", lw=1.0, label=rf"$A=1.0$: $\Delta={best_pref.gap_K:.2f}$ K")
        ax1.set_title(f"{ch} Roton Gap Goodness of Fit", fontsize=9, fontweight="bold")
        ax1.set_xlabel(r"2D Roton Gap $\Delta / k_B$ (K)", fontsize=8)
        ax1.set_ylabel(r"RMSE (kg m$^{-3}$)", fontsize=8)
        ax1.set_xlim([4.8, 6.8])
        ax1.tick_params(labelsize=7)
        if col == 0:
            ax1.legend(loc="upper right", fontsize=6, framealpha=0.5)

        # Row 2: Fitted prefactor A and tuned f02_0 vs Delta
        ax2 = axes[1, col]
        color = "tab:purple"
        ax2.set_xlabel(r"2D Roton Gap $\Delta / k_B$ (K)", fontsize=8)
        ax2.set_ylabel(r"Prefactor $A$ (Free fit)", color=color, fontsize=8)
        ax2.plot(gaps, a_free, color=color, lw=1.5)
        ax2.axhline(1.0, color="gray", ls="--", lw=0.8)
        ax2.tick_params(axis="y", labelcolor=color, labelsize=7)
        ax2.tick_params(axis="x", labelsize=7)
        ax2.set_xlim([4.8, 6.8])

        ax2_r = ax2.twinx()
        color_r = "tab:orange"
        ax2_r.set_ylabel(r"Tuned $f_{02,0}$ (Hz)", color=color_r, fontsize=8)
        ax2_r.plot(gaps, f02_0_fixed, color=color_r, lw=1.2, ls="--")
        ax2_r.tick_params(axis="y", labelcolor=color_r, labelsize=7)
        ax2.set_title(f"{ch} Prefactor $A$ & Limit $f_{{02,0}}$", fontsize=9)

        # Row 3: Arrhenius plot ln(Delta rho_n * sqrt(T)) vs 1/T for selected gaps
        ax3 = axes[2, col]
        ref = ReferenceThermodynamics.get_instance()
        T_arr = comb["T"]
        f01_arr = comb["f01"]
        f02_arr = comb["f02"]
        rho_arr = ref.total_density(T_arr)

        mask_p = (T_arr >= 1.35) & (T_arr <= 1.75)
        T_p = T_arr[mask_p]
        f01_p = f01_arr[mask_p]
        f02_p = f02_arr[mask_p]
        rho_p = rho_arr[mask_p]
        inv_T = 1.0 / T_p

        # For the best fixed-gap result:
        f02_0_opt = best_fixed.f02_0
        rhosb_p = rho_p * (f01_p**2) / (f01_0**2)
        rhosc_p = rho_p * (f02_p**2 - f01_p**2) / (f02_0_opt**2 - f01_0**2)
        drhos_p = rhosb_p - rhosc_p

        pos_mask = drhos_p > 0
        if np.sum(pos_mask) > 5:
            y_data = np.log(drhos_p[pos_mask] * np.sqrt(T_p[pos_mask]))
            ax3.plot(inv_T[pos_mask], y_data, "o", ms=2.0, alpha=0.4, color="gray", label="Data")

            # Compare theoretical slope lines for Delta = 5.0, 5.5, 6.0, 6.5 K
            palette = {"5.0": "tab:blue", "5.5": "tab:green", "6.0": "tab:orange", "6.5": "tab:red"}
            inv_T_line = np.linspace(0.57, 0.74, 100)
            T_line = 1.0 / inv_T_line
            for g_val in [5.0, 5.5, 6.0, 6.5]:
                h_res = optimize_f02_0_for_roton_gap(comb["T"], comb["f01"], comb["f02"], f01_0, Dc_nm, g_val, fit_prefactor=False)
                y_theo = np.log(roton_channel_density(T_line, g_val, Dc_nm, prefactor=1.0) * np.sqrt(T_line))
                ax3.plot(inv_T_line, y_theo, "-", lw=1.2, color=palette[str(g_val)], label=rf"$\Delta={g_val}$ K")

        ax3.set_title(f"{ch} Arrhenius Scaling", fontsize=9)
        ax3.set_xlabel(r"$1/T$ (K$^{-1}$)", fontsize=8)
        ax3.set_ylabel(r"$\ln(\Delta\rho_n \sqrt{T})$", fontsize=8)
        ax3.set_xlim([0.56, 0.74])
        ax3.tick_params(labelsize=7)
        if col == 0:
            ax3.legend(loc="lower left", fontsize=6, framealpha=0.5)

    out_p = get_figure_path("roton_gap_scan.pdf")
    fig.savefig(out_p, dpi=300)
    fig.savefig(out_p.with_suffix(".png"), dpi=200)
    print(f"Saved roton gap optimization suite: {out_p}")
    return fig


if __name__ == "__main__":
    run_complete_roton_analysis(save_figures=True)

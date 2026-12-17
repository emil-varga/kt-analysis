"""
Self-consistent frequency-to-temperature calibration, bulk superfluid density matching,
and 2D roton activation gap optimization across 10 nm, 15 nm, and 20 nm channels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator, interp1d
from scipy.optimize import least_squares

from kt_analysis.ahns import rhon_ch
from kt_analysis.config import (
    A_ROT_THEO,
    CHANNEL_NAMES,
    CHANNELS,
    HBAR,
    K0_ROTON,
    KB,
    M_HE4,
    M_STAR,
    T_LAMBDA_BULK_REF,
    get_figure_path,
)
from kt_analysis.fitting import PtoT
from kt_analysis.process_all_data import load_channel_runs
from kt_analysis.superfluid_density import ReferenceThermodynamics

# Aliases kept for backwards compatibility
M4 = M_HE4
MSTAR = M_STAR
K0 = K0_ROTON


def roton_2d_density(T: np.ndarray | float, gap_K: float, prefactor: float = 1.0) -> np.ndarray | float:
    """Theoretical 2D roton normal-fluid areal density (kg/m^2)."""
    T_safe = np.maximum(np.asarray(T, dtype=float), 1e-4)
    rhon = rhon_ch(T_safe, gap=gap_K, prefactor=prefactor)
    return float(rhon) if np.ndim(T) == 0 else rhon


def roton_channel_density(
    T: np.ndarray | float,
    gap_K: float,
    Dc_nm: float,
    prefactor: float = 1.0,
) -> np.ndarray | float:
    """Volumetric 2D roton normal-fluid enhancement rho_n^2D(T) / Dc (kg/m^3)."""
    return roton_2d_density(T, gap_K, prefactor=prefactor) / (Dc_nm * 1e-9)


def _pressure_to_temp(P: np.ndarray) -> np.ndarray:
    P_arr = np.asarray(P, dtype=float)
    T_svp = np.full_like(P_arr, np.nan)
    ok = np.isfinite(P_arr) & (P_arr > 0)
    if np.any(ok):
        T_svp[ok] = PtoT(P_arr[ok])
    return T_svp


def filter_valid_superfluid_points(
    f01: np.ndarray,
    f02: np.ndarray,
    P: np.ndarray,
    channel: str,
) -> np.ndarray:
    """Filter valid superfluid resonance points (excludes normal-state lock-on and unphysical fits)."""
    T_svp = _pressure_to_temp(P)
    valid = (
        np.isfinite(T_svp)
        & np.isfinite(f01)
        & np.isfinite(f02)
        & (T_svp >= 1.15)
        & (T_svp < 2.172)
        & (f01 > 20.0)
        & (f02 > f01 * 1.02)
        & ~((T_svp > 2.14) & (f01 > 350.0))
    )
    if channel == "10nm":
        valid &= f01 < 745.0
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
    dataset_offsets: dict[str, float]
    rmse_bulk: float
    rel_err_bulk: float
    critical_exponent: float
    interpolator: PchipInterpolator

    def __call__(self, f01: np.ndarray | float) -> np.ndarray | float:
        f_arr = np.asarray(f01, dtype=float)
        T_out = self.interpolator(np.clip(f_arr, self.f01_min, self.f01_max))
        if np.ndim(f01) == 0:
            return float(T_out) if f_arr > 10.0 else np.nan
        T_out = np.asarray(T_out, dtype=float)
        T_out[f_arr <= 10.0] = np.nan
        return T_out


def _bulk_T_from_fraction(ref: ReferenceThermodynamics) -> interp1d:
    frac_grid = ref.rhos / ref.rho
    order = np.argsort(frac_grid)
    return interp1d(frac_grid[order], ref.T_rhos[order], bounds_error=False, fill_value=np.nan)


def optimize_self_consistent_calibration(channel: str) -> FrequencyCalibrationResult:
    """Jointly optimize f01_0 and per-run SVP temperature offsets against bulk 4He superfluid density."""
    runs = load_channel_runs(channel)
    ref = ReferenceThermodynamics.get_instance()

    clean_runs = []
    for r in runs:
        f01 = np.asarray(r.get("f01_dir (Hz)", r.get("f01 (Hz)")), dtype=float)
        f02 = np.asarray(r.get("f02_dir (Hz)", r.get("f02 (Hz)")), dtype=float)
        P = np.asarray(r["pressure (Torr)"], dtype=float)
        valid = filter_valid_superfluid_points(f01, f02, P, channel)
        if np.sum(valid) >= 8:
            clean_runs.append({
                "run_id": r["run_id"],
                "mod": r.get("mod", 10),
                "f01": f01[valid],
                "f02": f02[valid],
                "P": P[valid],
                "T_svp": _pressure_to_temp(P[valid]),
            })

    if not clean_runs:
        raise ValueError(f"No valid runs found for channel {channel}.")

    def residuals(params):
        f01_0, dTs = params[0], params[1:]
        return np.concatenate([
            ref.total_density(np.clip(cr["T_svp"] + dT, 1.15, 2.1765)) * (cr["f01"] / f01_0) ** 2
            - ref.superfluid_density(np.clip(cr["T_svp"] + dT, 1.15, 2.1765))
            for cr, dT in zip(clean_runs, dTs)
        ])

    f0_init = {"10nm": 745.0, "15nm": 1045.0, "20nm": 1125.0}[channel]
    n_runs = len(clean_runs)
    sol = least_squares(
        residuals,
        [f0_init] + [0.0] * n_runs,
        bounds=([500.0] + [-0.08] * n_runs, [1400.0] + [0.08] * n_runs),
        loss="soft_l1",
        f_scale=0.5,
    )
    f01_0_opt, dTs_opt = float(sol.x[0]), sol.x[1:]
    dataset_offsets = {cr["run_id"]: float(dT) for cr, dT in zip(clean_runs, dTs_opt)}

    all_f01 = np.concatenate([cr["f01"] for cr in clean_runs])
    all_T_corr = np.concatenate([cr["T_svp"] + dT for cr, dT in zip(clean_runs, dTs_opt)])

    f_bins = np.linspace(np.min(all_f01), np.max(all_f01), 81)
    f_centers, T_medians = [], []
    for b0, b1 in zip(f_bins[:-1], f_bins[1:]):
        m = (all_f01 >= b0) & (all_f01 <= b1)
        if np.sum(m) >= 2:
            f_centers.append(float(np.median(all_f01[m])))
            T_medians.append(float(np.median(all_T_corr[m])))

    f_centers_arr = np.array(f_centers)
    T_mono = np.maximum.accumulate(np.array(T_medians)[::-1])[::-1]
    interpolator = PchipInterpolator(f_centers_arr, T_mono, extrapolate=True)

    T_cal_all = interpolator(all_f01)
    rhosb_all = ref.total_density(T_cal_all) * (all_f01 / f01_0_opt) ** 2
    rhos_ref_all = ref.superfluid_density(T_cal_all)
    mask_bulk = (T_cal_all >= 1.25) & (T_cal_all <= 2.05) & (rhos_ref_all > 0)
    diff = rhosb_all[mask_bulk] - rhos_ref_all[mask_bulk]
    rmse_bulk = float(np.sqrt(np.mean(diff**2)))
    rel_err_bulk = float(np.median(np.abs(diff) / rhos_ref_all[mask_bulk]))

    T_bulk_all = _bulk_T_from_fraction(ref)((all_f01 / f01_0_opt) ** 2)
    t_red = (T_LAMBDA_BULK_REF - T_bulk_all) / T_LAMBDA_BULK_REF
    m_crit = (t_red > 1e-4) & (t_red < 0.05) & np.isfinite(rhosb_all) & (rhosb_all > 0)
    critical_exponent = (
        float(np.polyfit(np.log(t_red[m_crit]), np.log(rhosb_all[m_crit]), 1)[0])
        if np.sum(m_crit) >= 10 else np.nan
    )

    return FrequencyCalibrationResult(
        channel=channel,
        f01_ref=f_centers_arr,
        T_ref=T_mono,
        f01_min=float(f_centers_arr[0]),
        f01_max=float(f_centers_arr[-1]),
        f01_0=f01_0_opt,
        dataset_offsets=dataset_offsets,
        rmse_bulk=rmse_bulk,
        rel_err_bulk=rel_err_bulk,
        critical_exponent=critical_exponent,
        interpolator=interpolator,
    )


build_frequency_calibration = optimize_self_consistent_calibration


def align_channel_runs(
    channel: str,
    calibrator: FrequencyCalibrationResult,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Align all valid runs of a channel onto the unified T_cal(f01) axis and compute per-run drift."""
    runs = load_channel_runs(channel)
    buckets: dict[str, list[Any]] = {k: [] for k in ("T", "T_corr", "f01", "f02", "P", "mod", "run_id", "drift")}
    run_summaries = []

    for r in runs:
        run_id, mod = r.get("run_id", "unknown"), r.get("mod", 10)
        f01 = np.asarray(r.get("f01_dir (Hz)", r.get("f01 (Hz)")), dtype=float)
        f02 = np.asarray(r.get("f02_dir (Hz)", r.get("f02 (Hz)")), dtype=float)
        P = np.asarray(r["pressure (Torr)"], dtype=float)

        valid = filter_valid_superfluid_points(f01, f02, P, channel)
        if np.sum(valid) < 8:
            continue

        f01_v, f02_v, P_v = f01[valid], f02[valid], P[valid]
        T_svp = _pressure_to_temp(P_v)
        T_cal = calibrator(f01_v)
        dT_opt = calibrator.dataset_offsets.get(run_id, 0.0)
        T_corr = T_svp + dT_opt
        drift = T_cal - T_svp

        buckets["T"].extend(T_cal)
        buckets["T_corr"].extend(T_corr)
        buckets["f01"].extend(f01_v)
        buckets["f02"].extend(f02_v)
        buckets["P"].extend(P_v)
        buckets["mod"].extend([mod] * len(T_cal))
        buckets["run_id"].extend([run_id] * len(T_cal))
        buckets["drift"].extend(drift)

        run_summaries.append({
            "run_id": run_id, "mod": mod, "n_points": len(T_cal),
            "T_min": float(np.min(T_cal)), "T_max": float(np.max(T_cal)),
            "dT_opt_mK": float(dT_opt * 1e3),
            "mean_drift_mK": float(np.nanmean(drift) * 1e3),
            "std_drift_mK": float(np.nanstd(drift) * 1e3),
            "f01": f01_v, "f02": f02_v, "T_cal": T_cal, "T_corr": T_corr, "T_svp": T_svp, "P": P_v,
        })

    order = np.argsort(buckets["T"])
    combined = {"channel": channel, **{k: np.array(v)[order] for k, v in buckets.items()}}
    return combined, run_summaries


def calibrate_f01_0_bulk(
    T: np.ndarray,
    f01: np.ndarray,
    T_min: float = 1.25,
    T_max: float = 1.85,
) -> tuple[float, float, float]:
    """Closed-form least-squares fit of f01_0 to reproduce bulk 4He superfluid density."""
    ref = ReferenceThermodynamics.get_instance()
    mask = (T >= T_min) & (T <= T_max) & np.isfinite(f01) & (f01 > 0)
    T_fit, f01_fit = T[mask], f01[mask]

    rho_fit = ref.total_density(T_fit)
    rhos_ref = ref.superfluid_density(T_fit)
    X = rho_fit * (f01_fit**2)
    f01_0 = float(1.0 / np.sqrt(np.sum(X * rhos_ref) / np.sum(X**2)))

    residuals = X / (f01_0**2) - rhos_ref
    return f01_0, float(np.sqrt(np.mean(residuals**2))), float(np.mean(np.abs(residuals) / rhos_ref))


@dataclass
class RotonOptimizationResult:
    """Results for a fixed 2D roton activation gap optimization."""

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
    """Closed-form linear least-squares optimization of f02_0 (and optional prefactor) for a fixed roton gap."""
    ref = ReferenceThermodynamics.get_instance()
    mask = (T >= T_min) & (T <= T_max) & np.isfinite(f01) & np.isfinite(f02) & (f02 > f01)
    T_fit, f01_fit, f02_fit = T[mask], f01[mask], f02[mask]

    rho_fit = ref.total_density(T_fit)
    rhosb_fit = rho_fit * (f01_fit / f01_0) ** 2
    X = rho_fit * (f02_fit**2 - f01_fit**2)
    M = roton_channel_density(T_fit, gap_K, Dc_nm, prefactor=1.0)

    if not fit_prefactor:
        prefactor = 1.0
        lambda_star = float(np.sum(X * (rhosb_fit - M)) / np.sum(X**2))
    else:
        pars, _, _, _ = np.linalg.lstsq(np.column_stack([X, M]), rhosb_fit, rcond=None)
        lambda_star, prefactor = float(pars[0]), float(pars[1])

    if lambda_star <= 0:
        f02_0, lambda_star = np.nan, np.nan
    else:
        f02_0 = float(np.sqrt(f01_0**2 + 1.0 / lambda_star))

    drhos_fit = rhosb_fit - lambda_star * X
    model_pred = prefactor * M
    res_lin = drhos_fit - model_pred
    rmse_linear = float(np.sqrt(np.mean(res_lin**2)))
    r2_linear = float(1.0 - np.sum(res_lin**2) / max(np.sum((drhos_fit - np.mean(drhos_fit)) ** 2), 1e-12))

    pos = (drhos_fit > 0) & (model_pred > 0)
    if np.sum(pos) >= 5:
        y_arr = np.log(drhos_fit[pos] * np.sqrt(T_fit[pos]))
        y_mod = np.log(model_pred[pos] * np.sqrt(T_fit[pos]))
        res_arr = y_arr - y_mod
        rmse_arrhenius = float(np.sqrt(np.mean(res_arr**2)))
        r2_arrhenius = float(1.0 - np.sum(res_arr**2) / max(np.sum((y_arr - np.mean(y_arr)) ** 2), 1e-12))
    else:
        rmse_arrhenius = r2_arrhenius = np.nan

    return RotonOptimizationResult(
        gap_K=gap_K, f02_0=f02_0, lambda_val=lambda_star, prefactor=prefactor,
        rmse_linear=rmse_linear, rmse_arrhenius=rmse_arrhenius,
        r2_linear=r2_linear, r2_arrhenius=r2_arrhenius, n_points=len(T_fit),
    )


def scan_roton_gaps(
    T: np.ndarray,
    f01: np.ndarray,
    f02: np.ndarray,
    f01_0: float,
    Dc_nm: float,
    gaps: np.ndarray | None = None,
    fit_prefactor: bool = False,
    T_min: float = 1.30,
    T_max: float = 1.70,
) -> list[RotonOptimizationResult]:
    """Scan 2D roton activation gaps over [4.8, 6.8] K (or custom grid)."""
    gap_grid = np.linspace(4.8, 6.8, 81) if gaps is None else gaps
    return [
        optimize_f02_0_for_roton_gap(
            T, f01, f02, f01_0, Dc_nm, gap_K=float(g),
            fit_prefactor=fit_prefactor, T_min=T_min, T_max=T_max,
        )
        for g in gap_grid
    ]


def _save_pdf_and_png(fig: plt.Figure, stem: str) -> None:
    out_pdf = get_figure_path(f"{stem}.pdf")
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_pdf.with_suffix(".png"), dpi=200)
    print(f"Saved figure: {out_pdf} and {out_pdf.with_suffix('.png')}")


def run_complete_roton_analysis(save_figures: bool = True) -> dict[str, Any]:
    """Run multi-channel self-consistent calibration, critical scaling, and roton gap scan."""
    channel_results = {}
    print("=" * 75)
    print("SELF-CONSISTENT ROTON & MULTI-DATASET ANALYSIS (10nm, 15nm, 20nm)")
    print("=" * 75)

    for ch in CHANNEL_NAMES:
        Dc_nm = float(CHANNELS[ch]["Dc_nm"])
        calibrator = optimize_self_consistent_calibration(ch)
        f01_0 = calibrator.f01_0
        combined, run_summaries = align_channel_runs(ch, calibrator)

        print(
            f"\n[{ch}] f01_0 = {f01_0:.2f} Hz | bulk RMSE = {calibrator.rmse_bulk:.3f} kg/m^3 "
            f"(median rel err {calibrator.rel_err_bulk * 100:.2f}%) | zeta = {calibrator.critical_exponent:.4f}"
        )
        for r in run_summaries:
            print(f"  {r['run_id']} (mod={r['mod']}): N={r['n_points']}, dT={r['dT_opt_mK']:+6.2f} mK, drift={r['mean_drift_mK']:+6.2f} mK")

        scan_fixed = scan_roton_gaps(combined["T"], combined["f01"], combined["f02"], f01_0, Dc_nm, fit_prefactor=False, T_min=1.35, T_max=1.70)
        scan_free = scan_roton_gaps(combined["T"], combined["f01"], combined["f02"], f01_0, Dc_nm, fit_prefactor=True, T_min=1.35, T_max=1.70)

        best_fixed = min(scan_fixed, key=lambda r: r.rmse_linear)
        best_free = min(scan_free, key=lambda r: r.rmse_linear)
        best_pref = min(scan_free, key=lambda r: abs(r.prefactor - 1.0))

        print(f"  Fixed A=1 best: Delta={best_fixed.gap_K:.3f} K, f02_0={best_fixed.f02_0:.2f} Hz, RMSE={best_fixed.rmse_linear:.4f}, R^2={best_fixed.r2_linear:.4f}")
        print(f"  Free A best:    Delta={best_free.gap_K:.3f} K, A={best_free.prefactor:.3f}, f02_0={best_free.f02_0:.2f} Hz, RMSE={best_free.rmse_linear:.4f}")
        print(f"  A=1 crossing:   Delta={best_pref.gap_K:.3f} K, A={best_pref.prefactor:.3f}, RMSE={best_pref.rmse_linear:.4f}")

        specific_gaps = [5.0, 5.25, 5.5, 5.75, 6.0, 6.25, 6.5]
        highlighted_fixed = [optimize_f02_0_for_roton_gap(combined["T"], combined["f01"], combined["f02"], f01_0, Dc_nm, g, False) for g in specific_gaps]
        highlighted_free = [optimize_f02_0_for_roton_gap(combined["T"], combined["f01"], combined["f02"], f01_0, Dc_nm, g, True) for g in specific_gaps]

        channel_results[ch] = {
            "Dc_nm": Dc_nm, "calibrator": calibrator, "combined": combined, "run_summaries": run_summaries,
            "f01_0": f01_0, "rmse_bulk": calibrator.rmse_bulk, "rel_err_bulk": calibrator.rel_err_bulk,
            "critical_exponent": calibrator.critical_exponent,
            "scan_fixed": scan_fixed, "scan_free": scan_free,
            "best_fixed": best_fixed, "best_free": best_free, "best_pref": best_pref,
            "highlighted_fixed": highlighted_fixed, "highlighted_free": highlighted_free,
        }

    if save_figures:
        plot_frequency_drift_and_collapse(channel_results)
        plot_bulk_superfluid_calibration(channel_results)
        plot_critical_scaling_suite(channel_results)
        plot_roton_gap_optimization_suite(channel_results)

    return channel_results


def plot_critical_scaling_suite(results: dict[str, Any]) -> plt.Figure:
    """Plot critical scaling of bare superfluid density near T_lambda across all channels."""
    ref = ReferenceThermodynamics.get_instance()
    T_from_frac = _bulk_T_from_fraction(ref)
    t_ref = (T_LAMBDA_BULK_REF - ref.T_rhos) / T_LAMBDA_BULK_REF
    m_ref = (t_ref > 1e-4) & (t_ref < 0.3) & (ref.rhos > 0)
    t_asympt = np.logspace(-4, -1, 100)
    rhos_at_1e2 = float(np.interp(0.01, t_ref[m_ref][::-1], ref.rhos[m_ref][::-1]))

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey="row", constrained_layout=True)
    for col, ch in enumerate(CHANNEL_NAMES):
        cr = results[ch]
        comb, f01_0 = cr["combined"], cr["f01_0"]
        frac = (comb["f01"] / f01_0) ** 2
        T_bulk = T_from_frac(frac)
        T_corr = comb.get("T_corr", comb["T"])
        rhosb_bulk = ref.total_density(T_bulk) * frac
        rhosb_svp = ref.total_density(T_corr) * frac
        t_bulk = (T_LAMBDA_BULK_REF - T_bulk) / T_LAMBDA_BULK_REF
        t_svp = (T_LAMBDA_BULK_REF - T_corr) / T_LAMBDA_BULK_REF

        m0 = (t_bulk > 1e-4) & (t_bulk < 0.3) & np.isfinite(rhosb_bulk) & (rhosb_bulk > 0)
        m_s = (t_svp > 1e-3) & (t_svp < 0.3) & np.isfinite(rhosb_svp) & (rhosb_svp > 0)

        ax0, ax1 = axes[0, col], axes[1, col]
        ax0.loglog(t_bulk[m0], rhosb_bulk[m0], ".", color="tab:blue", alpha=0.35, ms=3, label=r"Data via $T_{\mathrm{cal}}(f_{01})$")
        ax0.loglog(t_svp[m_s], rhosb_svp[m_s], "x", color="tab:gray", alpha=0.15, ms=2, label=r"Data via $T_{\mathrm{SVP}}+\Delta T_k$")
        ax0.loglog(t_ref[m_ref], ref.rhos[m_ref], "k--", lw=1.2, label="Reference")
        ax0.loglog(t_asympt, rhos_at_1e2 * (t_asympt / 0.01) ** 0.6717, "r:", lw=2, label=r"Critical scaling $\propto t^{0.67}$")
        ax0.set_title(f"{ch} ($f_{{01,0}} = {f01_0:.1f}$ Hz, $\\zeta = {cr['critical_exponent']:.4f}$)", fontsize=11)
        ax0.grid(True, which="both", ls=":", alpha=0.5)

        ax1.semilogx(t_bulk[m0], rhosb_bulk[m0] / (t_bulk[m0] ** 0.6717), ".", color="tab:blue", alpha=0.35, ms=3, label=r"Data $\rho_{sb} / t^{0.67}$")
        ax1.semilogx(t_ref[m_ref], ref.rhos[m_ref] / (t_ref[m_ref] ** 0.6717), "k--", lw=1.5, label="Reference amplitude")
        ax1.axhline(rhos_at_1e2 / (0.01**0.6717), color="r", ls=":", lw=2, label=r"Asymptotic constant $\rho_0$")
        ax1.set_xlabel(r"Reduced temperature $t = (T_\lambda - T)/T_\lambda$", fontsize=10)
        ax1.set_xlim(1e-4, 0.4)
        ax1.set_ylim(200, 450)
        ax1.grid(True, which="both", ls=":", alpha=0.5)

    axes[0, 0].set_ylabel(r"$\rho_{sb}$ (kg/m$^3$)", fontsize=10)
    axes[0, 0].legend(loc="lower right", frameon=True, fontsize=8)
    axes[1, 0].set_ylabel(r"$\rho_{sb} / t^{0.6717}$ (kg/m$^3$)", fontsize=10)
    axes[1, 0].legend(loc="lower left", frameon=True, fontsize=8)
    _save_pdf_and_png(fig, "critical_scaling_rhos")
    return fig


def plot_frequency_drift_and_collapse(results: dict[str, Any]) -> plt.Figure:
    """Plot SVP drift, inferred temperature offsets, and acoustic branch collapse across runs."""
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 8.5), constrained_layout=True)
    colors_mod = {10: "tab:blue", 20: "tab:orange", 50: "tab:green"}

    for col, ch in enumerate(CHANNEL_NAMES):
        cr = results[ch]
        ax1, ax2, ax3 = axes[0, col], axes[1, col], axes[2, col]
        for r in cr["run_summaries"]:
            c = colors_mod.get(r["mod"], "gray")
            ax1.plot(r["T_svp"], r["f01"], "o", ms=1.5, alpha=0.5, color=c, label=f"mod={r['mod']} ({r['run_id']})")
            ax2.plot(r["T_cal"], (r["T_cal"] - r["T_svp"]) * 1e3, "o", ms=1.5, alpha=0.5, color=c)
            ax2.axhline(r["dT_opt_mK"], color=c, ls=":", lw=0.8, alpha=0.7)
            ax3.plot((r["f01"] ** 2) * 1e-6, (r["f02"] ** 2 - r["f01"] ** 2) * 1e-6, "o", ms=1.5, alpha=0.4, color=c)

        ax1.plot(cr["calibrator"].T_ref, cr["calibrator"].f01_ref, "k-", lw=1.5, label=r"Consensus $T_{\mathrm{cal}}(f_{01})$")
        ax1.set(title=f"{ch} Frequency vs SVP $T$", xlabel=r"$T_{\mathrm{svp}}$ (K)", ylabel=r"$f_{01}$ (Hz)")
        ax2.axhline(0, color="black", ls="--", lw=0.8)
        ax2.set(title=rf"{ch} Helium Volume Drift $\Delta T$", xlabel=r"$T_{\mathrm{cal}}$ (K)", ylabel=r"$T_{\mathrm{cal}} - T_{\mathrm{svp}}$ (mK)")
        ax3.set(title=f"{ch} Branch Collapse across Mods", xlabel=r"$f_{01}^2$ ($10^6$ Hz$^2$)", ylabel=r"$f_{02}^2 - f_{01}^2$ ($10^6$ Hz$^2$)")
        for a in (ax1, ax2, ax3):
            a.tick_params(labelsize=7)
        if col == 0:
            ax1.legend(loc="upper right", fontsize=6, framealpha=0.5)

    _save_pdf_and_png(fig, "calibration_f01_T_all")
    return fig


def plot_bulk_superfluid_calibration(results: dict[str, Any]) -> plt.Figure:
    """Plot bare superfluid density agreement with bulk 4He reference across all channels."""
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.0), constrained_layout=True)
    ref = ReferenceThermodynamics.get_instance()
    T_fine = np.linspace(1.2, 2.176, 500)

    for col, ch in enumerate(CHANNEL_NAMES):
        cr = results[ch]
        T, f01, f01_0 = cr["combined"]["T"], cr["combined"]["f01"], cr["f01_0"]
        rhos_ref = ref.superfluid_density(T)
        rhosb = ref.total_density(T) * (f01 / f01_0) ** 2

        ax1, ax2 = axes[0, col], axes[1, col]
        ax1.plot(T_fine, ref.superfluid_density(T_fine), "k-", lw=1.2, label="Bulk reference (Brooks & Donnelly)")
        ax1.plot(T, rhosb, "o", ms=1.5, alpha=0.6, color="tab:blue", label=f"{ch} data ($f_{{01,0}}={f01_0:.1f}$ Hz)")
        ax1.set(title=f"{ch} Bare Superfluid Density $\\rho_{{sb}}$", xlabel="Temperature (K)", ylabel=r"$\rho_s$ (kg m$^{-3}$)", xlim=(1.2, 2.18), ylim=(0, 150))

        m = (T >= 1.25) & (T <= 2.10)
        rel_diff = (rhosb - rhos_ref) / np.maximum(rhos_ref, 1.0) * 100.0
        ax2.plot(T[m], rel_diff[m], "o", ms=1.5, alpha=0.5, color="tab:blue")
        ax2.axhline(0, color="black", ls="--", lw=0.8)
        ax2.axvspan(1.25, 2.05, color="gray", alpha=0.15, label="Superfluid window")
        ax2.set(title=f"{ch} Calibration Error (Median {cr['rel_err_bulk'] * 100:.2f}%)", xlabel="Temperature (K)", ylabel=r"$(\rho_{sb} - \rho_s^{\mathrm{ref}}) / \rho_s^{\mathrm{ref}}$ (%)", xlim=(1.2, 2.15), ylim=(-3.0, 3.0))
        for a in (ax1, ax2):
            a.tick_params(labelsize=7)
        if col == 0:
            ax1.legend(loc="lower left", fontsize=7, framealpha=0.6)
            ax2.legend(loc="lower right", fontsize=7)

    _save_pdf_and_png(fig, "bulk_rhos_calibration")
    return fig


def plot_roton_gap_optimization_suite(results: dict[str, Any]) -> plt.Figure:
    """Plot 2D roton gap RMSE curves, prefactor/f02_0 dependence, and Arrhenius scaling."""
    fig, axes = plt.subplots(3, 3, figsize=(11.0, 8.5), constrained_layout=True)
    ref = ReferenceThermodynamics.get_instance()
    inv_T_line = np.linspace(0.57, 0.74, 100)
    T_line = 1.0 / inv_T_line
    palette = {5.0: "tab:blue", 5.5: "tab:green", 6.0: "tab:orange", 6.5: "tab:red"}

    for col, ch in enumerate(CHANNEL_NAMES):
        cr = results[ch]
        comb, f01_0, Dc_nm = cr["combined"], cr["f01_0"], cr["Dc_nm"]
        scan_fixed, scan_free = cr["scan_fixed"], cr["scan_free"]
        best_fixed, best_pref = cr["best_fixed"], cr["best_pref"]

        gaps = np.array([r.gap_K for r in scan_fixed])
        ax1, ax2, ax3 = axes[0, col], axes[1, col], axes[2, col]

        ax1.plot(gaps, [r.rmse_linear for r in scan_fixed], "b-", lw=1.5, label="Fixed prefactor ($A=1$)")
        ax1.plot(gaps, [r.rmse_linear for r in scan_free], "r--", lw=1.2, label="Free prefactor ($A$)")
        ax1.axvline(best_fixed.gap_K, color="blue", ls=":", lw=1.0, label=rf"Min fix: $\Delta={best_fixed.gap_K:.2f}$ K")
        ax1.axvline(best_pref.gap_K, color="black", ls="-.", lw=1.0, label=rf"$A=1.0$: $\Delta={best_pref.gap_K:.2f}$ K")
        ax1.set(title=f"{ch} Roton Gap Goodness of Fit", xlabel=r"2D Roton Gap $\Delta / k_B$ (K)", ylabel=r"RMSE (kg m$^{-3}$)", xlim=(4.8, 6.8))

        ax2.plot(gaps, [r.prefactor for r in scan_free], color="tab:purple", lw=1.5)
        ax2.axhline(1.0, color="gray", ls="--", lw=0.8)
        ax2.set(title=f"{ch} Prefactor $A$ & Limit $f_{{02,0}}$", xlabel=r"2D Roton Gap $\Delta / k_B$ (K)", xlim=(4.8, 6.8))
        ax2.set_ylabel(r"Prefactor $A$ (Free fit)", color="tab:purple", fontsize=8)
        ax2.tick_params(axis="y", labelcolor="tab:purple", labelsize=7)
        ax2_r = ax2.twinx()
        ax2_r.plot(gaps, [r.f02_0 for r in scan_fixed], color="tab:orange", lw=1.2, ls="--")
        ax2_r.set_ylabel(r"Tuned $f_{02,0}$ (Hz)", color="tab:orange", fontsize=8)
        ax2_r.tick_params(axis="y", labelcolor="tab:orange", labelsize=7)

        T_arr, f01_arr, f02_arr = comb["T"], comb["f01"], comb["f02"]
        m_p = (T_arr >= 1.35) & (T_arr <= 1.75)
        T_p, f01_p, f02_p = T_arr[m_p], f01_arr[m_p], f02_arr[m_p]
        rho_p = ref.total_density(T_p)
        drhos_p = rho_p * ((f01_p / f01_0) ** 2 - (f02_p**2 - f01_p**2) / (best_fixed.f02_0**2 - f01_0**2))
        pos = drhos_p > 0
        if np.sum(pos) > 5:
            ax3.plot(1.0 / T_p[pos], np.log(drhos_p[pos] * np.sqrt(T_p[pos])), "o", ms=2.0, alpha=0.4, color="gray", label="Data")
            for g_val, c_val in palette.items():
                y_theo = np.log(roton_channel_density(T_line, g_val, Dc_nm, prefactor=1.0) * np.sqrt(T_line))
                ax3.plot(inv_T_line, y_theo, "-", lw=1.2, color=c_val, label=rf"$\Delta={g_val}$ K")
        ax3.set(title=f"{ch} Arrhenius Scaling", xlabel=r"$1/T$ (K$^{-1}$)", ylabel=r"$\ln(\Delta\rho_n \sqrt{T})$", xlim=(0.56, 0.74))

        for a in (ax1, ax2, ax3):
            a.tick_params(axis="x", labelsize=7)
        ax1.tick_params(axis="y", labelsize=7)
        ax3.tick_params(axis="y", labelsize=7)
        if col == 0:
            ax1.legend(loc="upper right", fontsize=6, framealpha=0.5)
            ax3.legend(loc="lower left", fontsize=6, framealpha=0.5)

    _save_pdf_and_png(fig, "roton_gap_scan")
    return fig


if __name__ == "__main__":
    run_complete_roton_analysis(save_figures=True)

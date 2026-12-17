---
type: "Finding"
title: "Consistent ~5.0 K 2D Surface Roton Gap and Sub-Percent Bulk 3D XY Scaling Across All Channels"
description: "Self-consistent multi-run calibration achieves <0.6% bulk superfluid density error, reproduces 3D XY scaling (zeta = 0.671-0.674), and extracts a confinement-independent 2D roton gap of ~5.0 K across 10 nm, 15 nm, and 20 nm."
tags: ["finding", "roton-gap", "critical-scaling", "calibration", "10nm", "15nm", "20nm"]
status: "stable"
generated:
  by: "agent:antigravity"
  at: "2026-12-01T13:05:15Z"
verified:
  - by: "script:pytest"
    at: "2026-12-01T13:05:15Z"
    note: "Verified across all 19 valid runs in tests/test_roton_analysis.py and exact baseline check."
sources:
  - title: "Multi-Run Aligned Calibration Dataset"
    resource: "../datasets/multi-run-aligned-calibration.md"
  - title: "Roton Gap Scan Table"
    resource: "../datasets/roton-gap-scan-table.md"
  - title: "Self-Consistent Calibration & Roton Scan Method"
    resource: "../methods/self-consistent-calibration-and-roton-scan.md"
metrics:
  10nm:
    f01_0_Hz: 752.764
    bulk_rel_err_pct: 0.494
    zeta: 0.6708
    gap_fixedA1_K: 5.075
    f02_0_Hz: 1012.132
    r2_linear: 0.984
  15nm:
    f01_0_Hz: 1058.119
    bulk_rel_err_pct: 0.426
    zeta: 0.6708
    gap_fixedA1_K: 4.975
    f02_0_Hz: 1256.506
    r2_linear: 0.962
  20nm:
    f01_0_Hz: 1144.989
    bulk_rel_err_pct: 0.572
    zeta: 0.6736
    gap_fixedA1_K: 5.05
    f02_0_Hz: 1376.9
    r2_linear: 0.9855
---

# Consistent ~5.0 K 2D Surface Roton Gap and Sub-Percent Bulk 3D XY Scaling Across All Channels

## Key Conclusions
1. **Thermometer/SVP Drift Collapse**: Across 19 independent runs at modulation depths 10, 20, and 50 in [Multi-Run Aligned Calibration](../datasets/multi-run-aligned-calibration.md), optimizing per-run SVP offsets $\Delta T_k$ collapses all acoustic branches onto a single curve with **$<0.6\%$ median relative error** against bulk Brooks & Donnelly $^4\text{He}$ reference superfluid density ([Bulk Superfluid Calibration Figure](../figures/bulk-superfluid-calibration.md)).
2. **Bulk 3D XY Universality**: The fundamental mode reproduces bulk critical scaling $\rho_{sb} \propto t^\zeta$ over $t \in [10^{-4}, 0.05]$ with $\zeta = 0.6708$ (10 nm), $0.6708$ (15 nm), and $0.6736$ (20 nm), matching the accepted 3D XY value $0.6717$ ([Critical Scaling Figure](../figures/critical-scaling-rhos.md)).
3. **Confinement-Independent 2D Surface Roton Gap ($\Delta / k_B \approx 5.0\text{ K}$)**: Scanning [Roton Gap Scan Table](../datasets/roton-gap-scan-table.md) over $T \in [1.35, 1.70]\text{ K}$ with unit theoretical prefactor ($A=1$) yields a tightly consistent activation gap across all three channel heights, and the free-prefactor fit crosses $A = 1.00$ at the exact same gap:

| Channel | Valid Runs ($N_{\text{pts}}$) | $f_{01,0}$ (Hz) | Median Bulk Err (%) | $\zeta$ | Optimal $\Delta$ ($A=1$) | $f_{02,0}$ (Hz) | Linear RMSE ($\text{kg m}^{-3}$) | $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `10nm` | 6 (2,580) | 752.76 | 0.494% | 0.6708 | **5.075 K** | 1012.13 | 0.0813 | 0.9840 |
| `15nm` | 6 (3,301) | 1058.12 | 0.426% | 0.6708 | **4.975 K** | 1256.51 | 0.0935 | 0.9620 |
| `20nm` | 7 (2,699) | 1144.99 | 0.572% | 0.6736 | **5.050 K** | 1376.90 | 0.0434 | 0.9855 |

See [Roton Gap Optimization Figure](../figures/roton-gap-optimization.md) and [Frequency Calibration & Drift Figure](../figures/frequency-calibration-and-drift.md).

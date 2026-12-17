---
type: "Dataset"
title: "Multi-Run Self-Consistent Calibration & Drift Summary (19 Valid Runs)"
description: "Per-run SVP temperature offsets, helium volume drift statistics, and bulk superfluid density calibration accuracy across 19 experimental runs spanning 10 nm, 15 nm, and 20 nm."
resource: "../assets/data/multi_run_calibration_summary.csv"
tags: ["multi-run", "calibration", "svp-drift", "modulation-depth", "csv"]
status: "stable"
generated:
  by: "agent:antigravity"
  at: "2026-12-01T13:05:15Z"
verified:
  - by: "script:export_okf_assets.py"
    at: "2026-12-01T13:05:15Z"
    note: "Verified <0.6% median bulk relative error and zeta in [0.6708, 0.6736] across all 3 channels."
sources:
  - title: "Self-Consistent Calibration & Roton Scan Method"
    resource: "../methods/self-consistent-calibration-and-roton-scan.md"
  - title: "Bulk 4He Reference Thermodynamics"
    resource: "bulk-he4-reference-thermodynamics.md"
total_valid_runs: 19
total_points:
  10nm: 2580
  15nm: 3301
  20nm: 2699
f01_0_Hz:
  10nm: 752.764
  15nm: 1058.119
  20nm: 1144.989
median_rel_err_pct:
  10nm: 0.494
  15nm: 0.426
  20nm: 0.572
critical_exponent_zeta:
  10nm: 0.6708
  15nm: 0.6708
  20nm: 0.6736
---

# Multi-Run Self-Consistent Calibration & Drift Summary

## Overview
Aggregates all 19 valid experimental runs from `KT_data_all/` (processed with 1.0 mK SVP temperature bins across modulation depths 10, 20, and 50) into `/assets/data/multi_run_calibration_summary.csv`:
- **10 nm**: 6 valid runs, 2,580 points ($f_{01,0} = 752.764\text{ Hz}$, bulk RMSE $= 0.689\text{ kg m}^{-3}$, median rel. error $= 0.494\%$, $\zeta = 0.6708$)
- **15 nm**: 6 valid runs, 3,301 points ($f_{01,0} = 1058.119\text{ Hz}$, bulk RMSE $= 0.703\text{ kg m}^{-3}$, median rel. error $= 0.426\%$, $\zeta = 0.6708$)
- **20 nm**: 7 valid runs, 2,699 points ($f_{01,0} = 1144.989\text{ Hz}$, bulk RMSE $= 0.605\text{ kg m}^{-3}$, median rel. error $= 0.572\%$, $\zeta = 0.6736$)

Individual runs exhibit constant SVP pressure-to-temperature offsets $\Delta T_k$ between $-19.7\text{ mK}$ and $+8.6\text{ mK}$, which collapse onto a single consensus $T_{\text{cal}}(f_{01})$ branch across all modulation depths. Visualized in [Frequency Calibration & Drift Figure](../figures/frequency-calibration-and-drift.md) and [Bulk Superfluid Calibration Figure](../figures/bulk-superfluid-calibration.md).

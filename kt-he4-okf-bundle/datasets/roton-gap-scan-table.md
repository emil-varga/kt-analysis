---
type: "Dataset"
title: "2D Surface Roton Activation Gap Scan Grid (4.8 K to 6.8 K)"
description: "81-point grid optimization of antisymmetric 0 K limit f02_0 for both fixed theoretical prefactor (A=1) and free prefactor across 10 nm, 15 nm, and 20 nm channels."
resource: "../assets/data/roton_gap_scan_summary.csv"
tags: ["roton-gap", "arrhenius", "optimization", "10nm", "15nm", "20nm", "csv"]
status: "stable"
generated:
  by: "agent:antigravity"
  at: "2026-12-01T13:05:15Z"
verified:
  - by: "script:export_okf_assets.py"
    at: "2026-12-01T13:05:15Z"
    note: "Generated from scan_roton_gaps() over T in [1.35, 1.70] K on self-consistently aligned runs."
sources:
  - title: "Multi-Run Aligned Calibration Dataset"
    resource: "multi-run-aligned-calibration.md"
  - title: "Self-Consistent Calibration & Roton Scan Method"
    resource: "../methods/self-consistent-calibration-and-roton-scan.md"
gap_range_K: [4.8, 6.8]
grid_points_per_channel: 81
temperature_window_K: [1.35, 1.7]
best_fixed_A1_gap_K:
  10nm: 5.075
  15nm: 4.975
  20nm: 5.05
---

# 2D Surface Roton Activation Gap Scan Grid (4.8 K to 6.8 K)

## Overview
Full 243-row scan table (81 gaps $\times$ 3 channels) exported to `/assets/data/roton_gap_scan_summary.csv`. For each candidate gap $\Delta / k_B \in [4.8, 6.8]\text{ K}$ in the temperature window $T \in [1.35, 1.70]\text{ K}$, records exact closed-form optimal $f_{02,0}$, linear-space RMSE and $R^2$, Arrhenius-space RMSE, and free-prefactor $A$ fits.

Directly supports [Universal 2D Roton Gap and Bulk Scaling Finding](../findings/universal-2d-roton-gap-and-bulk-scaling.md) and [Roton Gap Optimization Figure](../figures/roton-gap-optimization.md).

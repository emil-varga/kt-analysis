---
type: "Dataset"
title: "Primary Cooldown Joint Resonance Fits (10 nm, 15 nm, 20 nm)"
description: "Temperature-binned (0.5 mK) joint Direct-Cross complex Lorentzian resonance fits across 10 nm (1467 bins), 15 nm (1536 bins), and 20 nm (1422 bins) cooldown sweeps."
resource: "../assets/data/resonance_fits_10nm.csv"
tags: ["resonance-fits", "lorentzian", "cooldown", "10nm", "15nm", "20nm", "csv"]
status: "stable"
generated:
  by: "agent:antigravity"
  at: "2026-12-01T13:05:15Z"
verified:
  - by: "script:export_okf_assets.py"
    at: "2026-12-01T13:05:15Z"
    note: "Exported directly from data/processed/{10nm_meas31,15nm_meas6,20nm_meas782}_cool.npy."
sources:
  - title: "Joint Lorentzian Resonance Fitting Method"
    resource: "../methods/joint-lorentzian-resonance-fitting.md"
  - title: "Nanofluidic Helmholtz Resonators"
    resource: "../entities/nanofluidic-helmholtz-resonators.md"
files: ["../assets/data/resonance_fits_10nm.csv", "../assets/data/resonance_fits_15nm.csv", "../assets/data/resonance_fits_20nm.csv"]
bin_counts:
  10nm: 1467
  15nm: 1536
  20nm: 1422
---

# Primary Cooldown Joint Resonance Fits (10 nm, 15 nm, 20 nm)

## Overview
Fitted resonance frequencies and quality factors from primary cooldown runs exported to:
- `/assets/data/resonance_fits_10nm.csv` (1,467 temperature bins; source `10nm_meas31_cool.npy`)
- `/assets/data/resonance_fits_15nm.csv` (1,536 temperature bins; source `15nm_meas6_cool.npy`)
- `/assets/data/resonance_fits_20nm.csv` (1,422 temperature bins; source `20nm_meas782_cool.npy`)

Produced by [Joint Lorentzian Resonance Fitting](../methods/joint-lorentzian-resonance-fitting.md) and visualized on top of raw spectra in [Spectral Heatmaps](../figures/spectral-heatmaps.md).

## Column Dictionary
| Column | Type | Units | Description |
| :--- | :--- | :--- | :--- |
| `T_K` | `float` | K | Recalibrated thermometer temperature via `RtoT()` |
| `P_Torr` | `float` | Torr | Measured saturated vapour pressure |
| `f01_dir_Hz`, `f01_cr_Hz` | `float` | Hz | Symmetric bulk-like mode frequency $f_{01}$ (shared Direct/Cross) |
| `f02_dir_Hz`, `f02_cr_Hz` | `float` | Hz | Antisymmetric confined mode frequency $f_{02}$ (`nan` above single-mode switch) |
| `Q1_dir`, `Q2_dir`, `Q1_cr`, `Q2_cr` | `float` | dimensionless | Mode quality factors $Q = f_0 / \gamma$ |

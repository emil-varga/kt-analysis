---
type: "Dataset"
title: "Superfluid Density, Complex Dielectric Response, and AHNS Fit Parameters"
description: "Derived bare/confined superfluid densities, complex dielectric response functions, and AHNS dynamic scaling fit parameters for 10 nm, 15 nm, and 20 nm channels."
resource: "../assets/data/ahns_fit_parameters.csv"
tags: ["superfluid-density", "dielectric", "ahns", "10nm", "15nm", "20nm", "csv"]
status: "stable"
generated:
  by: "agent:antigravity"
  at: "2026-12-01T13:05:15Z"
verified:
  - by: "script:export_okf_assets.py"
    at: "2026-12-01T13:05:15Z"
    note: "Cross-checked against process_channel_density(), calculate_dielectric_constant(), and AHNS_fit_*.sav."
sources:
  - title: "Cooldown Resonance Fits"
    resource: "cooldown-resonance-fits.md"
  - title: "Bulk 4He Reference Thermodynamics"
    resource: "bulk-he4-reference-thermodynamics.md"
  - title: "AHNS Dynamic Scaling & KT-RG Method"
    resource: "../methods/ahns-dynamic-scaling-and-kt-rg.md"
files: ["../assets/data/ahns_fit_parameters.csv", "../assets/data/superfluid_dielectric_10nm.csv", "../assets/data/superfluid_dielectric_15nm.csv", "../assets/data/superfluid_dielectric_20nm.csv"]
---

# Superfluid Density, Complex Dielectric Response, and AHNS Fit Parameters

## Overview
Full per-channel superfluid density and complex dielectric response trajectories are stored in:
- `/assets/data/superfluid_dielectric_10nm.csv` (1,467 rows)
- `/assets/data/superfluid_dielectric_15nm.csv` (1,536 rows)
- `/assets/data/superfluid_dielectric_20nm.csv` (1,422 rows)
- Summary table: `/assets/data/ahns_fit_parameters.csv`

## Summary Metrics Across Channels
| Channel | $T_\lambda$ (K) | $f_{01,0}$ (Hz) | $f_{02,0}$ (Hz) | $T_{\text{KT}}^{\text{AHNS}}$ (K) | $T_\lambda - T_{\text{KT}}^{\text{AHNS}}$ (mK) | $D$ ($\text{m}^2/\text{s}$) | $y_0$ | $C_{\text{scale}}$ | $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `10nm` | 2.17758 | 747.06 | 1004.05 | 2.15247 | 25.10 | $3.51 \times 10^{-17}$ | 0.0952 | 0.570 | 0.564 |
| `15nm` | 2.17782 | 1053.25 | 1250.71 | 2.16524 | 12.58 | $2.04 \times 10^{-17}$ | 0.0776 | 1.441 | 0.715 |
| `20nm` | 2.17969 | 1134.45 | 1364.09 | 2.16795 | 11.75 | $3.87 \times 10^{-17}$ | 0.1156 | 0.870 | 0.438 |

See [Dielectric & AHNS Fits Figure](../figures/dielectric-and-ahns-fits.md) and [AHNS Diffusivity Anomaly Finding](../findings/ahns-dissipation-width-and-diffusivity-anomaly.md).

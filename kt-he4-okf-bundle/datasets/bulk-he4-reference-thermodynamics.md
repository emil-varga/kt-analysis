---
type: "Dataset"
title: "Bulk 4He Reference Thermodynamic Tables"
description: "Tabulated bulk liquid 4He density, superfluid density, compressibility, and saturated vapour pressure from Brooks & Donnelly (1977) and Donnelly & Barenghi (1998)."
resource: "../assets/data/bulk_he4_reference_summary.csv"
tags: ["reference", "thermodynamics", "bulk-he4", "svp", "csv"]
status: "stable"
generated:
  by: "agent:antigravity"
  at: "2026-12-01T13:05:15Z"
verified:
  - by: "script:export_okf_assets.py"
    at: "2026-12-01T13:05:15Z"
    note: "Interpolated cleanly from data/reference/*.txt via ReferenceThermodynamics and TtoP."
sources:
  - title: "Brooks & Donnelly (1977) JPCRD 6(1):51-104"
    resource: "https://doi.org/10.1063/1.555549"
  - title: "Donnelly & Barenghi (1998) JPCRD 27(6):1217-1274"
    resource: "https://doi.org/10.1063/1.556028"
schema:
  format: "CSV"
  columns: ["T_K", "total_density_kg_m3", "superfluid_density_kg_m3", "compressibility_Pa_inv", "svp_Torr"]
---

# Bulk $^4\text{He}$ Reference Thermodynamic Tables

## Overview
Consolidated bulk $^4\text{He}$ reference data exported to `/assets/data/bulk_he4_reference_summary.csv` from `data/reference/` (`total_density.txt`, `Superfluid_density.txt`, `compressibility.txt`, `Saturdated_vapour_pressure.txt`). Used by [Self-Consistent Calibration & Roton Scan](../methods/self-consistent-calibration-and-roton-scan.md) and [AHNS Dynamic Scaling & KT-RG](../methods/ahns-dynamic-scaling-and-kt-rg.md) to convert acoustic frequencies into absolute superfluid densities and SVP pressures into temperature.

## Column Dictionary
| Column | Type | Units | Description |
| :--- | :--- | :--- | :--- |
| `T_K` | `float` | K | Temperature grid from bulk superfluid density table |
| `total_density_kg_m3` | `float` | $\text{kg m}^{-3}$ | Bulk total liquid $^4\text{He}$ density $\rho(T)$ |
| `superfluid_density_kg_m3` | `float` | $\text{kg m}^{-3}$ | Bulk superfluid density $\rho_s^{\text{ref}}(T)$ |
| `compressibility_Pa_inv` | `float` | $\text{Pa}^{-1}$ | Isothermal compressibility $\chi(T)$ |
| `svp_Torr` | `float` | Torr | Saturated vapour pressure $P_{\text{SVP}}(T)$ |

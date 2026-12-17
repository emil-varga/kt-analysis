---
type: "Method"
title: "Self-Consistent Multi-Run Temperature Calibration & 2D Roton Gap Optimization"
description: "Joint robust least-squares calibration of f01_0 and per-run SVP offsets against bulk 4He superfluid density, followed by closed-form linear optimization of f02_0 across 2D roton gaps."
tags: ["method", "calibration", "roton-gap", "least-squares", "pchip"]
status: "stable"
generated:
  by: "agent:antigravity"
  at: "2026-12-01T13:05:15Z"
verified:
  - by: "script:pytest"
    at: "2026-12-01T13:05:15Z"
    note: "Verified in tests/test_roton_analysis.py (6 tests) with exact synthetic recovery and multi-channel consistency."
sources:
  - title: "Bulk 4He Reference Thermodynamics"
    resource: "../datasets/bulk-he4-reference-thermodynamics.md"
  - title: "Multi-Run Aligned Calibration Dataset"
    resource: "../datasets/multi-run-aligned-calibration.md"
  - title: "Roton Gap Scan Table"
    resource: "../datasets/roton-gap-scan-table.md"
module: "kt_analysis.roton_analysis"
loss_function: "soft_l1"
f_scale: 0.5
roton_fit_window_K: [1.35, 1.7]
---

# Self-Consistent Multi-Run Temperature Calibration & 2D Roton Gap Optimization

## Stage 1: Self-Consistent Joint Calibration (`optimize_self_consistent_calibration`)
To treat all experimental runs of a channel equally without favoring a master cooldown, we jointly optimize $\theta = (f_{01,0}, \Delta T_1, \dots, \Delta T_K)$ using robust `soft_l1` nonlinear least squares (`f_scale = 0.5`) minimizing:
$$r_{k,i} = \rho(T_{\text{SVP},k,i} + \Delta T_k)\left(\frac{f_{01,k,i}}{f_{01,0}}\right)^2 - \rho_s^{\text{ref}}(T_{\text{SVP},k,i} + \Delta T_k)$$
Pooled offset-corrected pairs $(f_{01}, T_{\text{SVP}} + \Delta T_k)$ are binned into 80 medians and enforced monotonically decreasing in $f_{01}$ to build a cubic PCHIP thermometer $T_{\text{cal}}(f_{01})$.

## Stage 2: Closed-Form Roton Gap Scan (`optimize_f02_0_for_roton_gap`)
With $\lambda = (f_{02,0}^2 - f_{01,0}^2)^{-1}$, the measured confined superfluid density deficit is linear in $\lambda$:
$$\Delta\rho_s(T; \lambda) = \rho_{sb}(T) - \lambda\,\rho(T)(f_{02}^2 - f_{01}^2)$$
Matching against the theoretical 2D roton enhancement $M(T; \Delta) = A\,\rho_n^{2D}(T; \Delta)/D_c$ over $T \in [1.35, 1.70]\text{ K}$ has an exact global analytical solution for both fixed theoretical prefactor ($A=1$) and joint free $( \lambda, A )$ linear least squares.

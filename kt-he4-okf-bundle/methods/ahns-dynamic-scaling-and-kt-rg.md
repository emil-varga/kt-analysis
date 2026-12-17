---
type: "Method"
title: "Complex Dielectric Constant, AHNS Dynamic Scaling, and 2D KT-RG Solver"
description: "Extracts Re(1/eps) and subtracted higher-mode dissipation Delta(1/Q), and fits the AHNS dynamic RG flow equations alongside static 2D KT-RG integration."
tags: ["method", "ahns", "kt-rg", "dielectric", "dissipation", "ode"]
status: "stable"
generated:
  by: "agent:antigravity"
  at: "2026-12-01T13:05:15Z"
verified:
  - by: "script:pytest"
    at: "2026-12-01T13:05:15Z"
    note: "Verified in tests/test_ahns.py (8 tests) and tests/test_superfluid_density.py (5 tests)."
sources:
  - title: "Superfluid Density & Dielectric Dataset"
    resource: "../datasets/superfluid-density-and-dielectric.md"
  - title: "Bulk 4He Reference Thermodynamics"
    resource: "../datasets/bulk-he4-reference-thermodynamics.md"
modules: ["kt_analysis.superfluid_density", "kt_analysis.ahns", "kt_analysis.rg_model"]
ahns_integrator: "LSODA"
rg_integrator: "Radau"
vortex_core_a0_m: 1.5e-10
core_coupling_C: 0.1
drift_v_fixed: 0.0
---

# Complex Dielectric Constant, AHNS Dynamic Scaling, and 2D KT-RG Solver

## Complex Dielectric Construction (`kt_analysis.ahns`)
- **Real part**: $\mathrm{Re}(\epsilon^{-1}) = \rho_{sc} / \rho_{sc}^0$, where $\rho_{sc}^0(T) = \rho_{sb}(T) - \rho_n^{2D}(T)/D_c$ removes thermally excited 2D surface rotons.
- **Imaginary part**: Background dissipation is fitted to $Q_{0d}^{-1}(T) = A|T - T_0|^{-0.67} + B$ outside the transition peak and scaled by $f_{01}/f_{02}$ to isolate $\Delta Q^{-1} = Q_{1c}^{-1} - Q_{0d}^{-1}(f_{01}/f_{02}) = C_{\text{scale}}\,\mathrm{Im}(-\epsilon^{-1})$.

## AHNS Dynamic RG Flow (`ahns_2` & `fit_ahns`)
Integrates the coupled Kosterlitz-Thouless-Nelson flow equations using `LSODA` with an analytical Jacobian up to the vortex diffusion length $l_{\max} = \ln(\sqrt{14 D / \omega}/a_0)$:
$$\frac{dK}{dl} = -4\pi^3 K^2 y^2, \qquad \frac{dy}{dl} = y(2 - \pi K)$$
Multi-start trust-region reflective (`trf`) optimization over $(\log_{10} D, y_0, C_{\text{scale}})$ (with $v = 0$ fixed, finite-difference step `1e-3`, and drive frequency $\omega = 2\pi f_{02}$ at the dissipation peak) fits real and imaginary residuals jointly while guarding against unphysical $\mathrm{Re}(\epsilon^{-1}) > 1$ points.

## Static 2D KT-RG (`kt_analysis.rg_model`)
Integrates the higher-order static KT-RG equations using `Radau` up to $l_{\max} = 15$ with and without 2D roton depletion, yielding $\rho_s^{\text{ren}}(T) = \rho_0 / \epsilon_\infty$.

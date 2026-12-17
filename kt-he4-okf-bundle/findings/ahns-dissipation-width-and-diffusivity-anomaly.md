---
type: "Finding"
title: "AHNS Joint Fits Reveal Broadened Dissipation Peaks (Unphysically Small Fitted D) and Re(1/eps) > 1 Sensitivity"
description: "Homogeneous AHNS fits drive vortex diffusivity D to (2.0-3.9)e-17 m^2/s (~9 orders below hbar/m_4) to absorb experimental peak width, while finite-size 3D loop cutoff does not explain the Re(1/eps) > 1 offset."
tags: ["finding", "ahns", "diffusivity", "dissipation-peak", "caveat", "dielectric"]
status: "stable"
generated:
  by: "agent:antigravity"
  at: "2026-12-01T13:05:15Z"
verified:
  - by: "script:pytest"
    at: "2026-12-01T13:05:15Z"
    note: "Verified in tests/test_ahns.py and tests/test_loop_rg.py (confinement_enhancement < 0.5% for dT > 20 mK)."
sources:
  - title: "Superfluid Density & Dielectric Dataset"
    resource: "../datasets/superfluid-density-and-dielectric.md"
  - title: "AHNS Dynamic Scaling & KT-RG Method"
    resource: "../methods/ahns-dynamic-scaling-and-kt-rg.md"
  - title: "Williams 3D Vortex-Loop RG Method"
    resource: "../methods/williams-3d-vortex-loop-rg.md"
fitted_D_m2_s:
  10nm: 3.513e-17
  15nm: 2.039e-17
  20nm: 3.873e-17
microscopic_hbar_over_m4_m2_s: 1.587e-08
r_squared:
  10nm: 0.5642
  15nm: 0.7151
  20nm: 0.4381
---

# AHNS Joint Fits Reveal Broadened Dissipation Peaks and $\mathrm{Re}(\epsilon^{-1}) > 1$ Sensitivity

## Diagnostic Findings from Complex Dielectric Modeling
1. **Vortex Diffusivity Anomaly ($D \sim 10^{-17}\text{ m}^2/\text{s}$)**: Joint AHNS fits ([Superfluid Density & Dielectric Dataset](../datasets/superfluid-density-and-dielectric.md)) converge cleanly (`xtol` satisfied) to $D = 3.51 \times 10^{-17}$ (10 nm), $2.04 \times 10^{-17}$ (15 nm), and $3.87 \times 10^{-17}\text{ m}^2/\text{s}$ (20 nm), corresponding to $l_\omega \sim 1$. This is $\sim 9$ orders of magnitude below the quantum circulation scale $\hbar / m_4 \approx 1.59 \times 10^{-8}\text{ m}^2/\text{s}$. Because the homogeneous AHNS dissipation peak is much narrower than the observed experimental peak at physical $D$, the optimizer drives $D$ down to broaden the peak—indicating inhomogeneous broadening (e.g., channel height roughness or finite-size/velocity effects) beyond homogeneous AHNS.
2. **Velocity Drift Parameter ($v = 0$)**: Leaving the drift parameter $v$ free without a physical AHNS pair-breaking velocity cutoff drives $v \to 0$ with uncertainty exceeding the value; holding $v = 0$ avoids double-exponential runaway in `ahns_2`.
3. **Origin of $\mathrm{Re}(\epsilon^{-1}) > 1$ Offset**: Points with $\rho_{sc}/\rho_{sc}^0 > 1$ (excluded from the real-part residual via `re_eps_max = 1.0`) are **not** explained by 3D vortex-loop confinement enhancement, because [Williams 3D Vortex-Loop RG](../methods/williams-3d-vortex-loop-rg.md) shows $\rho_s(D_c)/\rho_s^{\text{bulk}}$ differs from 1 by $<0.5\%$ for $T_\lambda - T > 20\text{ mK}$. Instead, this normalization offset is sensitive to the 2D roton prefactor and 0 K frequency calibration.

See [Dielectric & AHNS Fits Figure](../figures/dielectric-and-ahns-fits.md).

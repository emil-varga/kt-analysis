---
type: "Physical System"
title: "Confined Superfluid Helium-4 (4He)"
description: "Liquid 4He confined in quasi-2D nanochannels exhibiting the Kosterlitz-Thouless superfluid transition and 2D surface roton excitations."
tags: ["helium-4", "superfluid", "kosterlitz-thouless", "2d-rotons"]
status: "stable"
generated:
  by: "agent:antigravity"
  at: "2026-12-01T13:05:15Z"
verified:
  - by: "script:pytest"
    at: "2026-12-01T13:05:15Z"
    note: "Physical constants and reference curves verified across 65 unit tests."
sources:
  - title: "Brooks & Donnelly (1977) JPCRD 6(1):51-104"
    resource: "https://doi.org/10.1063/1.555549"
  - title: "Donnelly & Barenghi (1998) JPCRD 27(6):1217-1274"
    resource: "https://doi.org/10.1063/1.556028"
  - title: "Bulk 4He Reference Thermodynamics"
    resource: "../datasets/bulk-he4-reference-thermodynamics.md"
constants_si:
  m_he4_kg: 6.6464764e-27
  m_star_roton_kg: 1.32929528e-27
  k0_roton_m_inv: 18000000000.0
  T_lambda_bulk_K: 2.1768
  xy_exponent_zeta: 0.6717
---

# Confined Superfluid Helium-4 ($^4\text{He}$)

## Physical Overview
Below the bulk superfluid transition temperature $T_\lambda = 2.1768\text{ K}$ (at saturated vapour pressure), liquid $^4\text{He}$ exhibits a bulk superfluid density scaling as $\rho_s \propto t^{\zeta}$ with $t = (T_\lambda - T)/T_\lambda$ and 3D XY exponent $\zeta \approx 0.6717$.

When confined within quasi-2D nanochannels of height $D_c \in \{10, 15, 20\}\text{ nm}$ inside the [Nanofluidic Helmholtz Resonators](nanofluidic-helmholtz-resonators.md), three coupled effects govern the superfluid response:

1. **Universal Nelson-Kosterlitz Jump**: At $T_{\text{KT}}$, the 2D areal superfluid density $\sigma_s = \rho_s D_c$ undergoes a universal jump:
   $$\frac{\sigma_s(T_{\text{KT}}^-)}{T_{\text{KT}}} = \frac{8\pi k_B m_4^2}{h^2} \quad \Longleftrightarrow \quad K(T_{\text{KT}}^-) = \frac{2}{\pi}$$
2. **2D Surface Roton Depletion**: Confined walls support 2D roton excitations with wavevector $k_0 = 1.8 \times 10^{10}\text{ m}^{-1}$, effective mass $m^* = 0.2\,m_4$, and reduced energy gap $\Delta / k_B \approx 5.0\text{ K}$:
   $$\rho_n^{2D}(T) = \frac{\hbar k_0^3 \sqrt{m^*}}{2\sqrt{2\pi k_B T}} e^{-\Delta / T}$$
3. **3D-to-2D Dimensional Crossover**: Bulk 3D vortex loops with diameter larger than $D_c$ intercept the channel walls and cross over into 2D vortex-antivortex pairs, modeled by [Williams 3D Vortex-Loop RG](../methods/williams-3d-vortex-loop-rg.md).

## Key References in Bundle
- [Bulk 4He Reference Thermodynamics](../datasets/bulk-he4-reference-thermodynamics.md)
- [Universal 2D Roton Gap and Bulk Scaling Finding](../findings/universal-2d-roton-gap-and-bulk-scaling.md)
- [KT Transition and Confinement Scaling Finding](../findings/kt-transition-and-confinement-scaling.md)

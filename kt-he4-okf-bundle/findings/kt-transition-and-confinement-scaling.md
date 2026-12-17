---
type: "Finding"
title: "KT Transition Depression Follows 3D Vortex-Loop RG + 2D Surface Rotons Across 10–20 nm"
description: "Confinement pushes T_KT deeper below T_lambda (25.1 / 12.6 / 11.7 mK from AHNS fits; 17.6 / 10.1 / 6.3 mK from static NK+rotons), closely matched by Williams 3D vortex-loop RG + 2D rotons (19.8 / 10.9 / 7.1 mK)."
tags: ["finding", "tkt", "confinement-scaling", "vortex-loop", "nelson-kosterlitz"]
status: "stable"
generated:
  by: "agent:antigravity"
  at: "2026-12-01T13:05:15Z"
verified:
  - by: "script:pytest"
    at: "2026-12-01T13:05:15Z"
    note: "Cross-checked against tests/test_loop_rg.py and ahns_fit_parameters.csv."
sources:
  - title: "Superfluid Density & Dielectric Dataset"
    resource: "../datasets/superfluid-density-and-dielectric.md"
  - title: "Williams Loop RG Crossover Table"
    resource: "../datasets/williams-loop-rg-crossover-table.md"
  - title: "Williams 3D Vortex-Loop RG Method"
    resource: "../methods/williams-3d-vortex-loop-rg.md"
metrics_dT_mK:
  10nm:
    static_NK_no_roton: 5.64
    static_NK_with_roton: 17.62
    AHNS_fit: 25.1
    loop_RG_no_roton: 5.39
    loop_RG_with_roton: 19.78
  15nm:
    static_NK_no_roton: 3.11
    static_NK_with_roton: 10.13
    AHNS_fit: 12.58
    loop_RG_no_roton: 2.94
    loop_RG_with_roton: 10.86
  20nm:
    static_NK_no_roton: 2.18
    static_NK_with_roton: 6.26
    AHNS_fit: 11.75
    loop_RG_no_roton: 1.92
    loop_RG_with_roton: 7.09
---

# KT Transition Depression Follows 3D Vortex-Loop RG + 2D Surface Rotons Across 10–20 nm

## Quantitative Comparison of $T_\lambda - T_{\text{KT}}$ (mK)
| Channel | Static NK (no rotons) | Static NK + 2D rotons | AHNS Dynamic Fit | Williams Loop RG (no rotons) | Williams Loop RG + 2D rotons |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `10nm` | 5.64 mK | 17.62 mK | 25.10 mK | 5.39 mK | **19.78 mK** |
| `15nm` | 3.11 mK | 10.13 mK | 12.58 mK | 2.94 mK | **10.86 mK** |
| `20nm` | 2.18 mK | 6.26 mK | 11.75 mK | 1.92 mK | **7.09 mK** |

## Physical Interpretation
- Without 2D surface rotons, both static Nelson-Kosterlitz and pure 3D vortex-loop RG underestimate $T_\lambda - T_{\text{KT}}$ by a factor of $\sim 3\text{--}5\times$.
- Including thermally excited 2D surface rotons ($\Delta / k_B = 5.0\text{ K}$) dramatically improves agreement: [Williams 3D Vortex-Loop RG](../methods/williams-3d-vortex-loop-rg.md) with rotons lands within $\sim 15\text{--}40\%$ of the AHNS-fitted transition depths and within $\sim 12\%$ of the static-roton crossing across all three confinements.
- See [Confinement Scaling Comparison Figure](../figures/confinement-scaling-comparison.md) and [KT-RG Superfluid Density Figure](../figures/kt-rg-superfluid-density.md).

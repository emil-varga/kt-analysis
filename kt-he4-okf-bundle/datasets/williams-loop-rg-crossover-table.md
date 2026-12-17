---
type: "Dataset"
title: "Williams 3D Vortex-Loop RG Confinement Crossover Curve"
description: "Predicted T_KT and reduced transition temperature t = (T_lambda - T_KT)/T_lambda vs confinement height Dc in [3, 200] nm from Williams 3D vortex-loop RG with and without 2D rotons."
resource: "../assets/data/williams_loop_rg_crossover.csv"
tags: ["vortex-loop", "rg", "confinement-scaling", "theory", "csv"]
status: "stable"
generated:
  by: "agent:antigravity"
  at: "2026-12-01T13:05:15Z"
verified:
  - by: "script:pytest"
    at: "2026-12-01T13:05:15Z"
    note: "Validated by 24 physics tests in tests/test_loop_rg.py (D_o=0.390, nu=0.662)."
sources:
  - title: "Williams (1999) PRL 82, 1201 / arXiv:cond-mat/9807338"
    resource: "https://arxiv.org/abs/cond-mat/9807338"
  - title: "Williams 3D Vortex-Loop RG Method"
    resource: "../methods/williams-3d-vortex-loop-rg.md"
Dc_range_nm: [3.0, 200.0]
n_points: 30
D_o_fixed_point: 0.389787
T_lambda_RG_K: 2.172001
---

# Williams 3D Vortex-Loop RG Confinement Crossover Curve

## Overview
30-point logarithmically spaced theoretical curve over $D_c \in [3, 200]\text{ nm}$ ($30\text{--}2000\text{ \AA}$) exported to `/assets/data/williams_loop_rg_crossover.csv`. Provides both pure vortex-loop crossover predictions (`roton_gap=None`) and combined vortex-loop + 2D surface roton predictions (`roton_gap=5.0 K`).

Visualized in [Confinement Scaling Comparison Figure](../figures/confinement-scaling-comparison.md) and interpreted in [KT Transition and Confinement Scaling Finding](../findings/kt-transition-and-confinement-scaling.md).

---
type: "Method"
title: "Williams 3D Vortex-Loop RG & 3D-to-2D Dimensional Crossover"
description: "Integrates Williams' 3D vortex-loop recursion relations up to the channel height Dc and hands the resulting 2D areal coupling K_2D to the Nelson-Kosterlitz jump condition."
tags: ["method", "vortex-loop", "rg", "dimensional-crossover", "williams"]
status: "stable"
generated:
  by: "agent:antigravity"
  at: "2026-12-01T13:05:15Z"
verified:
  - by: "script:pytest"
    at: "2026-12-01T13:05:15Z"
    note: "Validated by 24 physics tests in tests/test_loop_rg.py reproducing D_o=0.390, nu=0.662, and bulk rho_s amplitudes."
sources:
  - title: "Williams (1999) PRL 82, 1201 / arXiv:cond-mat/9807338"
    resource: "https://arxiv.org/abs/cond-mat/9807338"
  - title: "Williams Loop RG Crossover Table"
    resource: "../datasets/williams-loop-rg-crossover-table.md"
module: "kt_analysis.loop_rg"
a0_m: 2.5e-10
C_core: 1.03
theta: 0.594
kappa_default: 0.673772
D_o_fixed_point: 0.389787
---

# Williams 3D Vortex-Loop RG & 3D-to-2D Dimensional Crossover

## 3D Recursion Relations (`kt_analysis.loop_rg`)
With loop diameter scale $l = \ln(a/a_0)$ and published constants $a_0 = 2.5\text{ \AA}$, $C = 1.03$, $\theta = 0.594$:
$$\frac{d(1/K_r)}{dl} = \frac{4\pi^3}{3} e^{7l} e^{-U/k_B T}, \qquad \frac{d(U/k_B T)}{dl} = \pi^2 K_r \left(\ln\frac{a}{a_c} + 1\right) e^l, \qquad \frac{a_c}{a} = (K_r e^l)^\theta$$
A single bare-coupling amplitude $\kappa = 0.673772$ ($K_o(T) = \kappa / T$) is fixed by $T_\lambda = 2.172\text{ K}$. Physics validation reproduces $D_o = 0.390$, $\rho_s \sim t^{0.662}$ (accepted $0.6705$), and bulk $\rho_s = 16.6 / 3.55\text{ kg m}^{-3}$ at $t = 10^{-2} / 10^{-3}$.

## Dimensional Crossover at $D_c$
Loops larger than $D_c$ intercept the channel walls, cutting off the 3D flow at $l_D = \ln(D_c / a_0)$ and handing $K_{2D} = K_r(l_D) e^{l_D}$ to the 2D universal jump $K_{2D} = 2/\pi$ (optionally after subtracting 2D surface rotons $\rho_n^{2D}(T)$).

---
type: "Experimental Apparatus"
title: "Nanofluidic Helmholtz Resonators (10 nm, 15 nm, 20 nm)"
description: "Three fourth-sound nanofluidic Helmholtz resonators probing bulk-like symmetric (f01) and confined antisymmetric (f02) superfluid modes at 10 nm, 15 nm, and 20 nm confinement."
tags: ["apparatus", "helmholtz-resonator", "10nm", "15nm", "20nm", "fourth-sound"]
status: "stable"
generated:
  by: "agent:antigravity"
  at: "2026-12-01T13:05:15Z"
verified:
  - by: "script:pytest"
    at: "2026-12-01T13:05:15Z"
    note: "Channel geometry and mode parameters verified against src/kt_analysis/config.py."
sources:
  - title: "Cooldown Resonance Fits Dataset"
    resource: "../datasets/cooldown-resonance-fits.md"
  - title: "Multi-Run Aligned Calibration Dataset"
    resource: "../datasets/multi-run-aligned-calibration.md"
channels:
  10nm:
    Dc_nm: 10.0
    Dc_eff_nm: 11.3745
    f01_init_Hz: 736.0
    f02_init_Hz: 987.0
    T_cutoff_K: 2.1613
  15nm:
    Dc_nm: 15.0
    Dc_eff_nm: 15.1722
    f01_init_Hz: 1039.4
    f02_init_Hz: 1232.5
    T_cutoff_K: 2.1667
  20nm:
    Dc_nm: 20.0
    Dc_eff_nm: 21.0531
    f01_init_Hz: 1120.1
    f02_init_Hz: 1345.5
    T_cutoff_K: 2.1711
---

# Nanofluidic Helmholtz Resonators (10 nm, 15 nm, 20 nm)

## Device Architecture & Acoustic Modes
Each resonator couples two liquid $^4\text{He}$ basins (nominal height $D = 460\text{ nm}$, radius $R = 2\text{ mm}$, channel width $w = 100\,\mu\text{m}$, length $l = 2\text{ mm}$) via a nanoconfined channel of height $D_c \in \{10, 15, 20\}\text{ nm}$ ($w_c = 0.5\text{ mm}$, $l_c = 1\text{ mm}$). Dual lock-in amplifiers measure both **Direct** and **Cross** acoustic responses simultaneously across two fourth-sound modes:

- **Symmetric mode ($f_{01}$)**: Probes the bulk-like basins, yielding the bare superfluid density $\rho_{sb}(T) = \rho(T)\,(f_{01}/f_{01,0})^2$.
- **Antisymmetric mode ($f_{02}$)**: Flows through the nanoconfined channel, yielding the confined superfluid density $\rho_{sc}(T) = \rho(T)\,(f_{02}^2 - f_{01}^2)/(f_{02,0}^2 - f_{01,0}^2)$ and vortex-unbinding dissipation $\Delta Q^{-1}$.

## Channel Parameters
| Channel | Nominal $D_c$ (nm) | Effective $D_c^{\text{eff}}$ (nm) | Low-$T$ $f_{01}$ (Hz) | Low-$T$ $f_{02}$ (Hz) | Mode Cutoff $T_{\text{cutoff}}$ (K) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `10nm` | 10.0 | 11.3745 | 736.0 | 987.0 | 2.1613 |
| `15nm` | 15.0 | 15.1722 | 1039.4 | 1232.5 | 2.1667 |
| `20nm` | 20.0 | 21.0531 | 1120.1 | 1345.5 | 2.1711 |

All three confinements are processed equally with explicit channel selection in the analysis pipeline. See [Joint Lorentzian Resonance Fitting](../methods/joint-lorentzian-resonance-fitting.md) and [Spectral Heatmaps](../figures/spectral-heatmaps.md).

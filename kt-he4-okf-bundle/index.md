---
okf_version: "0.2"
title: "Kosterlitz-Thouless Transition in Nanoconfined 2D Superfluid 4He"
description: "Experimental acoustic Helmholtz resonance analysis, self-consistent bulk calibration, 2D surface roton gap extraction, AHNS dynamic scaling fits, and 3D-to-2D vortex-loop RG modeling across 10 nm, 15 nm, and 20 nm nanochannels."
---

# Kosterlitz-Thouless Transition in Nanoconfined 2D Superfluid 4He

Experimental acoustic Helmholtz resonance analysis, self-consistent bulk calibration, 2D surface roton gap extraction, AHNS dynamic scaling fits, and 3D-to-2D vortex-loop RG modeling across 10 nm, 15 nm, and 20 nm nanochannels.

## Directory Structure

* [`datasets/`](datasets/index.md) (6 concepts)
* [`entities/`](entities/index.md) (2 concepts)
* [`figures/`](figures/index.md) (8 concepts)
* [`findings/`](findings/index.md) (3 concepts)
* [`methods/`](methods/index.md) (4 concepts)
* [`log.md`](log.md) — Chronological knowledge evolution log

## Concepts by Type

### Dataset (6)

* [Bulk 4He Reference Thermodynamic Tables](datasets/bulk-he4-reference-thermodynamics.md) `[stable]` — Tabulated bulk liquid 4He density, superfluid density, compressibility, and saturated vapour pressure from Brooks & Donnelly (1977) and Donnelly & Barenghi (1998).
* [Primary Cooldown Joint Resonance Fits (10 nm, 15 nm, 20 nm)](datasets/cooldown-resonance-fits.md) `[stable]` — Temperature-binned (0.5 mK) joint Direct-Cross complex Lorentzian resonance fits across 10 nm (1467 bins), 15 nm (1536 bins), and 20 nm (1422 bins) cooldown sweeps.
* [Multi-Run Self-Consistent Calibration & Drift Summary (19 Valid Runs)](datasets/multi-run-aligned-calibration.md) `[stable]` — Per-run SVP temperature offsets, helium volume drift statistics, and bulk superfluid density calibration accuracy across 19 experimental runs spanning 10 nm, 15 nm, and 20 nm.
* [2D Surface Roton Activation Gap Scan Grid (4.8 K to 6.8 K)](datasets/roton-gap-scan-table.md) `[stable]` — 81-point grid optimization of antisymmetric 0 K limit f02_0 for both fixed theoretical prefactor (A=1) and free prefactor across 10 nm, 15 nm, and 20 nm channels.
* [Superfluid Density, Complex Dielectric Response, and AHNS Fit Parameters](datasets/superfluid-density-and-dielectric.md) `[stable]` — Derived bare/confined superfluid densities, complex dielectric response functions, and AHNS dynamic scaling fit parameters for 10 nm, 15 nm, and 20 nm channels.
* [Williams 3D Vortex-Loop RG Confinement Crossover Curve](datasets/williams-loop-rg-crossover-table.md) `[stable]` — Predicted T_KT and reduced transition temperature t = (T_lambda - T_KT)/T_lambda vs confinement height Dc in [3, 200] nm from Williams 3D vortex-loop RG with and without 2D rotons.

### Experimental Apparatus (1)

* [Nanofluidic Helmholtz Resonators (10 nm, 15 nm, 20 nm)](entities/nanofluidic-helmholtz-resonators.md) `[stable]` — Three fourth-sound nanofluidic Helmholtz resonators probing bulk-like symmetric (f01) and confined antisymmetric (f02) superfluid modes at 10 nm, 15 nm, and 20 nm confinement.

### Figure (8)

* [Bulk Superfluid Density Calibration Verification](figures/bulk-superfluid-calibration.md) `[stable]` — Bare superfluid density rho_sb(T) overlaid on Brooks & Donnelly bulk 4He reference data with sub-percent relative residuals across 10 nm, 15 nm, and 20 nm.
* [KT Confinement Scaling: Data vs Static NK, Literature, and Williams 3D Loop RG](figures/confinement-scaling-comparison.md) `[stable]` — Log-log confinement scaling of reduced transition temperature t = (T_lambda - T_KT)/T_lambda vs Dc comparing this work, literature, static NK curves, and Williams 3D loop RG.
* [3D XY Critical Scaling of Bare Superfluid Density](figures/critical-scaling-rhos.md) `[stable]` — Log-log and compensated rho_sb / t^0.6717 critical scaling plots confirming 3D XY universality (zeta = 0.671-0.674) across 10 nm, 15 nm, and 20 nm.
* [Complex Dielectric Response and AHNS Dynamic Scaling Fits](figures/dielectric-and-ahns-fits.md) `[stable]` — Multi-channel comparison of Re(1/eps) = rhosc/rhosc0 and subtracted dissipation peaks Delta Q^-1 with joint AHNS dynamic scaling fits.
* [Multi-Run SVP Drift and Acoustic Branch Collapse](figures/frequency-calibration-and-drift.md) `[stable]` — Comparison of raw f01 vs T_SVP, inferred per-run helium volume drift Delta T, and acoustic branch collapse across modulation depths 10, 20, and 50.
* [2D KT-RG Renormalized Superfluid Density vs Experiment](figures/kt-rg-superfluid-density.md) `[stable]` — Measured bare and confined superfluid densities compared with static 2D KT-RG trajectories (with and without rotons) and universal jump lines across 10 nm, 15 nm, and 20 nm.
* [2D Surface Roton Activation Gap Optimization Suite](figures/roton-gap-optimization.md) `[stable]` — RMSE vs gap, free prefactor A and f02_0 sensitivity, and Arrhenius scaling ln(Delta rho_n * sqrt(T)) vs 1/T across 10 nm, 15 nm, and 20 nm.
* [2D Acoustic Spectral Response Heatmaps (10 nm, 15 nm, 20 nm)](figures/spectral-heatmaps.md) `[stable]` — Direct and Cross acoustic response amplitude maps over temperature and frequency with overlaid fitted f01 and f02 resonance trajectories.

### Finding (3)

* [AHNS Joint Fits Reveal Broadened Dissipation Peaks (Unphysically Small Fitted D) and Re(1/eps) > 1 Sensitivity](findings/ahns-dissipation-width-and-diffusivity-anomaly.md) `[stable]` — Homogeneous AHNS fits drive vortex diffusivity D to (2.0-3.9)e-17 m^2/s (~9 orders below hbar/m_4) to absorb experimental peak width, while finite-size 3D loop cutoff does not explain the Re(1/eps) > 1 offset.
* [KT Transition Depression Follows 3D Vortex-Loop RG + 2D Surface Rotons Across 10–20 nm](findings/kt-transition-and-confinement-scaling.md) `[stable]` — Confinement pushes T_KT deeper below T_lambda (25.1 / 12.6 / 11.7 mK from AHNS fits; 17.6 / 10.1 / 6.3 mK from static NK+rotons), closely matched by Williams 3D vortex-loop RG + 2D rotons (19.8 / 10.9 / 7.1 mK).
* [Consistent ~5.0 K 2D Surface Roton Gap and Sub-Percent Bulk 3D XY Scaling Across All Channels](findings/universal-2d-roton-gap-and-bulk-scaling.md) `[stable]` — Self-consistent multi-run calibration achieves <0.6% bulk superfluid density error, reproduces 3D XY scaling (zeta = 0.671-0.674), and extracts a confinement-independent 2D roton gap of ~5.0 K across 10 nm, 15 nm, and 20 nm.

### Method (4)

* [Complex Dielectric Constant, AHNS Dynamic Scaling, and 2D KT-RG Solver](methods/ahns-dynamic-scaling-and-kt-rg.md) `[stable]` — Extracts Re(1/eps) and subtracted higher-mode dissipation Delta(1/Q), and fits the AHNS dynamic RG flow equations alongside static 2D KT-RG integration.
* [Joint 4-Channel Complex Lorentzian Resonance Fitting & BIC Mode Selection](methods/joint-lorentzian-resonance-fitting.md) `[stable]` — Temperature-binned spectral averaging and simultaneous Direct/Cross complex double- and single-Lorentzian fitting with BIC-based non-reentrant mode tracking.
* [Self-Consistent Multi-Run Temperature Calibration & 2D Roton Gap Optimization](methods/self-consistent-calibration-and-roton-scan.md) `[stable]` — Joint robust least-squares calibration of f01_0 and per-run SVP offsets against bulk 4He superfluid density, followed by closed-form linear optimization of f02_0 across 2D roton gaps.
* [Williams 3D Vortex-Loop RG & 3D-to-2D Dimensional Crossover](methods/williams-3d-vortex-loop-rg.md) `[stable]` — Integrates Williams' 3D vortex-loop recursion relations up to the channel height Dc and hands the resulting 2D areal coupling K_2D to the Nelson-Kosterlitz jump condition.

### Physical System (1)

* [Confined Superfluid Helium-4 (4He)](entities/helium-4-superfluid.md) `[stable]` — Liquid 4He confined in quasi-2D nanochannels exhibiting the Kosterlitz-Thouless superfluid transition and 2D surface roton excitations.

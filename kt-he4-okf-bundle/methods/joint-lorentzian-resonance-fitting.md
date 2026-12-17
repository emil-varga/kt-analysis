---
type: "Method"
title: "Joint 4-Channel Complex Lorentzian Resonance Fitting & BIC Mode Selection"
description: "Temperature-binned spectral averaging and simultaneous Direct/Cross complex double- and single-Lorentzian fitting with BIC-based non-reentrant mode tracking."
tags: ["method", "lorentzian", "bic", "lmfit", "signal-processing"]
status: "stable"
generated:
  by: "agent:antigravity"
  at: "2026-12-01T13:05:15Z"
verified:
  - by: "script:pytest"
    at: "2026-12-01T13:05:15Z"
    note: "Verified in tests/test_fitting.py (10 tests) across synthetic and real raw sweep data."
sources:
  - title: "Nanofluidic Helmholtz Resonators"
    resource: "../entities/nanofluidic-helmholtz-resonators.md"
  - title: "Cooldown Resonance Fits"
    resource: "../datasets/cooldown-resonance-fits.md"
module: "kt_analysis.fitting"
bic_threshold: -10.0
default_bin_size_K: 0.0005
batch_bin_size_K: 0.001
direct_weight_scale: 0.1
---

# Joint 4-Channel Complex Lorentzian Resonance Fitting & BIC Mode Selection

## Algorithm (`kt_analysis.fitting`)
1. **Temperature Extraction & Binning**: Raw `.npy` lock-in sweeps are sorted monotonically in temperature (via recalibrated thermometer resistance `RtoT`, raw thermometer readout, or SVP pressure `PtoT`) and averaged within temperature bins ($0.5\text{ mK}$ for primary cooldown runs; $1.0\text{ mK}$ for batch multi-run processing in `kt_analysis.process_all_data`).
2. **Joint 4-Channel Model**: Direct $(X_d, Y_d)$ (scaled by $0.1$ to equalize variance) and Cross $(X_c, Y_c)$ complex spectra are fitted simultaneously to shared resonance frequencies $(f_{01}, f_{02})$ and linewidths $(\gamma_1, \gamma_2)$ with independent complex amplitudes and 2nd-order complex polynomial backgrounds:
   $$z_k(f) = \frac{f_{0k} A_k \gamma_k}{f_{0k}^2 - f^2 + i f \gamma_k} e^{i\phi_k}$$
3. **BIC Mode Selection**: At each temperature bin, both double-Lorentzian and single-Lorentzian models are fitted. Two modes are retained only when $\Delta\text{BIC} = \text{BIC}_{2} - \text{BIC}_{1} \le -10$, both modes are within $[f_{\min}, f_{\max}]$, linewidths exceed $0.1\text{ Hz}$, and $Q_k \ge 1$. Under `non_reentrant=True`, once the confined mode $f_{02}$ dissolves into the background, all hotter bins are treated as single-mode.

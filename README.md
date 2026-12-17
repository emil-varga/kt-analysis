# kt-analysis: Kosterlitz-Thouless Transition in Confined 2D Superfluid $^4\text{He}$

Analysis and theoretical modeling of the Kosterlitz-Thouless (KT) superfluid transition in ultra-thin liquid helium-4 ($^4\text{He}$) films confined within 1D nanochannels of heights $10\text{ nm}$, $15\text{ nm}$, and $20\text{ nm}$.

---

## Table of Contents

- [Scientific Background](#scientific-background)
- [Project Architecture](#project-architecture)
- [Codebase Walkthrough: Which Parts Do What](#codebase-walkthrough-which-parts-do-what)
  - [1. Central Configuration (`config.py`)](#1-central-configuration-configpy)
  - [2. Resonance Fitting & Calibrations (`fitting.py`)](#2-resonance-fitting--calibrations-fittingpy)
  - [3. Channel Processing Pipelines (`channel_*.py`)](#3-channel-processing-pipelines-channel_py)
  - [4. Spectral Response Heatmaps (`heatmap.py`)](#4-spectral-response-heatmaps-heatmappy)
  - [5. Data Analysis & AHNS Dynamic Scaling (`kt_plots.py`)](#5-data-analysis--ahns-dynamic-scaling-kt_plotspy)
  - [6. Renormalization Group Theoretical Model (`rg_model.py`)](#6-renormalization-group-theoretical-model-rg_modelpy)
  - [7. Vortex-Loop RG & Dimensional Crossover (`loop_rg.py`)](#7-vortex-loop-rg--dimensional-crossover-loop_rgpy)
  - [8. Interactive Notebooks (`notebooks/publication_plots.ipynb`)](#8-interactive-notebooks-notebookspublication_plotsipynb)
- [Data Pipeline & Workflow](#data-pipeline--workflow)
- [Directory Layout](#directory-layout)
- [Installation & Quickstart](#installation--quickstart)

---

## Scientific Background

In two-dimensional superfluids, true long-range order is destroyed by thermal fluctuations, but quasi-long-range order is established below the Kosterlitz-Thouless transition temperature $T_{\text{KT}}$ through the pairing of topological point vortices with opposite circulation.

Key physical aspects investigated in this codebase:
- **Acoustic Helmholtz/Fourth-Sound Resonances**: Direct and cross acoustic resonance modes of confined liquid helium measured via dual lock-in amplifiers.
- **Universal Jump of Superfluid Density**: At $T_{\text{KT}}$, the superfluid areal density undergoes a discontinuous Nelson-Kosterlitz jump:
  $$\frac{\rho_s(T_{\text{KT}}^-)}{T_{\text{KT}}} = \frac{2}{\pi} \left(\frac{k_B m_4^2}{\hbar^2}\right)$$
- **Dynamic Vortex Dissipation (AHNS Theory)**: Above $T_{\text{KT}}$, vortex pairs unbind into free vortices, generating an acoustic dissipation peak characterized by the Ambegaokar-Halperin-Nelson-Siggia (AHNS) dynamic scaling theory.
- **Renormalization Group (KT-RG) Flow**: The scale-dependent vortex polarizability and superfluid stiffness are governed by the coupled nonlinear RG flow equations:
  $$\frac{dK}{dl} = -4\pi^3 K^2 z \left(2 - \frac{K}{K_0}\right)$$
  $$\frac{dz}{dl} = (4 - 2\pi K)z - 4\pi^2 z^2$$
  where $K$ is the dimensionless stiffness, $z$ is the vortex fugacity, and roton excitations introduce a high-temperature depletion to the bare stiffness.

---

## Project Architecture

The project follows the standard Python `src/` layout with clean separation between source code, processed data, reference tables, raw data, and outputs:

```text
kt-analysis/
├── pyproject.toml              # Project dependencies and build configuration (uv / PEP 621)
├── uv.lock                     # Locked package dependency tree
├── README.md                   # Project documentation and code walkthrough
├── data/
│   ├── processed/              # Fitted resonances, Q-factors, and AHNS models (.npy, .sav)
│   │   ├── 10nm.npy            # Processed superfluid density summary (10 nm)
│   │   ├── 15nm.npy            # Processed superfluid density summary (15 nm)
│   │   ├── 20nm.npy            # Processed superfluid density summary (20 nm)
│   │   ├── 10nm_meas31_cool.npy
│   │   ├── 10nm_meas3_warmup.npy
│   │   ├── 15nm_meas6_cool.npy
│   │   ├── 20nm_meas782_cool.npy
│   │   ├── AHNS_fit_10nm.sav   # Saved AHNS fit parameters (10 nm)
│   │   ├── AHNS_fit_15nm.sav   # Saved AHNS fit parameters (15 nm)
│   │   └── AHNS_fit_20nm.sav   # Saved AHNS fit parameters (20 nm)
│   └── reference/              # Bulk 4He thermodynamic reference data (Brooks & Donnelly)
│       ├── Superfluid_density.txt
│       ├── total_density.txt
│       ├── normal_fluid_density.txt
│       ├── entropy.txt
│       ├── heat_capacity.txt
│       ├── viscosity.txt
│       └── compressibility.txt
├── figures/                    # Generated output publication figures (.pdf, .png)
├── notebooks/
│   └── publication_plots.ipynb # Interactive Jupyter notebook for publication analysis & figures
├── src/
│   └── kt_analysis/            # Core Python package
│       ├── __init__.py         # Package exports & CLI entry point
│       ├── config.py           # Centralized paths, SI constants & explicit channel definitions
│       ├── fitting.py          # Joint Lorentzian fits, calibrations & unified channel runner
│       ├── process_all_data.py # Batch resonance fitting across all runs in KT_data_all/
│       ├── roton_analysis.py   # Self-consistent calibration, bulk matching & 2D roton gap scan
│       ├── superfluid_density.py # Bulk reference loader, rho_sb/rho_sc & T_lambda extraction
│       ├── ahns.py             # Complex dielectric response & AHNS dynamic scaling fits
│       ├── heatmap.py          # 2D frequency-temperature response heatmaps
│       ├── kt_plots.py         # Diagnostic & complex dielectric plotting
│       ├── loop_rg.py          # Williams 3D vortex-loop RG & 3D->2D crossover
│       └── rg_model.py         # Static 2D KT-RG differential equations & theory
├── kt-he4-okf-bundle/          # OKF v0.2 scientific knowledge bundle of results obtained so far
└── KT_data/                    # (Ignored) Raw lock-in sweep data (~6.6 GB)
```

---

## Codebase Walkthrough: Which Parts Do What

### 1. Central Configuration (`config.py`)
- **Module**: `src/kt_analysis/config.py`
- **Purpose**: Defines dynamic project-relative paths using Python's `pathlib.Path` to avoid any machine-specific or operating-system-specific hardcoded paths.
- **Key Symbols**:
  - `PROJECT_ROOT`, `DATA_DIR`, `PROCESSED_DATA_DIR`, `REFERENCE_DATA_DIR`, `RAW_DATA_DIR`, `FIGURES_DIR`.
  - `get_processed_data_path(name)`: Retrieves paths to processed `.npy` and `.sav` files.
  - `get_reference_data_path(name)`: Retrieves paths to bulk reference `.txt` tables.
  - `get_raw_data_path(*parts)`: Resolves directories inside `KT_data/`.
  - `get_figure_path(name)`: Resolves destination paths inside `figures/`.

---

### 2. Resonance Fitting & Calibrations (`fitting.py`)
- **Module**: `src/kt_analysis/fitting.py`
- **Purpose**: Performs nonlinear peak fitting of acoustic resonance curves and converts between thermometer resistance and temperature.
- **Key Classes & Functions**:
  - `FitResult`: Structured results dataclass containing fitted resonance frequencies (`f01_dir`, `f02_dir`, `f01_cr`, `f02_cr`), quality factors (`Q1_dir`, `Q2_dir`, `Q1_cr`, `Q2_cr`), temperatures (`T`), and pressures (`P`). Supports slicing (`res[:10]`), concatenation (`FitResult.concat([...])`), serialization (`res.save(...)` / `res.to_dict()`), file loading (`FitResult.load(...)`), and legacy tuple unpacking.
  - `TtoR(T)` and `RtoT(R)`: Polynomial log-scale calibrations for saturated vapor pressure (SVP) calibrated resistance thermometers.
  - `lorentzFit_nobg(f, f0, A, gamma, phi)`: Complex Lorentzian resonance function:
    $$z(f) = \frac{f_0 A \gamma}{f_0^2 - f^2 + i f \gamma} e^{i\phi}$$
  - `double_lorentzFit_bg(...)`: Simultaneous fit of two coupled Lorentzian modes (direct and cross responses) with a 2nd-order polynomial complex background.
  - `process_confinement(confinement, ...)`: Batch-loads raw sweep `.npy` files from measurement directories, bins sweeps into temperature bins (default 0.5 mK), averages spectra in individual bins, fits direct/cross resonances using adaptive mode selection, displays a live progress bar, and returns a `FitResult`.

---

### 3. Unified Channel & Multi-Run Fitting (`fitting.py` & `process_all_data.py`)
- **Modules**:
  - `src/kt_analysis/fitting.py` (`run_channel_fit`, `python -m kt_analysis.fitting --channel 10nm|15nm|20nm|all`)
  - `src/kt_analysis/process_all_data.py` (parallel batch fitting across all runs in `KT_data_all/`)
- **Purpose**: Explicit, equal processing of 10 nm, 15 nm, and 20 nm confinements using channel parameters centralized in `config.CHANNELS`.
- **Outputs**: Fitted parameters saved to `data/processed/` (`10nm_meas31_cool.npy`, `15nm_meas6_cool.npy`, `20nm_meas782_cool.npy`, and `data/processed/all_runs/*.npy`).

---

### 4. Spectral Response Heatmaps (`heatmap.py`)
- **Module**: `src/kt_analysis/heatmap.py`
- **Purpose**: Visualizes the acoustic resonance spectrum over temperature.
- **What it does**:
  - Aggregates frequency sweeps from `KT_data/15nm_cooldown/meas_6/`.
  - Interpolates response amplitude onto a 2D grid $(T, f)$.
  - Generates 2D colormesh figures with high-resolution insets around $T_\lambda$ for direct and cross channels.
  - Saves high-DPI output to `figures/heatmap.png`.

---

### 5. Data Analysis & AHNS Dynamic Scaling (`kt_plots.py`)
- **Module**: `src/kt_analysis/kt_plots.py`
- **Purpose**: Main scientific processing script connecting fitted resonances with superfluid density calculations, dynamic KT scaling, and figure generation.
- **Key Components**:
  - **Thermodynamic Interpolation**: Reads bulk $^4\text{He}$ reference properties from `data/reference/` (density $\rho$, superfluid fraction $\rho_s$, compressibility $\chi$, entropy $s$, viscosity $\eta$, heat capacity $C_p$).
  - **Superfluid Density Calculation**: Determines the bare superfluid density $\rho_{sb}$ and confined superfluid density $\rho_{sc}$ from resonance frequency shifts $\Delta f / f_0$.
  - **Transition Temperature ($T_\lambda$) Extraction**: Fits low-temperature frequency behavior to determine the lambda transition temperature for each confinement.
  - **AHNS Vortex Dissipation Fitting**: Fits the Ambegaokar-Halperin-Nelson-Siggia dynamic scaling theory to the dissipation peaks $\Delta(1/Q) = Q^{-1} - Q_0^{-1}$.
  - **Result Caching**: Saves and loads AHNS fit results via `lmfit` (`data/processed/AHNS_fit_*.sav`).
  - **Publication Figures**: Generates comparison plots (frequency vs $T$, $1/Q$ dissipation, thermodynamic compressibility, and equilibrium comparisons).

---

### 6. Renormalization Group Theoretical Model (`rg_model.py`)
- **Module**: `src/kt_analysis/rg_model.py`
- **Purpose**: Solves the Kosterlitz-Thouless-Nelson Renormalization Group differential equations.
- **Key Functions**:
  - `rhon_ch(T, gap)`: 2D roton excitation density:
    $$\rho_n^{2D}(T) = \frac{\hbar k_0^3 m^{*1/2}}{2\sqrt{2\pi k_B T}} e^{-\Delta / T}$$
  - `RG_solution(file, Dc_eff)`: Solves the coupled RG equations with the Radau stiff integrator (`scipy.integrate.solve_ivp`), computing the macroscopic dielectric constant $\epsilon_\infty$ and renormalized superfluid density $\rho_s^{\text{ren}}(T)$ with roton corrections.
  - `RG_solution_no_rot(file, Dc_eff)`: Solves the bare RG flow without roton terms for comparison.
  - `TKT_cal(Dc, rhosb, T, Tl, corr)`: Computes the theoretical Kosterlitz-Thouless transition temperature $T_{\text{KT}}$ and jump magnitude.
  - `run_rg_analysis()`: Executes the RG model for 10 nm, 15 nm, and 20 nm channels simultaneously, plots comparison curves against experimental data, and saves `figures/rhos_theo.pdf`.

---

### 7. Vortex-Loop RG & Dimensional Crossover (`loop_rg.py`)
- **Module**: `src/kt_analysis/loop_rg.py`
- **Purpose**: Implements Williams' three-dimensional vortex-loop renormalization group for bulk $^4$He and its crossover to two-dimensional Kosterlitz-Thouless physics at the channel height. Where `rg_model.py` starts from the 2D pair equations, this module starts from 3D loops and *derives* the 2D coupling handed to them.
- **Equations** (Williams, [arXiv:cond-mat/9807338](https://arxiv.org/abs/cond-mat/9807338)), with $l = \ln(a/a_0)$:
  $$\frac{d(1/K_r)}{dl} = \frac{4\pi^3}{3} e^{7l} y, \qquad
    \frac{d(U/k_BT)}{dl} = \pi^2 K_r \left(\ln\frac{a}{a_c} + 1\right) e^{l}$$
  with $y = e^{-U/k_BT}$, $a_c/a = (K_r a/a_0)^\theta$, $K_r = \hbar^2 \rho_s a_0 / m^2 k_B T$, and the published constants $a_0 = 2.5$ Å, $C = 1.03$, $\theta = 0.594$. The correlation length is $\xi = a_0/K_r$.
- **Key Functions**:
  - `loop_fixed_point(theta)`: solves $\pi^2 D_o (1 - \theta \ln D_o) = 6$, the 3D analogue of the universal jump; returns $D_o = 0.390$.
  - `bulk_superfluid_density(T)` / `correlation_length(T)`: renormalized bulk $\rho_s$ and $\xi$.
  - `confined_coupling(T, Dc_nm)`: the 2D areal coupling handed over at the wall, $K_{2D} = K_r(l_D)e^{l_D}$ with $l_D = \ln(D_c/a_0)$.
  - `confinement_enhancement(T, Dc_nm)`: $\rho_s(D_c)/\rho_s^{\text{bulk}}$, the superfluid density the channel retains because the loop flow is cut off at the wall.
  - `TKT_crossover(Dc_nm, roton_gap)`: $T_{\text{KT}}$ from $K_{2D} = 2/\pi$, optionally after subtracting the 2D surface rotons.
  - `reduced_TKT_curve(Dc_nm)`: $t = (T_\lambda - T_{\text{KT}})/T_\lambda$ vs confinement, for the Figure 4 comparison.
- **Calibration**: a single bare-coupling amplitude `KAPPA_DEFAULT` ($K_o(T) = \kappa/T$) is fixed by requiring $T_\lambda = 2.172$ K; everything else uses Williams' published constants. `calibrate_kappa()` recomputes it (~10 s).
- **Validation** (`tests/test_loop_rg.py`): reproduces $D_o = 0.390$, $\rho_s \sim t^{0.662}$ (accepted $0.6705$), and $\rho_s = 16.6$ / $3.55$ kg m$^{-3}$ at $t = 10^{-2}$ / $10^{-3}$ (measured $\approx 15$ / $3.2$).
- **Caveat**: the confinement cutoff only matters once $\xi(T) \gtrsim D_c$, i.e. within $\sim 5$-$15$ mK of $T_\lambda$; for $T_\lambda - T > 20$ mK it leaves $\rho_s$ unchanged to better than $0.5\%$. It therefore does **not** account for the $\mathrm{Re}(\epsilon^{-1}) > 1$ offset seen in the dielectric analysis, which is instead sensitive to the roton prefactor.

---

### 8. Interactive Notebooks (`notebooks/publication_plots.ipynb`)
- **Notebook**: `notebooks/publication_plots.ipynb`
- **Purpose**: Unified interactive Jupyter notebook providing the complete analysis workflow: 2D spectral heatmaps, channel superfluid densities ($\rho_{sb}$, $\rho_{sc}$), complex dielectric constant calculation and AHNS dynamic scaling fits, publication figures 2, 3, and 4, and equilibrium checks with interactive `%matplotlib widget` figures.

---

## Data Pipeline & Workflow

```text
[ Raw Measurement Data ]
KT_data/ (10nm, 15nm, 20nm sweeps)
          │
          ▼
[ Resonance Fitting ]
src/kt_analysis/fitting.py
channel_10nm.py / channel_15nm.py / channel_20nm.py
          │
          ▼
[ Processed Data ]
data/processed/*_cool.npy
          │
          ├─────────────────────────────────────────┐
          ▼                                         ▼
[ Superfluid Analysis & AHNS Fits ]      [ Renormalization Group Theory ]
src/kt_analysis/kt_plots.py              src/kt_analysis/rg_model.py
Loads data/reference/*.txt               Loads data/processed/{10,15,20}nm.npy
          │                                         │
          ▼                                         ▼
[ Publication Figures ]                  [ Theoretical Comparison ]
figures/fig2_*.pdf, fig3_*.pdf           figures/rhos_theo.pdf
```

---

## Installation & Quickstart

This project uses [`uv`](https://github.com/astral-sh/uv) for fast, reproducible dependency management.

### 1. Synchronize Environment
```bash
uv sync
```

### 2. Run the CLI Overview
```bash
uv run kt-analysis
```

### 3. Run the Theoretical Renormalization Group Model
```bash
uv run python -m kt_analysis.rg_model
```
Outputs: `figures/rhos_theo.pdf`

### 4. Run Spectral Heatmap Generation
```bash
uv run python -m kt_analysis.heatmap
```
Outputs: `figures/heatmap.png`

### 5. Launch the Interactive Notebook
```bash
uv run jupyter lab notebooks/publication_plots.ipynb
```


"""
Central configuration, physical constants, channel definitions, and path helpers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

# Repository and data directories
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
SRC_DIR: Path = PROJECT_ROOT / "src"
DATA_DIR: Path = PROJECT_ROOT / "data"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
REFERENCE_DATA_DIR: Path = DATA_DIR / "reference"
RAW_DATA_DIR: Path = PROJECT_ROOT / "KT_data"
RAW_DATA_ALL_DIR: Path = PROJECT_ROOT / "KT_data_all"
FIGURES_DIR: Path = PROJECT_ROOT / "figures"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"

for _d in (FIGURES_DIR, PROCESSED_DATA_DIR, REFERENCE_DATA_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Physical constants (SI)
KB: float = 1.380649e-23  # Boltzmann constant (J/K)
H_PLANCK: float = 6.62607015e-34  # Planck constant (J s)
HBAR: float = H_PLANCK / (2.0 * np.pi)  # Reduced Planck constant (J s)
M_HE4: float = 6.6464764e-27  # Mass of 4He atom (kg)
M_STAR: float = 0.2 * M_HE4  # 2D roton effective mass (kg)
K0_ROTON: float = 1.8e10  # 2D roton wavevector (m^-1)
A_ROT_THEO: float = (HBAR * (K0_ROTON**3) * np.sqrt(M_STAR)) / (2.0 * np.sqrt(2.0 * np.pi * KB))
T_LAMBDA_BULK_REF: float = 2.1768  # Bulk 4He lambda temperature at SVP (K)

# Explicit, equal definitions for all three nanochannel confinements (no default channel)
CHANNEL_NAMES: tuple[str, ...] = ("10nm", "15nm", "20nm")

CHANNELS: dict[str, dict[str, Any]] = {
    "10nm": {
        "Dc_nm": 10.0,
        "Dc_eff_nm": 11.3745,
        "label": "10 nm",
        "color": "tab:blue",
        "folder": "10nm_cooldown",
        "default_fit": "10nm_meas31_cool.npy",
        "f01_init": 736.0,
        "f02_init": 987.0,
        "fmax": 1400.0,
        "fmin": 10.0,
        "T_cutoff": 2.1613,
        "T_cutoff_cr": 2.1633,
        "dissipation_cut": (2.15, 2.17),
        "tail_cut_Tc": 0,
    },
    "15nm": {
        "Dc_nm": 15.0,
        "Dc_eff_nm": 15.1722,
        "label": "15 nm",
        "color": "tab:orange",
        "folder": "15nm_cooldown",
        "default_fit": "15nm_meas6_cool.npy",
        "f01_init": 1039.4,
        "f02_init": 1232.5,
        "fmax": 1500.0,
        "fmin": 10.0,
        "T_cutoff": 2.1667,
        "T_cutoff_cr": 2.167,
        "dissipation_cut": (2.162, 2.171),
        "tail_cut_Tc": 10,
    },
    "20nm": {
        "Dc_nm": 20.0,
        "Dc_eff_nm": 21.0531,
        "label": "20 nm",
        "color": "tab:green",
        "folder": "20nm_cooldown",
        "default_fit": "20nm_meas782_cool.npy",
        "f01_init": 1120.1,
        "f02_init": 1345.5,
        "fmax": 1500.0,
        "fmin": 10.0,
        "T_cutoff": 2.1711,
        "T_cutoff_cr": 2.1732,
        "dissipation_cut": (2.167, 2.175),
        "tail_cut_Tc": 0,
    },
}


def normalize_channel(
    channel: str | None = None,
    folder: str | Path | None = None,
) -> str:
    """Resolve a channel or folder identifier to '10nm', '15nm', or '20nm', or fail loudly."""
    for candidate in (channel, folder):
        if candidate is None:
            continue
        text = str(candidate).strip().lower()
        for key, token in (("10nm", "10"), ("15nm", "15"), ("20nm", "20")):
            if token in text:
                return key
    raise ValueError(
        f"Cannot determine nanochannel from channel={channel!r}, folder={folder!r}. "
        f"Specify one of {CHANNEL_NAMES} explicitly."
    )


def get_processed_data_path(filename_or_channel: str | Path) -> Path:
    """Return path under data/processed/ (appends .npy if no .npy/.sav suffix)."""
    name = str(filename_or_channel)
    if not name.endswith((".npy", ".sav")):
        name = f"{name}.npy"
    return PROCESSED_DATA_DIR / name


def get_reference_data_path(filename: str | Path) -> Path:
    """Return path under data/reference/ (appends .txt if missing)."""
    name = str(filename)
    if not name.endswith(".txt"):
        name = f"{name}.txt"
    return REFERENCE_DATA_DIR / name


def get_raw_data_path(*parts: str) -> Path:
    """Return path under KT_data/, raising FileNotFoundError if missing."""
    p = RAW_DATA_DIR.joinpath(*parts)
    if not p.exists():
        raise FileNotFoundError(f"Raw data path not found in KT_data/: {p}")
    return p


def get_raw_data_all_path(*parts: str) -> Path:
    """Return path under KT_data_all/, raising FileNotFoundError if missing."""
    p = RAW_DATA_ALL_DIR.joinpath(*parts)
    if not p.exists():
        raise FileNotFoundError(f"Raw data path not found in KT_data_all/: {p}")
    return p


def get_figure_path(filename: str | Path) -> Path:
    """Return path under figures/."""
    return FIGURES_DIR / str(filename)


def load_npy_dict(path: str | Path) -> dict[str, Any]:
    """Load a dictionary stored in a .npy file (either scalar object or 1-element array)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Data file not found: {p}")
    arr = np.load(p, allow_pickle=True)
    if isinstance(arr, np.ndarray) and arr.shape == (1,):
        obj = arr[0]
    elif isinstance(arr, np.ndarray) and arr.dtype == object:
        obj = arr.item()
    else:
        obj = arr
    if not isinstance(obj, dict):
        raise TypeError(f"Expected dict in {p}, got {type(obj).__name__}")
    return obj

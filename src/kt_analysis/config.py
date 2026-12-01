"""
Configuration and path management for the kt-analysis package.

Provides centralized, cross-platform paths to raw data, processed datasets,
reference thermodynamic data, and generated figures.
"""

from pathlib import Path
from typing import Union


# Repository root (two levels up from src/kt_analysis/)
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

# Source directory
SRC_DIR: Path = PROJECT_ROOT / "src"

# Data directories
DATA_DIR: Path = PROJECT_ROOT / "data"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
REFERENCE_DATA_DIR: Path = DATA_DIR / "reference"
RAW_DATA_DIR: Path = PROJECT_ROOT / "KT_data"
RAW_DATA_ALL_DIR: Path = PROJECT_ROOT / "KT_data_all"

# Figures and Notebooks
FIGURES_DIR: Path = PROJECT_ROOT / "figures"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"

# Ensure output directories exist
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
REFERENCE_DATA_DIR.mkdir(parents=True, exist_ok=True)


def get_processed_data_path(filename_or_channel: Union[str, Path]) -> Path:
    """
    Get full path to a processed data file.
    Supports either filename (e.g. '10nm.npy') or channel prefix (e.g. '10nm').
    """
    name = str(filename_or_channel)
    if not name.endswith(".npy") and not name.endswith(".sav"):
        name = f"{name}.npy"
    return PROCESSED_DATA_DIR / name


def get_reference_data_path(filename: Union[str, Path]) -> Path:
    """Get full path to a reference property data file."""
    name = str(filename)
    if not name.endswith(".txt"):
        name = f"{name}.txt"
    return REFERENCE_DATA_DIR / name


def get_raw_data_path(*parts: str) -> Path:
    """Get full path to a raw data directory or file under KT_data/."""
    p = RAW_DATA_DIR.joinpath(*parts)
    if not p.exists():
        raise FileNotFoundError(f"Raw data path not found in KT_data/: {p}")
    return p


def get_raw_data_all_path(*parts: str) -> Path:
    """Get full path to a raw data directory or file under KT_data_all/."""
    p = RAW_DATA_ALL_DIR.joinpath(*parts)
    if not p.exists():
        raise FileNotFoundError(f"Raw data path not found in KT_data_all/: {p}")
    return p


def get_figure_path(filename: Union[str, Path]) -> Path:
    """Get full path to save a figure under figures/."""
    return FIGURES_DIR / str(filename)

"""
Batch processing of raw acoustic resonance sweeps across all experimental runs.

Processes sweeps across 10 nm, 15 nm, and 20 nm channels and modulation depths,
saving individual fitted runs to data/processed/all_runs/{channel}_{run_id}.npy.
"""

from __future__ import annotations

import concurrent.futures
from pathlib import Path
from typing import Any

import numpy as np

from kt_analysis.config import (
    CHANNEL_NAMES,
    CHANNELS,
    PROCESSED_DATA_DIR,
    RAW_DATA_ALL_DIR,
    RAW_DATA_DIR,
    load_npy_dict,
    normalize_channel,
)
from kt_analysis.fitting import process_confinement

ALL_RUNS_DIR = PROCESSED_DATA_DIR / "all_runs"
ALL_RUNS_DIR.mkdir(parents=True, exist_ok=True)

# Concise manifest: (channel, run_id, base_dir, relative_path, modulation_depth)
_RUN_SPECS: tuple[tuple[str, str, Path, str, int], ...] = (
    # 10 nm
    ("10nm", "meas_1", RAW_DATA_ALL_DIR, "10_channel/AM/meas_1", 10),
    ("10nm", "meas_2", RAW_DATA_ALL_DIR, "10_channel/AM/meas_2", 10),
    ("10nm", "meas_3", RAW_DATA_ALL_DIR, "10_channel/AM/meas_3", 20),
    ("10nm", "mod_10_meas_1", RAW_DATA_ALL_DIR, "10_channel/AM/mod_10/meas_1", 10),
    ("10nm", "mod_50_meas_1", RAW_DATA_ALL_DIR, "10_channel/AM/mod_50/meas_1", 50),
    ("10nm", "cool_meas_1", RAW_DATA_DIR, "10nm_cooldown/meas_1", 10),
    # 15 nm
    ("15nm", "meas_1", RAW_DATA_ALL_DIR, "15_channel/AM/meas_1", 10),
    ("15nm", "meas_2", RAW_DATA_ALL_DIR, "15_channel/AM/meas_2", 10),
    ("15nm", "meas_3", RAW_DATA_ALL_DIR, "15_channel/AM/meas_3", 10),
    ("15nm", "meas_5", RAW_DATA_ALL_DIR, "15_channel/AM/meas_5", 10),
    ("15nm", "meas_6", RAW_DATA_ALL_DIR, "15_channel/AM/meas_6", 20),
    ("15nm", "meas_7", RAW_DATA_ALL_DIR, "15_channel/AM/meas_7", 20),
    ("15nm", "am_ref_meas_1", RAW_DATA_ALL_DIR, "15_channel/AM_ref/meas_1", 10),
    # 20 nm
    ("20nm", "meas_1", RAW_DATA_ALL_DIR, "20_channel/AM/meas_1", 10),
    ("20nm", "meas_2", RAW_DATA_ALL_DIR, "20_channel/AM/meas_2", 10),
    ("20nm", "meas_3", RAW_DATA_ALL_DIR, "20_channel/AM/meas_3", 10),
    ("20nm", "meas_7", RAW_DATA_ALL_DIR, "20_channel/AM/meas_7", 20),
    ("20nm", "meas_8", RAW_DATA_ALL_DIR, "20_channel/AM/meas_8", 20),
    ("20nm", "mod_10_meas_1", RAW_DATA_ALL_DIR, "20_channel/AM/mod_10/meas_1", 10),
    ("20nm", "mod_50_meas_1", RAW_DATA_ALL_DIR, "20_channel/AM/mod_50/meas_1", 50),
)

RUN_MANIFEST: list[dict[str, Any]] = [
    {
        "channel": ch,
        "run_id": run_id,
        "path": base / rel,
        "f01_init": CHANNELS[ch]["f01_init"],
        "f02_init": CHANNELS[ch]["f02_init"],
        "fmax": CHANNELS[ch]["fmax"],
        "mod": mod,
    }
    for ch, run_id, base, rel, mod in _RUN_SPECS
]


def get_cached_run_path(channel: str, run_id: str) -> Path:
    """Return destination path for a cached fitted run."""
    return ALL_RUNS_DIR / f"{channel}_{run_id}.npy"


def process_single_run(spec: dict[str, Any], bin_size: float = 0.001, force: bool = False) -> Path:
    """Process one experimental run and save fitted resonances to data/processed/all_runs/."""
    channel, run_id, path = spec["channel"], spec["run_id"], spec["path"]
    out_file = get_cached_run_path(channel, run_id)
    if out_file.exists() and not force:
        return out_file
    if not path.exists():
        raise FileNotFoundError(f"Raw measurement path does not exist: {path}")

    print(f"[{channel}] Processing {run_id} ({path.name})...")
    res = process_confinement(
        path,
        f01_init=spec["f01_init"],
        f02_init=spec["f02_init"],
        fmax=spec["fmax"],
        bin_size=bin_size,
        temp_source="pressure",
        progress=False,
        desc=f"{channel} {run_id}",
    )

    data = res.to_dict(include_pressure=True)
    data.update({"channel": channel, "run_id": run_id, "mod": spec.get("mod", 10)})
    np.save(out_file, [data])
    print(f"[{channel}] Saved {run_id} ({len(res.T)} bins) to {out_file.name}")
    return out_file


def process_all_runs(
    channels: list[str] | None = None,
    bin_size: float = 0.001,
    max_workers: int = 8,
    force: bool = False,
) -> list[Path]:
    """Process all runs in parallel using ProcessPoolExecutor."""
    target_channels = {normalize_channel(c) for c in channels} if channels else set(CHANNEL_NAMES)
    manifest = [s for s in RUN_MANIFEST if s["channel"] in target_channels]

    for s in manifest:
        if not s["path"].exists():
            raise FileNotFoundError(f"Required raw dataset directory missing: {s['path']}")

    print(f"Executing batch fitting for {len(manifest)} runs using {max_workers} worker processes...")
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_single_run, spec, bin_size=bin_size, force=force) for spec in manifest]
        return [fut.result() for fut in concurrent.futures.as_completed(futures)]


def load_channel_runs(channel: str) -> list[dict[str, Any]]:
    """Load all cached fitted runs for a channel, failing loudly if any are missing."""
    ch = normalize_channel(channel)
    manifest = [s for s in RUN_MANIFEST if s["channel"] == ch]
    missing = [str(get_cached_run_path(ch, s["run_id"])) for s in manifest if not get_cached_run_path(ch, s["run_id"]).exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} processed run(s) for {ch}. "
            f"Run process_all_runs(channels=['{ch}']) first. Missing: {missing}"
        )
    return [load_npy_dict(get_cached_run_path(ch, s["run_id"])) for s in manifest]


if __name__ == "__main__":
    process_all_runs(max_workers=8)

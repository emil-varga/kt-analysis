"""
Batch processing of raw acoustic resonance sweeps from KT_data_all/.

Processes sweeps across all channels (10 nm, 15 nm, 20 nm) and modulation depths,
saving individual fitted runs to data/processed/all_runs/{channel}_{run_id}.npy.
"""

from __future__ import annotations

import concurrent.futures
from pathlib import Path
from typing import Any

import numpy as np

from kt_analysis.config import (
    PROCESSED_DATA_DIR,
    RAW_DATA_ALL_DIR,
    RAW_DATA_DIR,
)
from kt_analysis.fitting import FitResult, process_confinement

ALL_RUNS_DIR = PROCESSED_DATA_DIR / "all_runs"
ALL_RUNS_DIR.mkdir(parents=True, exist_ok=True)

# Manifest of experimental runs across 10nm, 15nm, and 20nm confinements
RUN_MANIFEST = [
    # --- 10 nm channel ---
    {
        "channel": "10nm",
        "run_id": "meas_1",
        "path": RAW_DATA_ALL_DIR / "10_channel" / "AM" / "meas_1",
        "f01_init": 736.0,
        "f02_init": 987.0,
        "fmax": 1400.0,
        "mod": 10,
    },
    {
        "channel": "10nm",
        "run_id": "meas_2",
        "path": RAW_DATA_ALL_DIR / "10_channel" / "AM" / "meas_2",
        "f01_init": 736.0,
        "f02_init": 987.0,
        "fmax": 1400.0,
        "mod": 10,
    },
    {
        "channel": "10nm",
        "run_id": "meas_3",
        "path": RAW_DATA_ALL_DIR / "10_channel" / "AM" / "meas_3",
        "f01_init": 736.0,
        "f02_init": 987.0,
        "fmax": 1400.0,
        "mod": 20,
    },
    {
        "channel": "10nm",
        "run_id": "mod_10_meas_1",
        "path": RAW_DATA_ALL_DIR / "10_channel" / "AM" / "mod_10" / "meas_1",
        "f01_init": 736.0,
        "f02_init": 987.0,
        "fmax": 1400.0,
        "mod": 10,
    },
    {
        "channel": "10nm",
        "run_id": "mod_50_meas_1",
        "path": RAW_DATA_ALL_DIR / "10_channel" / "AM" / "mod_50" / "meas_1",
        "f01_init": 736.0,
        "f02_init": 987.0,
        "fmax": 1400.0,
        "mod": 50,
    },
    {
        "channel": "10nm",
        "run_id": "cool_meas_1",
        "path": RAW_DATA_DIR / "10nm_cooldown" / "meas_1",
        "f01_init": 736.0,
        "f02_init": 987.0,
        "fmax": 1400.0,
        "mod": 10,
    },
    # --- 15 nm channel ---
    {
        "channel": "15nm",
        "run_id": "meas_1",
        "path": RAW_DATA_ALL_DIR / "15_channel" / "AM" / "meas_1",
        "f01_init": 1039.4,
        "f02_init": 1232.5,
        "fmax": 1500.0,
        "mod": 10,
    },
    {
        "channel": "15nm",
        "run_id": "meas_2",
        "path": RAW_DATA_ALL_DIR / "15_channel" / "AM" / "meas_2",
        "f01_init": 1039.4,
        "f02_init": 1232.5,
        "fmax": 1500.0,
        "mod": 10,
    },
    {
        "channel": "15nm",
        "run_id": "meas_3",
        "path": RAW_DATA_ALL_DIR / "15_channel" / "AM" / "meas_3",
        "f01_init": 1039.4,
        "f02_init": 1232.5,
        "fmax": 1500.0,
        "mod": 10,
    },
    {
        "channel": "15nm",
        "run_id": "meas_5",
        "path": RAW_DATA_ALL_DIR / "15_channel" / "AM" / "meas_5",
        "f01_init": 1039.4,
        "f02_init": 1232.5,
        "fmax": 1500.0,
        "mod": 10,
    },
    {
        "channel": "15nm",
        "run_id": "meas_6",
        "path": RAW_DATA_ALL_DIR / "15_channel" / "AM" / "meas_6",
        "f01_init": 1039.4,
        "f02_init": 1232.5,
        "fmax": 1500.0,
        "mod": 20,
    },
    {
        "channel": "15nm",
        "run_id": "meas_7",
        "path": RAW_DATA_ALL_DIR / "15_channel" / "AM" / "meas_7",
        "f01_init": 1039.4,
        "f02_init": 1232.5,
        "fmax": 1500.0,
        "mod": 20,
    },
    {
        "channel": "15nm",
        "run_id": "am_ref_meas_1",
        "path": RAW_DATA_ALL_DIR / "15_channel" / "AM_ref" / "meas_1",
        "f01_init": 1039.4,
        "f02_init": 1232.5,
        "fmax": 1500.0,
        "mod": 10,
    },
    # --- 20 nm channel ---
    {
        "channel": "20nm",
        "run_id": "meas_1",
        "path": RAW_DATA_ALL_DIR / "20_channel" / "AM" / "meas_1",
        "f01_init": 1120.1,
        "f02_init": 1345.5,
        "fmax": 1500.0,
        "mod": 10,
    },
    {
        "channel": "20nm",
        "run_id": "meas_2",
        "path": RAW_DATA_ALL_DIR / "20_channel" / "AM" / "meas_2",
        "f01_init": 1120.1,
        "f02_init": 1345.5,
        "fmax": 1500.0,
        "mod": 10,
    },
    {
        "channel": "20nm",
        "run_id": "meas_3",
        "path": RAW_DATA_ALL_DIR / "20_channel" / "AM" / "meas_3",
        "f01_init": 1120.1,
        "f02_init": 1345.5,
        "fmax": 1500.0,
        "mod": 10,
    },
    {
        "channel": "20nm",
        "run_id": "meas_7",
        "path": RAW_DATA_ALL_DIR / "20_channel" / "AM" / "meas_7",
        "f01_init": 1120.1,
        "f02_init": 1345.5,
        "fmax": 1500.0,
        "mod": 20,
    },
    {
        "channel": "20nm",
        "run_id": "meas_8",
        "path": RAW_DATA_ALL_DIR / "20_channel" / "AM" / "meas_8",
        "f01_init": 1120.1,
        "f02_init": 1345.5,
        "fmax": 1500.0,
        "mod": 20,
    },
    {
        "channel": "20nm",
        "run_id": "mod_10_meas_1",
        "path": RAW_DATA_ALL_DIR / "20_channel" / "AM" / "mod_10" / "meas_1",
        "f01_init": 1120.1,
        "f02_init": 1345.5,
        "fmax": 1500.0,
        "mod": 10,
    },
    {
        "channel": "20nm",
        "run_id": "mod_50_meas_1",
        "path": RAW_DATA_ALL_DIR / "20_channel" / "AM" / "mod_50" / "meas_1",
        "f01_init": 1120.1,
        "f02_init": 1345.5,
        "fmax": 1500.0,
        "mod": 50,
    },
]


def get_cached_run_path(channel: str, run_id: str) -> Path:
    """Return destination path for cached fitted run."""
    return ALL_RUNS_DIR / f"{channel}_{run_id}.npy"


def process_single_run(spec: dict[str, Any], bin_size: float = 0.001, force: bool = False) -> Path:
    """
    Process a single experimental run and save fitted resonances to all_runs/.
    """
    channel = spec["channel"]
    run_id = spec["run_id"]
    out_file = get_cached_run_path(channel, run_id)

    if out_file.exists() and not force:
        return out_file

    path = spec["path"]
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
    data["channel"] = channel
    data["run_id"] = run_id
    data["mod"] = spec.get("mod", 10)

    np.save(out_file, [data])
    print(f"[{channel}] Saved {run_id} ({len(res.T)} bins) to {out_file.name}")
    return out_file


def process_all_runs(
    channels: list[str] | None = None,
    bin_size: float = 0.001,
    max_workers: int = 8,
    force: bool = False,
) -> list[Path]:
    """
    Process all runs in parallel using ProcessPoolExecutor.
    """
    target_channels = set(channels) if channels else {"10nm", "15nm", "20nm"}
    manifest = [s for s in RUN_MANIFEST if s["channel"] in target_channels]

    # Pre-check paths
    for s in manifest:
        if not s["path"].exists():
            raise FileNotFoundError(f"Required raw dataset directory missing: {s['path']}")

    results = []
    print(f"Executing batch fitting for {len(manifest)} runs using {max_workers} worker processes...")

    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_single_run, spec, bin_size=bin_size, force=force): spec for spec in manifest}
        for fut in concurrent.futures.as_completed(futures):
            spec = futures[fut]
            try:
                res_path = fut.result()
                results.append(res_path)
            except Exception as exc:
                print(f"Error processing {spec['channel']} {spec['run_id']}: {exc}")
                raise

    return results


def load_channel_runs(channel: str) -> list[dict[str, Any]]:
    """
    Load all cached fitted runs for a specific channel.
    Fails loudly if any cached run is missing.
    """
    manifest = [s for s in RUN_MANIFEST if s["channel"] == channel]
    if not manifest:
        raise ValueError(f"Unknown channel: {channel}. Supported: '10nm', '15nm', '20nm'")

    runs = []
    missing = []
    for spec in manifest:
        p = get_cached_run_path(spec["channel"], spec["run_id"])
        if not p.exists():
            missing.append(str(p))
        else:
            d = np.load(p, allow_pickle=True)
            if isinstance(d, np.ndarray) and d.shape == (1,):
                d = d[0]
            elif isinstance(d, np.ndarray) and d.dtype == object:
                d = d.item()
            runs.append(d)

    if missing:
        raise FileNotFoundError(
            f"Missing {len(missing)} processed run(s) for {channel}. "
            f"Please run process_all_runs(channels=['{channel}']) first. Missing: {missing}"
        )

    return runs


if __name__ == "__main__":
    process_all_runs(max_workers=8)

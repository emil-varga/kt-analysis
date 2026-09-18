"""
kt-analysis: Kosterlitz-Thouless transition analysis in confined 2D superfluid helium-4.
"""

from typing import TYPE_CHECKING

from kt_analysis import config, fitting, rg_model
from kt_analysis.fitting import (
    FitResult,
    FitResults,
    discover_and_sort_sweeps,
    evaluate_mode_selection,
    process,
    process_confinement,
)

if TYPE_CHECKING:
    from kt_analysis.heatmap import generate_all_heatmaps, generate_heatmap, load_heatmap_data

__version__ = "0.1.0"
__all__ = [
    "config",
    "fitting",
    "rg_model",
    "FitResult",
    "FitResults",
    "process",
    "process_confinement",
    "discover_and_sort_sweeps",
    "evaluate_mode_selection",
    "generate_heatmap",
    "generate_all_heatmaps",
    "load_heatmap_data",
]


def __getattr__(name: str):
    if name in ("generate_heatmap", "generate_all_heatmaps", "load_heatmap_data"):
        import kt_analysis.heatmap as hm

        return getattr(hm, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main() -> None:
    """CLI entrypoint displaying package information and available commands."""
    print("=" * 60)
    print("kt-analysis: 2D Superfluid Helium-4 Kosterlitz-Thouless Analysis")
    print(f"Version: {__version__}")
    print("=" * 60)
    print("Available modules:")
    print("  - kt_analysis.rg_model      : Run KT Renormalization Group theoretical solution")
    print("  - kt_analysis.kt_plots      : AHNS dynamic scaling fits & publication figures")
    print("  - kt_analysis.heatmap       : 2D acoustic response frequency vs temperature map")
    print("  - kt_analysis.channel_10nm  : Process 10 nm nanochannel cooldown sweeps")
    print("  - kt_analysis.channel_15nm  : Process 15 nm nanochannel cooldown sweeps")
    print("  - kt_analysis.channel_20nm  : Process 20 nm nanochannel cooldown sweeps")
    print("=" * 60)
    print(f"Project root : {config.PROJECT_ROOT}")
    print(f"Processed data: {config.PROCESSED_DATA_DIR}")
    print(f"Reference data: {config.REFERENCE_DATA_DIR}")
    print(f"Figures dir   : {config.FIGURES_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()

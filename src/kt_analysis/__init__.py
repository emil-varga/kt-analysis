"""
kt-analysis: Kosterlitz-Thouless transition analysis in confined 2D superfluid helium-4.
"""

from typing import TYPE_CHECKING

from kt_analysis import (
    ahns,
    config,
    fitting,
    kt_plots,
    loop_rg,
    process_all_data,
    rg_model,
    roton_analysis,
    superfluid_density,
)
from kt_analysis.fitting import (
    FitResult,
    FitResults,
    discover_and_sort_sweeps,
    evaluate_mode_selection,
    process_confinement,
)
from kt_analysis.superfluid_density import (
    ChannelDensityResult,
    ModeDensityResult,
    calculate_superfluid_density,
    process_channel_density,
)
from kt_analysis.ahns import (
    AHNSFitResult,
    DielectricResult,
    TKT_cal,
    ahns_2,
    calculate_dielectric_constant,
    fit_ahns,
    rhon_ch,
    run_ahns_fits,
    subtract_background_dissipation,
)
from kt_analysis.kt_plots import (
    plot_dielectric_constant,
    plot_dielectric_summary,
)
from kt_analysis.loop_rg import (
    LoopFlow,
    TKT_crossover,
    bulk_superfluid_density,
    confinement_enhancement,
    correlation_length,
    lambda_temperature,
    loop_fixed_point,
    loop_flow,
    reduced_TKT_curve,
)
from kt_analysis.roton_analysis import (
    FrequencyCalibrationResult,
    RotonOptimizationResult,
    align_channel_runs,
    build_frequency_calibration,
    calibrate_f01_0_bulk,
    optimize_f02_0_for_roton_gap,
    roton_2d_density,
    roton_channel_density,
    run_complete_roton_analysis,
    scan_roton_gaps,
)

if TYPE_CHECKING:
    from kt_analysis.heatmap import generate_all_heatmaps, generate_heatmap, load_heatmap_data

__version__ = "0.1.0"
__all__ = [
    "AHNSFitResult",
    "ChannelDensityResult",
    "DielectricResult",
    "FitResult",
    "FitResults",
    "FrequencyCalibrationResult",
    "ModeDensityResult",
    "RotonOptimizationResult",
    "TKT_cal",
    "ahns",
    "ahns_2",
    "align_channel_runs",
    "build_frequency_calibration",
    "bulk_superfluid_density",
    "calculate_dielectric_constant",
    "calculate_superfluid_density",
    "calibrate_f01_0_bulk",
    "config",
    "confinement_enhancement",
    "correlation_length",
    "discover_and_sort_sweeps",
    "evaluate_mode_selection",
    "fit_ahns",
    "fitting",
    "generate_all_heatmaps",
    "generate_heatmap",
    "kt_plots",
    "lambda_temperature",
    "load_heatmap_data",
    "loop_fixed_point",
    "loop_flow",
    "loop_rg",
    "optimize_f02_0_for_roton_gap",
    "plot_dielectric_constant",
    "plot_dielectric_summary",
    "process_all_data",
    "process_channel_density",
    "process_confinement",
    "reduced_TKT_curve",
    "rg_model",
    "rhon_2d_density",
    "rhon_channel_density",
    "rhon_ch",
    "roton_analysis",
    "run_ahns_fits",
    "run_complete_roton_analysis",
    "scan_roton_gaps",
    "subtract_background_dissipation",
    "superfluid_density",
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
    print("  - kt_analysis.rg_model         : Run KT Renormalization Group theoretical solution")
    print("  - kt_analysis.kt_plots         : AHNS dynamic scaling fits & publication figures")
    print("  - kt_analysis.heatmap          : 2D acoustic response frequency vs temperature map")
    print("  - kt_analysis.process_all_data : Batch fit sweeps across all runs in KT_data_all/")
    print("  - kt_analysis.roton_analysis   : Frequency calibration, bulk rho_s & 2D roton gap scan")
    print("  - kt_analysis.channel_10nm     : Process 10 nm nanochannel cooldown sweeps")
    print("  - kt_analysis.channel_15nm     : Process 15 nm nanochannel cooldown sweeps")
    print("  - kt_analysis.channel_20nm     : Process 20 nm nanochannel cooldown sweeps")
    print("=" * 60)
    print(f"Project root : {config.PROJECT_ROOT}")
    print(f"Processed data: {config.PROCESSED_DATA_DIR}")
    print(f"Reference data: {config.REFERENCE_DATA_DIR}")
    print(f"Figures dir   : {config.FIGURES_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()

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
from kt_analysis.fitting import (
    FitResult,
    discover_and_sort_sweeps,
    evaluate_mode_selection,
    process_confinement,
    run_channel_fit,
)
from kt_analysis.kt_plots import plot_dielectric_constant, plot_dielectric_summary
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
    optimize_self_consistent_calibration,
    roton_2d_density,
    roton_channel_density,
    run_complete_roton_analysis,
    scan_roton_gaps,
)
from kt_analysis.superfluid_density import (
    ChannelDensityResult,
    calculate_superfluid_density,
    process_channel_density,
)

if TYPE_CHECKING:
    from kt_analysis.heatmap import generate_all_heatmaps, generate_heatmap, load_heatmap_data

__version__ = "0.1.0"
__all__ = [
    "AHNSFitResult",
    "ChannelDensityResult",
    "DielectricResult",
    "FitResult",
    "FrequencyCalibrationResult",
    "LoopFlow",
    "RotonOptimizationResult",
    "TKT_cal",
    "TKT_crossover",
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
    "optimize_self_consistent_calibration",
    "plot_dielectric_constant",
    "plot_dielectric_summary",
    "process_all_data",
    "process_channel_density",
    "process_confinement",
    "reduced_TKT_curve",
    "rg_model",
    "rhon_ch",
    "roton_2d_density",
    "roton_analysis",
    "roton_channel_density",
    "run_ahns_fits",
    "run_channel_fit",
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
    """CLI entrypoint displaying available analysis modules and project paths."""
    print(f"kt-analysis v{__version__} — 2D Superfluid 4He Kosterlitz-Thouless Analysis")
    print("Modules:")
    print("  kt_analysis.fitting          : Joint resonance fitting (--channel 10nm|15nm|20nm|all)")
    print("  kt_analysis.process_all_data : Batch fit all runs in KT_data_all/")
    print("  kt_analysis.heatmap          : 2D frequency-temperature response heatmaps")
    print("  kt_analysis.roton_analysis   : Self-consistent calibration, bulk rho_s & 2D roton gap scan")
    print("  kt_analysis.kt_plots         : Superfluid density diagnostics & AHNS dielectric plots")
    print("  kt_analysis.rg_model         : 2D KT-RG differential equations")
    print("  kt_analysis.loop_rg          : Williams 3D vortex-loop RG & 3D->2D crossover")
    print(f"Project root: {config.PROJECT_ROOT}")


if __name__ == "__main__":
    main()

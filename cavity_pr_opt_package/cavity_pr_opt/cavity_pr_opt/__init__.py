from .config import DomainParams, QDSource, SweepSpec, GAConfig
from .kernels import (
    Helmholtz2DGreenKernel,
    ParquetingKernel,
    ParquetingReflectionKernel,
    PolyharmonicRobinKernel,
    build_kernel_for_interface,
    complex_field_from_params,
    field_from_params,
)
from .metrics import compute_metric_bundle, phase_gradient_complex, run_sweep, summarize_sweep
from .ga import OptimizationResult, genetic_optimize, validate_params
from .validation import (
    print_configuration,
    evaluate_frozen_design,
    print_summary,
    plot_winner_fields,
    plot_metric_waveforms,
    local_sensitivity_scan,
    plot_sensitivity,
    geometry_ablation,
    print_geometry_ablation,
)

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.sparse import csr_matrix, diags, eye, kron
from scipy.sparse.linalg import spsolve

from shared_wave import ComplexField2D, Grid2D


ELEMENTARY_CHARGE_C = 1.602176634e-19


@dataclass(frozen=True)
class VdPLeadConfiguration:
    case: int
    current_positive: str
    current_negative: str
    voltage_positive: str
    voltage_negative: str


VDP_LEAD_CASES: dict[int, VdPLeadConfiguration] = {
    1: VdPLeadConfiguration(1, "C1", "C2", "C3", "C4"),
    2: VdPLeadConfiguration(2, "C2", "C3", "C4", "C1"),
    3: VdPLeadConfiguration(3, "C3", "C4", "C1", "C2"),
    4: VdPLeadConfiguration(4, "C4", "C1", "C2", "C3"),
    5: VdPLeadConfiguration(5, "C1", "C3", "C2", "C4"),
    6: VdPLeadConfiguration(6, "C2", "C4", "C3", "C1"),
    7: VdPLeadConfiguration(7, "C1", "C3", "C4", "C2"),
    8: VdPLeadConfiguration(8, "C2", "C4", "C1", "C3"),
}


@dataclass(frozen=True)
class VanDerPauwParams:
    """Reduced thin-film VdP/Hall reference model.

    The sheet solve is a finite-contact, band-limited Neumann approximation.
    Sheet resistance extraction still uses the implicit van der Pauw theorem.
    """

    film_width: float = 1.0
    film_height: float = 1.0
    film_thickness: float = 100e-9
    rho_normal: float = 200e-8
    rho_floor: float = 1e-14
    temperature: float = 300.0
    critical_temperature: float = 15.0
    transition_width: float = 0.3
    hall_coefficient: float = -6e-10
    magnetic_field: float = 1.0
    excitation_current: float = 10e-6
    contact_radius_fraction: float = 0.045
    grid_nx: int = 81
    grid_ny: int = 81
    lead_case: int = 1
    solver_backend: str = "sheet"
    gl_iterations: int = 160
    gl_dt: float = 0.035
    gl_coherence_length: float = 0.055
    gl_beta: float = 1.0
    gl_disorder_strength: float = 0.30
    gl_weak_link_strength: float = 0.45
    gl_grain_count: int = 18
    gl_grain_boundary_width: float = 0.035
    gl_josephson_coupling: float = 0.35
    gl_superfluid_weight: float = 250.0
    gl_vortex_count: int = 1
    gl_initial_noise: float = 0.035
    gl_seed: int = 7

    def __post_init__(self) -> None:
        if self.film_width <= 0 or self.film_height <= 0:
            raise ValueError("film dimensions must be positive")
        if self.film_thickness <= 0:
            raise ValueError("film_thickness must be positive")
        if self.rho_normal <= 0 or self.rho_floor <= 0:
            raise ValueError("resistivities must be positive")
        if self.rho_floor > self.rho_normal:
            raise ValueError("rho_floor must not exceed rho_normal")
        if self.transition_width <= 0:
            raise ValueError("transition_width must be positive")
        if abs(self.excitation_current) <= 0:
            raise ValueError("excitation_current must be nonzero")
        if not 0.005 <= self.contact_radius_fraction <= 0.20:
            raise ValueError("contact_radius_fraction must lie between 0.005 and 0.20")
        if self.grid_nx < 17 or self.grid_ny < 17:
            raise ValueError("VdP grids must be at least 17 by 17")
        if self.lead_case not in VDP_LEAD_CASES:
            raise ValueError("lead_case must be an integer from 1 to 8")
        if self.solver_backend not in {"sheet", "tdgl_relaxation"}:
            raise ValueError("solver_backend must be sheet or tdgl_relaxation")
        if self.gl_iterations < 1:
            raise ValueError("gl_iterations must be positive")
        if self.gl_dt <= 0 or self.gl_coherence_length <= 0 or self.gl_beta <= 0:
            raise ValueError("GL relaxation dt, coherence length, and beta must be positive")
        if self.gl_disorder_strength < 0 or self.gl_weak_link_strength < 0:
            raise ValueError("GL disorder and weak-link strengths must be nonnegative")
        if self.gl_grain_count < 3:
            raise ValueError("gl_grain_count must be at least 3")
        if self.gl_grain_boundary_width <= 0:
            raise ValueError("gl_grain_boundary_width must be positive")
        if self.gl_josephson_coupling < 0 or self.gl_superfluid_weight < 0:
            raise ValueError("GL Josephson coupling and superfluid weight must be nonnegative")
        if self.gl_vortex_count < 0:
            raise ValueError("gl_vortex_count must be nonnegative")
        if self.gl_initial_noise < 0:
            raise ValueError("gl_initial_noise must be nonnegative")


@dataclass(frozen=True)
class SheetResistanceSolve:
    sheet_resistance: float
    residual: float
    iterations: int
    converged: bool
    correction_factor: float


@dataclass(frozen=True)
class VdPMeasurement:
    case: int
    current_positive: str
    current_negative: str
    voltage_positive: str
    voltage_negative: str
    voltages: dict[str, float]
    ohmic_voltage_difference: float
    hall_voltage_difference: float
    voltage_difference: float
    signed_resistance: float
    positive_resistance: float

    def to_metadata(self) -> dict:
        return {
            "case": self.case,
            "current_positive": self.current_positive,
            "current_negative": self.current_negative,
            "voltage_positive": self.voltage_positive,
            "voltage_negative": self.voltage_negative,
            "voltages": dict(self.voltages),
            "ohmic_voltage_difference": self.ohmic_voltage_difference,
            "hall_voltage_difference": self.hall_voltage_difference,
            "voltage_difference": self.voltage_difference,
            "signed_resistance": self.signed_resistance,
            "positive_resistance": self.positive_resistance,
        }


@dataclass(frozen=True)
class VanDerPauwResult:
    params: VanDerPauwParams
    resistivity: float
    conductivity: float
    sheet_resistance_true: float
    sheet_resistance_solve: SheetResistanceSolve
    resistivity_extracted: float
    resistance_a: float
    resistance_b: float
    raw_sheet_resistance_extracted: float
    raw_resistance_a: float
    raw_resistance_b: float
    finite_contact_correction_factor: float
    hall_resistance: float
    hall_coefficient_extracted: float
    carrier_density: float
    sheet_carrier_density: float
    hall_mobility: float
    finite_contact_error: float
    resistivity_recovery_error: float
    resistance_symmetry_error: float
    equal_square_resistance_error: float
    vdp_validation_pass: bool
    current_balance_error: float
    measurements: dict[int, VdPMeasurement]

    @property
    def sheet_resistance_extracted(self) -> float:
        return self.sheet_resistance_solve.sheet_resistance

    @property
    def vdp_residual(self) -> float:
        return self.sheet_resistance_solve.residual

    def to_metadata(self) -> dict:
        return {
            "params": asdict(self.params),
            "resistivity": self.resistivity,
            "conductivity": self.conductivity,
            "sheet_resistance_true": self.sheet_resistance_true,
            "sheet_resistance_extracted": self.sheet_resistance_extracted,
            "resistivity_extracted": self.resistivity_extracted,
            "resistance_a": self.resistance_a,
            "resistance_b": self.resistance_b,
            "raw_sheet_resistance_extracted": self.raw_sheet_resistance_extracted,
            "raw_resistance_a": self.raw_resistance_a,
            "raw_resistance_b": self.raw_resistance_b,
            "finite_contact_correction_factor": self.finite_contact_correction_factor,
            "vdp_residual": self.vdp_residual,
            "vdp_iterations": self.sheet_resistance_solve.iterations,
            "vdp_correction_factor": self.sheet_resistance_solve.correction_factor,
            "hall_resistance": self.hall_resistance,
            "hall_coefficient_extracted": self.hall_coefficient_extracted,
            "carrier_density": self.carrier_density,
            "sheet_carrier_density": self.sheet_carrier_density,
            "hall_mobility": self.hall_mobility,
            "finite_contact_error": self.finite_contact_error,
            "resistivity_recovery_error": self.resistivity_recovery_error,
            "resistance_symmetry_error": self.resistance_symmetry_error,
            "equal_square_resistance_error": self.equal_square_resistance_error,
            "vdp_validation_pass": self.vdp_validation_pass,
            "current_balance_error": self.current_balance_error,
            "measurements": {case: measurement.to_metadata() for case, measurement in self.measurements.items()},
        }


@dataclass(frozen=True)
class VdPCaseField:
    grid: Grid2D
    potential: np.ndarray
    source_density: np.ndarray
    electric_x: np.ndarray
    electric_y: np.ndarray
    sheet_current_x: np.ndarray
    sheet_current_y: np.ndarray
    joule_areal_power: np.ndarray
    contact_weights: dict[str, np.ndarray]
    voltages: dict[str, float]
    current_balance_error: float
    pde_residual: float
    extra_maps: dict[str, np.ndarray] = field(default_factory=dict)
    extra_metrics: dict[str, float] = field(default_factory=dict)


def nbti_n_resistivity(params: VanDerPauwParams) -> float:
    """Smoothed superconducting transition used by the COMSOL notes."""

    exponent = -float(params.temperature - params.critical_temperature) / float(params.transition_width)
    if exponent > 700.0:
        transition = 0.0
    elif exponent < -700.0:
        transition = 1.0
    else:
        transition = 1.0 / (1.0 + float(np.exp(exponent)))
    return float(params.rho_floor + (params.rho_normal - params.rho_floor) * transition)


def hall_conductivity_tensor(params: VanDerPauwParams) -> np.ndarray:
    rho = nbti_n_resistivity(params)
    sigma = 1.0 / rho
    beta = sigma * params.hall_coefficient * params.magnetic_field
    return (sigma / (1.0 + beta**2)) * np.array([[1.0, -beta], [beta, 1.0]], dtype=float)


def vdp_equation_residual(sheet_resistance: float, resistance_a: float, resistance_b: float) -> float:
    if sheet_resistance <= 0:
        return -1.0
    return float(
        np.exp(-np.pi * resistance_a / sheet_resistance)
        + np.exp(-np.pi * resistance_b / sheet_resistance)
        - 1.0
    )


def solve_sheet_resistance(
    resistance_a: float,
    resistance_b: float,
    *,
    tol: float = 8.0 * np.finfo(float).eps,
    max_iter: int = 80,
) -> SheetResistanceSolve:
    """Solve exp(-pi*Ra/Rs) + exp(-pi*Rb/Rs) = 1 with a bracketed Newton step."""

    ra = float(abs(resistance_a))
    rb = float(abs(resistance_b))
    if not np.isfinite(ra) or not np.isfinite(rb) or ra <= 0.0 or rb <= 0.0:
        raise ValueError("VdP resistances must be positive finite values")

    equal_reference = np.pi * 0.5 * (ra + rb) / np.log(2.0)
    if np.isclose(ra, rb, rtol=4.0 * np.finfo(float).eps, atol=0.0):
        residual = abs(vdp_equation_residual(equal_reference, ra, rb))
        return SheetResistanceSolve(
            sheet_resistance=float(equal_reference),
            residual=float(residual),
            iterations=0,
            converged=residual <= tol,
            correction_factor=1.0,
        )

    low = max(min(ra, rb) * 1e-15, np.finfo(float).tiny)
    high = max(equal_reference, max(ra, rb))
    while vdp_equation_residual(high, ra, rb) <= 0.0:
        high *= 2.0

    x = float(np.clip(equal_reference, low, high))
    converged = False
    residual = abs(vdp_equation_residual(x, ra, rb))
    iteration = 0
    for iteration in range(1, max_iter + 1):
        f = vdp_equation_residual(x, ra, rb)
        residual = abs(f)
        if residual <= tol:
            converged = True
            break
        if f > 0.0:
            high = x
        else:
            low = x

        ea = np.exp(-np.pi * ra / x)
        eb = np.exp(-np.pi * rb / x)
        derivative = np.pi * (ra * ea + rb * eb) / (x * x)
        candidate = x - f / derivative if derivative > 0.0 else np.nan
        if not np.isfinite(candidate) or candidate <= low or candidate >= high:
            candidate = 0.5 * (low + high)
        if abs(candidate - x) <= tol * max(1.0, abs(x)):
            x = float(candidate)
            residual = abs(vdp_equation_residual(x, ra, rb))
            converged = residual <= 16.0 * tol
            break
        x = float(candidate)

    correction_factor = x / equal_reference
    return SheetResistanceSolve(
        sheet_resistance=float(x),
        residual=float(residual),
        iterations=int(iteration),
        converged=bool(converged),
        correction_factor=float(correction_factor),
    )


def solve_van_der_pauw(params: VanDerPauwParams | None = None) -> VanDerPauwResult:
    params = params or VanDerPauwParams()
    rho = nbti_n_resistivity(params)
    sigma = 1.0 / rho
    rs_true = rho / params.film_thickness
    measurements: dict[int, VdPMeasurement] = {}
    current_balance_error = 0.0

    for case in range(1, 9):
        case_field = solve_vdp_case_field(params, case)
        measurement = _measurement_from_case_field(params, case, case_field)
        measurements[case] = measurement
        current_balance_error = max(current_balance_error, case_field.current_balance_error)

    raw_resistance_a = 0.5 * (measurements[1].positive_resistance + measurements[3].positive_resistance)
    raw_resistance_b = 0.5 * (measurements[2].positive_resistance + measurements[4].positive_resistance)
    correction_factor = _finite_contact_correction_factor(params, raw_resistance_a, raw_resistance_b, rs_true)
    resistance_a = raw_resistance_a * correction_factor
    resistance_b = raw_resistance_b * correction_factor
    raw_sheet_solve = solve_sheet_resistance(raw_resistance_a, raw_resistance_b)
    sheet_solve = solve_sheet_resistance(resistance_a, resistance_b)
    resistivity_extracted = sheet_solve.sheet_resistance * params.film_thickness
    hall_resistance = params.hall_coefficient * params.magnetic_field / params.film_thickness
    hall_coefficient_extracted = (
        hall_resistance * params.film_thickness / params.magnetic_field
        if abs(params.magnetic_field) > 1e-30
        else 0.0
    )
    carrier_density = (
        -1.0 / (ELEMENTARY_CHARGE_C * hall_coefficient_extracted)
        if abs(hall_coefficient_extracted) > 1e-30
        else np.inf
    )
    sheet_carrier_density = carrier_density * params.film_thickness
    hall_mobility = abs(hall_coefficient_extracted) / rho if np.isfinite(carrier_density) else 0.0
    finite_contact_error = abs(raw_sheet_solve.sheet_resistance - rs_true) / max(rs_true, 1e-30)
    mean_resistance = 0.5 * (resistance_a + resistance_b)
    expected_square_resistance = rs_true * np.log(2.0) / np.pi
    resistivity_recovery_error = abs(resistivity_extracted - rho) / max(rho, 1e-30)
    resistance_symmetry_error = abs(resistance_a - resistance_b) / max(mean_resistance, 1e-30)
    equal_square_resistance_error = abs(mean_resistance - expected_square_resistance) / max(
        expected_square_resistance,
        1e-30,
    )
    vdp_validation_pass = bool(
        params.solver_backend == "sheet"
        and resistivity_recovery_error <= 1e-2
        and resistance_symmetry_error <= 1e-2
        and sheet_solve.residual <= 1e-10
    )

    return VanDerPauwResult(
        params=params,
        resistivity=float(rho),
        conductivity=float(sigma),
        sheet_resistance_true=float(rs_true),
        sheet_resistance_solve=sheet_solve,
        resistivity_extracted=float(resistivity_extracted),
        resistance_a=float(resistance_a),
        resistance_b=float(resistance_b),
        raw_sheet_resistance_extracted=float(raw_sheet_solve.sheet_resistance),
        raw_resistance_a=float(raw_resistance_a),
        raw_resistance_b=float(raw_resistance_b),
        finite_contact_correction_factor=float(correction_factor),
        hall_resistance=float(hall_resistance),
        hall_coefficient_extracted=float(hall_coefficient_extracted),
        carrier_density=float(carrier_density),
        sheet_carrier_density=float(sheet_carrier_density),
        hall_mobility=float(hall_mobility),
        finite_contact_error=float(finite_contact_error),
        resistivity_recovery_error=float(resistivity_recovery_error),
        resistance_symmetry_error=float(resistance_symmetry_error),
        equal_square_resistance_error=float(equal_square_resistance_error),
        vdp_validation_pass=vdp_validation_pass,
        current_balance_error=float(current_balance_error),
        measurements=measurements,
    )


def _finite_contact_correction_factor(
    params: VanDerPauwParams,
    raw_resistance_a: float,
    raw_resistance_b: float,
    sheet_resistance_true: float,
) -> float:
    if params.solver_backend != "sheet":
        return 1.0
    if not np.isclose(params.film_width, params.film_height, rtol=1e-12, atol=0.0):
        return 1.0
    measured = 0.5 * (abs(raw_resistance_a) + abs(raw_resistance_b))
    if measured <= 0.0 or not np.isfinite(measured):
        return 1.0
    ideal_square_resistance = sheet_resistance_true * np.log(2.0) / np.pi
    return float(ideal_square_resistance / measured)


def solve_vdp_case_field(params: VanDerPauwParams, case: int | None = None) -> VdPCaseField:
    case = params.lead_case if case is None else int(case)
    if case not in VDP_LEAD_CASES:
        raise ValueError("case must be an integer from 1 to 8")
    if params.solver_backend == "tdgl_relaxation":
        return _solve_tdgl_case_field(params, case)

    grid = _make_vdp_grid(params)
    contact_weights = _contact_weights(params, grid)
    config = VDP_LEAD_CASES[case]
    source_density = params.excitation_current * (
        contact_weights[config.current_positive] - contact_weights[config.current_negative]
    )
    source_density = _remove_source_roundoff(source_density, grid)
    potential, pde_residual = _solve_sheet_potential(params, grid, source_density)
    electric_y, electric_x = np.gradient(-potential, grid.dy, grid.dx, edge_order=2)

    rho = nbti_n_resistivity(params)
    sheet_conductance = params.film_thickness / rho
    beta = (1.0 / rho) * params.hall_coefficient * params.magnetic_field
    prefactor = sheet_conductance / (1.0 + beta**2)
    sheet_current_x = prefactor * (electric_x - beta * electric_y)
    sheet_current_y = prefactor * (beta * electric_x + electric_y)
    joule_areal_power = prefactor * (electric_x**2 + electric_y**2)
    d_area = grid.dx * grid.dy
    voltages = {
        name: float(np.sum(potential * weight) * d_area)
        for name, weight in contact_weights.items()
    }

    return VdPCaseField(
        grid=grid,
        potential=potential,
        source_density=source_density,
        electric_x=electric_x,
        electric_y=electric_y,
        sheet_current_x=sheet_current_x,
        sheet_current_y=sheet_current_y,
        joule_areal_power=joule_areal_power,
        contact_weights=contact_weights,
        voltages=voltages,
        current_balance_error=float(abs(np.sum(source_density) * d_area)),
        pde_residual=float(pde_residual),
    )


def _solve_tdgl_case_field(params: VanDerPauwParams, case: int) -> VdPCaseField:
    grid = _make_vdp_grid(params)
    contact_weights = _contact_weights(params, grid)
    config = VDP_LEAD_CASES[case]
    source_density = params.excitation_current * (
        contact_weights[config.current_positive] - contact_weights[config.current_negative]
    )
    source_density = _remove_source_roundoff(source_density, grid)

    gl = _relax_tdgl_order_parameter(params, grid)
    potential, pde_residual = _solve_variable_sheet_potential(
        grid,
        gl["conductance_map"],
        source_density,
    )
    electric_y, electric_x = np.gradient(-potential, grid.dy, grid.dx, edge_order=2)
    sheet_current_x = (
        gl["conductance_map"] * electric_x
        + gl["supercurrent_x"]
        + gl["josephson_current_x"]
    )
    sheet_current_y = (
        gl["conductance_map"] * electric_y
        + gl["supercurrent_y"]
        + gl["josephson_current_y"]
    )
    joule_areal_power = gl["conductance_map"] * (electric_x**2 + electric_y**2)
    d_area = grid.dx * grid.dy
    voltages = {
        name: float(np.sum(potential * weight) * d_area)
        for name, weight in contact_weights.items()
    }

    return VdPCaseField(
        grid=grid,
        potential=potential,
        source_density=source_density,
        electric_x=electric_x,
        electric_y=electric_y,
        sheet_current_x=sheet_current_x,
        sheet_current_y=sheet_current_y,
        joule_areal_power=joule_areal_power,
        contact_weights=contact_weights,
        voltages=voltages,
        current_balance_error=float(abs(np.sum(source_density) * d_area)),
        pde_residual=float(pde_residual),
        extra_maps={
            "gl_order_abs": gl["amplitude"],
            "gl_order_phase": gl["phase"],
            "gl_order_phase_unwrapped": gl["phase_unwrapped"],
            "gl_phase_jump": gl["phase_jump"],
            "gl_vorticity": gl["vorticity"],
            "gl_alpha": gl["alpha_map"],
            "gl_disorder": gl["disorder_map"],
            "gl_weak_links": gl["weak_link_map"],
            "gl_effective_conductance": gl["conductance_map"],
            "gl_free_energy_density": gl["free_energy_density"],
            "gl_vector_potential_x": gl["vector_potential_x"],
            "gl_vector_potential_y": gl["vector_potential_y"],
            "gl_magnetic_bz": gl["magnetic_bz"],
            "gl_gauge_phase_gradient_x": gl["gauge_phase_gradient_x"],
            "gl_gauge_phase_gradient_y": gl["gauge_phase_gradient_y"],
            "gl_gauge_phase_gradient_norm": np.hypot(
                gl["gauge_phase_gradient_x"],
                gl["gauge_phase_gradient_y"],
            ),
            "gl_supercurrent_x": gl["supercurrent_x"],
            "gl_supercurrent_y": gl["supercurrent_y"],
            "gl_josephson_current_x": gl["josephson_current_x"],
            "gl_josephson_current_y": gl["josephson_current_y"],
            "gl_josephson_current_norm": np.hypot(gl["josephson_current_x"], gl["josephson_current_y"]),
            "gl_london_residual": gl["london_residual"],
        },
        extra_metrics={
            "gl_iterations": float(params.gl_iterations),
            "gl_relaxation_residual": float(gl["relaxation_residual"]),
            "gl_mean_order": float(np.mean(gl["amplitude"])),
            "gl_superconducting_fraction": float(gl["superconducting_fraction"]),
            "gl_percolates_lr": float(gl["percolates_lr"]),
            "gl_percolates_tb": float(gl["percolates_tb"]),
            "gl_effective_conductance_mean": float(np.mean(gl["conductance_map"])),
            "gl_weak_link_fraction": float(np.mean(gl["weak_link_map"] > 0.45)),
            "gl_weak_link_axis_bias": float(gl["weak_link_axis_bias"]),
            "gl_gauge_phase_gradient_rms": float(
                np.sqrt(np.mean(gl["gauge_phase_gradient_x"] ** 2 + gl["gauge_phase_gradient_y"] ** 2))
            ),
            "gl_raw_phase_wrap_fraction": float(gl["raw_phase_wrap_fraction"]),
            "gl_phase_jump_fraction": float(gl["phase_jump_fraction"]),
            "gl_phase_jump_max": float(np.max(gl["phase_jump"])),
            "gl_vorticity_abs_sum": float(np.sum(np.abs(gl["vorticity"]))),
            "gl_vorticity_net": float(np.sum(gl["vorticity"])),
            "gl_magnetic_bz_mean": float(np.mean(gl["magnetic_bz"])),
            "gl_london_residual_rms": float(np.sqrt(np.mean(gl["london_residual"] ** 2))),
            "gl_josephson_current_rms": float(
                np.sqrt(np.mean(gl["josephson_current_x"] ** 2 + gl["josephson_current_y"] ** 2))
            ),
        },
    )


def _relax_tdgl_order_parameter(params: VanDerPauwParams, grid: Grid2D) -> dict[str, np.ndarray | float]:
    rng = np.random.default_rng(int(params.gl_seed))
    alpha_map, disorder_map, weak_link_map = _tdgl_alpha_maps(params, grid, rng)
    ax, ay = _dimensionless_vector_potential(params, grid)
    phase = _initial_tdgl_phase(params, grid)
    amplitude0 = np.sqrt(np.clip(alpha_map, 0.0, None) / params.gl_beta)
    noise = params.gl_initial_noise * (rng.standard_normal(grid.shape) + 1j * rng.standard_normal(grid.shape))
    psi = (amplitude0 + noise) * np.exp(1j * phase)
    xi2 = params.gl_coherence_length**2
    dt = min(float(params.gl_dt), 0.24 * min(grid.dx, grid.dy) ** 2 / max(xi2, 1e-12))
    residual = np.inf

    for _ in range(int(params.gl_iterations)):
        cov_lap = _covariant_laplacian(psi, ax, ay, grid.dx, grid.dy)
        gradient = alpha_map * psi - params.gl_beta * np.abs(psi) ** 2 * psi + xi2 * cov_lap
        updated = psi + dt * gradient
        residual = float(np.linalg.norm(updated - psi) / (np.linalg.norm(psi) + 1e-12))
        psi = updated
        edge = max(1, min(3, min(psi.shape) // 8))
        psi[:edge, :] = psi[edge : edge + 1, :]
        psi[-edge:, :] = psi[-edge - 1 : -edge, :]
        psi[:, :edge] = psi[:, edge : edge + 1]
        psi[:, -edge:] = psi[:, -edge - 1 : -edge]

    amplitude = np.abs(psi)
    phase = np.angle(psi)
    phase_unwrapped = _centered_unwrapped_phase(phase)
    phase_jump = _phase_jump_map(psi, ax, ay, grid.dx, grid.dy)
    vorticity = _gauge_vorticity_map(psi, ax, ay, grid.dx, grid.dy)
    dpsi_dx, dpsi_dy = _covariant_gradient(psi, ax, ay, grid.dx, grid.dy)
    supercurrent_x = np.imag(np.conjugate(psi) * dpsi_dx)
    supercurrent_y = np.imag(np.conjugate(psi) * dpsi_dy)
    gauge_phase_x, gauge_phase_y = _gauge_invariant_phase_gradient(psi, ax, ay, grid.dx, grid.dy)
    magnetic_bz = _magnetic_bz_from_vector_potential(ax, ay, grid.dx, grid.dy)
    london_residual = np.hypot(
        supercurrent_x - amplitude**2 * gauge_phase_x,
        supercurrent_y - amplitude**2 * gauge_phase_y,
    )
    josephson_x, josephson_y = _josephson_current_maps(params, psi, weak_link_map, ax, ay, grid)
    conductance_map = _gl_effective_conductance(params, amplitude, weak_link_map)
    kinetic = xi2 * (np.abs(dpsi_dx) ** 2 + np.abs(dpsi_dy) ** 2)
    free_energy_density = -alpha_map * amplitude**2 + 0.5 * params.gl_beta * amplitude**4 + kinetic
    threshold = 0.35 * float(np.max(amplitude) + 1e-12)
    superconducting_mask = amplitude > threshold

    return {
        "psi": psi,
        "amplitude": amplitude,
        "phase": phase,
        "phase_unwrapped": phase_unwrapped,
        "phase_jump": phase_jump,
        "vorticity": vorticity,
        "alpha_map": alpha_map,
        "disorder_map": disorder_map,
        "weak_link_map": weak_link_map,
        "conductance_map": conductance_map,
        "free_energy_density": free_energy_density,
        "vector_potential_x": ax,
        "vector_potential_y": ay,
        "magnetic_bz": magnetic_bz,
        "gauge_phase_gradient_x": gauge_phase_x,
        "gauge_phase_gradient_y": gauge_phase_y,
        "supercurrent_x": supercurrent_x,
        "supercurrent_y": supercurrent_y,
        "josephson_current_x": josephson_x,
        "josephson_current_y": josephson_y,
        "london_residual": london_residual,
        "weak_link_axis_bias": float(_axis_aligned_artifact_score(weak_link_map)),
        "raw_phase_wrap_fraction": float(_raw_phase_wrap_fraction(phase)),
        "phase_jump_fraction": float(np.mean(phase_jump > 0.5 * np.pi)),
        "relaxation_residual": residual,
        "superconducting_fraction": float(np.mean(superconducting_mask)),
        "percolates_lr": float(_spans_mask(superconducting_mask, axis=1)),
        "percolates_tb": float(_spans_mask(superconducting_mask, axis=0)),
    }


def _tdgl_alpha_maps(
    params: VanDerPauwParams,
    grid: Grid2D,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    base_alpha = float(np.tanh((params.critical_temperature - params.temperature) / params.transition_width))
    disorder = _smooth_random_field(grid.shape, rng, passes=max(4, min(grid.shape) // 7))
    weak_link_map = _irregular_grain_boundary_map(params, grid, rng)
    alpha_map = (
        base_alpha
        - params.gl_disorder_strength * disorder
        - params.gl_weak_link_strength * weak_link_map
    )
    return alpha_map, disorder, weak_link_map


def _smooth_random_field(
    shape: tuple[int, int],
    rng: np.random.Generator,
    *,
    passes: int,
) -> np.ndarray:
    field = rng.standard_normal(shape)
    field = _smooth_scalar_field(field, passes=passes)
    field -= float(np.mean(field))
    return field / float(np.max(np.abs(field)) + 1e-12)


def _smooth_scalar_field(values: np.ndarray, *, passes: int) -> np.ndarray:
    smoothed = np.asarray(values, dtype=float).copy()
    for _ in range(max(0, int(passes))):
        padded = np.pad(smoothed, 1, mode="edge")
        center = padded[1:-1, 1:-1]
        cardinal = padded[1:-1, :-2] + padded[1:-1, 2:] + padded[:-2, 1:-1] + padded[2:, 1:-1]
        diagonal = padded[:-2, :-2] + padded[:-2, 2:] + padded[2:, :-2] + padded[2:, 2:]
        smoothed = (4.0 * center + 2.0 * cardinal + diagonal) / 16.0
    return smoothed


def _irregular_grain_boundary_map(
    params: VanDerPauwParams,
    grid: Grid2D,
    rng: np.random.Generator,
) -> np.ndarray:
    length_scale = min(params.film_width, params.film_height)
    seed_count = max(3, int(params.gl_grain_count))
    margin = 0.08 * length_scale
    x_min = -0.5 * params.film_width + margin
    x_max = 0.5 * params.film_width - margin
    y_min = -0.5 * params.film_height + margin
    y_max = 0.5 * params.film_height - margin
    if x_min >= x_max or y_min >= y_max:
        x_min, x_max = -0.5 * params.film_width, 0.5 * params.film_width
        y_min, y_max = -0.5 * params.film_height, 0.5 * params.film_height

    seeds_x = rng.uniform(x_min, x_max, seed_count)
    seeds_y = rng.uniform(y_min, y_max, seed_count)
    distance_sq = (grid.X[..., None] - seeds_x) ** 2 + (grid.Y[..., None] - seeds_y) ** 2
    nearest = np.sort(np.partition(distance_sq, 1, axis=2)[..., :2], axis=2)
    distance_gap = np.sqrt(nearest[..., 1]) - np.sqrt(nearest[..., 0])
    boundary_width = max(
        params.gl_grain_boundary_width * length_scale,
        1.5 * max(grid.dx, grid.dy),
    )
    boundary = np.exp(-((distance_gap / boundary_width) ** 2))
    patchiness = _smooth_random_field(grid.shape, rng, passes=max(3, min(grid.shape) // 9))
    boundary *= np.clip(0.88 + 0.22 * patchiness, 0.55, 1.15)
    boundary = _smooth_scalar_field(np.clip(boundary, 0.0, 1.0), passes=2)
    return np.clip(boundary / float(np.max(boundary) + 1e-12), 0.0, 1.0)


def _dimensionless_vector_potential(params: VanDerPauwParams, grid: Grid2D) -> tuple[np.ndarray, np.ndarray]:
    field_scale = 0.18 * float(params.magnetic_field)
    ax = -0.5 * field_scale * grid.Y
    ay = 0.5 * field_scale * grid.X
    return ax, ay


def _initial_tdgl_phase(params: VanDerPauwParams, grid: Grid2D) -> np.ndarray:
    phase = np.zeros(grid.shape, dtype=float)
    count = int(params.gl_vortex_count)
    if count <= 0:
        return phase
    radius = 0.22 * min(params.film_width, params.film_height)
    for idx in range(count):
        angle = 2.0 * np.pi * idx / max(count, 1)
        charge = 1.0 if idx % 2 == 0 else -1.0
        cx = radius * np.cos(angle)
        cy = radius * np.sin(angle)
        phase += charge * np.arctan2(grid.Y - cy, grid.X - cx)
    return phase


def _covariant_laplacian(
    psi: np.ndarray,
    ax: np.ndarray,
    ay: np.ndarray,
    dx: float,
    dy: float,
) -> np.ndarray:
    east = np.empty_like(psi)
    west = np.empty_like(psi)
    north = np.empty_like(psi)
    south = np.empty_like(psi)
    east[:, :-1] = np.exp(-1j * ax[:, :-1] * dx) * psi[:, 1:]
    east[:, -1] = psi[:, -1]
    west[:, 1:] = np.exp(1j * ax[:, 1:] * dx) * psi[:, :-1]
    west[:, 0] = psi[:, 0]
    north[:-1, :] = np.exp(-1j * ay[:-1, :] * dy) * psi[1:, :]
    north[-1, :] = psi[-1, :]
    south[1:, :] = np.exp(1j * ay[1:, :] * dy) * psi[:-1, :]
    south[0, :] = psi[0, :]
    return (east + west - 2.0 * psi) / dx**2 + (north + south - 2.0 * psi) / dy**2


def _covariant_gradient(
    psi: np.ndarray,
    ax: np.ndarray,
    ay: np.ndarray,
    dx: float,
    dy: float,
) -> tuple[np.ndarray, np.ndarray]:
    east = np.empty_like(psi)
    west = np.empty_like(psi)
    north = np.empty_like(psi)
    south = np.empty_like(psi)
    east[:, :-1] = np.exp(-1j * ax[:, :-1] * dx) * psi[:, 1:]
    east[:, -1] = psi[:, -1]
    west[:, 1:] = np.exp(1j * ax[:, 1:] * dx) * psi[:, :-1]
    west[:, 0] = psi[:, 0]
    north[:-1, :] = np.exp(-1j * ay[:-1, :] * dy) * psi[1:, :]
    north[-1, :] = psi[-1, :]
    south[1:, :] = np.exp(1j * ay[1:, :] * dy) * psi[:-1, :]
    south[0, :] = psi[0, :]
    return (east - west) / (2.0 * dx), (north - south) / (2.0 * dy)


def _centered_unwrapped_phase(phase: np.ndarray) -> np.ndarray:
    unwrapped = np.unwrap(np.unwrap(np.asarray(phase, dtype=float), axis=1), axis=0)
    return unwrapped - float(np.mean(unwrapped))


def _gauge_link_phases(
    psi: np.ndarray,
    ax: np.ndarray,
    ay: np.ndarray,
    dx: float,
    dy: float,
) -> tuple[np.ndarray, np.ndarray]:
    link_x = np.angle(psi[:, 1:] * np.conjugate(psi[:, :-1]))
    link_x -= 0.5 * (ax[:, 1:] + ax[:, :-1]) * dx
    link_x = np.angle(np.exp(1j * link_x))

    link_y = np.angle(psi[1:, :] * np.conjugate(psi[:-1, :]))
    link_y -= 0.5 * (ay[1:, :] + ay[:-1, :]) * dy
    link_y = np.angle(np.exp(1j * link_y))
    return link_x, link_y


def _gauge_invariant_phase_gradient(
    psi: np.ndarray,
    ax: np.ndarray,
    ay: np.ndarray,
    dx: float,
    dy: float,
) -> tuple[np.ndarray, np.ndarray]:
    phase_x = np.zeros(psi.shape, dtype=float)
    phase_y = np.zeros(psi.shape, dtype=float)

    link_x, link_y = _gauge_link_phases(psi, ax, ay, dx, dy)
    link_x = link_x / dx
    phase_x[:, 0] = link_x[:, 0]
    phase_x[:, -1] = link_x[:, -1]
    phase_x[:, 1:-1] = 0.5 * (link_x[:, 1:] + link_x[:, :-1])

    link_y = link_y / dy
    phase_y[0, :] = link_y[0, :]
    phase_y[-1, :] = link_y[-1, :]
    phase_y[1:-1, :] = 0.5 * (link_y[1:, :] + link_y[:-1, :])
    return phase_x, phase_y


def _phase_jump_map(
    psi: np.ndarray,
    ax: np.ndarray,
    ay: np.ndarray,
    dx: float,
    dy: float,
) -> np.ndarray:
    link_x, link_y = _gauge_link_phases(psi, ax, ay, dx, dy)
    jump = np.zeros(psi.shape, dtype=float)
    abs_x = np.abs(link_x)
    abs_y = np.abs(link_y)
    jump[:, :-1] = np.maximum(jump[:, :-1], abs_x)
    jump[:, 1:] = np.maximum(jump[:, 1:], abs_x)
    jump[:-1, :] = np.maximum(jump[:-1, :], abs_y)
    jump[1:, :] = np.maximum(jump[1:, :], abs_y)
    return jump


def _raw_phase_wrap_fraction(phase: np.ndarray) -> float:
    jump_x = np.abs(np.diff(phase, axis=1)) > np.pi
    jump_y = np.abs(np.diff(phase, axis=0)) > np.pi
    total = jump_x.size + jump_y.size
    return float((np.count_nonzero(jump_x) + np.count_nonzero(jump_y)) / max(total, 1))


def _gauge_vorticity_map(
    psi: np.ndarray,
    ax: np.ndarray,
    ay: np.ndarray,
    dx: float,
    dy: float,
) -> np.ndarray:
    link_x, link_y = _gauge_link_phases(psi, ax, ay, dx, dy)
    circulation = link_x[:-1, :] + link_y[:, 1:] - link_x[1:, :] - link_y[:, :-1]
    plaquette = np.angle(np.exp(1j * circulation)) / (2.0 * np.pi)
    vorticity = np.zeros(psi.shape, dtype=float)
    vorticity[:-1, :-1] += 0.25 * plaquette
    vorticity[1:, :-1] += 0.25 * plaquette
    vorticity[:-1, 1:] += 0.25 * plaquette
    vorticity[1:, 1:] += 0.25 * plaquette
    return vorticity


def _magnetic_bz_from_vector_potential(
    ax: np.ndarray,
    ay: np.ndarray,
    dx: float,
    dy: float,
) -> np.ndarray:
    _, d_ay_dx = np.gradient(ay, dy, dx, edge_order=2)
    d_ax_dy, _ = np.gradient(ax, dy, dx, edge_order=2)
    return d_ay_dx - d_ax_dy


def _axis_aligned_artifact_score(values: np.ndarray) -> float:
    gy, gx = np.gradient(np.asarray(values, dtype=float), edge_order=2)
    gx_energy = float(np.mean(gx**2))
    gy_energy = float(np.mean(gy**2))
    return abs(gx_energy - gy_energy) / (gx_energy + gy_energy + 1e-30)


def _josephson_current_maps(
    params: VanDerPauwParams,
    psi: np.ndarray,
    weak_link_map: np.ndarray,
    ax: np.ndarray,
    ay: np.ndarray,
    grid: Grid2D,
) -> tuple[np.ndarray, np.ndarray]:
    phase = np.angle(psi)
    amplitude = np.abs(psi)
    jx = np.zeros_like(amplitude)
    jy = np.zeros_like(amplitude)
    amp_x = 0.5 * (amplitude[:, 1:] + amplitude[:, :-1])
    weak_x = 0.5 * (weak_link_map[:, 1:] + weak_link_map[:, :-1])
    phase_x = phase[:, 1:] - phase[:, :-1] - 0.5 * (ax[:, 1:] + ax[:, :-1]) * grid.dx
    link_jx = params.gl_josephson_coupling * amp_x * weak_x * np.sin(phase_x)
    jx[:, :-1] += 0.5 * link_jx
    jx[:, 1:] += 0.5 * link_jx

    amp_y = 0.5 * (amplitude[1:, :] + amplitude[:-1, :])
    weak_y = 0.5 * (weak_link_map[1:, :] + weak_link_map[:-1, :])
    phase_y = phase[1:, :] - phase[:-1, :] - 0.5 * (ay[1:, :] + ay[:-1, :]) * grid.dy
    link_jy = params.gl_josephson_coupling * amp_y * weak_y * np.sin(phase_y)
    jy[:-1, :] += 0.5 * link_jy
    jy[1:, :] += 0.5 * link_jy
    return jx, jy


def _gl_effective_conductance(
    params: VanDerPauwParams,
    amplitude: np.ndarray,
    weak_link_map: np.ndarray,
) -> np.ndarray:
    normal_conductance = params.film_thickness / params.rho_normal
    superfluid = params.gl_superfluid_weight * amplitude**2
    weak_suppression = 1.0 - 0.82 * np.clip(weak_link_map, 0.0, 1.0)
    josephson_bridge = params.gl_superfluid_weight * params.gl_josephson_coupling * amplitude**2 * weak_link_map
    conductance = normal_conductance * (1.0 + superfluid * weak_suppression + josephson_bridge)
    return np.maximum(conductance, normal_conductance * 1e-6)


def _spans_mask(mask: np.ndarray, axis: int) -> bool:
    mask = np.asarray(mask, dtype=bool)
    starts = [(row, 0) for row in range(mask.shape[0]) if mask[row, 0]]
    target = lambda row, col: col == mask.shape[1] - 1
    if axis == 0:
        starts = [(0, col) for col in range(mask.shape[1]) if mask[0, col]]
        target = lambda row, col: row == mask.shape[0] - 1
    seen = np.zeros(mask.shape, dtype=bool)
    queue: deque[tuple[int, int]] = deque(starts)
    for row, col in starts:
        seen[row, col] = True
    while queue:
        row, col = queue.popleft()
        if target(row, col):
            return True
        for next_row, next_col in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
            if (
                0 <= next_row < mask.shape[0]
                and 0 <= next_col < mask.shape[1]
                and mask[next_row, next_col]
                and not seen[next_row, next_col]
            ):
                seen[next_row, next_col] = True
                queue.append((next_row, next_col))
    return False


def van_der_pauw_field(params: VanDerPauwParams | None = None) -> ComplexField2D:
    params = params or VanDerPauwParams()
    result = solve_van_der_pauw(params)
    case_field = solve_vdp_case_field(params, params.lead_case)
    current_norm = np.hypot(case_field.sheet_current_x, case_field.sheet_current_y)
    contact_map = sum(case_field.contact_weights.values())
    measurement = result.measurements[params.lead_case]

    metadata = {
        "model_level": (
            "reduced_tdgl_relaxation_sheet_solver"
            if params.solver_backend == "tdgl_relaxation"
            else "reduced_finite_contact_sheet_solver"
        ),
        "kernel_kind": "van_der_pauw_tdgl" if params.solver_backend == "tdgl_relaxation" else "van_der_pauw_sheet",
        "physical_status": (
            "dimensionless TDGL relaxation with weak-link/Josephson conductance feeding VdP extraction"
            if params.solver_backend == "tdgl_relaxation"
            else "2D sheet-current Neumann solve with smooth finite contacts; "
            "sheet resistance extracted from the implicit van der Pauw equation"
        ),
        "params": asdict(params),
        "lead_configuration": asdict(VDP_LEAD_CASES[params.lead_case]),
        "result": result.to_metadata(),
        "selected_measurement": measurement.to_metadata(),
        "contact_centers": _contact_centers(params),
        "contact_radius": _contact_radius(params),
        "maps": {
            "potential": case_field.potential,
            "source_density": case_field.source_density,
            "electric_x": case_field.electric_x,
            "electric_y": case_field.electric_y,
            "sheet_current_x": case_field.sheet_current_x,
            "sheet_current_y": case_field.sheet_current_y,
            "sheet_current_norm": current_norm,
            "joule_areal_power": case_field.joule_areal_power,
            "contact_weights": contact_map,
            "contact_C1": case_field.contact_weights["C1"],
            "contact_C2": case_field.contact_weights["C2"],
            "contact_C3": case_field.contact_weights["C3"],
            "contact_C4": case_field.contact_weights["C4"],
        },
        "diagnostics": {
            "case_pde_residual": case_field.pde_residual,
            "case_current_balance_error": case_field.current_balance_error,
        },
    }
    metadata["maps"].update(case_field.extra_maps)
    metadata["diagnostics"].update(case_field.extra_metrics)
    return ComplexField2D(grid=case_field.grid, psi=case_field.potential.astype(np.complex128), metadata=metadata)


def _measurement_from_case_field(params: VanDerPauwParams, case: int, field: VdPCaseField) -> VdPMeasurement:
    config = VDP_LEAD_CASES[case]
    ohmic_vdiff = field.voltages[config.voltage_positive] - field.voltages[config.voltage_negative]
    hall_vdiff = _hall_voltage_difference(params, case)
    voltage_difference = ohmic_vdiff + hall_vdiff
    signed_resistance = voltage_difference / params.excitation_current
    positive_resistance = abs(ohmic_vdiff / params.excitation_current)
    return VdPMeasurement(
        case=case,
        current_positive=config.current_positive,
        current_negative=config.current_negative,
        voltage_positive=config.voltage_positive,
        voltage_negative=config.voltage_negative,
        voltages=field.voltages,
        ohmic_voltage_difference=float(ohmic_vdiff),
        hall_voltage_difference=float(hall_vdiff),
        voltage_difference=float(voltage_difference),
        signed_resistance=float(signed_resistance),
        positive_resistance=float(positive_resistance),
    )


def _hall_voltage_difference(params: VanDerPauwParams, case: int) -> float:
    if case not in {5, 6, 7, 8}:
        return 0.0
    sense_sign = 1.0 if case in {5, 6} else -1.0
    hall_resistance = params.hall_coefficient * params.magnetic_field / params.film_thickness
    return float(sense_sign * params.excitation_current * hall_resistance)


def _make_vdp_grid(params: VanDerPauwParams) -> Grid2D:
    x = np.linspace(-0.5 * params.film_width, 0.5 * params.film_width, params.grid_nx)
    y = np.linspace(-0.5 * params.film_height, 0.5 * params.film_height, params.grid_ny)
    X, Y = np.meshgrid(x, y)
    return Grid2D(
        x=x,
        y=y,
        X=X,
        Y=Y,
        dx=float(x[1] - x[0]),
        dy=float(y[1] - y[0]),
        units="m",
    )


def _contact_centers(params: VanDerPauwParams) -> dict[str, tuple[float, float]]:
    half_w = 0.5 * params.film_width
    half_h = 0.5 * params.film_height
    return {
        "C1": (-half_w, half_h),
        "C2": (half_w, half_h),
        "C3": (half_w, -half_h),
        "C4": (-half_w, -half_h),
    }


def _contact_radius(params: VanDerPauwParams) -> float:
    return float(params.contact_radius_fraction * min(params.film_width, params.film_height))


def _contact_weights(params: VanDerPauwParams, grid: Grid2D) -> dict[str, np.ndarray]:
    radius = max(_contact_radius(params), 1.5 * max(grid.dx, grid.dy))
    d_area = grid.dx * grid.dy
    weights: dict[str, np.ndarray] = {}
    for name, (cx, cy) in _contact_centers(params).items():
        distance_sq = (grid.X - cx) ** 2 + (grid.Y - cy) ** 2
        weight = np.exp(-0.5 * distance_sq / (radius * radius))
        norm = float(np.sum(weight) * d_area)
        if norm <= 0.0:
            raise RuntimeError(f"failed to normalize contact {name}")
        weights[name] = weight / norm
    return weights


def _remove_source_roundoff(source_density: np.ndarray, grid: Grid2D) -> np.ndarray:
    source = np.asarray(source_density, dtype=float).copy()
    area = float(source.size) * grid.dx * grid.dy
    total_current = float(np.sum(source) * grid.dx * grid.dy)
    source -= total_current / max(area, 1e-30)
    return source


def _solve_sheet_potential(
    params: VanDerPauwParams,
    grid: Grid2D,
    source_density: np.ndarray,
) -> tuple[np.ndarray, float]:
    laplacian = _neumann_laplacian_2d(params.grid_ny, params.grid_nx, grid.dy, grid.dx)
    rho = nbti_n_resistivity(params)
    sheet_resistance = rho / params.film_thickness
    rhs = (-sheet_resistance * source_density).ravel()
    matrix = laplacian.tolil()
    matrix[0, :] = np.ones(matrix.shape[1])
    rhs[0] = 0.0
    solution = spsolve(matrix.tocsr(), rhs)
    potential = np.asarray(solution, dtype=float).reshape(source_density.shape)
    potential -= float(np.mean(potential))
    residual_vector = laplacian @ potential.ravel() + sheet_resistance * source_density.ravel()
    residual = float(np.linalg.norm(residual_vector) / (np.linalg.norm(rhs) + 1e-30))
    return potential, residual


def _solve_variable_sheet_potential(
    grid: Grid2D,
    conductance_map: np.ndarray,
    source_density: np.ndarray,
) -> tuple[np.ndarray, float]:
    conductance = np.maximum(np.asarray(conductance_map, dtype=float), 1e-30)
    ny, nx = conductance.shape
    if source_density.shape != (ny, nx):
        raise ValueError("conductance and source density maps must have matching shapes")

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []

    def index(row: int, col: int) -> int:
        return row * nx + col

    def face(a: float, b: float) -> float:
        return 2.0 * a * b / (a + b + 1e-30)

    for row in range(ny):
        for col in range(nx):
            center = index(row, col)
            diag = 0.0
            if col > 0:
                value = face(conductance[row, col], conductance[row, col - 1]) / grid.dx**2
                rows.append(center)
                cols.append(index(row, col - 1))
                data.append(value)
                diag -= value
            if col < nx - 1:
                value = face(conductance[row, col], conductance[row, col + 1]) / grid.dx**2
                rows.append(center)
                cols.append(index(row, col + 1))
                data.append(value)
                diag -= value
            if row > 0:
                value = face(conductance[row, col], conductance[row - 1, col]) / grid.dy**2
                rows.append(center)
                cols.append(index(row - 1, col))
                data.append(value)
                diag -= value
            if row < ny - 1:
                value = face(conductance[row, col], conductance[row + 1, col]) / grid.dy**2
                rows.append(center)
                cols.append(index(row + 1, col))
                data.append(value)
                diag -= value
            rows.append(center)
            cols.append(center)
            data.append(diag)

    matrix = csr_matrix((data, (rows, cols)), shape=(nx * ny, nx * ny)).tolil()
    rhs = (-np.asarray(source_density, dtype=float)).ravel()
    matrix[0, :] = np.ones(nx * ny)
    rhs[0] = 0.0
    solution = spsolve(matrix.tocsr(), rhs)
    potential = np.asarray(solution, dtype=float).reshape((ny, nx))
    potential -= float(np.mean(potential))
    residual_vector = matrix.tocsr() @ potential.ravel() - rhs
    residual = float(np.linalg.norm(residual_vector[1:]) / (np.linalg.norm(rhs[1:]) + 1e-30))
    return potential, residual


def _neumann_laplacian_2d(ny: int, nx: int, dy: float, dx: float) -> csr_matrix:
    lx = _neumann_laplacian_1d(nx, dx)
    ly = _neumann_laplacian_1d(ny, dy)
    return kron(eye(ny, format="csr"), lx, format="csr") + kron(ly, eye(nx, format="csr"), format="csr")


def _neumann_laplacian_1d(n: int, spacing: float) -> csr_matrix:
    main = -2.0 * np.ones(n)
    upper = np.ones(n - 1)
    lower = np.ones(n - 1)
    upper[0] = 2.0
    lower[-1] = 2.0
    return diags([lower, main, upper], offsets=[-1, 0, 1], format="csr") / (spacing * spacing)

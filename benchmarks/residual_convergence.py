"""Layered convergence studies for physical and statistical MZI residuals."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Iterable, Mapping

import numpy as np
from scipy.optimize import minimize

from .gaussian_sampling import (
    apply_passive_gaussian_transfer,
    gaussian_probability_report,
    total_photon_patterns,
)
from .polyrobin_boundary import polyrobin_order_sweep


MatrixBuilder = Callable[[Mapping[str, float]], np.ndarray]
CalibrationBuilder = Callable[[Mapping[str, float]], Mapping[str, object]]


@dataclass(frozen=True)
class ResidualConvergenceStudy:
    """Complete convergence record for one frozen MZI/source configuration."""

    configuration: dict[str, object]
    target_unitary: np.ndarray
    target_probabilities: np.ndarray
    fock_cutoff_sweep: tuple[dict[str, object], ...]
    polyrobin_order_sweep: tuple[dict[str, object], ...]
    maxwell_residual: float
    boundary_residual: float
    fock_residual: float
    recommended_next_parameter: str
    unitary_residual: float
    q_residual: float
    total_residual: float
    residual_families: dict[str, object]
    geometry_fit: dict[str, object]
    calibrated_unitary: np.ndarray
    anti_classical_observables: dict[str, object]
    comparison_channels: dict[str, object]
    converged: bool

    def as_dict(self) -> dict[str, object]:
        return {
            "configuration": self.configuration,
            "target_unitary": self.target_unitary,
            "target_probabilities": self.target_probabilities,
            "fock_cutoff_sweep": self.fock_cutoff_sweep,
            "polyrobin_order_sweep": self.polyrobin_order_sweep,
            "maxwell_residual": self.maxwell_residual,
            "boundary_residual": self.boundary_residual,
            "fock_residual": self.fock_residual,
            "recommended_next_parameter": self.recommended_next_parameter,
            "unitary_residual": self.unitary_residual,
            "q_residual": self.q_residual,
            "total_residual": self.total_residual,
            "residual_families": self.residual_families,
            "geometry_fit": self.geometry_fit,
            "calibrated_unitary": self.calibrated_unitary,
            "anti_classical_observables": self.anti_classical_observables,
            "comparison_channels": self.comparison_channels,
            "converged": self.converged,
        }


def nearest_unitary(matrix: np.ndarray) -> np.ndarray:
    """Return the polar-factor unitary nearest to a square complex matrix."""

    matrix = np.asarray(matrix, dtype=np.complex128)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square")
    left, _, right_h = np.linalg.svd(matrix)
    return left @ right_h


def global_phase_aligned_unitary_residual(
    physical: np.ndarray,
    target: np.ndarray,
    *,
    normalized: bool = False,
) -> float:
    """Evaluate ``||U_physical-exp(i phi) U_target||_F`` at optimal phase."""

    physical = np.asarray(physical, dtype=np.complex128)
    target = np.asarray(target, dtype=np.complex128)
    if physical.shape != target.shape or physical.ndim != 2:
        raise ValueError("physical and target matrices must have the same 2D shape")
    overlap = np.vdot(target, physical)
    phase = float(np.angle(overlap)) if abs(overlap) > 1e-15 else 0.0
    residual = float(np.linalg.norm(physical - np.exp(1j * phase) * target, ord="fro"))
    if normalized:
        residual /= float(np.linalg.norm(target, ord="fro")) + 1e-15
    return residual


def fit_physical_configuration_to_target(
    configuration: Mapping[str, object],
    target_unitary: np.ndarray,
    current_unitary: np.ndarray,
    *,
    transfer_builder: MatrixBuilder | None = None,
    accepted_update_builder: CalibrationBuilder | None = None,
    parameter_bounds: Mapping[str, tuple[float, float]] | None = None,
    measured_scattering_matrix: np.ndarray | None = None,
    measured_scattering_weight: float = 1.0,
    max_iterations: int = 24,
    tolerance: float = 1e-7,
) -> tuple[np.ndarray, dict[str, object]]:
    """Fit geometry/material parameters and refresh physics on accepted steps.

    ``transfer_builder`` supplies the inexpensive optimizer model.  When provided,
    ``accepted_update_builder`` is called for every accepted optimizer iterate and
    must rebuild the calibrated transfer and its Maxwell/Polyrobin diagnostics.
    """

    current = np.asarray(current_unitary, dtype=np.complex128)
    target = np.asarray(target_unitary, dtype=np.complex128)
    initial_residual = global_phase_aligned_unitary_residual(
        current,
        target,
        normalized=True,
    )
    measured = (
        None
        if measured_scattering_matrix is None
        else np.asarray(measured_scattering_matrix, dtype=np.complex128)
    )
    if measured is not None and measured.shape != current.shape:
        raise ValueError("measured_scattering_matrix must match the transfer matrix")
    measured_weight = max(0.0, float(measured_scattering_weight))

    def scattering_residual(candidate: np.ndarray) -> float:
        if measured is None:
            return 0.0
        return global_phase_aligned_unitary_residual(
            candidate,
            measured,
            normalized=True,
        )

    initial_scattering_residual = scattering_residual(current)
    initial_objective = float(
        np.hypot(initial_residual, np.sqrt(measured_weight) * initial_scattering_residual)
    )
    bounds_map = dict(parameter_bounds or {})
    if (
        transfer_builder is None
        or not bounds_map
        or max_iterations <= 0
        or initial_objective <= tolerance
    ):
        return current, {
            "attempted": False,
            "success": bool(initial_residual <= tolerance),
            "initial_unitary_residual": initial_residual,
            "final_unitary_residual": initial_residual,
            "initial_measured_scattering_residual": initial_scattering_residual,
            "final_measured_scattering_residual": initial_scattering_residual,
            "accepted_update_count": 0,
            "accepted_updates": (),
            "physics_recomputed_after_each_accept": False,
            "iterations": 0,
            "fitted_parameters": {},
            "parameter_block": "geometry_material_scattering_boundary",
        }

    names = tuple(bounds_map)
    start = np.array([float(configuration[name]) for name in names], dtype=float)
    scipy_bounds = [tuple(map(float, bounds_map[name])) for name in names]

    def objective(values: np.ndarray) -> float:
        updates = {name: float(value) for name, value in zip(names, values, strict=False)}
        candidate = np.asarray(transfer_builder(updates), dtype=np.complex128)
        unitary_residual = global_phase_aligned_unitary_residual(
            candidate,
            target,
            normalized=True,
        )
        return float(
            np.hypot(
                unitary_residual,
                np.sqrt(measured_weight) * scattering_residual(candidate),
            )
        )

    accepted_updates: list[dict[str, object]] = []
    final_snapshot: dict[str, object] = {}
    last_snapshot_values: np.ndarray | None = None

    def refresh_accepted(values: np.ndarray) -> None:
        nonlocal final_snapshot, last_snapshot_values
        if accepted_update_builder is None:
            return
        values = np.asarray(values, dtype=float)
        if last_snapshot_values is not None and np.allclose(
            values,
            last_snapshot_values,
            rtol=0.0,
            atol=1e-12,
        ):
            return
        updates = {name: float(value) for name, value in zip(names, values, strict=False)}
        snapshot = dict(accepted_update_builder(updates))
        snapshot_transfer = np.asarray(
            snapshot.get("transfer_matrix", transfer_builder(updates)),
            dtype=np.complex128,
        )
        if snapshot_transfer.shape != current.shape:
            raise ValueError("accepted calibration transfer must match the circuit matrix")
        maxwell = dict(snapshot.get("maxwell_report", {}))
        q_report = dict(snapshot.get("q_report", {}))
        accepted_updates.append(
            {
                "step": len(accepted_updates) + 1,
                "parameters": updates,
                "unitary_residual": global_phase_aligned_unitary_residual(
                    snapshot_transfer,
                    target,
                    normalized=True,
                ),
                "measured_scattering_residual": scattering_residual(snapshot_transfer),
                "maxwell_residual": float(
                    maxwell.get(
                        "maxwell_equation_residual",
                        maxwell.get("maxwell_residual_proxy", 0.0),
                    )
                ),
                "boundary_residual": float(
                    q_report.get(
                        "piecewise_polyrobin_report",
                        {},
                    ).get("boundary_residual", q_report.get("max_arc_defect", 0.0))
                ),
                "q_loaded": float(q_report.get("q_loaded", 0.0)),
            }
        )
        final_snapshot = snapshot
        final_snapshot["transfer_matrix"] = snapshot_transfer
        last_snapshot_values = values.copy()

    optimized = minimize(
        objective,
        start,
        method="L-BFGS-B",
        bounds=scipy_bounds,
        callback=refresh_accepted,
        options={"maxiter": int(max_iterations), "ftol": float(tolerance)},
    )
    fitted_parameters = {
        name: float(value) for name, value in zip(names, optimized.x, strict=False)
    }
    refresh_accepted(np.asarray(optimized.x, dtype=float))
    calibrated = np.asarray(
        final_snapshot.get("transfer_matrix", transfer_builder(fitted_parameters)),
        dtype=np.complex128,
    )
    final_residual = global_phase_aligned_unitary_residual(
        calibrated,
        target,
        normalized=True,
    )
    report = {
        "attempted": True,
        "success": bool(optimized.success or final_residual < initial_residual),
        "optimizer_message": str(optimized.message),
        "initial_unitary_residual": initial_residual,
        "final_unitary_residual": final_residual,
        "initial_measured_scattering_residual": initial_scattering_residual,
        "final_measured_scattering_residual": scattering_residual(calibrated),
        "measured_scattering_weight": measured_weight,
        "accepted_update_count": len(accepted_updates),
        "accepted_updates": tuple(accepted_updates),
        "physics_recomputed_after_each_accept": bool(
            accepted_update_builder is not None and accepted_updates
        ),
        "iterations": int(getattr(optimized, "nit", 0)),
        "fitted_parameters": fitted_parameters,
        "parameter_block": "geometry_material_scattering_boundary",
    }
    for source_key, report_key in (
        ("maxwell_report", "final_maxwell_report"),
        ("q_report", "final_q_report"),
        ("polyrobin_context", "final_polyrobin_context"),
        ("polyrobin_coefficients", "final_polyrobin_coefficients"),
        ("material_response", "final_material_response"),
        ("scattering_report", "final_scattering_report"),
        ("geometry", "final_geometry"),
    ):
        if source_key in final_snapshot:
            report[report_key] = final_snapshot[source_key]
    return calibrated, report


def _normalize_probabilities(probabilities: np.ndarray) -> np.ndarray:
    probabilities = np.clip(np.asarray(probabilities, dtype=float), 0.0, None)
    total = float(np.sum(probabilities))
    if total <= 1e-15:
        return np.zeros_like(probabilities)
    return probabilities / total


def _poisson_distribution(mean: float, support: int) -> tuple[np.ndarray, float]:
    support = max(2, int(support))
    mean = max(0.0, float(mean))
    probabilities = np.zeros(support, dtype=float)
    probabilities[0] = math.exp(-mean)
    for number in range(1, support):
        probabilities[number] = probabilities[number - 1] * mean / number
    retained = float(np.sum(probabilities))
    if retained > 1e-15:
        probabilities /= retained
    return probabilities, retained


def _squeezed_distribution(
    mean: float,
    support: int,
    subtraction_order: int = 0,
) -> tuple[np.ndarray, float]:
    support = max(2, int(support))
    subtraction_order = max(0, int(subtraction_order))
    squeeze_r = float(np.arcsinh(np.sqrt(max(0.0, float(mean)))))
    base_support = support + subtraction_order
    base = np.zeros(base_support, dtype=float)
    base[0] = 1.0 / max(float(np.cosh(squeeze_r)), 1e-15)
    tanh_squared = float(np.tanh(squeeze_r) ** 2)
    for pair_index in range(1, (base_support + 1) // 2):
        previous_number = 2 * (pair_index - 1)
        number = 2 * pair_index
        ratio = (
            (number * (number - 1))
            / (4.0 * pair_index * pair_index)
            * tanh_squared
        )
        base[number] = base[previous_number] * ratio

    if subtraction_order:
        probabilities = np.zeros(support, dtype=float)
        for number in range(support):
            source_number = number + subtraction_order
            if source_number >= base.size or base[source_number] <= 0.0:
                continue
            ladder = math.exp(
                math.lgamma(source_number + 1) - math.lgamma(number + 1)
            )
            probabilities[number] = ladder * base[source_number]
    else:
        probabilities = base[:support].copy()

    retained = float(np.sum(probabilities))
    if retained > 1e-15:
        probabilities /= retained
    else:
        probabilities[0] = 1.0
        retained = 0.0
    return probabilities, retained


def _natural_modes(
    one_body_matrix: np.ndarray,
    *,
    threshold: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(one_body_matrix, dtype=np.complex128)
    matrix = 0.5 * (matrix + matrix.conj().T)
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.clip(np.real(eigenvalues[order]), 0.0, None)
    eigenvectors = eigenvectors[:, order]
    keep = eigenvalues > float(threshold)
    if not np.any(keep):
        return eigenvectors[:, :1], np.zeros(1, dtype=float)
    return eigenvectors[:, keep], eigenvalues[keep]


def _joint_number_moments(
    distributions: tuple[np.ndarray, ...],
    max_cutoff: int,
) -> tuple[np.ndarray, np.ndarray]:
    mode_count = len(distributions)
    probabilities = np.zeros(max_cutoff + 1, dtype=float)
    probabilities[0] = 1.0
    moments = np.zeros((mode_count, max_cutoff + 1), dtype=float)
    for mode, distribution in enumerate(distributions):
        updated_probabilities = np.zeros_like(probabilities)
        updated_moments = np.zeros_like(moments)
        for prior_total in range(max_cutoff + 1):
            prior_probability = probabilities[prior_total]
            if prior_probability <= 0.0:
                continue
            max_number = min(max_cutoff - prior_total, distribution.size - 1)
            for number in range(max_number + 1):
                probability = float(distribution[number])
                if probability <= 0.0:
                    continue
                total = prior_total + number
                updated_probabilities[total] += prior_probability * probability
                updated_moments[:, total] += moments[:, prior_total] * probability
                updated_moments[mode, total] += prior_probability * probability * number
        probabilities = updated_probabilities
        moments = updated_moments
    return probabilities, moments


def _source_number_model(
    *,
    source_state: str,
    source_amplitudes: np.ndarray,
    one_body_matrix: np.ndarray | None,
    mean_photon_number: float,
    pnr_pattern: tuple[int, ...],
    max_cutoff: int,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, ...], dict[str, object]]:
    amplitudes = np.asarray(source_amplitudes, dtype=np.complex128)
    mode_count = amplitudes.size
    norm = float(np.linalg.norm(amplitudes))
    normalized_mode = np.zeros(mode_count, dtype=np.complex128)
    if norm > 1e-15:
        normalized_mode = amplitudes / norm
    else:
        normalized_mode[0] = 1.0

    support = max(64, int(max_cutoff) + sum(max(0, int(v)) for v in pnr_pattern) + 24)
    support = min(support, 192)
    retained_support: list[float] = []
    subtraction_orders: list[int] = []

    if source_state == "single_excitation":
        natural_modes = normalized_mode[:, None]
        full_means = np.array([1.0], dtype=float)
        distribution = np.zeros(max(2, support), dtype=float)
        distribution[1] = 1.0
        distributions = (distribution,)
        retained_support.append(1.0)
        model_kind = "exact_single_supermode_fock"
    elif source_state == "coherent":
        natural_modes = normalized_mode[:, None]
        coherent_mean = max(0.0, float(mean_photon_number))
        full_means = np.array([coherent_mean], dtype=float)
        distribution, retained = _poisson_distribution(coherent_mean, support)
        distributions = (distribution,)
        retained_support.append(retained)
        model_kind = "poisson_weighted_supermode_fock"
    else:
        if one_body_matrix is None:
            inferred_mean = max(norm * norm, 0.0)
            one_body_matrix = inferred_mean * np.outer(normalized_mode, normalized_mode.conj())
        natural_modes, gaussian_means = _natural_modes(one_body_matrix)
        if source_state == "squeezed_gaussian" and gaussian_means.size > 1:
            natural_modes = natural_modes[:, :1]
            gaussian_means = gaussian_means[:1]
        subtraction_orders = [0 for _ in range(gaussian_means.size)]
        if source_state == "heralded_gkp" and subtraction_orders:
            for index, count in enumerate(pnr_pattern):
                subtraction_orders[index % len(subtraction_orders)] += max(0, int(count))

        distributions_list: list[np.ndarray] = []
        conditioned_means: list[float] = []
        for mode, gaussian_mean in enumerate(gaussian_means):
            distribution, retained = _squeezed_distribution(
                float(gaussian_mean),
                support,
                subtraction_orders[mode],
            )
            distributions_list.append(distribution)
            retained_support.append(retained)
            conditioned_means.append(
                float(np.dot(np.arange(distribution.size, dtype=float), distribution))
            )
        distributions = tuple(distributions_list)
        full_means = np.asarray(conditioned_means, dtype=float)
        model_kind = (
            "pnr_conditioned_natural_mode_fock_proxy"
            if source_state == "heralded_gkp"
            else "squeezed_natural_mode_fock_weights"
        )

    return natural_modes, full_means, distributions, {
        "kind": model_kind,
        "natural_mode_count": int(natural_modes.shape[1]),
        "support": support,
        "support_retained_probability": float(np.prod(retained_support or [1.0])),
        "subtraction_orders": tuple(subtraction_orders),
        "pnr_pattern": tuple(int(value) for value in pnr_pattern),
        "mixture_rule": "P(m)=sum_n p_source(n) P(m|n)",
        "event_model_note": (
            "Natural modes provide the source-number summary; the convergence path "
            "uses complete captured PNR laws, including repeated-hafnian Gaussian outcomes."
        ),
    }


def _pnr_distance_metrics(
    physical: Mapping[tuple[int, ...], float],
    target: Mapping[tuple[int, ...], float],
) -> dict[str, float]:
    """Compare absolute PNR laws, including one explicit omitted-tail outcome."""

    patterns = set(physical) | set(target)
    physical_mass = float(sum(max(float(value), 0.0) for value in physical.values()))
    target_mass = float(sum(max(float(value), 0.0) for value in target.values()))
    physical_tail = float(np.clip(1.0 - physical_mass, 0.0, 1.0))
    target_tail = float(np.clip(1.0 - target_mass, 0.0, 1.0))
    absolute_difference = sum(
        abs(max(float(physical.get(pattern, 0.0)), 0.0) - max(float(target.get(pattern, 0.0)), 0.0))
        for pattern in patterns
    ) + abs(physical_tail - target_tail)
    bhattacharyya = sum(
        math.sqrt(
            max(float(physical.get(pattern, 0.0)), 0.0)
            * max(float(target.get(pattern, 0.0)), 0.0)
        )
        for pattern in patterns
    ) + math.sqrt(physical_tail * target_tail)
    bhattacharyya = float(np.clip(bhattacharyya, 0.0, 1.0))

    physical_conditional = {
        pattern: max(float(value), 0.0) / physical_mass
        for pattern, value in physical.items()
    } if physical_mass > 1e-15 else {}
    target_conditional = {
        pattern: max(float(value), 0.0) / target_mass
        for pattern, value in target.items()
    } if target_mass > 1e-15 else {}
    conditional_patterns = set(physical_conditional) | set(target_conditional)
    conditional_tv = 0.5 * sum(
        abs(physical_conditional.get(pattern, 0.0) - target_conditional.get(pattern, 0.0))
        for pattern in conditional_patterns
    )
    return {
        "total_variation_distance": float(0.5 * absolute_difference),
        "classical_fidelity": float(bhattacharyya**2),
        "bhattacharyya_coefficient": bhattacharyya,
        "hellinger_distance": float(math.sqrt(max(0.0, 1.0 - bhattacharyya))),
        "diagonal_density_matrix_trace_distance": float(0.5 * absolute_difference),
        "diagonal_density_matrix_fidelity": float(bhattacharyya**2),
        "conditional_captured_total_variation": float(conditional_tv),
        "physical_captured_probability": physical_mass,
        "target_captured_probability": target_mass,
        "physical_omitted_probability": physical_tail,
        "target_omitted_probability": target_tail,
    }


def _pnr_port_means(
    probabilities: Mapping[tuple[int, ...], float],
    mode_count: int,
) -> np.ndarray:
    means = np.zeros(mode_count, dtype=float)
    for pattern, probability in probabilities.items():
        means += max(float(probability), 0.0) * np.asarray(pattern, dtype=float)
    return means


def _coherent_pnr_distribution(
    output_amplitudes: np.ndarray,
    cutoff: int,
) -> dict[tuple[int, ...], float]:
    means = np.abs(np.asarray(output_amplitudes, dtype=np.complex128)) ** 2
    vacuum_factor = math.exp(-float(np.sum(means)))
    probabilities: dict[tuple[int, ...], float] = {}
    for total in range(int(cutoff) + 1):
        for pattern in total_photon_patterns(total, means.size):
            probability = vacuum_factor
            for mean, number in zip(means, pattern, strict=False):
                probability *= float(mean) ** number / math.factorial(number)
            probabilities[pattern] = float(probability)
    return probabilities


def _single_supermode_pnr_distribution(
    output_mode: np.ndarray,
    number_probabilities: np.ndarray,
    cutoff: int,
) -> dict[tuple[int, ...], float]:
    """Propagate a diagonal single-supermode Fock mixture through passive loss."""

    output_weights = np.abs(np.asarray(output_mode, dtype=np.complex128)) ** 2
    output_sum = float(np.sum(output_weights))
    if output_sum > 1.0 + 1e-10:
        output_weights = output_weights / output_sum
        output_sum = 1.0
    loss_weight = max(0.0, 1.0 - output_sum)
    probabilities: dict[tuple[int, ...], float] = {}
    for emitted_number, source_probability in enumerate(number_probabilities):
        source_probability = max(float(source_probability), 0.0)
        if source_probability <= 0.0:
            continue
        for detected_total in range(min(emitted_number, int(cutoff)) + 1):
            lost = emitted_number - detected_total
            for pattern in total_photon_patterns(detected_total, output_weights.size):
                coefficient = math.factorial(emitted_number) / math.factorial(lost)
                probability = source_probability * coefficient * loss_weight**lost
                for weight, number in zip(output_weights, pattern, strict=False):
                    probability *= float(weight) ** number / math.factorial(number)
                probabilities[pattern] = probabilities.get(pattern, 0.0) + float(probability)
    return probabilities


def _subset_pnr_distribution(
    probabilities: Mapping[tuple[int, ...], float],
    cutoff: int,
) -> dict[tuple[int, ...], float]:
    return {
        pattern: float(probability)
        for pattern, probability in probabilities.items()
        if sum(pattern) <= int(cutoff)
    }


def source_weighted_fock_cutoff_sweep(
    *,
    transfer_matrix: np.ndarray,
    target_unitary: np.ndarray,
    target_probabilities: np.ndarray | None,
    source_state: str,
    source_amplitudes: np.ndarray,
    one_body_matrix: np.ndarray | None,
    mean_photon_number: float,
    pnr_pattern: tuple[int, ...],
    cutoffs: Iterable[int],
    tolerance: float,
    input_covariance: np.ndarray | None = None,
    input_number_probabilities: np.ndarray | None = None,
) -> tuple[tuple[dict[str, object], ...], np.ndarray, dict[str, object]]:
    """Compare complete captured multimode PNR laws while increasing total cutoff."""

    physical = np.asarray(transfer_matrix, dtype=np.complex128)
    target = np.asarray(target_unitary, dtype=np.complex128)
    normalized_cutoffs = tuple(sorted({max(1, int(value)) for value in cutoffs}))
    if not normalized_cutoffs:
        raise ValueError("cutoffs must contain at least one positive value")
    max_cutoff = normalized_cutoffs[-1]
    natural_modes, full_means, distributions, source_model = _source_number_model(
        source_state=source_state,
        source_amplitudes=source_amplitudes,
        one_body_matrix=one_body_matrix,
        mean_photon_number=mean_photon_number,
        pnr_pattern=pnr_pattern,
        max_cutoff=max_cutoff,
    )
    physical_modes = physical @ natural_modes
    target_modes = target @ natural_modes
    target_output_means = np.abs(target_modes) ** 2 @ full_means
    derived_target = _normalize_probabilities(target_output_means)
    if target_probabilities is None:
        comparison_target = derived_target
        target_origin = "source_aware_target_unitary_statistics"
    else:
        comparison_target = _normalize_probabilities(target_probabilities)
        if comparison_target.shape != (physical.shape[0],):
            raise ValueError("target_probabilities length must match output mode count")
        target_origin = "explicit_target_probabilities"

    gaussian_states = {
        "squeezed_gaussian",
        "amplitude_squeezed_array",
        "heralded_gkp",
    }
    probability_backend: str
    effective_max_cutoff = max_cutoff
    if source_state in gaussian_states and input_covariance is not None:
        physical_covariance = apply_passive_gaussian_transfer(input_covariance, physical)
        target_covariance = (
            physical_covariance
            if np.allclose(physical, target, rtol=0.0, atol=1e-14)
            else apply_passive_gaussian_transfer(input_covariance, target)
        )
        physical_report = gaussian_probability_report(
            physical_covariance,
            max_cutoff,
            max_pnr_patterns=2000,
            max_threshold_patterns=1,
        )
        target_report = (
            physical_report
            if target_covariance is physical_covariance
            else gaussian_probability_report(
                target_covariance,
                max_cutoff,
                max_pnr_patterns=2000,
                max_threshold_patterns=1,
            )
        )
        physical_full = dict(physical_report["pnr_probabilities"])
        target_full = dict(target_report["pnr_probabilities"])
        effective_max_cutoff = min(
            int(physical_report["effective_total_cutoff"]),
            int(target_report["effective_total_cutoff"]),
        )
        probability_backend = "exact_repeated_hafnian_multimode_pnr"
    elif source_state == "coherent":
        physical_full = _coherent_pnr_distribution(physical @ source_amplitudes, max_cutoff)
        target_full = _coherent_pnr_distribution(target @ source_amplitudes, max_cutoff)
        probability_backend = "exact_multimode_coherent_poisson_pnr"
    else:
        input_norm = float(np.linalg.norm(source_amplitudes))
        input_mode = (
            np.asarray(source_amplitudes, dtype=np.complex128) / input_norm
            if input_norm > 1e-15
            else np.eye(physical.shape[1], dtype=np.complex128)[:, 0]
        )
        number_probabilities = np.asarray(
            input_number_probabilities
            if input_number_probabilities is not None
            else (0.0, 1.0),
            dtype=float,
        )
        number_probabilities = _normalize_probabilities(number_probabilities)
        physical_full = _single_supermode_pnr_distribution(
            physical @ input_mode, number_probabilities, max_cutoff
        )
        target_full = _single_supermode_pnr_distribution(
            target @ input_mode, number_probabilities, max_cutoff
        )
        probability_backend = "exact_single_supermode_fock_mixture_pnr"

    sweep: list[dict[str, object]] = []
    previous_distribution: dict[tuple[int, ...], float] | None = None
    best_residual = float("inf")
    for cutoff in normalized_cutoffs:
        evaluated_cutoff = min(cutoff, effective_max_cutoff)
        output_distribution = _subset_pnr_distribution(physical_full, evaluated_cutoff)
        target_distribution = _subset_pnr_distribution(target_full, evaluated_cutoff)
        metrics = _pnr_distance_metrics(output_distribution, target_distribution)
        residual = float(metrics["total_variation_distance"])
        best_residual = min(best_residual, residual)
        distribution_delta = (
            float(
                _pnr_distance_metrics(output_distribution, previous_distribution)[
                    "total_variation_distance"
                ]
            )
            if previous_distribution is not None
            else float("inf")
        )
        retained_probability = float(metrics["physical_captured_probability"])
        tail = float(metrics["physical_omitted_probability"])
        physical_means = _pnr_port_means(output_distribution, physical.shape[0])
        target_means = _pnr_port_means(target_distribution, physical.shape[0])
        normalized_physical_means = _normalize_probabilities(physical_means)
        normalized_target_means = _normalize_probabilities(target_means)
        mean_port_residual = float(
            np.linalg.norm(normalized_physical_means - normalized_target_means)
        )
        sweep.append(
            {
                "cutoff": cutoff,
                "effective_cutoff": evaluated_cutoff,
                "pnr_probabilities": output_distribution,
                "target_pnr_probabilities": target_distribution,
                "probabilities": normalized_physical_means,
                "target_probabilities": normalized_target_means,
                "fock_residual": residual,
                "fock_residual_metric": "total_variation_distance_with_aggregated_tail",
                **metrics,
                "mean_port_residual_legacy": mean_port_residual,
                "residual_envelope": best_residual,
                "distribution_delta": distribution_delta,
                "retained_probability": retained_probability,
                "truncation_tail": tail,
                "target_truncation_tail": float(metrics["target_omitted_probability"]),
                "output_mean_photons_within_cutoff": float(np.sum(physical_means)),
                "target_mean_photons_within_cutoff": float(np.sum(target_means)),
                "probability_backend": probability_backend,
                "density_matrix_scope": (
                    "diagonal Fock-basis density matrices over captured outcomes plus one tail bin"
                ),
                "converged": bool(
                    residual <= tolerance
                    and (distribution_delta <= tolerance or previous_distribution is None)
                ),
            }
        )
        previous_distribution = output_distribution

    source_model.update(
        {
            "target_origin": target_origin,
            "asymptotic_natural_mode_means": full_means,
            "natural_modes": natural_modes,
            "derived_target_probabilities": derived_target,
            "probability_backend": probability_backend,
            "effective_max_total_cutoff": effective_max_cutoff,
            "full_distribution_comparison": True,
            "tail_handling": "all omitted outcomes aggregated into one explicit tail event",
        }
    )
    return tuple(sweep), comparison_target, source_model


def _polyrobin_q_sweep(
    *,
    orders: tuple[int, ...],
    context: Mapping[str, float | int] | None,
    q_report: Mapping[str, object] | None,
    target_q: float | None,
    tolerance: float,
) -> tuple[tuple[dict[str, object], ...], float, float]:
    if not context:
        q_loaded = float((q_report or {}).get("q_loaded", 0.0))
        boundary_defect = float((q_report or {}).get("max_arc_defect", 0.0))
        boundary_satisfied = boundary_defect <= tolerance
        return (
            (
                {
                    "poly_order": int(orders[-1]),
                    "boundary_residual": boundary_defect,
                    "profile_convergence_residual": 0.0,
                    "order_to_order_profile_delta": 0.0,
                    "boundary_tolerance": float(tolerance),
                    "boundary_condition_satisfied": boundary_satisfied,
                    "classification": (
                        "converged" if boundary_satisfied else "coefficient_calibration_limited"
                    ),
                    "refinement_required": False,
                    "recommendation": (
                        "no boundary-order refinement required"
                        if boundary_satisfied
                        else "fit boundary coefficients or reference data"
                    ),
                    "q_loaded": q_loaded,
                    "q_residual": 0.0,
                },
            ),
            boundary_defect,
            0.0,
        )

    boundary_sweep = list(
        polyrobin_order_sweep(
            orders=orders,
            tolerance=tolerance,
            **dict(context),
        )
    )
    report = dict(q_report or {})
    stored = max(float(report.get("stored_energy_proxy", 1.0)), 1e-15)
    omega0 = max(float(report.get("omega0", 1.0)), 1e-15)
    current_poly_loss = max(float(report.get("polyrobin_power_loss_proxy", 0.0)), 0.0)
    intrinsic_loss = max(float(report.get("intrinsic_power_loss_proxy", 0.0)), 0.0)
    base_intrinsic_loss = max(0.0, intrinsic_loss - current_poly_loss)
    external_loss = max(float(report.get("external_power_loss_proxy", 0.0)), 0.0)

    q_values: list[float] = []
    for row in boundary_sweep:
        poly_loss = stored * max(float(row["regularized_objective"]), 0.0)
        q_intrinsic = (
            omega0 * stored / (base_intrinsic_loss + poly_loss)
            if base_intrinsic_loss + poly_loss > 1e-15
            else float("inf")
        )
        q_external = (
            omega0 * stored / external_loss
            if external_loss > 1e-15
            else float("inf")
        )
        inverse_q = (
            (0.0 if not np.isfinite(q_intrinsic) else 1.0 / q_intrinsic)
            + (0.0 if not np.isfinite(q_external) else 1.0 / q_external)
        )
        q_values.append(float(1.0 / inverse_q) if inverse_q > 0.0 else float("inf"))

    q_reference = float(q_values[-1] if target_q is None or target_q <= 0.0 else target_q)
    for row, q_loaded in zip(boundary_sweep, q_values, strict=False):
        if np.isfinite(q_reference) and q_reference > 1e-15:
            q_residual = abs(q_loaded - q_reference) / q_reference
        else:
            q_residual = 0.0 if q_loaded == q_reference else float("inf")
        row["q_loaded"] = q_loaded
        row["q_target"] = q_reference
        row["q_residual"] = float(q_residual)

    return (
        tuple(boundary_sweep),
        float(boundary_sweep[-1]["regularized_objective"]),
        float(boundary_sweep[-1]["q_residual"]),
    )


def _recommend_parameter(
    *,
    unitary_residual: float,
    fock_residual: float,
    fock_tail: float,
    maxwell_residual: float,
    boundary_residual: float,
    q_residual: float,
    weights: tuple[float, float, float, float],
    tolerance: float,
) -> tuple[str, str, float]:
    w_fock, w_maxwell, w_boundary, w_q = weights
    candidates = [
        (
            "fock_cutoff",
            max(w_fock * fock_residual, fock_tail),
            "statistical",
        ),
        (
            "guide_width_or_material_index",
            w_maxwell * maxwell_residual,
            "physical",
        ),
        (
            "polyrobin_segment_coefficients",
            w_boundary * boundary_residual,
            "physical",
        ),
        ("loss_terms_or_target_q", w_q * q_residual, "physical"),
    ]
    if unitary_residual > tolerance:
        candidates.append(
            (
                "coupler_lengths_gaps_and_arm_phase",
                unitary_residual,
                "physical_geometry",
            )
        )
    parameter, score, family = max(candidates, key=lambda item: item[1])
    if score <= tolerance:
        return "converged", "none", float(score)
    return parameter, family, float(score)


def run_residual_convergence_study(
    *,
    configuration: Mapping[str, object],
    transfer_matrix: np.ndarray,
    source_state: str,
    source_amplitudes: np.ndarray,
    one_body_matrix: np.ndarray | None,
    mean_photon_number: float,
    pnr_pattern: tuple[int, ...],
    maxwell_report: Mapping[str, object] | None,
    q_report: Mapping[str, object] | None,
    anti_classical_diagnostics: Mapping[str, object] | None,
    input_covariance: np.ndarray | None = None,
    input_number_probabilities: np.ndarray | None = None,
    target_unitary: np.ndarray | None = None,
    target_probabilities: np.ndarray | None = None,
    target_q: float | None = None,
    fock_cutoffs: Iterable[int] = range(1, 9),
    polyrobin_orders: Iterable[int] = range(1, 6),
    polyrobin_context: Mapping[str, float | int] | None = None,
    weights: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    tolerance: float = 1e-5,
    transfer_builder: MatrixBuilder | None = None,
    accepted_update_builder: CalibrationBuilder | None = None,
    geometry_parameter_bounds: Mapping[str, tuple[float, float]] | None = None,
    measured_scattering_matrix: np.ndarray | None = None,
    measured_scattering_weight: float = 1.0,
    fit_max_iterations: int = 24,
) -> ResidualConvergenceStudy:
    """Run the geometry -> field -> transfer -> statistics convergence workflow."""

    physical = np.asarray(transfer_matrix, dtype=np.complex128)
    target = physical.copy() if target_unitary is None else np.asarray(
        target_unitary,
        dtype=np.complex128,
    )
    if target.shape != physical.shape:
        raise ValueError("target_unitary shape must match the physical transfer matrix")
    normalized_weights = tuple(float(max(0.0, value)) for value in weights)
    if len(normalized_weights) != 4 or sum(normalized_weights) <= 0.0:
        raise ValueError("weights must contain four nonnegative values with positive sum")
    cutoffs = tuple(sorted({max(1, int(value)) for value in fock_cutoffs}))
    orders = tuple(sorted({max(1, int(value)) for value in polyrobin_orders}))
    if not cutoffs or not orders:
        raise ValueError("Fock and Polyrobin sweeps must be nonempty")

    calibrated, geometry_fit = fit_physical_configuration_to_target(
        configuration,
        target,
        physical,
        transfer_builder=transfer_builder,
        accepted_update_builder=accepted_update_builder,
        parameter_bounds=geometry_parameter_bounds,
        measured_scattering_matrix=measured_scattering_matrix,
        measured_scattering_weight=measured_scattering_weight,
        max_iterations=fit_max_iterations,
        tolerance=tolerance,
    )
    maxwell_report = geometry_fit.get("final_maxwell_report", maxwell_report)
    q_report = geometry_fit.get("final_q_report", q_report)
    polyrobin_context = geometry_fit.get(
        "final_polyrobin_context",
        polyrobin_context,
    )
    unitary_residual = global_phase_aligned_unitary_residual(
        calibrated,
        target,
        normalized=True,
    )
    fock_sweep, comparison_target, source_model = source_weighted_fock_cutoff_sweep(
        transfer_matrix=calibrated,
        target_unitary=target,
        target_probabilities=target_probabilities,
        source_state=source_state,
        source_amplitudes=source_amplitudes,
        one_body_matrix=one_body_matrix,
        mean_photon_number=mean_photon_number,
        pnr_pattern=pnr_pattern,
        cutoffs=cutoffs,
        tolerance=tolerance,
        input_covariance=input_covariance,
        input_number_probabilities=input_number_probabilities,
    )
    poly_sweep, boundary_residual, q_residual = _polyrobin_q_sweep(
        orders=orders,
        context=polyrobin_context,
        q_report=q_report,
        target_q=target_q,
        tolerance=tolerance,
    )

    maxwell = dict(maxwell_report or {})
    maxwell_residual = float(
        maxwell.get("maxwell_equation_residual", maxwell.get("maxwell_residual_proxy", 0.0))
    )
    fock_residual = float(fock_sweep[-1]["fock_residual"])
    fock_tail = float(fock_sweep[-1]["truncation_tail"])
    w_fock, w_maxwell, w_boundary, w_q = normalized_weights
    total_residual = float(
        w_fock * fock_residual
        + w_maxwell * maxwell_residual
        + w_boundary * boundary_residual
        + w_q * q_residual
    )

    natural_modes = np.asarray(source_model["natural_modes"], dtype=np.complex128)
    natural_means = np.asarray(
        source_model["asymptotic_natural_mode_means"],
        dtype=float,
    )
    mean_port_residual = float(fock_sweep[-1]["mean_port_residual_legacy"])
    gaussian_residual = (
        float(fock_sweep[-1]["total_variation_distance"])
        if source_state
        in {"squeezed_gaussian", "amplitude_squeezed_array", "heralded_gkp"}
        else None
    )
    squeeze_parameters = np.arcsinh(np.sqrt(np.clip(natural_means, 0.0, None)))
    gbs_residual: float | None = None
    if source_state in {
        "squeezed_gaussian",
        "amplitude_squeezed_array",
        "heralded_gkp",
    }:
        physical_modes = calibrated @ natural_modes
        target_modes = target @ natural_modes
        adjacency_physical = (
            physical_modes @ np.diag(np.tanh(squeeze_parameters)) @ physical_modes.T
        )
        adjacency_target = target_modes @ np.diag(np.tanh(squeeze_parameters)) @ target_modes.T
        gbs_residual = float(
            np.linalg.norm(adjacency_physical - adjacency_target, ord="fro")
            / (np.linalg.norm(adjacency_target, ord="fro") + 1e-15)
        )

    anti = dict(anti_classical_diagnostics or {})
    two_photon = anti.get("two_photon", {}) if isinstance(anti.get("two_photon"), dict) else {}
    anti_observables = {
        "excluded_from_convergence_objective": True,
        "reason": (
            "HOM suppression and nonclassical coincidence structure are observables, "
            "not model errors."
        ),
        "hom_visibility": float(two_photon.get("hom_visibility", 0.0)),
        "anti_classicality_score": float(two_photon.get("anti_classicality_score", 0.0)),
        "quantum_coincidence_probability": float(
            two_photon.get("quantum_coincidence_probability", 0.0)
        ),
        "distinguishable_coincidence_probability": float(
            two_photon.get("distinguishable_coincidence_probability", 0.0)
        ),
        "quantum_survival_probability": float(
            two_photon.get("quantum_survival_probability", 0.0)
        ),
        "distinguishable_survival_probability": float(
            two_photon.get("distinguishable_survival_probability", 0.0)
        ),
        "partial_distinguishability_sweep": tuple(
            two_photon.get("partial_distinguishability_sweep", ())
        ),
        "convention": anti.get("convention"),
    }
    recommended, recommended_family, recommendation_score = _recommend_parameter(
        unitary_residual=unitary_residual,
        fock_residual=fock_residual,
        fock_tail=fock_tail,
        maxwell_residual=maxwell_residual,
        boundary_residual=boundary_residual,
        q_residual=q_residual,
        weights=normalized_weights,
        tolerance=tolerance,
    )
    physical_family = {
        "unitary_residual": unitary_residual,
        "maxwell_residual": maxwell_residual,
        "cell_maxwell_residuals": tuple(
            float(value) for value in maxwell.get("cell_maxwell_residuals", ())
        ),
        "worst_maxwell_cell": maxwell.get("worst_cell"),
        "maxwell_grid_sweep": tuple(maxwell.get("grid_convergence_sweep", ())),
        "boundary_residual": boundary_residual,
        "cell_boundary_residuals": tuple(
            float(value)
            for value in (q_report or {}).get("cell_boundary_residuals", ())
        ),
        "limiting_q_cell": (q_report or {}).get("limiting_cell"),
        "cell_q_loaded": tuple(
            float(value) for value in (q_report or {}).get("cell_q_loaded", ())
        ),
        "boundary_equation_residual": float(
            poly_sweep[-1].get("boundary_residual", boundary_residual)
        ),
        "boundary_regularization_floor": float(
            poly_sweep[-1].get("regularization_floor", 0.0)
        ),
        "boundary_classification": str(
            poly_sweep[-1].get("classification", "unclassified")
        ),
        "boundary_order_refinement_required": bool(
            poly_sweep[-1].get("refinement_required", False)
        ),
        "convergence_tolerance": float(tolerance),
        "q_residual": q_residual,
        "measured_scattering_residual": float(
            geometry_fit.get("final_measured_scattering_residual", 0.0)
        ),
        "accepted_calibration_updates": int(
            geometry_fit.get("accepted_update_count", 0)
        ),
        "physics_recomputed_after_each_accept": bool(
            geometry_fit.get("physics_recomputed_after_each_accept", False)
        ),
        "fitted_material_response": geometry_fit.get("final_material_response", {}),
        "fitted_scattering_report": geometry_fit.get("final_scattering_report", {}),
        "fitted_polyrobin_coefficients": geometry_fit.get(
            "final_polyrobin_coefficients",
            {},
        ),
        "failure_mode": "geometry, discretization, interface continuity, or loss/Q calibration",
        "interpretation": (
            "Grid/profile convergence can reach zero relative to the finest reference "
            "while the absolute Maxwell or boundary equation defect remains nonzero."
        ),
        "converged": bool(
            max(unitary_residual, maxwell_residual, boundary_residual, q_residual)
            <= tolerance
        ),
    }
    statistical_family = {
        "fock_residual": fock_residual,
        "fock_residual_metric": "total_variation_distance_with_aggregated_tail",
        "fock_truncation_tail": fock_tail,
        "gaussian_probability_residual": gaussian_residual,
        "gaussian_probability_residual_metric": (
            "total_variation_distance_over_repeated_hafnian_multimode_PNR"
            if gaussian_residual is not None
            else "not_applicable"
        ),
        "full_pnr_total_variation": float(
            fock_sweep[-1]["total_variation_distance"]
        ),
        "full_pnr_classical_fidelity": float(
            fock_sweep[-1]["classical_fidelity"]
        ),
        "full_pnr_hellinger_distance": float(
            fock_sweep[-1]["hellinger_distance"]
        ),
        "diagonal_density_matrix_trace_distance": float(
            fock_sweep[-1]["diagonal_density_matrix_trace_distance"]
        ),
        "diagonal_density_matrix_fidelity": float(
            fock_sweep[-1]["diagonal_density_matrix_fidelity"]
        ),
        "mean_port_residual_legacy": mean_port_residual,
        "probability_backend": fock_sweep[-1]["probability_backend"],
        "gbs_adjacency_residual": gbs_residual,
        "source_number_model": source_model,
        "failure_mode": "Fock truncation, source weighting, loss, or distinguishability",
        "converged": bool(fock_residual <= tolerance and fock_tail <= tolerance),
    }
    converged = bool(physical_family["converged"] and statistical_family["converged"])
    configuration_copy = dict(configuration)
    configuration_copy["workflow"] = (
        "geometry -> Maxwell mode -> scattering matrices -> calibrated MZI transfer "
        "-> Fock/Gaussian/GBS statistics"
    )
    configuration_copy["fitted_geometry"] = dict(geometry_fit.get("fitted_parameters", {}))
    return ResidualConvergenceStudy(
        configuration=configuration_copy,
        target_unitary=target,
        target_probabilities=comparison_target,
        fock_cutoff_sweep=fock_sweep,
        polyrobin_order_sweep=poly_sweep,
        maxwell_residual=maxwell_residual,
        boundary_residual=boundary_residual,
        fock_residual=fock_residual,
        recommended_next_parameter=recommended,
        unitary_residual=unitary_residual,
        q_residual=q_residual,
        total_residual=total_residual,
        residual_families={
            "physical": physical_family,
            "statistical": statistical_family,
            "weights": {
                "fock": w_fock,
                "maxwell": w_maxwell,
                "boundary": w_boundary,
                "q": w_q,
            },
            "formula": "R_total=w_F R_Fock+w_M R_Maxwell+w_B R_boundary+w_Q R_Q",
            "recommended_family": recommended_family,
            "recommendation_score": recommendation_score,
        },
        geometry_fit=geometry_fit,
        calibrated_unitary=calibrated,
        anti_classical_observables=anti_observables,
        comparison_channels={
            "fock_probability_residual": fock_residual,
            "gaussian_probability_residual": gaussian_residual,
            "full_pnr_total_variation": float(
                fock_sweep[-1]["total_variation_distance"]
            ),
            "full_pnr_classical_fidelity": float(
                fock_sweep[-1]["classical_fidelity"]
            ),
            "full_pnr_hellinger_distance": float(
                fock_sweep[-1]["hellinger_distance"]
            ),
            "diagonal_density_matrix_trace_distance": float(
                fock_sweep[-1]["diagonal_density_matrix_trace_distance"]
            ),
            "diagonal_density_matrix_fidelity": float(
                fock_sweep[-1]["diagonal_density_matrix_fidelity"]
            ),
            "physical_captured_probability": float(
                fock_sweep[-1]["physical_captured_probability"]
            ),
            "target_captured_probability": float(
                fock_sweep[-1]["target_captured_probability"]
            ),
            "mean_port_residual_legacy": mean_port_residual,
            "probability_backend": fock_sweep[-1]["probability_backend"],
            "gbs_adjacency_residual": gbs_residual,
            "target_kind": source_model["target_origin"],
        },
        converged=converged,
    )

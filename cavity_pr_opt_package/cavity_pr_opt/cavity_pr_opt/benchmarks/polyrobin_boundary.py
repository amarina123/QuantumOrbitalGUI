"""Piecewise-continuous Polyrobin boundary model for integrated MZIs.

The full cavity kernel lives in :mod:`cavity_pr_opt.arc_geometry`.  This module
adds a lightweight, geometry-aware boundary operator for convergence studies:
each physical MZI region owns a local Robin profile and the profiles are joined
continuously at segment interfaces.  It is a reduced boundary model, not an
FEM replacement, but it makes polynomial-order and fabrication sensitivities
explicit instead of hiding them in one global ``alpha, beta`` pair.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class PolyRobinBoundarySegment:
    """One local arc in the piecewise MZI Robin parametrization."""

    name: str
    role: str
    start: float
    stop: float
    length: float
    curvature: float
    roughness: float
    loss: float
    alpha_coefficients: tuple[float, ...]
    beta_coefficients: tuple[float, ...]
    quadrature_points: int


def _segment_layout(
    *,
    guide_width: float,
    coupling_gap: float,
    arm_length: float,
    roughness: float,
    loss: float,
    bend_count: int,
    crossing_count: int,
) -> tuple[dict[str, float | str], ...]:
    width = max(float(guide_width), 1e-6)
    gap = max(float(coupling_gap), 1e-6)
    arm = max(float(arm_length), width)
    bend_radius = max(2.0 * width + gap, 1e-6)
    bend_curvature = 1.0 / bend_radius
    coupler_curvature = 0.5 / max(width + gap, 1e-6)
    crossing_curvature = 0.25 / width if crossing_count else 0.0
    roughness = max(0.0, float(roughness))
    loss = max(0.0, float(loss))

    return (
        {
            "name": "input sidewalls",
            "role": "sidewall",
            "length": 0.45 * arm,
            "curvature": 0.0,
            "roughness": roughness,
            "loss": loss,
        },
        {
            "name": "directional coupler 1",
            "role": "coupler",
            "length": max(4.0 * (width + gap), 0.12 * arm),
            "curvature": coupler_curvature,
            "roughness": 1.15 * roughness,
            "loss": 1.10 * loss,
        },
        {
            "name": "bend arcs",
            "role": "bend",
            "length": max(1, int(bend_count)) * 0.5 * math.pi * bend_radius,
            "curvature": bend_curvature,
            "roughness": 1.25 * roughness,
            "loss": 1.20 * loss,
        },
        {
            "name": "phase-arm sidewalls",
            "role": "phase_sidewall",
            "length": 1.10 * arm,
            "curvature": 0.0,
            "roughness": roughness,
            "loss": loss,
        },
        {
            "name": "crossing interfaces",
            "role": "crossing",
            "length": max(1, int(crossing_count)) * 2.0 * width,
            "curvature": crossing_curvature,
            "roughness": 1.40 * roughness,
            "loss": (1.35 if crossing_count else 1.0) * loss,
        },
        {
            "name": "directional coupler 2",
            "role": "coupler",
            "length": max(4.0 * (width + gap), 0.12 * arm),
            "curvature": coupler_curvature,
            "roughness": 1.15 * roughness,
            "loss": 1.10 * loss,
        },
        {
            "name": "output interfaces",
            "role": "interface",
            "length": 0.45 * arm,
            "curvature": 0.15 * bend_curvature,
            "roughness": roughness,
            "loss": loss,
        },
    )


def _reference_profile(
    local_coordinate: np.ndarray,
    *,
    base: float,
    curvature: float,
    roughness: float,
    loss: float,
    role_index: int,
    beta_profile: bool,
) -> np.ndarray:
    """Smooth calibration profile with common endpoint values.

    The ``1-x**2`` window makes adjacent segments C0-continuous.  Curvature,
    roughness, and loss only modulate the interior of each physical region.
    """

    x = np.asarray(local_coordinate, dtype=float)
    window = np.clip(1.0 - x * x, 0.0, None)
    curvature_scale = math.tanh(max(0.0, float(curvature)))
    roughness_scale = math.tanh(max(0.0, float(roughness)))
    loss_scale = math.tanh(max(0.0, float(loss)))
    frequency = 1 + (int(role_index) % 3)
    shape = (
        (0.08 if beta_profile else 0.05) * curvature_scale * window
        + (0.045 if beta_profile else 0.030)
        * roughness_scale
        * window
        * np.cos(frequency * np.pi * x)
        + (0.035 if beta_profile else 0.020)
        * loss_scale
        * window
        * np.sin(0.5 * (frequency + 1) * np.pi * x)
    )
    return float(base) * (1.0 + shape)


def _fit_continuous_chebyshev(
    values: np.ndarray,
    coordinates: np.ndarray,
    degree: int,
    endpoint_value: float,
) -> np.ndarray:
    degree = max(0, int(degree))
    coefficients = np.polynomial.chebyshev.chebfit(coordinates, values, degree)
    if degree == 0:
        coefficients[0] = float(endpoint_value)
        return coefficients

    left = float(np.polynomial.chebyshev.chebval(-1.0, coefficients))
    right = float(np.polynomial.chebyshev.chebval(1.0, coefficients))
    delta_left = float(endpoint_value) - left
    delta_right = float(endpoint_value) - right
    coefficients[0] += 0.5 * (delta_left + delta_right)
    coefficients[1] += 0.5 * (delta_right - delta_left)
    return coefficients


def _weighted_relative_norm(
    values: np.ndarray,
    reference: np.ndarray,
    weights: np.ndarray,
) -> float:
    values = np.asarray(values)
    reference = np.asarray(reference)
    weights = np.asarray(weights, dtype=float)
    numerator = float(np.sum(weights * np.abs(values) ** 2))
    denominator = float(np.sum(weights * np.abs(reference) ** 2)) + 1e-15
    return float(np.sqrt(numerator / denominator))


def mzi_polyrobin_boundary_report(
    *,
    alpha: float,
    beta: float,
    poly_order: int,
    guide_width: float,
    coupling_gap: float,
    arm_length: float,
    propagation_beta: float,
    roughness: float = 0.0,
    loss: float = 0.0,
    bend_count: int = 4,
    crossing_count: int = 0,
    lambda_smooth: float = 1e-3,
    lambda_jump: float = 1e-2,
) -> dict[str, object]:
    """Build and evaluate the segmented Polyrobin boundary operator.

    Local Chebyshev expansions approximate curvature/material calibration
    profiles.  Gauss-Legendre points are allocated per segment, with more
    points on highly curved arcs.  The returned residual separates the Robin
    condition defect, convolution defect, and regularization penalties.
    """

    poly_order = max(1, int(poly_order))
    alpha = float(alpha)
    beta = float(beta)
    width = max(float(guide_width), 1e-6)
    layout = _segment_layout(
        guide_width=width,
        coupling_gap=coupling_gap,
        arm_length=arm_length,
        roughness=roughness,
        loss=loss,
        bend_count=bend_count,
        crossing_count=crossing_count,
    )
    total_length = float(sum(float(item["length"]) for item in layout))

    positions: list[np.ndarray] = []
    weights: list[np.ndarray] = []
    alpha_reference_parts: list[np.ndarray] = []
    beta_reference_parts: list[np.ndarray] = []
    alpha_model_parts: list[np.ndarray] = []
    beta_model_parts: list[np.ndarray] = []
    gamma_parts: list[np.ndarray] = []
    segment_rows: list[PolyRobinBoundarySegment] = []
    cursor = 0.0

    for role_index, item in enumerate(layout):
        length = float(item["length"])
        curvature = float(item["curvature"])
        segment_roughness = float(item["roughness"])
        segment_loss = float(item["loss"])
        curvature_scale = math.tanh(max(0.0, curvature))
        quadrature_count = max(
            8,
            int(math.ceil((2 * poly_order + 6) * (1.0 + 0.75 * curvature_scale))),
        )
        local_nodes, local_weights = np.polynomial.legendre.leggauss(quadrature_count)
        physical_nodes = cursor + 0.5 * length * (local_nodes + 1.0)
        physical_weights = 0.5 * length * local_weights

        fit_nodes = np.linspace(-1.0, 1.0, max(24, 5 * poly_order + 1))
        alpha_fit_values = _reference_profile(
            fit_nodes,
            base=alpha,
            curvature=curvature,
            roughness=segment_roughness,
            loss=segment_loss,
            role_index=role_index,
            beta_profile=False,
        )
        beta_fit_values = _reference_profile(
            fit_nodes,
            base=beta,
            curvature=curvature,
            roughness=segment_roughness,
            loss=segment_loss,
            role_index=role_index,
            beta_profile=True,
        )
        alpha_coefficients = _fit_continuous_chebyshev(
            alpha_fit_values,
            fit_nodes,
            poly_order - 1,
            alpha,
        )
        beta_coefficients = _fit_continuous_chebyshev(
            beta_fit_values,
            fit_nodes,
            poly_order - 1,
            beta,
        )
        alpha_reference = _reference_profile(
            local_nodes,
            base=alpha,
            curvature=curvature,
            roughness=segment_roughness,
            loss=segment_loss,
            role_index=role_index,
            beta_profile=False,
        )
        beta_reference = _reference_profile(
            local_nodes,
            base=beta,
            curvature=curvature,
            roughness=segment_roughness,
            loss=segment_loss,
            role_index=role_index,
            beta_profile=True,
        )
        alpha_model = np.polynomial.chebyshev.chebval(local_nodes, alpha_coefficients)
        beta_model = np.polynomial.chebyshev.chebval(local_nodes, beta_coefficients)
        gamma = np.full(
            local_nodes.shape,
            (0.24 + 0.10 * curvature_scale) / width,
            dtype=float,
        )

        positions.append(physical_nodes)
        weights.append(physical_weights)
        alpha_reference_parts.append(alpha_reference)
        beta_reference_parts.append(beta_reference)
        alpha_model_parts.append(alpha_model)
        beta_model_parts.append(beta_model)
        gamma_parts.append(gamma)
        segment_rows.append(
            PolyRobinBoundarySegment(
                name=str(item["name"]),
                role=str(item["role"]),
                start=cursor,
                stop=cursor + length,
                length=length,
                curvature=curvature,
                roughness=segment_roughness,
                loss=segment_loss,
                alpha_coefficients=tuple(float(value) for value in alpha_coefficients),
                beta_coefficients=tuple(float(value) for value in beta_coefficients),
                quadrature_points=quadrature_count,
            )
        )
        cursor += length

    s = np.concatenate(positions)
    quadrature_weights = np.concatenate(weights)
    alpha_reference = np.concatenate(alpha_reference_parts)
    beta_reference = np.concatenate(beta_reference_parts)
    alpha_model = np.concatenate(alpha_model_parts)
    beta_model = np.concatenate(beta_model_parts)
    gamma = np.concatenate(gamma_parts)

    normalized_s = s / max(total_length, 1e-15)
    attenuation = max(0.0, float(loss)) / max(total_length, 1e-15)
    boundary_field = np.exp(
        (1j * float(propagation_beta) - attenuation) * s
    ) * (1.0 + 0.04 * np.sin(2.0 * np.pi * normalized_s))
    normal_derivative = -gamma * boundary_field
    robin_data = alpha_reference * boundary_field + beta_reference * normal_derivative
    robin_model = alpha_model * boundary_field + beta_model * normal_derivative
    boundary_condition_residual = _weighted_relative_norm(
        robin_model - robin_data,
        robin_data,
        quadrature_weights,
    )

    probe_count = max(18, 3 * poly_order + 8)
    probe = np.linspace(0.0, total_length, probe_count)
    source_density = (
        np.exp(-((normalized_s - 0.22) / 0.09) ** 2)
        + np.exp(-((normalized_s - 0.78) / 0.09) ** 2)
    )
    density_norm = float(np.sum(quadrature_weights * source_density)) + 1e-15
    source_density = source_density / density_norm
    distance = np.abs(probe[:, None] - s[None, :])
    propagation = np.exp(
        (-0.18 * gamma[None, :] + 1j * float(propagation_beta)) * distance
    )
    reference_denominator = (
        np.abs(alpha_reference) + np.abs(beta_reference) * gamma + 1e-12
    )
    model_denominator = np.abs(alpha_model) + np.abs(beta_model) * gamma + 1e-12
    reference_integral = propagation @ (
        quadrature_weights * source_density / reference_denominator
    )
    model_integral = propagation @ (
        quadrature_weights * source_density / model_denominator
    )
    convolution_residual = float(
        np.linalg.norm(model_integral - reference_integral)
        / (np.linalg.norm(reference_integral) + 1e-15)
    )

    smoothness_numerator = 0.0
    smoothness_denominator = 0.0
    jumps: list[float] = []
    for index, segment in enumerate(segment_rows):
        alpha_coefficients = np.asarray(segment.alpha_coefficients, dtype=float)
        beta_coefficients = np.asarray(segment.beta_coefficients, dtype=float)
        alpha_derivative = np.polynomial.chebyshev.chebder(alpha_coefficients)
        beta_derivative = np.polynomial.chebyshev.chebder(beta_coefficients)
        local = np.linspace(-1.0, 1.0, 32)
        scale = 2.0 / max(segment.length, 1e-15)
        da_ds = scale * np.polynomial.chebyshev.chebval(local, alpha_derivative)
        db_ds = scale * np.polynomial.chebyshev.chebval(local, beta_derivative)
        smoothness_numerator += segment.length * float(np.mean(da_ds**2 + db_ds**2))
        smoothness_denominator += segment.length * (alpha * alpha + beta * beta + 1e-15)
        next_segment = segment_rows[(index + 1) % len(segment_rows)]
        alpha_right = np.polynomial.chebyshev.chebval(1.0, alpha_coefficients)
        beta_right = np.polynomial.chebyshev.chebval(1.0, beta_coefficients)
        alpha_left = np.polynomial.chebyshev.chebval(
            -1.0,
            np.asarray(next_segment.alpha_coefficients, dtype=float),
        )
        beta_left = np.polynomial.chebyshev.chebval(
            -1.0,
            np.asarray(next_segment.beta_coefficients, dtype=float),
        )
        jumps.append(float(np.hypot(alpha_right - alpha_left, beta_right - beta_left)))

    smoothness_penalty = float(
        np.sqrt(smoothness_numerator / (smoothness_denominator + 1e-15))
    )
    jump_penalty = float(np.linalg.norm(jumps) / math.sqrt(max(len(jumps), 1)))
    boundary_residual = float(np.hypot(boundary_condition_residual, convolution_residual))
    regularized_objective = float(
        boundary_residual
        + max(0.0, float(lambda_smooth)) * smoothness_penalty
        + max(0.0, float(lambda_jump)) * jump_penalty
    )

    common_coordinate = np.linspace(0.0, 1.0, 257)
    alpha_common = np.interp(common_coordinate, normalized_s, alpha_model)
    beta_common = np.interp(common_coordinate, normalized_s, beta_model)
    return {
        "model": "piecewise_continuous_polyrobin_convolution",
        "poly_order": poly_order,
        "segments": tuple(asdict(segment) for segment in segment_rows),
        "segment_count": len(segment_rows),
        "total_boundary_length": total_length,
        "boundary_condition_residual": boundary_condition_residual,
        "convolution_residual": convolution_residual,
        "boundary_residual": boundary_residual,
        "smoothness_penalty": smoothness_penalty,
        "jump_penalty": jump_penalty,
        "lambda_smooth": float(lambda_smooth),
        "lambda_jump": float(lambda_jump),
        "regularized_objective": regularized_objective,
        "adaptive_quadrature_points": int(sum(row.quadrature_points for row in segment_rows)),
        "alpha_profile": alpha_common,
        "beta_profile": beta_common,
        "probe_coordinate": probe,
        "model_boundary_integral": model_integral,
        "reference_boundary_integral": reference_integral,
        "equations": {
            "piecewise_profiles": (
                "alpha(t)=sum_s chi_s(t) sum_k a_s,k B_k(t); "
                "beta(t)=sum_s chi_s(t) sum_k b_s,k B_k(t)"
            ),
            "boundary_condition": "alpha_s psi + beta_s partial_n psi = g_s on Gamma_s",
            "convolution": "psi_R(x)=integral_boundary K_R(x,y;alpha(y),beta(y)) sigma(y) dy",
            "objective": (
                "R_boundary=||BC_Robin||+||psi_model-psi_boundary_integral||"
                "+lambda_smooth||d(alpha,beta)/dt||+lambda_jump||jump||"
            ),
        },
        "status": (
            "Reduced segmented boundary-convolution calibration; absolute Maxwell/FEM "
            "validation remains a separate residual."
        ),
    }


def polyrobin_order_sweep(
    *,
    orders: Iterable[int],
    tolerance: float = 1e-5,
    plateau_relative_tolerance: float = 0.02,
    **context: float | int,
) -> tuple[dict[str, object], ...]:
    """Evaluate Polyrobin orders without conflating regularization with BC failure."""

    normalized_orders = tuple(sorted({max(1, int(order)) for order in orders}))
    if not normalized_orders:
        raise ValueError("orders must contain at least one positive order")
    reports = [
        mzi_polyrobin_boundary_report(poly_order=order, **context)
        for order in normalized_orders
    ]
    reference = reports[-1]
    alpha_reference = np.asarray(reference["alpha_profile"], dtype=float)
    beta_reference = np.asarray(reference["beta_profile"], dtype=float)
    reference_norm = float(
        np.linalg.norm(np.concatenate((alpha_reference, beta_reference)))
    ) + 1e-15
    sweep: list[dict[str, object]] = []
    previous_profile: np.ndarray | None = None
    previous_boundary_residual: float | None = None
    tolerance = max(float(tolerance), np.finfo(float).eps)
    plateau_relative_tolerance = max(0.0, float(plateau_relative_tolerance))
    for report in reports:
        current_profile = np.concatenate(
            (
                np.asarray(report["alpha_profile"], dtype=float),
                np.asarray(report["beta_profile"], dtype=float),
            )
        )
        profile_difference = np.concatenate(
            (
                np.asarray(report["alpha_profile"], dtype=float) - alpha_reference,
                np.asarray(report["beta_profile"], dtype=float) - beta_reference,
            )
        )
        boundary_residual = float(report["boundary_residual"])
        regularized_objective = float(report["regularized_objective"])
        regularization_floor = max(0.0, regularized_objective - boundary_residual)
        if previous_profile is None:
            order_delta = float("inf")
            relative_improvement = float("nan")
        else:
            order_delta = float(
                np.linalg.norm(current_profile - previous_profile)
                / (np.linalg.norm(current_profile) + 1e-15)
            )
            relative_improvement = float(
                (previous_boundary_residual - boundary_residual)
                / max(abs(previous_boundary_residual), tolerance)
            )

        boundary_satisfied = boundary_residual <= tolerance
        near_tolerance = boundary_residual <= 10.0 * tolerance
        profile_stable = bool(
            np.isfinite(order_delta) and order_delta <= max(10.0 * tolerance, 1e-6)
        )
        plateaued = bool(
            previous_boundary_residual is not None
            and int(report["poly_order"]) >= 3
            and relative_improvement <= plateau_relative_tolerance
            and profile_stable
        )
        if boundary_satisfied:
            classification = (
                "boundary_satisfied_regularization_floor"
                if regularization_floor > tolerance
                else "converged"
            )
            recommendation = "no boundary-order refinement required"
            refinement_required = False
        elif near_tolerance and profile_stable:
            classification = "tolerance_limited"
            recommendation = "review tolerance before refining boundary order"
            refinement_required = False
        elif plateaued:
            classification = "coefficient_calibration_limited"
            recommendation = "fit boundary coefficients or reference data"
            refinement_required = False
        else:
            classification = "order_refinement_required"
            recommendation = "increase Polyrobin order"
            refinement_required = True
        sweep.append(
            {
                "poly_order": int(report["poly_order"]),
                "boundary_residual": boundary_residual,
                "boundary_condition_residual": float(
                    report["boundary_condition_residual"]
                ),
                "convolution_residual": float(report["convolution_residual"]),
                "regularized_objective": regularized_objective,
                "regularization_floor": regularization_floor,
                "smoothness_penalty": float(report["smoothness_penalty"]),
                "jump_penalty": float(report["jump_penalty"]),
                "profile_convergence_residual": float(
                    np.linalg.norm(profile_difference) / reference_norm
                ),
                "order_to_order_profile_delta": order_delta,
                "relative_boundary_improvement": relative_improvement,
                "boundary_tolerance": tolerance,
                "boundary_condition_satisfied": boundary_satisfied,
                "profile_stable": profile_stable,
                "plateaued": plateaued,
                "classification": classification,
                "refinement_required": refinement_required,
                "recommendation": recommendation,
                "adaptive_quadrature_points": int(report["adaptive_quadrature_points"]),
                "segment_count": int(report["segment_count"]),
            }
        )
        previous_profile = current_profile
        previous_boundary_residual = boundary_residual
    return tuple(sweep)

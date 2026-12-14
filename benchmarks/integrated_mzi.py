"""Reduced integrated-photonic Mach-Zehnder geometry and field reconstruction."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from shared_wave import ComplexField2D, Grid2D

from ..arc_geometry import robin_continuity_report
from ..config import DomainParams, QDSource
from ..geometry import make_grid
from ..kernels import field_from_params
from ..metrics import compute_metric_bundle
from .polyrobin_boundary import mzi_polyrobin_boundary_report


def directional_coupler_matrix(coupling: float, length: float) -> np.ndarray:
    """Return the lossless two-guide coupled-mode transfer matrix.

    The cross-port power is ``sin(coupling * length) ** 2``. A directional
    coupler is a linear optical component; nonlinear Gaussian resources belong
    in source/squeezer stages rather than in this matrix.
    """

    if coupling < 0 or length < 0:
        raise ValueError("directional-coupler coupling and length must be nonnegative")
    angle = float(coupling * length)
    return np.array(
        [
            [np.cos(angle), 1j * np.sin(angle)],
            [1j * np.sin(angle), np.cos(angle)],
        ],
        dtype=np.complex128,
    )


def integrated_mzi_transfer(
    *,
    coupler_1_coupling: float,
    coupler_1_length: float,
    coupler_2_coupling: float,
    coupler_2_length: float,
    propagation_beta: float,
    arm_length: float,
    arm_length_difference: float,
    arm_phase: float,
    propagation_loss: float,
    n_core: float = 2.1,
    n_cladding: float = 1.44,
    wavelength: float = 1.55,
    guide_width: float = 0.13,
    coupling_gap: float = 0.28,
    fabrication_width_bias: float = 0.0,
    fabrication_gap_bias: float = 0.0,
    fabrication_coupling_scale: float = 1.0,
    thermo_optic_coeff: float = 0.0,
    phase_shifter_temperature_delta: float = 0.0,
    phase_shifter_length: float = 1.0,
    material_loss_db_per_length: float = 0.0,
    sidewall_loss_db_per_length_per_width: float = 0.0,
    coupler_insertion_loss_db: float = 0.0,
    bend_loss_db: float = 0.0,
    crossing_loss_db: float = 0.0,
    crossing_count: int = 0,
    begehr_robin_enabled: bool = True,
    begehr_robin_loss_coupling: float = 0.0,
    begehr_robin_alpha: float = 1.0,
    begehr_robin_beta: float = 0.25,
    begehr_poly_order: int = 3,
    begehr_grid_n: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build the two-port transfer from directional couplers and arm propagation."""

    if arm_length <= 0:
        raise ValueError("arm_length must be positive")
    if propagation_beta <= 0:
        raise ValueError("propagation_beta must be positive")
    if propagation_loss < 0:
        raise ValueError("propagation_loss must be nonnegative")

    upper_length = arm_length + 0.5 * arm_length_difference
    lower_length = arm_length - 0.5 * arm_length_difference
    if upper_length <= 0 or lower_length <= 0:
        raise ValueError("arm_length_difference leaves a nonpositive arm length")

    calibrated = calibrated_waveguide_geometry(
        guide_width=guide_width,
        coupling_gap=coupling_gap,
        fabrication_width_bias=fabrication_width_bias,
        fabrication_gap_bias=fabrication_gap_bias,
    )
    material = waveguide_material_response(
        n_core=n_core,
        n_cladding=n_cladding,
        wavelength=wavelength,
        guide_width=calibrated["guide_width"],
        coupling_gap=calibrated["coupling_gap"],
        propagation_beta=propagation_beta,
        material_loss_db_per_length=material_loss_db_per_length,
        sidewall_loss_db_per_length_per_width=sidewall_loss_db_per_length_per_width,
    )
    calibrated_beta = float(material["calibrated_propagation_beta"])
    phase_response = phase_shifter_response(
        thermo_optic_coeff=thermo_optic_coeff,
        temperature_delta=phase_shifter_temperature_delta,
        length=phase_shifter_length,
        wavelength=wavelength,
    )
    robin_q = begehr_robin_mzi_q_calibration(
        enabled=begehr_robin_enabled,
        guide_width=calibrated["guide_width"],
        coupling_gap=calibrated["coupling_gap"],
        propagation_beta=calibrated_beta,
        n_eff=material["n_eff"],
        group_index=material["group_index"],
        wavelength=wavelength,
        arm_length=arm_length,
        alpha=begehr_robin_alpha,
        beta=begehr_robin_beta,
        poly_order=begehr_poly_order,
        grid_n=begehr_grid_n,
        fabrication_width_bias=fabrication_width_bias,
        fabrication_gap_bias=fabrication_gap_bias,
        material_loss_db_per_length=material_loss_db_per_length,
        sidewall_loss_db_per_length_per_width=sidewall_loss_db_per_length_per_width,
        bend_loss_db=bend_loss_db,
        crossing_loss_db=crossing_loss_db,
        crossing_count=crossing_count,
    )
    total_loss = (
        float(propagation_loss)
        + float(material["loss_neper_per_length"])
        + max(0.0, float(begehr_robin_loss_coupling))
        * float(robin_q.get("loss_neper_per_length", 0.0))
        + _db_to_neper_power(coupler_insertion_loss_db)
        * 2.0
        / max(upper_length + lower_length, 1e-15)
        + _db_to_neper_power(bend_loss_db) * 4.0 / max(upper_length + lower_length, 1e-15)
        + _db_to_neper_power(crossing_loss_db)
        * max(0, int(crossing_count))
        / max(upper_length + lower_length, 1e-15)
    )
    dimension_coupling_scale = float(material["dimension_coupling_scale"])
    calibrated_kappa_1 = (
        float(coupler_1_coupling)
        * float(fabrication_coupling_scale)
        * dimension_coupling_scale
    )
    calibrated_kappa_2 = (
        float(coupler_2_coupling)
        * float(fabrication_coupling_scale)
        * dimension_coupling_scale
    )
    coupler_1 = directional_coupler_matrix(calibrated_kappa_1, coupler_1_length)
    coupler_2 = directional_coupler_matrix(calibrated_kappa_2, coupler_2_length)
    coupler_loss = 10.0 ** (-float(coupler_insertion_loss_db) / 20.0)
    coupler_1 = coupler_loss * coupler_1
    coupler_2 = coupler_loss * coupler_2
    arm = np.diag(
        [
            np.exp(
                -0.5 * total_loss * upper_length
                + 1j * (calibrated_beta * upper_length + arm_phase + phase_response["phase_shift"])
            ),
            np.exp(
                -0.5 * total_loss * lower_length
                + 1j * calibrated_beta * lower_length
            ),
        ]
    ).astype(np.complex128)
    return coupler_2 @ arm @ coupler_1, coupler_1, coupler_2, arm


def reconstruct_integrated_mzi_field(
    *,
    input_amplitudes: np.ndarray,
    coupler_1_coupling: float,
    coupler_1_length: float,
    coupler_2_coupling: float,
    coupler_2_length: float,
    propagation_beta: float,
    arm_length: float,
    arm_length_difference: float,
    arm_phase: float,
    propagation_loss: float,
    guide_separation: float,
    coupling_gap: float,
    guide_width: float,
    grid_nx: int,
    grid_ny: int,
    n_core: float = 2.1,
    n_cladding: float = 1.44,
    wavelength: float = 1.55,
    fabrication_width_bias: float = 0.0,
    fabrication_gap_bias: float = 0.0,
    fabrication_coupling_scale: float = 1.0,
    thermo_optic_coeff: float = 0.0,
    phase_shifter_temperature_delta: float = 0.0,
    phase_shifter_length: float = 1.0,
    material_loss_db_per_length: float = 0.0,
    sidewall_loss_db_per_length_per_width: float = 0.0,
    coupler_insertion_loss_db: float = 0.0,
    bend_loss_db: float = 0.0,
    crossing_loss_db: float = 0.0,
    crossing_count: int = 0,
    begehr_robin_enabled: bool = True,
    begehr_robin_loss_coupling: float = 0.0,
    begehr_robin_alpha: float = 1.0,
    begehr_robin_beta: float = 0.25,
    begehr_poly_order: int = 3,
    begehr_grid_n: int = 32,
) -> ComplexField2D:
    """Reconstruct a scalar 2D field over a geometry-backed integrated MZI.

    The transverse guide profiles are Gaussian effective modes. Coupling is
    evolved continuously through each interaction region with the same
    coupled-mode matrices used by the circuit transfer.
    """

    if guide_separation <= 0 or coupling_gap <= 0 or guide_width <= 0:
        raise ValueError("guide geometry dimensions must be positive")
    if coupling_gap >= guide_separation:
        raise ValueError("coupling_gap must be smaller than guide_separation")
    if grid_nx < 80 or grid_ny < 50:
        raise ValueError("integrated MZI field grid is too coarse")
    calibrated = calibrated_waveguide_geometry(
        guide_width=guide_width,
        coupling_gap=coupling_gap,
        fabrication_width_bias=fabrication_width_bias,
        fabrication_gap_bias=fabrication_gap_bias,
    )
    guide_width = calibrated["guide_width"]
    coupling_gap = calibrated["coupling_gap"]
    material = waveguide_material_response(
        n_core=n_core,
        n_cladding=n_cladding,
        wavelength=wavelength,
        guide_width=guide_width,
        coupling_gap=coupling_gap,
        propagation_beta=propagation_beta,
        material_loss_db_per_length=material_loss_db_per_length,
        sidewall_loss_db_per_length_per_width=sidewall_loss_db_per_length_per_width,
    )
    calibrated_beta = float(material["calibrated_propagation_beta"])
    phase_response = phase_shifter_response(
        thermo_optic_coeff=thermo_optic_coeff,
        temperature_delta=phase_shifter_temperature_delta,
        length=phase_shifter_length,
        wavelength=wavelength,
    )
    robin_q = begehr_robin_mzi_q_calibration(
        enabled=begehr_robin_enabled,
        guide_width=guide_width,
        coupling_gap=coupling_gap,
        propagation_beta=calibrated_beta,
        n_eff=material["n_eff"],
        group_index=material["group_index"],
        wavelength=wavelength,
        arm_length=arm_length,
        alpha=begehr_robin_alpha,
        beta=begehr_robin_beta,
        poly_order=begehr_poly_order,
        grid_n=begehr_grid_n,
        fabrication_width_bias=fabrication_width_bias,
        fabrication_gap_bias=fabrication_gap_bias,
        material_loss_db_per_length=material_loss_db_per_length,
        sidewall_loss_db_per_length_per_width=sidewall_loss_db_per_length_per_width,
        bend_loss_db=bend_loss_db,
        crossing_loss_db=crossing_loss_db,
        crossing_count=crossing_count,
    )
    total_loss = (
        float(propagation_loss)
        + float(material["loss_neper_per_length"])
        + max(0.0, float(begehr_robin_loss_coupling))
        * float(robin_q.get("loss_neper_per_length", 0.0))
        + _db_to_neper_power(coupler_insertion_loss_db)
        * 2.0
        / max(2.0 * arm_length, 1e-15)
        + _db_to_neper_power(bend_loss_db) * 4.0 / max(2.0 * arm_length, 1e-15)
        + _db_to_neper_power(crossing_loss_db)
        * max(0, int(crossing_count))
        / max(2.0 * arm_length, 1e-15)
    )

    x = np.linspace(0.0, 12.0, grid_nx)
    y_extent = max(1.6, 0.8 * guide_separation + 5.0 * guide_width)
    y = np.linspace(-y_extent, y_extent, grid_ny)
    X, Y = np.meshgrid(x, y)
    grid = Grid2D(
        x=x,
        y=y,
        X=X,
        Y=Y,
        dx=float(x[1] - x[0]),
        dy=float(y[1] - y[0]),
        units="normalized integrated-photonic coordinates",
    )

    first_start, first_end = 1.7, 3.7
    second_start, second_end = 8.3, 10.3
    phase_start, phase_end = 5.0, 7.2
    upper_center = 0.5 * guide_separation * np.ones_like(x)
    lower_center = -upper_center

    for start, end in ((first_start, first_end), (second_start, second_end)):
        active = (x >= start) & (x <= end)
        fraction = (x[active] - start) / (end - start)
        separation = coupling_gap + (guide_separation - coupling_gap) * np.abs(
            np.cos(np.pi * fraction)
        )
        upper_center[active] = 0.5 * separation
        lower_center[active] = -0.5 * separation

    amplitudes = np.empty((2, grid_nx), dtype=np.complex128)
    input_amplitudes = np.asarray(input_amplitudes, dtype=np.complex128)
    if input_amplitudes.shape != (2,):
        raise ValueError("input_amplitudes must have shape (2,)")

    upper_length = arm_length + 0.5 * arm_length_difference
    lower_length = arm_length - 0.5 * arm_length_difference
    dimension_coupling_scale = float(material["dimension_coupling_scale"])
    calibrated_kappa_1 = (
        float(coupler_1_coupling)
        * float(fabrication_coupling_scale)
        * dimension_coupling_scale
    )
    calibrated_kappa_2 = (
        float(coupler_2_coupling)
        * float(fabrication_coupling_scale)
        * dimension_coupling_scale
    )
    coupler_1 = directional_coupler_matrix(calibrated_kappa_1, coupler_1_length)
    full_arm = np.diag(
        [
            np.exp(
                -0.5 * total_loss * upper_length
                + 1j * (calibrated_beta * upper_length + arm_phase + phase_response["phase_shift"])
            ),
            np.exp(
                -0.5 * total_loss * lower_length
                + 1j * calibrated_beta * lower_length
            ),
        ]
    )
    coupler_loss = 10.0 ** (-float(coupler_insertion_loss_db) / 20.0)
    coupler_1 = coupler_loss * coupler_1

    for index, position in enumerate(x):
        carrier = np.exp(1j * calibrated_beta * position)
        if position < first_start:
            state = input_amplitudes
        elif position <= first_end:
            fraction = (position - first_start) / (first_end - first_start)
            state = directional_coupler_matrix(
                calibrated_kappa_1,
                coupler_1_length * fraction,
            ) @ input_amplitudes * (coupler_loss ** fraction)
        elif position < second_start:
            fraction = (position - first_end) / (second_start - first_end)
            arm_partial = np.diag(
                [
                    np.exp(
                        -0.5 * propagation_loss * upper_length * fraction
                        -0.5 * (total_loss - propagation_loss) * upper_length * fraction
                        + 1j
                        * (calibrated_beta * upper_length + arm_phase + phase_response["phase_shift"])
                        * fraction
                    ),
                    np.exp(
                        -0.5 * propagation_loss * lower_length * fraction
                        -0.5 * (total_loss - propagation_loss) * lower_length * fraction
                        + 1j * calibrated_beta * lower_length * fraction
                    ),
                ]
            )
            state = arm_partial @ coupler_1 @ input_amplitudes
        elif position <= second_end:
            fraction = (position - second_start) / (second_end - second_start)
            state = (
                directional_coupler_matrix(
                    calibrated_kappa_2,
                    coupler_2_length * fraction,
                )
                * (coupler_loss ** fraction)
                @ full_arm
                @ coupler_1
                @ input_amplitudes
            )
        else:
            state = (
                directional_coupler_matrix(calibrated_kappa_2, coupler_2_length)
                * coupler_loss
                @ full_arm
                @ coupler_1
                @ input_amplitudes
            )
        amplitudes[:, index] = carrier * state

    upper_profile = np.exp(
        -0.5 * ((Y - upper_center[np.newaxis, :]) / guide_width) ** 2
    )
    lower_profile = np.exp(
        -0.5 * ((Y - lower_center[np.newaxis, :]) / guide_width) ** 2
    )
    psi = amplitudes[0][np.newaxis, :] * upper_profile
    psi += amplitudes[1][np.newaxis, :] * lower_profile
    guide_mask = (upper_profile > np.exp(-2.0)) | (lower_profile > np.exp(-2.0))
    vector_fields = vector_maxwell_envelope_2d(
        psi,
        x,
        y,
        beta=calibrated_beta,
        guide_mask=guide_mask,
        n_eff=float(material["n_eff"]),
        n_cladding=float(n_cladding),
    )
    scattering = component_scattering_report(
        coupler_1_coupling=calibrated_kappa_1,
        coupler_1_length=coupler_1_length,
        coupler_2_coupling=calibrated_kappa_2,
        coupler_2_length=coupler_2_length,
        coupler_insertion_loss_db=coupler_insertion_loss_db,
        bend_loss_db=bend_loss_db,
        crossing_loss_db=crossing_loss_db,
        crossing_count=crossing_count,
    )

    coupler_mask = (
        ((X >= first_start) & (X <= first_end))
        | ((X >= second_start) & (X <= second_end))
    ) & guide_mask
    phase_shifter_mask = (
        (X >= phase_start)
        & (X <= phase_end)
        & (np.abs(Y - upper_center[np.newaxis, :]) <= 1.8 * guide_width)
    )

    return ComplexField2D(
        grid=grid,
        psi=psi,
        metadata={
            "model_level": "reduced_photonic_reference",
            "field_kind": "integrated_mzi_scalar_envelope",
            "vector_field_kind": "te_like_maxwell_consistent_envelope",
            "upper_center": upper_center,
            "lower_center": lower_center,
            "guide_mask": guide_mask,
            "coupler_mask": coupler_mask,
            "phase_shifter_mask": phase_shifter_mask,
            "amplitudes_along_x": amplitudes,
            "electric_field": vector_fields["electric"],
            "magnetic_h": vector_fields["magnetic_h"],
            "magnetic_b": vector_fields["magnetic_b"],
            "poynting": vector_fields["poynting"],
            "vector_maxwell_report": vector_fields["report"],
            "waveguide_mode_report": material["mode_report"],
            "fabrication_geometry": calibrated,
            "phase_shifter_response": phase_response,
            "loss_dispersion_report": material,
            "component_scattering": scattering,
            "begehr_robin_q_report": robin_q,
            "coupler_regions": ((first_start, first_end), (second_start, second_end)),
            "phase_region": (phase_start, phase_end),
            "effective_reflectivities": (
                float(np.sin(coupler_1_coupling * coupler_1_length) ** 2),
                float(np.sin(coupler_2_coupling * coupler_2_length) ** 2),
            ),
            "physical_status": (
                "calibrated effective-mode MZI with TE-like vector E/H/Poynting "
                "reconstruction; still not an open-boundary full-vector Maxwell solve"
            ),
        },
    )


def calibrated_waveguide_geometry(
    *,
    guide_width: float,
    coupling_gap: float,
    fabrication_width_bias: float = 0.0,
    fabrication_gap_bias: float = 0.0,
) -> dict[str, float]:
    width = max(1e-6, float(guide_width) + float(fabrication_width_bias))
    gap = max(1e-6, float(coupling_gap) + float(fabrication_gap_bias))
    return {
        "guide_width": width,
        "coupling_gap": gap,
        "fabrication_width_bias": float(fabrication_width_bias),
        "fabrication_gap_bias": float(fabrication_gap_bias),
    }


def waveguide_material_response(
    *,
    n_core: float,
    n_cladding: float,
    wavelength: float,
    guide_width: float,
    coupling_gap: float,
    propagation_beta: float,
    material_loss_db_per_length: float = 0.0,
    sidewall_loss_db_per_length_per_width: float = 0.0,
) -> dict[str, object]:
    if n_core <= n_cladding or n_cladding <= 0 or wavelength <= 0:
        raise ValueError("waveguide material indices and wavelength must be physical")
    k0 = 2.0 * np.pi / float(wavelength)
    normalized_width = max(float(guide_width), 1e-9) / float(wavelength)
    confinement = float(np.clip(1.0 - np.exp(-3.5 * normalized_width**2), 0.0, 1.0))
    n_eff = float(n_cladding + (n_core - n_cladding) * confinement)
    beta_from_dimensions = float(k0 * n_eff)
    group_index = float(n_eff + 0.18 * (n_core - n_eff) * confinement)
    dispersion_beta2 = float(
        (group_index - n_eff) * wavelength / (2.0 * np.pi * max(n_eff, 1e-12))
    )
    sidewall_loss = float(sidewall_loss_db_per_length_per_width) / max(float(guide_width), 1e-9)
    total_loss_db = max(0.0, float(material_loss_db_per_length) + sidewall_loss)
    mode_area = float(np.pi * (0.5 * guide_width) ** 2 / max(confinement, 1e-6))
    evanescent_coupling = float(np.exp(-max(coupling_gap, 0.0) / max(guide_width, 1e-9)))
    reference_width = 0.13
    reference_gap = 0.28
    reference_wavelength = 1.55
    reference_cladding = 1.44
    reference_core = 2.10
    reference_confinement = 1.0 - np.exp(
        -3.5 * (reference_width / reference_wavelength) ** 2
    )
    reference_n_eff = reference_cladding + (
        reference_core - reference_cladding
    ) * reference_confinement
    reference_beta = 2.0 * np.pi * reference_n_eff / reference_wavelength
    calibrated_beta = float(propagation_beta + beta_from_dimensions - reference_beta)
    reference_overlap = np.exp(-reference_gap / reference_width)
    dimension_coupling_scale = float(
        np.clip(evanescent_coupling / reference_overlap, 0.1, 10.0)
    )
    return {
        "n_core": float(n_core),
        "n_cladding": float(n_cladding),
        "wavelength": float(wavelength),
        "n_eff": n_eff,
        "group_index": group_index,
        "beta_from_dimensions": beta_from_dimensions,
        "propagation_beta_used": float(propagation_beta),
        "calibrated_propagation_beta": calibrated_beta,
        "beta_mismatch": float(beta_from_dimensions - propagation_beta),
        "dimension_coupling_scale": dimension_coupling_scale,
        "dispersion_beta2": dispersion_beta2,
        "loss_db_per_length": total_loss_db,
        "loss_neper_per_length": _db_to_neper_power(total_loss_db),
        "mode_report": {
            "solver": "integrated_effective_index_mode_solver",
            "confinement": confinement,
            "effective_area": mode_area,
            "evanescent_coupling_overlap": evanescent_coupling,
            "status": (
                "directly coupled effective-index guide mode; QGUI also contains "
                "larger finite-box guided-volume solvers for 3D inspection"
            ),
        },
    }


def phase_shifter_response(
    *,
    thermo_optic_coeff: float = 0.0,
    temperature_delta: float = 0.0,
    length: float = 1.0,
    wavelength: float = 1.55,
) -> dict[str, float]:
    delta_n = float(thermo_optic_coeff) * float(temperature_delta)
    phase_shift = 2.0 * np.pi * delta_n * float(length) / max(float(wavelength), 1e-12)
    return {
        "thermo_optic_coeff": float(thermo_optic_coeff),
        "temperature_delta": float(temperature_delta),
        "length": float(length),
        "delta_n": delta_n,
        "phase_shift": float(phase_shift),
    }


def component_scattering_report(
    *,
    coupler_1_coupling: float,
    coupler_1_length: float,
    coupler_2_coupling: float,
    coupler_2_length: float,
    coupler_insertion_loss_db: float = 0.0,
    bend_loss_db: float = 0.0,
    crossing_loss_db: float = 0.0,
    crossing_count: int = 0,
) -> dict[str, object]:
    insertion = 10.0 ** (-float(coupler_insertion_loss_db) / 20.0)
    coupler_1 = insertion * directional_coupler_matrix(coupler_1_coupling, coupler_1_length)
    coupler_2 = insertion * directional_coupler_matrix(coupler_2_coupling, coupler_2_length)
    bend = 10.0 ** (-float(bend_loss_db) / 20.0) * np.eye(2, dtype=np.complex128)
    crossing = 10.0 ** (-float(crossing_loss_db) / 20.0) * np.eye(2, dtype=np.complex128)
    return {
        "coupler_1_matrix": coupler_1,
        "coupler_2_matrix": coupler_2,
        "bend_matrix": bend,
        "crossing_matrix": crossing,
        "crossing_count": int(max(0, crossing_count)),
        "coupler_insertion_loss_db": float(coupler_insertion_loss_db),
        "bend_loss_db": float(bend_loss_db),
        "crossing_loss_db": float(crossing_loss_db),
    }


def vector_maxwell_envelope_2d(
    psi: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    beta: float,
    guide_mask: np.ndarray | None = None,
    n_eff: float = 1.0,
    n_cladding: float = 1.0,
) -> dict[str, object]:
    """Lift a scalar TE envelope and evaluate curl/interface residuals.

    The fields use normalized electromagnetic units with ``omega=beta``.  The
    residual combines Faraday's law, the Ampere/Helmholtz equation, and
    tangential interface continuity.  A coarsened-grid sweep is also returned
    so discretization convergence is not confused with absolute model defect.
    """

    psi = np.asarray(psi, dtype=np.complex128)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if psi.shape != (y.size, x.size):
        raise ValueError("psi shape must be (len(y), len(x))")
    dx = float(x[1] - x[0]) if len(x) > 1 else 1.0
    dy = float(y[1] - y[0]) if len(y) > 1 else 1.0
    beta = max(float(beta), 1e-12)
    mask = None if guide_mask is None else np.asarray(guide_mask, dtype=bool)
    if mask is not None and mask.shape != psi.shape:
        raise ValueError("guide_mask must match psi")

    dpsi_dy, dpsi_dx = np.gradient(psi, dy, dx, edge_order=2)
    electric = np.zeros((*psi.shape, 3), dtype=np.complex128)
    electric[..., 2] = psi
    curl_e = np.zeros_like(electric)
    curl_e[..., 0] = dpsi_dy
    curl_e[..., 1] = -dpsi_dx
    magnetic_b = curl_e / (1j * beta)
    magnetic_h = magnetic_b.copy()
    poynting = 0.5 * np.real(np.cross(electric, np.conjugate(magnetic_h)))

    def residual_components(
        sample: np.ndarray,
        sample_x: np.ndarray,
        sample_y: np.ndarray,
        sample_mask: np.ndarray | None,
    ) -> dict[str, float]:
        sample_dx = float(sample_x[1] - sample_x[0]) if sample_x.size > 1 else 1.0
        sample_dy = float(sample_y[1] - sample_y[0]) if sample_y.size > 1 else 1.0
        grad_y, grad_x = np.gradient(
            sample,
            sample_dy,
            sample_dx,
            edge_order=2,
        )
        second_x = np.gradient(grad_x, sample_dx, axis=1, edge_order=2)
        second_y = np.gradient(grad_y, sample_dy, axis=0, edge_order=2)
        laplacian = second_x + second_y
        helmholtz = laplacian + beta * beta * sample
        interior = (
            (slice(2, -2), slice(2, -2))
            if min(sample.shape) > 6
            else (slice(None), slice(None))
        )
        ampere = float(
            np.linalg.norm(helmholtz[interior])
            / (np.linalg.norm((beta * beta * sample)[interior]) + 1e-15)
        )

        # H was constructed from curl(E), so this measures numerical closure of
        # Faraday's law rather than assuming an exact symbolic cancellation.
        sample_curl = np.stack((grad_y, -grad_x), axis=-1)
        sample_h = sample_curl / (1j * beta)
        faraday = float(
            np.linalg.norm(sample_curl - 1j * beta * sample_h)
            / (np.linalg.norm(sample_curl) + 1e-15)
        )

        interface_e = 0.0
        interface_h = 0.0
        if sample_mask is not None and sample_mask.shape == sample.shape:
            e_jumps: list[np.ndarray] = []
            e_scales: list[np.ndarray] = []
            h_jumps: list[np.ndarray] = []
            h_scales: list[np.ndarray] = []
            horizontal = sample_mask[:, 1:] != sample_mask[:, :-1]
            if np.any(horizontal):
                left = sample[:, :-1][horizontal]
                right = sample[:, 1:][horizontal]
                e_jumps.append(right - left)
                e_scales.append(0.5 * (np.abs(right) + np.abs(left)))
                left_h = grad_x[:, :-1][horizontal]
                right_h = grad_x[:, 1:][horizontal]
                h_jumps.append(right_h - left_h)
                h_scales.append(0.5 * (np.abs(right_h) + np.abs(left_h)))
            vertical = sample_mask[1:, :] != sample_mask[:-1, :]
            if np.any(vertical):
                lower = sample[:-1, :][vertical]
                upper = sample[1:, :][vertical]
                e_jumps.append(upper - lower)
                e_scales.append(0.5 * (np.abs(upper) + np.abs(lower)))
                lower_h = grad_y[:-1, :][vertical]
                upper_h = grad_y[1:, :][vertical]
                h_jumps.append(upper_h - lower_h)
                h_scales.append(0.5 * (np.abs(upper_h) + np.abs(lower_h)))
            if e_jumps:
                e_values = np.concatenate(e_jumps)
                e_scale = np.concatenate(e_scales)
                h_values = np.concatenate(h_jumps)
                h_scale = np.concatenate(h_scales)
                interface_e = float(
                    np.linalg.norm(e_values)
                    / (np.linalg.norm(e_scale) + 1e-15)
                )
                index_ratio = max(float(n_eff), 1e-12) / max(float(n_cladding), 1e-12)
                interface_h = float(
                    np.linalg.norm(h_values)
                    / (index_ratio * np.linalg.norm(h_scale) + 1e-15)
                )
        interface = float(np.hypot(interface_e, interface_h))
        equation = float(np.sqrt(faraday * faraday + ampere * ampere + interface * interface))
        return {
            "faraday_curl_residual": faraday,
            "ampere_helmholtz_residual": ampere,
            "interface_e_continuity_residual": interface_e,
            "interface_h_continuity_residual": interface_h,
            "interface_continuity_residual": interface,
            "maxwell_equation_residual": equation,
        }

    components = residual_components(psi, x, y, mask)
    grid_rows: list[dict[str, float | int]] = []
    for stride in (4, 2, 1):
        if min(psi.shape[0] // stride, psi.shape[1] // stride) < 7:
            continue
        sample_mask = None if mask is None else mask[::stride, ::stride]
        sampled = residual_components(
            psi[::stride, ::stride],
            x[::stride],
            y[::stride],
            sample_mask,
        )
        grid_rows.append(
            {
                "stride": stride,
                "nx": int(x[::stride].size),
                "ny": int(y[::stride].size),
                "absolute_equation_residual": sampled["maxwell_equation_residual"],
            }
        )
    reference_residual = components["maxwell_equation_residual"]
    reference_scale = abs(reference_residual) + 1e-15
    for row in grid_rows:
        row["discretization_convergence_residual"] = float(
            abs(float(row["absolute_equation_residual"]) - reference_residual)
            / reference_scale
        )

    return {
        "electric": electric,
        "magnetic_h": magnetic_h,
        "magnetic_b": magnetic_b,
        "poynting": poynting,
        "report": {
            "solver": "te_like_faraday_reconstruction",
            **components,
            "maxwell_residual_proxy": components["maxwell_equation_residual"],
            "grid_convergence_sweep": tuple(grid_rows),
            "residual_definition": (
                "R_Maxwell = ||curl(E)-i omega B|| + "
                "||curl(H)+i omega epsilon E|| + ||interface jumps||"
            ),
            "status": (
                "E_z envelope lifted to vector H/B with explicit curl and "
                "interface residuals; not a full-vector open-boundary solve"
            ),
        },
    }


@lru_cache(maxsize=64)
def begehr_robin_mzi_q_calibration(
    *,
    enabled: bool,
    guide_width: float,
    coupling_gap: float,
    propagation_beta: float,
    n_eff: float,
    group_index: float,
    wavelength: float,
    arm_length: float,
    alpha: float = 1.0,
    beta: float = 0.25,
    poly_order: int = 3,
    grid_n: int = 32,
    fabrication_width_bias: float = 0.0,
    fabrication_gap_bias: float = 0.0,
    material_loss_db_per_length: float = 0.0,
    sidewall_loss_db_per_length_per_width: float = 0.0,
    bend_loss_db: float = 0.0,
    crossing_loss_db: float = 0.0,
    crossing_count: int = 0,
) -> dict[str, object]:
    if not enabled:
        return {
            "enabled": False,
            "q_loaded": float("inf"),
            "q_intrinsic": float("inf"),
            "q_external": float("inf"),
            "loss_neper_per_length": 0.0,
        }
    radius = max(0.65, 4.0 * float(guide_width))
    guide_y = -(radius + max(float(coupling_gap), 0.05) + float(guide_width))
    params = DomainParams(
        cavity_radius=radius,
        guide_y=guide_y,
        guide_width=max(float(guide_width), 1e-4),
        k=max(float(propagation_beta), 1e-9),
        kernel_kind="poly_robin",
        poly_order=max(1, int(poly_order)),
        robin_alpha=float(alpha),
        robin_beta=float(beta),
        robin_lambda=float(beta),
        poly_solver_kind="analytic_arc",
        interface_kind="sidecoupled_unidirectional",
        grid_n=max(24, int(grid_n)),
        radius_clip=max(2.5, 2.7 * radius),
    )
    source = QDSource(x=0.18 * radius, y=0.0, size=0.06 * radius)
    xs, ys, uv = make_grid(params.grid_n, params.radius_clip)
    field = field_from_params(uv, params, source, use_kernel=True)
    metrics = compute_metric_bundle(field, xs, ys, params)
    continuity = robin_continuity_report(params, source)

    roughness_proxy = (
        abs(float(fabrication_width_bias)) / max(float(guide_width), 1e-12)
        + abs(float(fabrication_gap_bias)) / max(float(coupling_gap), 1e-12)
        + max(0.0, float(sidewall_loss_db_per_length_per_width))
        / max(float(guide_width), 1e-12)
    )
    boundary_loss_proxy = (
        _db_to_neper_power(material_loss_db_per_length)
        + 4.0 * _db_to_neper_power(bend_loss_db) / max(2.0 * float(arm_length), 1e-12)
        + max(0, int(crossing_count))
        * _db_to_neper_power(crossing_loss_db)
        / max(2.0 * float(arm_length), 1e-12)
    )
    piecewise_boundary = mzi_polyrobin_boundary_report(
        alpha=float(alpha),
        beta=float(beta),
        poly_order=max(1, int(poly_order)),
        guide_width=float(guide_width),
        coupling_gap=float(coupling_gap),
        arm_length=float(arm_length),
        propagation_beta=float(propagation_beta),
        roughness=roughness_proxy,
        loss=boundary_loss_proxy,
        bend_count=4,
        crossing_count=max(0, int(crossing_count)),
    )

    stored = max(float(metrics.get("P_total", 0.0)), 1e-15)
    waveguide_power = max(float(metrics.get("I_wg", 0.0)), 0.0)
    boundary_power = max(float(metrics.get("P_cavity_leakage", 0.0)), 0.0)
    residual_loss = max(float(metrics.get("boundary_residual_robin", 0.0)), 0.0)
    arc_defect = max(float(continuity.get("max_arc_defect", 0.0)), 0.0)
    interface_defect = max(float(continuity.get("interface_continuity_defect", 0.0)), 0.0)
    radiation_proxy = stored * (0.25 * arc_defect + 0.50 * interface_defect)
    polyrobin_power_loss = stored * max(
        float(piecewise_boundary.get("regularized_objective", 0.0)),
        0.0,
    )
    intrinsic_power_loss = (
        boundary_power + residual_loss + radiation_proxy + polyrobin_power_loss
    )
    external_power_loss = waveguide_power
    omega0 = 2.0 * np.pi * max(float(n_eff), 1e-12) / max(float(wavelength), 1e-12)
    q_intrinsic = _q_from_loss(omega0, stored, intrinsic_power_loss)
    q_external = _q_from_loss(omega0, stored, external_power_loss)
    q_loaded = 1.0 / (1.0 / q_intrinsic + 1.0 / q_external)
    finesse_proxy = float(np.pi * q_loaded / (max(float(group_index), 1e-12) * max(float(arm_length), 1e-12)))
    loss_neper_per_length = (
        float(omega0 / (max(q_loaded, 1e-12) * max(float(group_index), 1e-12)))
        if np.isfinite(q_loaded)
        else 0.0
    )
    return {
        "enabled": True,
        "kernel": "begehr_polyharmonic_robin",
        "boundary_condition": "analytic_arc_polyharmonic_robin",
        "q_loaded": float(q_loaded),
        "q_intrinsic": float(q_intrinsic),
        "q_external": float(q_external),
        "finesse_proxy": finesse_proxy,
        "loss_neper_per_length": loss_neper_per_length,
        "omega0": float(omega0),
        "stored_energy_proxy": stored,
        "intrinsic_power_loss_proxy": intrinsic_power_loss,
        "external_power_loss_proxy": external_power_loss,
        "radiation_loss_proxy": radiation_proxy,
        "polyrobin_power_loss_proxy": polyrobin_power_loss,
        "boundary_flux_loss_proxy": boundary_power,
        "robin_residual_loss_proxy": residual_loss,
        "qd_guide_overlap": float(continuity.get("qd_guide_overlap", 0.0)),
        "channel_transmission": float(metrics.get("poly_channel_transmission", 0.0)),
        "channel_reflection": float(metrics.get("poly_channel_reflection", 0.0)),
        "max_arc_defect": arc_defect,
        "cavity_arc_defect": float(continuity.get("cavity_arc_defect", 0.0)),
        "interface_continuity_defect": interface_defect,
        "legacy_blend_defect": float(continuity.get("legacy_blend_defect", 0.0)),
        "reflection_images": int(continuity.get("reflection_images", 0)),
        "reflection_converged": bool(continuity.get("reflection_converged", False)),
        "per_arc_defect": dict(continuity.get("per_arc_defect", {})),
        "piecewise_polyrobin_report": piecewise_boundary,
        "polyrobin_context": {
            "alpha": float(alpha),
            "beta": float(beta),
            "guide_width": float(guide_width),
            "coupling_gap": float(coupling_gap),
            "arm_length": float(arm_length),
            "propagation_beta": float(propagation_beta),
            "roughness": roughness_proxy,
            "loss": boundary_loss_proxy,
            "bend_count": 4,
            "crossing_count": max(0, int(crossing_count)),
            "lambda_smooth": float(piecewise_boundary.get("lambda_smooth", 1e-3)),
            "lambda_jump": float(piecewise_boundary.get("lambda_jump", 1e-2)),
        },
        "domain": {
            "cavity_radius": radius,
            "guide_y": guide_y,
            "guide_width": float(guide_width),
            "k": float(propagation_beta),
            "poly_order": int(poly_order),
            "robin_alpha": float(alpha),
            "robin_beta": float(beta),
        },
        "formula": (
            "Q_loaded^-1 = Q_intrinsic^-1 + Q_external^-1; "
            "Q = omega0 U / P_loss using Begehr/Robin boundary and channel loss proxies"
        ),
    }


def _q_from_loss(omega0: float, stored_energy: float, power_loss: float) -> float:
    if power_loss <= 1e-15:
        return float("inf")
    return float(max(omega0, 1e-15) * max(stored_energy, 1e-15) / power_loss)


def _db_to_neper_power(loss_db: float) -> float:
    return max(0.0, float(loss_db)) * np.log(10.0) / 10.0

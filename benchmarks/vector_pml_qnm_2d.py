"""Open-boundary 2.5D TE-vector quasi-normal modes with stretched-coordinate PML.

The backend solves the non-Hermitian generalized TE equation

    -div(epsilon^-1 grad(H_z)) = k_0^2 H_z

on the actual cavity/waveguide cross-section.  A complex coordinate stretch
terminates every transverse boundary.  The solved ``H_z`` field is converted
to the in-plane complex electric field through Ampere's law, so local
polarization and Poynting flux are derived from the numerical mode rather than
assigned by an interface heuristic.

This remains an effective-index 2.5D model: the vertical slab profile is
integrated analytically and is reconstructed only for display.  It is a useful
open-boundary vector reference, not a replacement for a converged 3D
edge-element/FDTD calculation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from scipy.linalg import eigh
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import ArpackNoConvergence, eigs, splu

from ..config import DomainParams
from ..geometry import cavity_mask, interface_fields
from .coupled_cavity_solver import (
    VECTOR_PML_BACKEND,
    CoupledCavitySolverConfig,
    CoupledCavitySolverReport,
)
from .qd_cavity_coupling import (
    TRANSITION_LABELS,
    analyze_qd_vector_mode,
)
from .qd_confinement_3d import (
    QDConfinement3DParams,
    solve_qd_confinement_3d,
)
from .vector_slab_3d import EMVectorField3D


@dataclass
class VectorPMLMode2D:
    """One open-boundary effective-index TE quasi-normal mode."""

    mode_index: int
    x: np.ndarray
    y: np.ndarray
    psi: np.ndarray
    electric_xy: np.ndarray
    magnetic_hz: np.ndarray
    index_profile: np.ndarray
    epsilon_profile: np.ndarray
    cavity_mask: np.ndarray
    guide_mask: np.ndarray
    interface_weight: np.ndarray
    pml_mask: np.ndarray
    complex_k: complex
    k_mode: float
    cavity_fraction: float
    guide_fraction: float
    interface_fraction: float
    device_fraction: float
    hybridization: float
    coupling_score: float
    effective_area: float
    effective_volume: float
    qd_overlap: float
    quality_factors: dict[str, Any]
    selection_report: dict[str, Any]
    architecture_screening_score: float
    directionality_prior: float
    residual: float
    label: str
    electric_energy_integral_um3: float
    peak_electric: float
    local_electric: tuple[complex, complex, complex]
    pml_energy_fraction: float
    reciprocal_port_fields: dict[str, tuple[complex, complex, complex]]
    port_normalization_report: dict[str, Any]
    directionality_kind: str
    solver_backend: str = "vector_pml_2p5d"
    tracking_overlap: float | None = None
    convergence_report: dict[str, Any] = field(default_factory=dict)

    @property
    def directionality_value(self) -> float:
        return float(self.directionality_prior)


@dataclass
class VectorPMLSolveResult:
    """Container matching the reduced coupled-mode result interface."""

    params: Any
    modes: list[VectorPMLMode2D]
    candidate_eigenvalues: np.ndarray
    solver_config: CoupledCavitySolverConfig
    solver_report: CoupledCavitySolverReport
    backend_id: str = VECTOR_PML_BACKEND
    model_level: str = "open_boundary_vector_effective_index_qnm"
    physical_status: str = (
        "non-Hermitian 2.5D TE-vector effective-index QNM with "
        "stretched-coordinate PML and pre-PML flux partitioning; not a "
        "fully converged 3D edge-element/FDTD Maxwell solve"
    )


@dataclass(frozen=True)
class VectorPMLAssembly:
    """Sparse operator and geometry data exposed for independent tests."""

    operator: Any
    stiffness: Any
    mass_diagonal: np.ndarray
    x: np.ndarray
    y: np.ndarray
    epsilon: np.ndarray
    epsilon_real: np.ndarray
    stretch_x: np.ndarray
    stretch_y: np.ndarray
    pml_mask: np.ndarray
    cavity: np.ndarray
    guide_env: np.ndarray
    interface_env: np.ndarray
    device_profile: np.ndarray


def solve_vector_pml_modes(
    params: Any,
    num_modes: int = 4,
    *,
    solver_config: CoupledCavitySolverConfig | None = None,
    grid_level: int = 0,
) -> VectorPMLSolveResult:
    """Solve TE-vector QNMs and attach field-derived QD diagnostics."""

    if solver_config is None:
        solver_config = CoupledCavitySolverConfig(
            backend_id=VECTOR_PML_BACKEND
        )
    if solver_config.backend_id != VECTOR_PML_BACKEND:
        raise ValueError("Vector PML solve requires the vector_pml_2p5d backend")
    assembly = assemble_vector_pml_operator(
        params,
        solver_config=solver_config,
        grid_level=grid_level,
    )
    requested = max(1, int(num_modes))
    unknown_count = assembly.operator.shape[0]
    candidate_count = min(
        max(3 * requested, 12),
        max(2, unknown_count - 2),
    )
    tolerance = float(solver_config.eigensolver_tolerance)
    max_iterations = int(solver_config.eigensolver_maxiter)
    try:
        eigenvalues, eigenvectors = eigs(
            assembly.operator,
            k=candidate_count,
            sigma=float(params.k_target) ** 2,
            which="LM",
            tol=tolerance,
            maxiter=max_iterations,
        )
    except ArpackNoConvergence as exc:
        if exc.eigenvalues is None or len(exc.eigenvalues) < requested:
            raise RuntimeError(
                "Vector PML eigensolver did not converge enough candidate modes"
            ) from exc
        eigenvalues = np.asarray(exc.eigenvalues)
        eigenvectors = np.asarray(exc.eigenvectors)

    complex_wavenumbers = _passive_square_roots(eigenvalues)
    passive = (
        (np.real(complex_wavenumbers) > 0.0)
        & (np.imag(complex_wavenumbers) < -1e-12)
    )
    eigenvalues = np.asarray(eigenvalues[passive])
    eigenvectors = np.asarray(eigenvectors[:, passive])
    complex_wavenumbers = np.asarray(complex_wavenumbers[passive])
    if complex_wavenumbers.size < requested:
        raise RuntimeError(
            "Vector PML eigensolver did not return enough passive QNM candidates"
        )
    order = np.argsort(np.abs(complex_wavenumbers - float(params.k_target)))
    eigenvalues = np.asarray(eigenvalues[order], dtype=np.complex128)
    eigenvectors = np.asarray(eigenvectors[:, order], dtype=np.complex128)
    complex_wavenumbers = complex_wavenumbers[order]

    confinement = solve_qd_confinement_3d(
        QDConfinement3DParams(
            length_x_nm=float(params.qd_confinement_x_nm),
            length_y_nm=float(params.qd_confinement_y_nm),
            length_z_nm=float(params.qd_confinement_z_nm),
            effective_mass_ratio=float(params.qd_effective_mass_ratio),
            irregularity=float(params.qd_irregularity),
            azimuth_deg=float(params.qd_axis_azimuth_deg),
            tilt_deg=float(params.qd_tilt_deg),
        )
    )

    candidates: list[dict[str, Any]] = []
    for candidate_index, (eigenvalue, complex_k) in enumerate(
        zip(eigenvalues, complex_wavenumbers, strict=True)
    ):
        candidate = _evaluate_candidate(
            params,
            assembly,
            eigenvalue=complex(eigenvalue),
            eigenvector=eigenvectors[:, candidate_index],
            complex_k=complex(complex_k),
            confinement=confinement,
            solver_config=solver_config,
        )
        if candidate is not None:
            candidates.append(candidate)

    candidates.sort(
        key=lambda item: (
            -item["architecture_screening_score"],
            -item["cavity_fraction"],
            item["pml_energy_fraction"],
            abs(item["k_mode"] - float(params.k_target)),
        )
    )
    selected_candidates = candidates[:requested]
    for candidate in selected_candidates:
        reciprocal_fields, port_report = _solve_reciprocal_port_fields(
            params,
            assembly,
            k_real=float(candidate["k_mode"]),
            solver_config=solver_config,
        )
        selection_report = analyze_qd_vector_mode(
            params,
            confinement,
            complex_k=complex(candidate["complex_k"]),
            local_electric=np.asarray(candidate["local_electric"]),
            peak_electric=float(candidate["peak_electric"]),
            electric_energy_integral_um3=float(
                candidate["electric_energy_integral_um3"]
            ),
            effective_volume_um3=float(candidate["effective_volume"]),
            quality_report=candidate["quality_factors"],
            reciprocal_port_fields=reciprocal_fields,
            port_normalization_report=port_report,
        )
        selected_transition = selection_report["selected_transition"]
        directionality_available = bool(
            selected_transition["directionality_available"]
        )
        candidate.update(
            {
                "selection_report": selection_report,
                "architecture_screening_score": selection_report[
                    "architecture_screening_score"
                ],
                "directionality_prior": float(
                    selected_transition["directionality_field_estimate"]
                ),
                "reciprocal_port_fields": {
                    key: tuple(complex(value) for value in values)
                    for key, values in (reciprocal_fields or {}).items()
                },
                "port_normalization_report": port_report,
                "directionality_kind": (
                    "solved_reciprocal_port_fields"
                    if directionality_available
                    else "unavailable"
                ),
            }
        )
    modes: list[VectorPMLMode2D] = []
    for mode_index, candidate in enumerate(selected_candidates):
        modes.append(
            VectorPMLMode2D(
                mode_index=mode_index,
                label=(
                    f"Vector-PML QD mode {mode_index + 1} "
                    f"({TRANSITION_LABELS[str(params.qd_transition)]})"
                ),
                **candidate,
            )
        )
    solver_report = CoupledCavitySolverReport.from_config(solver_config)
    if solver_config.convergence_levels == 1:
        solver_report.warnings.append(
            "single vector solve only; discretization convergence is not established"
        )
    flux_audit_failures = [
        mode.mode_index + 1
        for mode in modes
        if float(
            mode.quality_factors[
                "raw_flux_q_disagreement_fraction"
            ]
        )
        > 0.10
    ]
    if flux_audit_failures:
        solver_report.warnings.append(
            "raw stored-energy/flux Q disagrees with complex-frequency Q by "
            "more than 10% for mode(s) "
            + ", ".join(str(index) for index in flux_audit_failures)
        )
    invalid_partitions = [
        mode.mode_index + 1
        for mode in modes
        if not bool(
            mode.quality_factors.get(
                "partial_q_partition_available",
                False,
            )
        )
    ]
    if invalid_partitions:
        solver_report.warnings.append(
            "channel-resolved partial Q is unavailable because projected "
            "guided-mode power failed signed closed-surface flux closure for "
            "mode(s) "
            + ", ".join(str(index) for index in invalid_partitions)
        )
    multimode_ports = [
        mode.mode_index + 1
        for mode in modes
        if max(
            int(
                mode.port_normalization_report.get(
                    "left_propagating_guided_mode_count",
                    0,
                )
            ),
            int(
                mode.port_normalization_report.get(
                    "right_propagating_guided_mode_count",
                    0,
                )
            ),
        )
        > 1
    ]
    if multimode_ports:
        solver_report.warnings.append(
            "reciprocal directionality is resolved for the fundamental TE "
            "port mode only; higher guided modes exist for mode(s) "
            + ", ".join(str(index) for index in multimode_ports)
        )
    if any(
        not mode.selection_report.get("directionality_available", False)
        for mode in modes
    ):
        solver_report.warnings.append(
            "emitter directionality is unavailable for one or more modes "
            "because a validated reciprocal port pair or nonzero transition "
            "overlap is unavailable"
        )
    if modes and all(
        not mode.selection_report.get("directionality_available", False)
        for mode in modes
    ):
        solver_report.directionality_source = "unavailable"
    return VectorPMLSolveResult(
        params=params,
        modes=modes,
        candidate_eigenvalues=eigenvalues,
        solver_config=solver_config,
        solver_report=solver_report,
    )


def assemble_vector_pml_operator(
    params: Any,
    *,
    solver_config: CoupledCavitySolverConfig | None = None,
    grid_level: int = 0,
) -> VectorPMLAssembly:
    """Build the sparse non-Hermitian TE operator and PML tensors."""

    if solver_config is None:
        solver_config = CoupledCavitySolverConfig(
            backend_id=VECTOR_PML_BACKEND
        )
    n = int(solver_config.grid_n_for_level(grid_level))
    if n < 25:
        raise ValueError("vector_grid_n must be at least 25")
    extent = float(params.radius_clip)
    x = np.linspace(-extent, extent, n)
    y = np.linspace(-extent, extent, n)
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])
    X, Y = np.meshgrid(x, y, indexing="ij")

    domain = DomainParams(
        cavity_radius=float(params.cavity_radius),
        guide_y=float(params.guide_y),
        guide_width=float(params.guide_width),
        interface_kind=str(params.interface_kind),
        radius_clip=extent,
        grid_n=n,
        k=float(params.k_target),
    )
    cavity = cavity_mask(X, Y, domain)
    interface = interface_fields(X, Y, domain)
    guide_env = np.clip(interface["waveguide_env"], 0.0, 1.0)
    interface_env = np.clip(interface["interface_env"], 0.0, 1.0)
    device_profile = np.maximum.reduce(
        (cavity.astype(float), guide_env, interface_env)
    )
    n_background = float(params.n_background)
    n_device = float(params.n_device)
    epsilon_real = (
        n_background**2
        + (n_device**2 - n_background**2) * device_profile
    )
    loss_tangent = max(float(params.material_loss_tangent), 0.0)
    epsilon = epsilon_real.astype(np.complex128) + (
        1j * n_device**2 * loss_tangent * device_profile
    )

    pml_cells = int(solver_config.pml_cells(extent, n))
    if pml_cells < 3 or 2 * pml_cells >= n - 7:
        raise ValueError("pml_cells must leave at least seven non-PML grid cells")
    pml_strength = float(solver_config.pml_strength)
    pml_order = int(solver_config.pml_order)
    if pml_strength <= 0.0 or not 2 <= pml_order <= 6:
        raise ValueError("PML strength must be positive and order must be 2..6")
    stretch_x = _pml_stretch(n, pml_cells, pml_strength, pml_order)
    stretch_y = _pml_stretch(n, pml_cells, pml_strength, pml_order)
    SX, SY = np.meshgrid(stretch_x, stretch_y, indexing="ij")
    pml_mask = (np.abs(SX - 1.0) > 0.0) | (np.abs(SY - 1.0) > 0.0)

    coefficient_x = SY / (SX * epsilon)
    coefficient_y = SX / (SY * epsilon)
    stiffness = assemble_variable_divergence(
        coefficient_x,
        coefficient_y,
        dx,
        dy,
    )
    mass_diagonal = np.asarray((SX * SY)[1:-1, 1:-1].ravel())
    operator = diags(1.0 / mass_diagonal, format="csr") @ stiffness
    return VectorPMLAssembly(
        operator=operator.tocsr(),
        stiffness=stiffness,
        mass_diagonal=mass_diagonal,
        x=x,
        y=y,
        epsilon=epsilon,
        epsilon_real=epsilon_real,
        stretch_x=stretch_x,
        stretch_y=stretch_y,
        pml_mask=pml_mask,
        cavity=cavity,
        guide_env=guide_env,
        interface_env=interface_env,
        device_profile=device_profile,
    )


def assemble_variable_divergence(
    coefficient_x: np.ndarray,
    coefficient_y: np.ndarray,
    dx: float,
    dy: float,
):
    """Assemble ``-d_x(a_x d_x)-d_y(a_y d_y)`` with zero outer trace."""

    coefficient_x = np.asarray(coefficient_x, dtype=np.complex128)
    coefficient_y = np.asarray(coefficient_y, dtype=np.complex128)
    if coefficient_x.shape != coefficient_y.shape or coefficient_x.ndim != 2:
        raise ValueError("coefficient arrays must be matching 2D grids")
    nx, ny = coefficient_x.shape
    interior_x = nx - 2
    interior_y = ny - 2
    if min(interior_x, interior_y) < 1:
        raise ValueError("operator grid must contain interior points")

    rows: list[int] = []
    columns: list[int] = []
    values: list[complex] = []

    def index(i: int, j: int) -> int:
        return (i - 1) * interior_y + (j - 1)

    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            row = index(i, j)
            x_minus = 0.5 * (
                coefficient_x[i, j] + coefficient_x[i - 1, j]
            )
            x_plus = 0.5 * (
                coefficient_x[i, j] + coefficient_x[i + 1, j]
            )
            y_minus = 0.5 * (
                coefficient_y[i, j] + coefficient_y[i, j - 1]
            )
            y_plus = 0.5 * (
                coefficient_y[i, j] + coefficient_y[i, j + 1]
            )
            diagonal = (
                (x_minus + x_plus) / dx**2
                + (y_minus + y_plus) / dy**2
            )
            rows.append(row)
            columns.append(row)
            values.append(diagonal)
            if i > 1:
                rows.append(row)
                columns.append(index(i - 1, j))
                values.append(-x_minus / dx**2)
            if i < nx - 2:
                rows.append(row)
                columns.append(index(i + 1, j))
                values.append(-x_plus / dx**2)
            if j > 1:
                rows.append(row)
                columns.append(index(i, j - 1))
                values.append(-y_minus / dy**2)
            if j < ny - 2:
                rows.append(row)
                columns.append(index(i, j + 1))
                values.append(-y_plus / dy**2)
    size = interior_x * interior_y
    return coo_matrix(
        (values, (rows, columns)),
        shape=(size, size),
        dtype=np.complex128,
    ).tocsr()


def reconstruct_vector_pml_field(
    params: Any,
    mode: VectorPMLMode2D,
) -> EMVectorField3D:
    """Extrude the solved in-plane vector field through the reference slab."""

    z = np.linspace(
        -float(params.vertical_extent),
        float(params.vertical_extent),
        int(params.grid_nz),
    )
    half_thickness = 0.5 * float(params.slab_thickness)
    vertical = np.zeros_like(z)
    inside = np.abs(z) <= half_thickness
    vertical[inside] = np.cos(
        0.5 * np.pi * z[inside] / max(half_thickness, 1e-12)
    )

    shape = (len(mode.x), len(mode.y), len(z), 3)
    electric = np.zeros(shape, dtype=np.complex128)
    magnetic_h = np.zeros(shape, dtype=np.complex128)
    electric[..., 0] = mode.electric_xy[..., 0, None] * vertical
    electric[..., 1] = mode.electric_xy[..., 1, None] * vertical
    magnetic_h[..., 2] = mode.magnetic_hz[..., None] * vertical
    magnetic_b = magnetic_h.copy()
    poynting = 0.5 * np.real(
        np.cross(electric, np.conjugate(magnetic_h))
    )

    peak_e = float(np.max(np.linalg.norm(electric, axis=-1)))
    if peak_e > 1e-15:
        electric /= peak_e
        magnetic_h /= peak_e
        magnetic_b /= peak_e
        poynting /= peak_e**2

    dx = float(mode.x[1] - mode.x[0])
    guide_points = float(params.guide_width) / max(dx, 1e-15)
    convergence = mode.convergence_report
    if convergence.get("passed") is True:
        mesh_status = "two_level_vector_audit_passed"
    elif guide_points < 6.0:
        mesh_status = "under_resolved_vector_reference"
    else:
        mesh_status = "vector_refinement_required"
    metadata = {
        "model_level": "open_boundary_vector_effective_index_qnm",
        "physical_status": (
            "solved 2.5D TE-vector effective-index QNM with complex-frequency "
            "PML loss and pre-PML flux partitioning; local E polarization is "
            "field-derived, but a full 3D vector reference is still required"
        ),
        "solver_backend": mode.solver_backend,
        "solver_config": (
            mode.convergence_report.get("solver_config", {})
        ),
        "units": "mode-shape normalized",
        "geometry_kind": "coupled_cavity_waveguide",
        "params": asdict(params),
        "mode_index": mode.mode_index,
        "mode_label": mode.label,
        "k_mode": mode.k_mode,
        "complex_k": mode.complex_k,
        "detuning": mode.k_mode - float(params.k_target),
        "cavity_fraction": mode.cavity_fraction,
        "guide_fraction": mode.guide_fraction,
        "interface_fraction": mode.interface_fraction,
        "device_fraction": mode.device_fraction,
        "hybridization": mode.hybridization,
        "coupling_score": mode.coupling_score,
        "architecture_screening_score": mode.architecture_screening_score,
        "effective_area": mode.effective_area,
        "effective_volume": mode.effective_volume,
        "electric_energy_integral_um3": mode.electric_energy_integral_um3,
        "qd_overlap": mode.qd_overlap,
        "qd_overlap_model": "solved_local_vector_electric_intensity",
        "quality_factors": mode.quality_factors,
        "selection_report": mode.selection_report,
        "selected_transition": mode.selection_report["selected_transition"],
        "directionality_value": mode.directionality_value,
        "directionality_kind": mode.directionality_kind,
        "tracking_overlap": mode.tracking_overlap,
        "convergence_report": convergence,
        "mesh_status": mesh_status,
        "transverse_spacing_um": dx,
        "guide_points_across_width": guide_points,
        "cavity_points_across_diameter": float(
            2.0 * float(params.cavity_radius) / max(dx, 1e-15)
        ),
        "eigen_residual": mode.residual,
        "plane_mode": mode.psi,
        "index_profile": mode.index_profile,
        "cavity_mask": mode.cavity_mask,
        "guide_mask": mode.guide_mask,
        "interface_weight": mode.interface_weight,
        "pml_mask": mode.pml_mask,
        "local_electric": mode.local_electric,
        "reciprocal_port_fields": mode.reciprocal_port_fields,
        "port_normalization_report": mode.port_normalization_report,
    }
    return EMVectorField3D(
        x=mode.x,
        y=mode.y,
        z=z,
        electric=electric,
        magnetic_h=magnetic_h,
        magnetic_b=magnetic_b,
        poynting=poynting,
        metadata=metadata,
    )


def _evaluate_candidate(
    params: Any,
    assembly: VectorPMLAssembly,
    *,
    eigenvalue: complex,
    eigenvector: np.ndarray,
    complex_k: complex,
    confinement: Any,
    solver_config: CoupledCavitySolverConfig,
) -> dict[str, Any] | None:
    n = len(assembly.x)
    dx = float(assembly.x[1] - assembly.x[0])
    dy = float(assembly.y[1] - assembly.y[0])
    hz = np.zeros((n, n), dtype=np.complex128)
    hz[1:-1, 1:-1] = np.asarray(eigenvector).reshape((n - 2, n - 2))
    hz = _fix_global_phase(hz)
    staggered = _te_staggered_field_data(
        assembly,
        hz=hz,
        k_value=complex_k,
    )
    electric_xy = staggered["electric_xy"]

    physical_mask = ~assembly.pml_mask
    electric_intensity = np.sum(np.abs(electric_xy) ** 2, axis=-1)
    magnetic_intensity = np.abs(hz) ** 2
    electric_energy = staggered["electric_energy_density"]
    physical_electric_integral = float(
        np.sum(electric_energy[physical_mask]) * dx * dy
    )
    if physical_electric_integral <= 1e-18:
        return None
    normalization = np.sqrt(physical_electric_integral)
    hz /= normalization
    electric_xy /= normalization
    electric_energy /= physical_electric_integral
    electric_loss_density = (
        staggered["electric_loss_density"] / physical_electric_integral
    )
    sx_faces = staggered["sx_faces"] / physical_electric_integral
    sy_faces = staggered["sy_faces"] / physical_electric_integral
    electric_intensity = np.sum(np.abs(electric_xy) ** 2, axis=-1)
    magnetic_intensity = np.abs(hz) ** 2

    total_energy_density = 0.25 * (
        electric_energy + magnetic_intensity
    )
    physical_energy = float(
        np.sum(total_energy_density[physical_mask]) * dx * dy
    )
    full_energy = float(np.sum(total_energy_density) * dx * dy)
    pml_energy_fraction = float(
        np.sum(total_energy_density[assembly.pml_mask])
        * dx
        * dy
        / (full_energy + 1e-30)
    )
    cavity_energy = float(
        np.sum(total_energy_density[assembly.cavity & physical_mask])
        * dx
        * dy
    )
    guide_mask = (
        (assembly.guide_env > 0.30)
        & ~assembly.cavity
        & physical_mask
    )
    interface_mask = (
        (assembly.interface_env > 0.08) & physical_mask
    )
    device_mask = (
        (
            assembly.cavity
            | guide_mask
            | interface_mask
        )
        & physical_mask
    )
    denominator = physical_energy + 1e-30
    cavity_fraction = cavity_energy / denominator
    guide_fraction = float(
        np.sum(total_energy_density[guide_mask]) * dx * dy / denominator
    )
    interface_fraction = float(
        np.sum(
            total_energy_density
            * assembly.interface_env
            * physical_mask
        )
        * dx
        * dy
        / denominator
    )
    device_fraction = float(
        np.sum(total_energy_density[device_mask]) * dx * dy / denominator
    )
    if device_fraction < 0.025 or pml_energy_fraction > 0.72:
        return None
    hybridization = float(
        2.0 * np.sqrt(max(cavity_fraction * guide_fraction, 0.0))
        / (cavity_fraction + guide_fraction + 1e-30)
    )
    coupling_score = float(
        device_fraction
        * (0.35 + 0.65 * hybridization)
        * (0.55 + 0.45 * min(4.0 * interface_fraction, 1.0))
    )

    effective_area = float(
        np.sum(electric_energy[physical_mask])
        * dx
        * dy
        / (np.max(electric_energy[physical_mask]) + 1e-30)
    )
    vertical_energy_length = 0.5 * float(params.slab_thickness)
    effective_volume = effective_area * vertical_energy_length
    local_electric_xy = _sample_complex_vector(
        electric_xy,
        assembly.x,
        assembly.y,
        float(params.qd_x),
        float(params.qd_y),
    )
    vertical_amplitude = _vertical_field_amplitude(params)
    local_electric = np.array(
        [
            local_electric_xy[0] * vertical_amplitude,
            local_electric_xy[1] * vertical_amplitude,
            0.0j,
        ],
        dtype=np.complex128,
    )
    peak_electric = float(
        np.max(np.linalg.norm(electric_xy[physical_mask], axis=-1))
    )
    qd_overlap = float(
        np.clip(
            np.linalg.norm(local_electric) ** 2
            / (peak_electric**2 + 1e-30),
            0.0,
            1.0,
        )
    )

    residual_vector = (
        assembly.stiffness @ eigenvector
        - eigenvalue * assembly.mass_diagonal * eigenvector
    )
    residual = float(
        np.linalg.norm(residual_vector)
        / (
            abs(eigenvalue)
            * np.linalg.norm(assembly.mass_diagonal * eigenvector)
            + 1e-30
        )
    )
    flux = _pre_pml_flux_report(
        params,
        assembly,
        hz=hz,
        electric_xy=electric_xy,
        sx_faces=sx_faces,
        sy_faces=sy_faces,
        electric_loss_density=electric_loss_density,
        energy_density=total_energy_density,
        physical_energy_non_pml=physical_energy * vertical_energy_length,
        k_real=float(np.real(complex_k)),
        solver_config=solver_config,
    )
    electric_energy_non_pml = float(
        np.sum(electric_energy[physical_mask])
        * dx
        * dy
        * vertical_energy_length
    )
    magnetic_energy_non_pml = float(
        np.sum(magnetic_intensity[physical_mask])
        * dx
        * dy
        * vertical_energy_length
    )
    flux.update(
        {
            "electric_energy_non_pml": electric_energy_non_pml,
            "magnetic_energy_non_pml": magnetic_energy_non_pml,
            "electric_magnetic_energy_disagreement_fraction": float(
                abs(electric_energy_non_pml - magnetic_energy_non_pml)
                / (
                    0.5
                    * (
                        electric_energy_non_pml
                        + magnetic_energy_non_pml
                    )
                    + 1e-30
                )
            ),
        }
    )
    quality = _field_quality_report(
        params,
        complex_k=complex_k,
        flux=flux,
    )
    electric_energy_integral_um3 = float(
        np.sum(electric_energy[physical_mask])
        * dx
        * dy
        * vertical_energy_length
    )
    selection_report = analyze_qd_vector_mode(
        params,
        confinement,
        complex_k=complex_k,
        local_electric=local_electric,
        peak_electric=peak_electric,
        electric_energy_integral_um3=electric_energy_integral_um3,
        effective_volume_um3=effective_volume,
        quality_report=quality,
    )
    selected = selection_report["selected_transition"]
    return {
        "x": assembly.x,
        "y": assembly.y,
        "psi": hz,
        "electric_xy": electric_xy,
        "magnetic_hz": hz,
        "index_profile": np.sqrt(assembly.epsilon_real),
        "epsilon_profile": assembly.epsilon,
        "cavity_mask": assembly.cavity,
        "guide_mask": guide_mask,
        "interface_weight": assembly.interface_env,
        "pml_mask": assembly.pml_mask,
        "complex_k": complex_k,
        "k_mode": float(np.real(complex_k)),
        "cavity_fraction": float(cavity_fraction),
        "guide_fraction": float(guide_fraction),
        "interface_fraction": float(interface_fraction),
        "device_fraction": float(device_fraction),
        "hybridization": hybridization,
        "coupling_score": coupling_score,
        "effective_area": effective_area,
        "effective_volume": effective_volume,
        "qd_overlap": qd_overlap,
        "quality_factors": quality,
        "selection_report": selection_report,
        "architecture_screening_score": selection_report[
            "architecture_screening_score"
        ],
        "directionality_prior": float(
            selected["directionality_field_estimate"]
        ),
        "residual": residual,
        "electric_energy_integral_um3": electric_energy_integral_um3,
        "peak_electric": peak_electric,
        "local_electric": tuple(complex(value) for value in local_electric),
        "pml_energy_fraction": pml_energy_fraction,
        "reciprocal_port_fields": {},
        "port_normalization_report": {
            "available": False,
            "status": "not evaluated during candidate ranking",
        },
        "directionality_kind": "unavailable",
    }


def _te_staggered_field_data(
    assembly: VectorPMLAssembly,
    *,
    hz: np.ndarray,
    k_value: complex,
) -> dict[str, np.ndarray]:
    """Reconstruct energy-consistent TE fields on finite-volume faces.

    The eigen-operator stores electric-gradient energy on cell faces.  Using a
    collocated central derivative can strongly undercount that energy for a
    high-index guide with only a few cells across its width.  This routine
    keeps the native face fields for Poynting/energy audits and only averages
    them to nodes for display and local-QD interpolation.
    """

    hz = np.asarray(hz, dtype=np.complex128)
    dx = float(assembly.x[1] - assembly.x[0])
    dy = float(assembly.y[1] - assembly.y[0])
    safe_k = k_value if abs(k_value) > 1e-12 else 1e-12 + 0j
    SX, SY = np.meshgrid(
        assembly.stretch_x,
        assembly.stretch_y,
        indexing="ij",
    )
    inverse_x_node = 1.0 / (assembly.epsilon * SX)
    inverse_y_node = 1.0 / (assembly.epsilon * SY)
    inverse_x_face = 0.5 * (
        inverse_x_node[:-1, :] + inverse_x_node[1:, :]
    )
    inverse_y_face = 0.5 * (
        inverse_y_node[:, :-1] + inverse_y_node[:, 1:]
    )
    ey_faces = (
        -1j
        * inverse_x_face
        * (hz[1:, :] - hz[:-1, :])
        / (safe_k * dx)
    )
    ex_faces = (
        1j
        * inverse_y_face
        * (hz[:, 1:] - hz[:, :-1])
        / (safe_k * dy)
    )

    electric_xy = np.zeros((*hz.shape, 2), dtype=np.complex128)
    electric_xy[:-1, :, 1] += 0.5 * ey_faces
    electric_xy[1:, :, 1] += 0.5 * ey_faces
    electric_xy[:, :-1, 0] += 0.5 * ex_faces
    electric_xy[:, 1:, 0] += 0.5 * ex_faces

    inverse_epsilon_real = 1.0 / np.maximum(
        assembly.epsilon_real,
        1e-12,
    )
    inverse_epsilon_x_face = 0.5 * (
        inverse_epsilon_real[:-1, :]
        + inverse_epsilon_real[1:, :]
    )
    inverse_epsilon_y_face = 0.5 * (
        inverse_epsilon_real[:, :-1]
        + inverse_epsilon_real[:, 1:]
    )
    epsilon_x_face = 1.0 / np.maximum(
        inverse_epsilon_x_face,
        1e-12,
    )
    epsilon_y_face = 1.0 / np.maximum(
        inverse_epsilon_y_face,
        1e-12,
    )
    energy_x_face = epsilon_x_face * np.abs(ey_faces) ** 2
    energy_y_face = epsilon_y_face * np.abs(ex_faces) ** 2
    electric_energy_density = np.zeros(hz.shape, dtype=float)
    electric_energy_density[:-1, :] += 0.5 * energy_x_face
    electric_energy_density[1:, :] += 0.5 * energy_x_face
    electric_energy_density[:, :-1] += 0.5 * energy_y_face
    electric_energy_density[:, 1:] += 0.5 * energy_y_face

    epsilon_imag = np.maximum(np.imag(assembly.epsilon), 0.0)
    loss_x_face = (
        0.5 * (epsilon_imag[:-1, :] + epsilon_imag[1:, :])
        * np.abs(ey_faces) ** 2
    )
    loss_y_face = (
        0.5 * (epsilon_imag[:, :-1] + epsilon_imag[:, 1:])
        * np.abs(ex_faces) ** 2
    )
    electric_loss_density = np.zeros(hz.shape, dtype=float)
    electric_loss_density[:-1, :] += 0.5 * loss_x_face
    electric_loss_density[1:, :] += 0.5 * loss_x_face
    electric_loss_density[:, :-1] += 0.5 * loss_y_face
    electric_loss_density[:, 1:] += 0.5 * loss_y_face

    hz_x_faces = 0.5 * (hz[:-1, :] + hz[1:, :])
    hz_y_faces = 0.5 * (hz[:, :-1] + hz[:, 1:])
    sx_faces = 0.5 * np.real(
        ey_faces * np.conjugate(hz_x_faces)
    )
    sy_faces = -0.5 * np.real(
        ex_faces * np.conjugate(hz_y_faces)
    )
    return {
        "electric_xy": electric_xy,
        "electric_energy_density": electric_energy_density,
        "electric_loss_density": electric_loss_density,
        "ey_faces": ey_faces,
        "ex_faces": ex_faces,
        "sx_faces": sx_faces,
        "sy_faces": sy_faces,
    }


def _solve_reciprocal_port_fields(
    params: Any,
    assembly: VectorPMLAssembly,
    *,
    k_real: float,
    solver_config: CoupledCavitySolverConfig,
) -> tuple[dict[str, np.ndarray] | None, dict[str, Any]]:
    """Solve unit-inward-power reciprocal fields from both straight ports.

    A discrete fundamental TE lead mode is injected with an equivalent-current
    commutator source.  This launches one propagation direction without
    truncating the incident field at the source plane.  The solved incident
    amplitude is independently projected at a pre-PML monitor before the
    local QD field is normalized.
    """

    interface_kind = str(params.interface_kind)
    supported = {
        "through_cavity",
        "sidecoupled_unidirectional",
    }
    if interface_kind not in supported:
        return None, {
            "available": False,
            "interface_kind": interface_kind,
            "status": (
                "reciprocal emitter directionality requires two straight, "
                "uniform lead cross-sections; this geometry does not provide them"
            ),
        }

    n = len(assembly.x)
    dx = float(assembly.x[1] - assembly.x[0])
    dy = float(assembly.y[1] - assembly.y[0])
    pml_cells = int(
        solver_config.pml_cells(float(params.radius_clip), n)
    )
    source_inset = max(2, int(solver_config.flux_buffer_cells) + 1)
    monitor_inset = source_inset + 3
    left_source = pml_cells + source_inset
    right_source = n - 1 - pml_cells - source_inset
    left_monitor = pml_cells + monitor_inset
    right_monitor = n - 1 - pml_cells - monitor_inset
    if not (
        1 < left_source < left_monitor < right_monitor < right_source < n - 2
    ):
        return None, {
            "available": False,
            "interface_kind": interface_kind,
            "status": "the non-PML lead sections are too short for port injection",
        }

    left_uniformity = _lead_section_uniformity(
        assembly,
        indices=range(
            pml_cells + int(solver_config.flux_buffer_cells),
            left_monitor + 1,
        ),
        reference_index=left_source,
    )
    right_uniformity = _lead_section_uniformity(
        assembly,
        indices=range(
            right_monitor,
            n - pml_cells - int(solver_config.flux_buffer_cells),
        ),
        reference_index=right_source,
    )
    if not (
        left_uniformity["uniform"]
        and right_uniformity["uniform"]
    ):
        return None, {
            "available": False,
            "interface_kind": interface_kind,
            "left_lead_uniformity": left_uniformity,
            "right_lead_uniformity": right_uniformity,
            "status": (
                "reciprocal ports are unavailable because the source, "
                "monitor, and flux planes do not lie in translationally "
                "uniform lead sections"
            ),
        }

    left_mode = _fundamental_discrete_port_mode(
        epsilon_line=assembly.epsilon_real[left_source, :],
        guide_line=assembly.guide_env[left_source, :],
        k_real=k_real,
        dx=dx,
        dy=dy,
    )
    right_mode = _fundamental_discrete_port_mode(
        epsilon_line=assembly.epsilon_real[right_source, :],
        guide_line=assembly.guide_env[right_source, :],
        k_real=k_real,
        dx=dx,
        dy=dy,
    )
    if left_mode is None or right_mode is None:
        return None, {
            "available": False,
            "interface_kind": interface_kind,
            "status": "no propagating, guide-localized discrete port mode was found",
        }
    left_mode_count = int(left_mode["propagating_guided_mode_count"])
    right_mode_count = int(right_mode["propagating_guided_mode_count"])

    mass = diags(assembly.mass_diagonal, offsets=0, format="csc")
    system = (
        assembly.stiffness.tocsc() - float(k_real) ** 2 * mass
    )
    try:
        factor = splu(system, permc_spec="COLAMD")
    except RuntimeError as exc:
        return None, {
            "available": False,
            "interface_kind": interface_kind,
            "status": f"reciprocal port factorization failed: {exc}",
        }

    left_solution = _equivalent_current_port_excitation(
        assembly,
        factor=factor,
        system=system,
        source_index=left_source,
        profile=left_mode["profile"],
        beta=float(left_mode["beta"]),
        k_real=k_real,
        direction=1,
    )
    right_solution = _equivalent_current_port_excitation(
        assembly,
        factor=factor,
        system=system,
        source_index=right_source,
        profile=right_mode["profile"],
        beta=float(right_mode["beta"]),
        k_real=k_real,
        direction=-1,
    )

    left_projection = _project_port_amplitudes(
        assembly,
        hz=left_solution["hz"],
        electric_xy=left_solution["electric_xy"],
        plane_index=left_monitor,
        profile=left_mode["profile"],
        flux_beta=float(left_mode["flux_beta"]),
        k_real=k_real,
        vertical_energy_length=0.5 * float(params.slab_thickness),
    )
    right_projection = _project_port_amplitudes(
        assembly,
        hz=right_solution["hz"],
        electric_xy=right_solution["electric_xy"],
        plane_index=right_monitor,
        profile=right_mode["profile"],
        flux_beta=float(right_mode["flux_beta"]),
        k_real=k_real,
        vertical_energy_length=0.5 * float(params.slab_thickness),
    )
    vertical_energy_length = 0.5 * float(params.slab_thickness)
    left_incident_amplitude = complex(left_projection["forward_amplitude"])
    right_incident_amplitude = complex(right_projection["backward_amplitude"])
    left_incident_power = float(
        left_mode["unit_amplitude_power_2d"]
        * vertical_energy_length
        * abs(left_incident_amplitude) ** 2
    )
    right_incident_power = float(
        right_mode["unit_amplitude_power_2d"]
        * vertical_energy_length
        * abs(right_incident_amplitude) ** 2
    )
    if min(left_incident_power, right_incident_power) <= 1e-18:
        return None, {
            "available": False,
            "interface_kind": interface_kind,
            "status": (
                "the solved inward port amplitude was too small to normalize"
            ),
            "left_incident_power": left_incident_power,
            "right_incident_power": right_incident_power,
        }

    vertical_amplitude = _vertical_field_amplitude(params)
    left_local = _sample_complex_vector(
        left_solution["electric_xy"],
        assembly.x,
        assembly.y,
        float(params.qd_x),
        float(params.qd_y),
    )
    right_local = _sample_complex_vector(
        right_solution["electric_xy"],
        assembly.x,
        assembly.y,
        float(params.qd_x),
        float(params.qd_y),
    )
    left_local_3d = np.array(
        [left_local[0], left_local[1], 0.0j],
        dtype=np.complex128,
    )
    right_local_3d = np.array(
        [right_local[0], right_local[1], 0.0j],
        dtype=np.complex128,
    )
    left_local_3d *= vertical_amplitude / np.sqrt(left_incident_power)
    right_local_3d *= vertical_amplitude / np.sqrt(right_incident_power)

    left_reflection_fraction = float(
        abs(left_projection["backward_amplitude"]) ** 2
        / (abs(left_incident_amplitude) ** 2 + 1e-30)
    )
    right_reflection_fraction = float(
        abs(right_projection["forward_amplitude"]) ** 2
        / (abs(right_incident_amplitude) ** 2 + 1e-30)
    )
    left_normalized_inward_flux = float(
        left_projection["net_positive_x_power"]
        / left_incident_power
    )
    right_normalized_inward_flux = float(
        -right_projection["net_positive_x_power"]
        / right_incident_power
    )
    normalization_valid = bool(
        np.isfinite(left_normalized_inward_flux)
        and np.isfinite(right_normalized_inward_flux)
        and np.isfinite(left_reflection_fraction)
        and np.isfinite(right_reflection_fraction)
        and -0.05 <= left_normalized_inward_flux <= 1.05
        and -0.05 <= right_normalized_inward_flux <= 1.05
        and left_reflection_fraction <= 1.05
        and right_reflection_fraction <= 1.05
    )
    if not normalization_valid:
        return None, {
            "available": False,
            "interface_kind": interface_kind,
            "left_lead_uniformity": left_uniformity,
            "right_lead_uniformity": right_uniformity,
            "left_normalized_net_inward_flux": (
                left_normalized_inward_flux
            ),
            "right_normalized_net_inward_flux": (
                right_normalized_inward_flux
            ),
            "left_fundamental_reflected_power_fraction": (
                left_reflection_fraction
            ),
            "right_fundamental_reflected_power_fraction": (
                right_reflection_fraction
            ),
            "status": (
                "reciprocal port normalization failed passive net-flux "
                "bounds; directionality is unavailable"
            ),
        }
    report = {
        "available": True,
        "interface_kind": interface_kind,
        "method": "discrete_port_mode_equivalent_current_reciprocity",
        "normalization": "one inward pre-PML modal power unit",
        "left_propagating_guided_mode_count": left_mode_count,
        "right_propagating_guided_mode_count": right_mode_count,
        "directionality_scope": "fundamental_guided_te_mode_only",
        "left_lead_uniformity": left_uniformity,
        "right_lead_uniformity": right_uniformity,
        "emission_port_mapping": {
            "plus": "reciprocal excitation incident from the right port",
            "minus": "reciprocal excitation incident from the left port",
        },
        "left_excitation": {
            "source_index": left_source,
            "monitor_index": left_monitor,
            "beta": float(left_mode["beta"]),
            "effective_index": float(left_mode["beta"]) / k_real,
            "guide_confinement": float(left_mode["guide_confinement"]),
            "incident_amplitude": left_incident_amplitude,
            "incident_power_before_normalization": left_incident_power,
            "fundamental_reflected_power_fraction": (
                left_reflection_fraction
            ),
            "normalized_net_inward_flux": left_normalized_inward_flux,
        },
        "right_excitation": {
            "source_index": right_source,
            "monitor_index": right_monitor,
            "beta": float(right_mode["beta"]),
            "effective_index": float(right_mode["beta"]) / k_real,
            "guide_confinement": float(right_mode["guide_confinement"]),
            "incident_amplitude": right_incident_amplitude,
            "incident_power_before_normalization": right_incident_power,
            "fundamental_reflected_power_fraction": (
                right_reflection_fraction
            ),
            "normalized_net_inward_flux": right_normalized_inward_flux,
        },
        "status": (
            "left/right reciprocal fields solved independently and normalized "
            "by projected inward fundamental guided-mode power"
            + (
                "; higher guided modes exist and are outside this "
                "directionality channel"
                if max(left_mode_count, right_mode_count) > 1
                else ""
            )
        ),
    }
    # Reciprocity maps collection at an output port to illumination from that
    # same port in the time-reversed direction.
    return {
        "plus": right_local_3d,
        "minus": left_local_3d,
    }, report


def _lead_section_uniformity(
    assembly: VectorPMLAssembly,
    *,
    indices: Any,
    reference_index: int,
) -> dict[str, Any]:
    """Check that several x-slices share one discrete lead cross-section."""

    selected_indices = tuple(int(index) for index in indices)
    if not selected_indices:
        return {
            "uniform": False,
            "indices": (),
            "status": "no lead slices were supplied",
        }
    epsilon_reference = assembly.epsilon_real[reference_index, :]
    guide_reference = assembly.guide_env[reference_index, :]
    epsilon_scale = max(
        float(np.max(np.abs(epsilon_reference))),
        1e-30,
    )
    epsilon_deviation = max(
        float(
            np.max(
                np.abs(
                    assembly.epsilon_real[index, :]
                    - epsilon_reference
                )
            )
        )
        / epsilon_scale
        for index in selected_indices
    )
    guide_deviation = max(
        float(
            np.max(
                np.abs(
                    assembly.guide_env[index, :]
                    - guide_reference
                )
            )
        )
        for index in selected_indices
    )
    uniform = bool(
        epsilon_deviation <= 1e-10
        and guide_deviation <= 1e-10
    )
    return {
        "uniform": uniform,
        "indices": selected_indices,
        "reference_index": int(reference_index),
        "epsilon_relative_deviation": epsilon_deviation,
        "guide_absolute_deviation": guide_deviation,
        "status": (
            "uniform discrete lead cross-section"
            if uniform
            else "cross-section varies across the requested lead planes"
        ),
    }


def _fundamental_discrete_port_mode(
    *,
    epsilon_line: np.ndarray,
    guide_line: np.ndarray,
    k_real: float,
    dx: float,
    dy: float,
) -> dict[str, Any] | None:
    """Return the fundamental and catalog all bound TE modes of a lead slice."""

    epsilon_full = np.asarray(epsilon_line, dtype=float)
    guide_full = np.asarray(guide_line, dtype=float)
    inverse_epsilon_full = 1.0 / np.maximum(epsilon_full, 1e-12)
    inverse_epsilon = inverse_epsilon_full[1:-1]
    count = len(inverse_epsilon)
    transverse = np.zeros((count, count), dtype=float)
    for index in range(count):
        full_index = index + 1
        minus_face = 0.5 * (
            inverse_epsilon_full[full_index]
            + inverse_epsilon_full[full_index - 1]
        )
        plus_face = 0.5 * (
            inverse_epsilon_full[full_index]
            + inverse_epsilon_full[full_index + 1]
        )
        transverse[index, index] = (minus_face + plus_face) / dy**2
        if index > 0:
            transverse[index, index - 1] = -minus_face / dy**2
        if index < count - 1:
            transverse[index, index + 1] = -plus_face / dy**2
    propagation_operator = (
        float(k_real) ** 2 * np.eye(count) - transverse
    )
    propagation_mass = np.diag(inverse_epsilon)
    eigenvalues, eigenvectors = eigh(
        propagation_operator,
        propagation_mass,
        check_finite=True,
    )
    discrete_limit = 4.0 / dx**2
    allowed = np.flatnonzero(
        (eigenvalues > 1e-10)
        & (eigenvalues < discrete_limit * (1.0 - 1e-10))
    )
    if allowed.size == 0:
        return None
    guided_candidates: list[tuple[int, float]] = []
    cladding_longitudinal_threshold = (
        float(k_real) ** 2
        * max(float(np.min(epsilon_full)), 1e-12)
    )
    for candidate_index in allowed:
        candidate_longitudinal = float(eigenvalues[int(candidate_index)])
        # The eigenvalue is the longitudinal eigenvalue of the discrete
        # x-stencil, not beta**2. Compare it directly with the matching
        # discrete cladding light line; an arcsin-mapped beta compared with a
        # continuum light line misclassifies modes close to cutoff.
        if candidate_longitudinal <= (
            cladding_longitudinal_threshold * (1.0 + 1e-3)
        ):
            continue
        candidate_profile = eigenvectors[:, int(candidate_index)]
        candidate_weight = np.abs(candidate_profile) ** 2
        candidate_confinement = float(
            np.sum(
                candidate_weight
                * np.clip(guide_full[1:-1], 0.0, 1.0)
            )
            / (np.sum(candidate_weight) + 1e-30)
        )
        if candidate_confinement >= 0.08:
            guided_candidates.append(
                (int(candidate_index), candidate_confinement)
            )
    if not guided_candidates:
        return None
    guided_modes: list[dict[str, Any]] = []
    for mode_index, guide_confinement in guided_candidates:
        longitudinal_eigenvalue = float(eigenvalues[mode_index])
        profile = np.asarray(
            eigenvectors[:, mode_index],
            dtype=np.complex128,
        )
        peak_index = int(np.argmax(np.abs(profile)))
        profile *= np.exp(-1j * np.angle(profile[peak_index]))
        beta = float(
            2.0
            / dx
            * np.arcsin(0.5 * dx * np.sqrt(longitudinal_eigenvalue))
        )
        flux_beta = float(np.sin(beta * dx) / dx)
        y_weight = np.abs(profile) ** 2
        unit_amplitude_power = float(
            0.5
            * flux_beta
            / max(float(k_real), 1e-30)
            * np.sum(y_weight * inverse_epsilon)
            * dy
        )
        guided_modes.append(
            {
                "mode_index": int(mode_index),
                "profile": profile,
                "beta": beta,
                "flux_beta": flux_beta,
                "longitudinal_eigenvalue": longitudinal_eigenvalue,
                "guide_confinement": float(guide_confinement),
                "unit_amplitude_power_2d": unit_amplitude_power,
            }
        )
    fundamental = max(
        guided_modes,
        key=lambda mode: float(mode["longitudinal_eigenvalue"]),
    )
    return {
        **fundamental,
        "propagating_guided_mode_count": len(guided_modes),
        "guided_modes": tuple(guided_modes),
    }


def _equivalent_current_port_excitation(
    assembly: VectorPMLAssembly,
    *,
    factor: Any,
    system: Any,
    source_index: int,
    profile: np.ndarray,
    beta: float,
    k_real: float,
    direction: int,
) -> dict[str, np.ndarray]:
    """Launch one discrete port direction using ``[A, mask] H_inc``."""

    interior_x = assembly.x[1:-1]
    source_x = float(assembly.x[source_index])
    incident = (
        np.exp(1j * int(direction) * beta * (interior_x - source_x))[:, None]
        * np.asarray(profile, dtype=np.complex128)[None, :]
    )
    if direction > 0:
        mask_x = interior_x >= source_x
    else:
        mask_x = interior_x <= source_x
    mask = np.broadcast_to(mask_x[:, None], incident.shape).ravel()
    incident_vector = incident.ravel()
    rhs = (
        system @ (mask * incident_vector)
        - mask * (system @ incident_vector)
    )
    solved = factor.solve(np.asarray(rhs, dtype=np.complex128))
    n = len(assembly.x)
    hz = np.zeros((n, n), dtype=np.complex128)
    hz[1:-1, 1:-1] = solved.reshape((n - 2, n - 2))
    electric_xy = _electric_from_hz(
        assembly,
        hz=hz,
        k_value=complex(k_real),
    )
    return {"hz": hz, "electric_xy": electric_xy}


def _electric_from_hz(
    assembly: VectorPMLAssembly,
    *,
    hz: np.ndarray,
    k_value: complex,
) -> np.ndarray:
    """Return the node-interpolated view of native staggered TE fields."""

    return _te_staggered_field_data(
        assembly,
        hz=hz,
        k_value=k_value,
    )["electric_xy"]


def _project_port_amplitudes(
    assembly: VectorPMLAssembly,
    *,
    hz: np.ndarray,
    electric_xy: np.ndarray,
    plane_index: int,
    profile: np.ndarray,
    flux_beta: float,
    k_real: float,
    vertical_energy_length: float,
) -> dict[str, complex | float]:
    """Separate forward/backward amplitudes at a uniform pre-PML plane."""

    y = assembly.y[1:-1]
    epsilon = assembly.epsilon_real[plane_index, 1:-1]
    inverse_epsilon = 1.0 / np.maximum(epsilon, 1e-12)
    profile = np.asarray(profile, dtype=np.complex128)
    hz_line = hz[plane_index, 1:-1]
    ey_line = electric_xy[plane_index, 1:-1, 1]
    norm = float(
        np.trapezoid(
            inverse_epsilon * np.abs(profile) ** 2,
            y,
        )
    )
    h_coefficient = complex(
        np.trapezoid(
            inverse_epsilon * np.conjugate(profile) * hz_line,
            y,
        )
        / (norm + 1e-30)
    )
    difference_profile = (
        max(float(k_real), 1e-30)
        * epsilon
        * ey_line
        / max(float(flux_beta), 1e-30)
    )
    difference_coefficient = complex(
        np.trapezoid(
            inverse_epsilon
            * np.conjugate(profile)
            * difference_profile,
            y,
        )
        / (norm + 1e-30)
    )
    forward = 0.5 * (h_coefficient + difference_coefficient)
    backward = 0.5 * (h_coefficient - difference_coefficient)
    net_positive_x_power = float(
        np.trapezoid(
            0.5 * np.real(ey_line * np.conjugate(hz_line)),
            y,
        )
        * vertical_energy_length
    )
    return {
        "forward_amplitude": forward,
        "backward_amplitude": backward,
        "net_positive_x_power": net_positive_x_power,
    }


def _pre_pml_flux_report(
    params: Any,
    assembly: VectorPMLAssembly,
    *,
    hz: np.ndarray,
    electric_xy: np.ndarray,
    sx_faces: np.ndarray,
    sy_faces: np.ndarray,
    electric_loss_density: np.ndarray,
    energy_density: np.ndarray,
    physical_energy_non_pml: float,
    k_real: float,
    solver_config: CoupledCavitySolverConfig,
) -> dict[str, Any]:
    dx = float(assembly.x[1] - assembly.x[0])
    dy = float(assembly.y[1] - assembly.y[0])
    pml_cells = int(
        solver_config.pml_cells(
            float(params.radius_clip),
            len(assembly.x),
        )
    )
    offset = max(1, int(solver_config.flux_buffer_cells))
    left = min(pml_cells + offset, len(assembly.x) // 2 - 1)
    right = len(assembly.x) - 1 - left
    bottom = min(pml_cells + offset, len(assembly.y) // 2 - 1)
    top = len(assembly.y) - 1 - bottom

    vertical_energy_length = 0.5 * float(params.slab_thickness)
    left_face = left - 1
    right_face = right
    bottom_face = bottom - 1
    top_face = top
    outward_left_signed = float(
        np.trapezoid(
            -sx_faces[left_face, :],
            assembly.y,
        )
        * vertical_energy_length
    )
    outward_right_signed = float(
        np.trapezoid(
            sx_faces[right_face, :],
            assembly.y,
        )
        * vertical_energy_length
    )
    outward_top_signed = float(
        np.trapezoid(
            sy_faces[:, top_face],
            assembly.x,
        )
        * vertical_energy_length
    )
    outward_bottom_signed = float(
        np.trapezoid(
            -sy_faces[:, bottom_face],
            assembly.x,
        )
        * vertical_energy_length
    )
    surface_power_signed = (
        outward_left_signed
        + outward_right_signed
        + outward_top_signed
        + outward_bottom_signed
    )
    surface_power = max(surface_power_signed, 0.0)

    port_minus_unscaled = 0.0
    port_plus_unscaled = 0.0
    fundamental_minus_unscaled = 0.0
    fundamental_plus_unscaled = 0.0
    port_projection_status = (
        "no validated uniform modal port pair; all surface power is assigned "
        "to radiation/unprojected channels"
    )
    left_mode_count = right_mode_count = 0
    straight_interface = str(params.interface_kind) in {
        "through_cavity",
        "sidecoupled_unidirectional",
    }
    left_uniformity = _lead_section_uniformity(
        assembly,
        indices=range(left, min(left + 4, right + 1)),
        reference_index=left,
    )
    right_uniformity = _lead_section_uniformity(
        assembly,
        indices=range(max(left, right - 3), right + 1),
        reference_index=right,
    )
    uniform_port_sections = bool(
        left_uniformity["uniform"]
        and right_uniformity["uniform"]
    )
    if straight_interface and uniform_port_sections:
        left_mode = _fundamental_discrete_port_mode(
            epsilon_line=assembly.epsilon_real[left, :],
            guide_line=assembly.guide_env[left, :],
            k_real=k_real,
            dx=dx,
            dy=dy,
        )
        right_mode = _fundamental_discrete_port_mode(
            epsilon_line=assembly.epsilon_real[right, :],
            guide_line=assembly.guide_env[right, :],
            k_real=k_real,
            dx=dx,
            dy=dy,
        )
        if left_mode is not None:
            left_mode_count = int(
                left_mode["propagating_guided_mode_count"]
            )
            for guided_mode in left_mode.get(
                "guided_modes",
                (left_mode,),
            ):
                left_projection = _project_port_amplitudes(
                    assembly,
                    hz=hz,
                    electric_xy=electric_xy,
                    plane_index=left,
                    profile=guided_mode["profile"],
                    flux_beta=float(guided_mode["flux_beta"]),
                    k_real=k_real,
                    vertical_energy_length=vertical_energy_length,
                )
                mode_power = float(
                    guided_mode["unit_amplitude_power_2d"]
                    * vertical_energy_length
                    * abs(left_projection["backward_amplitude"]) ** 2
                )
                port_minus_unscaled += mode_power
                if int(guided_mode["mode_index"]) == int(
                    left_mode["mode_index"]
                ):
                    fundamental_minus_unscaled = mode_power
        if right_mode is not None:
            right_mode_count = int(
                right_mode["propagating_guided_mode_count"]
            )
            for guided_mode in right_mode.get(
                "guided_modes",
                (right_mode,),
            ):
                right_projection = _project_port_amplitudes(
                    assembly,
                    hz=hz,
                    electric_xy=electric_xy,
                    plane_index=right,
                    profile=guided_mode["profile"],
                    flux_beta=float(guided_mode["flux_beta"]),
                    k_real=k_real,
                    vertical_energy_length=vertical_energy_length,
                )
                mode_power = float(
                    guided_mode["unit_amplitude_power_2d"]
                    * vertical_energy_length
                    * abs(right_projection["forward_amplitude"]) ** 2
                )
                port_plus_unscaled += mode_power
                if int(guided_mode["mode_index"]) == int(
                    right_mode["mode_index"]
                ):
                    fundamental_plus_unscaled = mode_power
        if left_mode is not None or right_mode is not None:
            port_projection_status = (
                "outgoing powers summed over every detected bound TE lead mode "
                "by discrete modal projection; the fundamental pair is also "
                "reported separately"
            )
    elif straight_interface:
        port_projection_status = (
            "invalid: the pre-PML modal planes are not inside "
            "translationally uniform lead sections"
        )

    projected_total = port_minus_unscaled + port_plus_unscaled
    projection_excess_fraction = (
        max(projected_total - surface_power, 0.0)
        / max(surface_power, projected_total, 1e-30)
    )
    modal_port_partition_available = bool(
        straight_interface
        and uniform_port_sections
        and left_mode_count > 0
        and right_mode_count > 0
    )
    projection_valid = bool(
        modal_port_partition_available
        and surface_power > 1e-30
        and projection_excess_fraction <= 0.02
    )
    if projection_valid:
        port_minus = port_minus_unscaled
        port_plus = port_plus_unscaled
        fundamental_minus = fundamental_minus_unscaled
        fundamental_plus = fundamental_plus_unscaled
        higher_order_minus = max(port_minus - fundamental_minus, 0.0)
        higher_order_plus = max(port_plus - fundamental_plus, 0.0)
        radiation = max(surface_power - port_minus - port_plus, 0.0)
    else:
        # Do not force a plausible partial-Q closure by renormalizing an
        # inconsistent modal projection. Keep the unscaled diagnostics above,
        # but make channel-resolved publication explicitly unavailable.
        port_minus = port_plus = float("nan")
        fundamental_minus = fundamental_plus = float("nan")
        higher_order_minus = higher_order_plus = float("nan")
        radiation = float("nan")
        if not modal_port_partition_available:
            port_projection_status += (
                "; channel-resolved waveguide/radiation partial Q is unavailable"
            )
        elif surface_power <= 1e-30:
            port_projection_status = (
                "invalid: signed closed-surface outward power is nonpositive; "
                "channel-resolved partial Q is unavailable"
            )
        else:
            port_projection_status = (
                "invalid: projected guided-mode power exceeds signed "
                "closed-surface power by more than 2%; channel-resolved "
                "partial Q is unavailable"
            )

    physical_box = np.zeros_like(assembly.pml_mask, dtype=bool)
    physical_box[left : right + 1, bottom : top + 1] = True
    stored_energy_box = float(
        np.sum(np.asarray(energy_density, dtype=float) * physical_box)
        * dx
        * dy
        * vertical_energy_length
    )
    absorbed = float(
        0.5
        * max(k_real, 0.0)
        * np.sum(
            electric_loss_density * physical_box
        )
        * dx
        * dy
        * vertical_energy_length
    )
    raw_total = surface_power + absorbed
    q_flux_raw = (
        float(k_real * stored_energy_box / raw_total)
        if raw_total > 1e-30 and stored_energy_box > 0.0
        else float("inf")
    )
    return {
        "power_port_plus_raw": port_plus,
        "power_port_minus_raw": port_minus,
        "power_port_plus_fundamental_raw": fundamental_plus,
        "power_port_minus_fundamental_raw": fundamental_minus,
        "power_port_plus_higher_order_raw": higher_order_plus,
        "power_port_minus_higher_order_raw": higher_order_minus,
        "power_radiation_raw": radiation,
        "power_absorption_raw": absorbed,
        "power_total_raw": raw_total,
        "stored_energy_physical": stored_energy_box,
        "stored_energy_non_pml": float(physical_energy_non_pml),
        "stored_energy_surface_status": (
            "energy integrated inside the same closed pre-PML flux surface"
        ),
        "q_loaded_flux_raw": q_flux_raw,
        "measurement_left_index": float(left),
        "measurement_right_index": float(right),
        "measurement_bottom_index": float(bottom),
        "measurement_top_index": float(top),
        "flux_discretization": "native_staggered_finite_volume_faces",
        "port_power_method": "discrete_all_bound_guided_mode_projection",
        "port_projection_status": port_projection_status,
        "left_flux_plane_uniformity": left_uniformity,
        "right_flux_plane_uniformity": right_uniformity,
        "partial_q_partition_available": projection_valid,
        "modal_port_partition_available": (
            modal_port_partition_available
        ),
        "port_projection_excess_tolerance_fraction": 0.02,
        "port_projection_excess_fraction": float(
            projection_excess_fraction
        ),
        "port_minus_power_unscaled": port_minus_unscaled,
        "port_plus_power_unscaled": port_plus_unscaled,
        "port_minus_fundamental_power_unscaled": (
            fundamental_minus_unscaled
        ),
        "port_plus_fundamental_power_unscaled": (
            fundamental_plus_unscaled
        ),
        "port_projection_scale": 1.0,
        "left_propagating_guided_mode_count": left_mode_count,
        "right_propagating_guided_mode_count": right_mode_count,
        "surface_outward_power_raw": float(surface_power_signed),
        "surface_outward_power_nonnegative": float(surface_power),
        "surface_left_outward_power_raw": outward_left_signed,
        "surface_right_outward_power_raw": outward_right_signed,
        "surface_top_outward_power_raw": outward_top_signed,
        "surface_bottom_outward_power_raw": outward_bottom_signed,
    }


def _field_quality_report(
    params: Any,
    *,
    complex_k: complex,
    flux: dict[str, Any],
) -> dict[str, Any]:
    k_real = float(np.real(complex_k))
    k_imag = float(np.imag(complex_k))
    q_complex = (
        k_real / (-2.0 * k_imag)
        if k_real > 0.0 and k_imag < 0.0
        else float("inf")
    )
    partition_available = bool(
        flux.get("partial_q_partition_available", True)
    )
    raw_power_total = max(
        float(flux.get("power_total_raw", 0.0)),
        0.0,
    )
    absorption_power = max(
        float(flux.get("power_absorption_raw", 0.0)),
        0.0,
    )
    residual_or_unprojected_power = max(
        float(
            flux.get(
                "surface_outward_power_nonnegative",
                flux.get("surface_outward_power_raw", 0.0),
            )
        ),
        0.0,
    )
    absorption_fraction = (
        absorption_power / raw_power_total
        if raw_power_total > 1e-30
        else 0.0
    )
    residual_or_unprojected_fraction = (
        residual_or_unprojected_power / raw_power_total
        if raw_power_total > 1e-30
        else 0.0
    )
    if partition_available:
        plus_fraction = (
            max(float(flux["power_port_plus_raw"]), 0.0)
            / raw_power_total
            if raw_power_total > 1e-30
            else 0.0
        )
        minus_fraction = (
            max(float(flux["power_port_minus_raw"]), 0.0)
            / raw_power_total
            if raw_power_total > 1e-30
            else 0.0
        )
        radiation_fraction = (
            max(float(flux["power_radiation_raw"]), 0.0)
            / raw_power_total
            if raw_power_total > 1e-30
            else 0.0
        )
        fundamental_plus_fraction = (
            max(
                float(
                    flux.get(
                        "power_port_plus_fundamental_raw",
                        0.0,
                    )
                ),
                0.0,
            )
            / raw_power_total
            if raw_power_total > 1e-30
            else 0.0
        )
        fundamental_minus_fraction = (
            max(
                float(
                    flux.get(
                        "power_port_minus_fundamental_raw",
                        0.0,
                    )
                ),
                0.0,
            )
            / raw_power_total
            if raw_power_total > 1e-30
            else 0.0
        )
    else:
        plus_fraction = minus_fraction = float("nan")
        radiation_fraction = float("nan")
        fundamental_plus_fraction = float("nan")
        fundamental_minus_fraction = float("nan")
    external_fraction = plus_fraction + minus_fraction
    fundamental_external_fraction = (
        fundamental_plus_fraction + fundamental_minus_fraction
    )
    higher_order_external_fraction = (
        max(
            external_fraction - fundamental_external_fraction,
            0.0,
        )
        if partition_available
        else float("nan")
    )
    intrinsic_fraction = (
        radiation_fraction + absorption_fraction
        if partition_available
        else float("nan")
    )

    def partial_q(fraction: float) -> float:
        if not np.isfinite(fraction):
            return float("nan")
        if not np.isfinite(q_complex) or fraction <= 0.0:
            return float("inf")
        return float(q_complex / fraction)

    q_port_plus = partial_q(plus_fraction)
    q_port_minus = partial_q(minus_fraction)
    q_external = partial_q(external_fraction)
    q_external_fundamental = partial_q(
        fundamental_external_fraction
    )
    q_external_higher_order = partial_q(
        higher_order_external_fraction
    )
    q_radiation = partial_q(radiation_fraction)
    q_absorption = partial_q(absorption_fraction)
    q_residual_or_unprojected = partial_q(
        residual_or_unprojected_fraction
    )
    q_intrinsic = partial_q(intrinsic_fraction)
    q_loaded_flux = float(flux["q_loaded_flux_raw"])
    flux_q_disagreement = (
        abs(q_loaded_flux - q_complex) / q_complex
        if np.isfinite(q_loaded_flux)
        and np.isfinite(q_complex)
        and q_complex > 0.0
        else float("inf")
    )
    frequency_ghz = (
        299_792.458 / (2.0 * np.pi / max(k_real, 1e-30))
    )
    return {
        "model_level": "complex_frequency_q_with_pre_pml_flux_partition",
        "field_derived": True,
        "partial_q_partition_available": partition_available,
        "complex_k": complex_k,
        "passive_root": bool(k_real > 0.0 and k_imag < 0.0),
        "q_loaded": q_complex,
        "q_loaded_complex_frequency": q_complex,
        "q_loaded_flux_raw": q_loaded_flux,
        "q_radiation": q_radiation,
        "q_absorption": q_absorption,
        "q_scattering": float("inf"),
        "q_intrinsic": q_intrinsic,
        "q_external": q_external,
        "q_port_plus": q_port_plus,
        "q_port_minus": q_port_minus,
        "external_channel_scope": "all_detected_bound_guided_te_modes",
        "directionality_channel_scope": (
            "fundamental_guided_te_mode_pair_only"
        ),
        "port_plus_loss_fraction": plus_fraction,
        "port_minus_loss_fraction": minus_fraction,
        "fundamental_port_plus_loss_fraction": (
            fundamental_plus_fraction
        ),
        "fundamental_port_minus_loss_fraction": (
            fundamental_minus_fraction
        ),
        "fundamental_external_loss_fraction": (
            fundamental_external_fraction
        ),
        "higher_order_external_loss_fraction": (
            higher_order_external_fraction
        ),
        "radiation_loss_fraction": radiation_fraction,
        "radiation_or_unprojected_loss_fraction": (
            residual_or_unprojected_fraction
        ),
        "q_radiation_or_unprojected": (
            q_residual_or_unprojected
        ),
        "absorption_loss_fraction": absorption_fraction,
        "waveguide_extraction_fraction": external_fraction,
        "fundamental_waveguide_extraction_fraction": (
            fundamental_external_fraction
        ),
        "higher_order_waveguide_extraction_fraction": (
            higher_order_external_fraction
        ),
        "q_external_fundamental": q_external_fundamental,
        "q_external_higher_order": q_external_higher_order,
        "cavity_port_directionality": (
            (plus_fraction - minus_fraction) / external_fraction
            if np.isfinite(external_fraction)
            and external_fraction > 1e-12
            else float("nan")
        ),
        "cavity_fundamental_port_directionality": (
            (
                fundamental_plus_fraction
                - fundamental_minus_fraction
            )
            / fundamental_external_fraction
            if np.isfinite(fundamental_external_fraction)
            and fundamental_external_fraction > 1e-12
            else float("nan")
        ),
        "inverse_q_closure_error": (
            float(
                abs(
                    _inverse_q(q_complex)
                    - _inverse_q(q_external)
                    - _inverse_q(q_radiation)
                    - _inverse_q(q_absorption)
                )
            )
            if partition_available
            else float("nan")
        ),
        "raw_flux_q_disagreement_fraction": float(flux_q_disagreement),
        "kappa_loaded_ghz": (
            frequency_ghz / q_complex
            if np.isfinite(q_complex) and q_complex > 0.0
            else 0.0
        ),
        "kappa_intrinsic_ghz": (
            frequency_ghz / q_intrinsic
            if np.isfinite(q_intrinsic) and q_intrinsic > 0.0
            else 0.0
        ),
        "kappa_external_ghz": (
            frequency_ghz / q_external
            if np.isfinite(q_external) and q_external > 0.0
            else 0.0
        ),
        "roughness_status": (
            "roughness is not explicitly meshed in the vector backend; "
            "Q_scattering is therefore infinite rather than calibrated"
        ),
        "flux_partition_status": (
            (
                "partial Q values partition the complex-frequency loss rate "
                "by all detected bound guided TE modes projected at the "
                "pre-PML ports, material absorption, and residual radiation/"
                "unprojected power; the fundamental pair is reported "
                "separately for the reciprocal directionality channel, raw "
                "flux-Q disagreement is reported independently, and inverse-Q "
                "closure is a bookkeeping identity"
            )
            if partition_available
            else (
                "channel-resolved waveguide/radiation partial Q is "
                "unavailable; only pole Q, raw flux Q, material absorption, "
                "and combined radiation-or-unprojected surface loss are "
                "reported"
            )
        ),
        **flux,
    }


def _pml_stretch(
    size: int,
    cells: int,
    strength: float,
    order: int,
) -> np.ndarray:
    stretch = np.ones(size, dtype=np.complex128)
    for index in range(size):
        depth = max(
            cells - index,
            index - (size - 1 - cells),
            0,
        )
        if depth > 0:
            normalized = depth / cells
            stretch[index] = (
                1.0 + 1j * strength * normalized**order
            )
    return stretch


def _passive_square_roots(values: np.ndarray) -> np.ndarray:
    """Choose the positive-real square-root branch without altering eigenvalues.

    Passivity is validated by the caller from ``Im(k) < 0``.  Conjugating an
    active root would no longer square to the computed eigenvalue and would
    therefore hide a sign or PML failure.
    """

    roots = np.sqrt(np.asarray(values, dtype=np.complex128))
    roots = np.where(np.real(roots) < 0.0, -roots, roots)
    return roots


def _fix_global_phase(field_value: np.ndarray) -> np.ndarray:
    peak_index = np.unravel_index(
        int(np.argmax(np.abs(field_value))),
        field_value.shape,
    )
    phase = np.angle(field_value[peak_index])
    rotated = field_value * np.exp(-1j * phase)
    if np.real(rotated[peak_index]) < 0.0:
        rotated = -rotated
    return rotated


def _sample_complex_vector(
    values: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    sample_x: float,
    sample_y: float,
) -> np.ndarray:
    sample_x = float(np.clip(sample_x, x[0], x[-1]))
    sample_y = float(np.clip(sample_y, y[0], y[-1]))
    ix_hi = int(np.clip(np.searchsorted(x, sample_x), 1, len(x) - 1))
    iy_hi = int(np.clip(np.searchsorted(y, sample_y), 1, len(y) - 1))
    ix_lo = ix_hi - 1
    iy_lo = iy_hi - 1
    tx = float((sample_x - x[ix_lo]) / (x[ix_hi] - x[ix_lo]))
    ty = float((sample_y - y[iy_lo]) / (y[iy_hi] - y[iy_lo]))
    return (
        (1.0 - tx) * (1.0 - ty) * values[ix_lo, iy_lo]
        + tx * (1.0 - ty) * values[ix_hi, iy_lo]
        + (1.0 - tx) * ty * values[ix_lo, iy_hi]
        + tx * ty * values[ix_hi, iy_hi]
    )


def _vertical_field_amplitude(params: Any) -> float:
    half_thickness = 0.5 * float(params.slab_thickness)
    qd_z = float(params.qd_z)
    if abs(qd_z) > half_thickness:
        return 0.0
    return float(
        np.cos(
            0.5 * np.pi * qd_z / max(half_thickness, 1e-12)
        )
    )


def _inverse_q(value: float) -> float:
    return 0.0 if np.isinf(value) else 1.0 / max(float(value), 1e-300)

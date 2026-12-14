"""Reduced scalar mode solver for cavity/waveguide geometries.

This module computes numerical modes of a 2D effective scalar operator. It is a
useful geometry-sensitive mode explorer, not a full-vector Maxwell eigenmode
solver.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import eigsh

from shared_wave import ComplexField2D, Grid2D

from .config import DomainParams, QDSource
from .geometry import cavity_mask, interface_fields, make_grid
from .kernels.poly_robin import PolyharmonicRobinKernel


@dataclass
class ModeSolveResult:
    modes: list[ComplexField2D]
    eigenvalues: np.ndarray
    model_level: str = "reduced_photonic_reference"
    physical_status: str = "reduced scalar eigenmode model; not full-vector Maxwell"


def effective_index_profile(grid: Grid2D, params: DomainParams) -> np.ndarray:
    cavity = cavity_mask(grid.X, grid.Y, params).astype(float)
    ifields = interface_fields(grid.X, grid.Y, params)
    waveguide = np.clip(ifields["waveguide_env"], 0.0, 1.0)
    interface = np.clip(ifields["interface_env"], 0.0, 1.0)
    n_background = 1.0
    n_cavity = 2.1
    n_guide = 2.0
    n_interface = 1.8
    profile = n_background + (n_cavity - n_background) * cavity
    profile = np.maximum(profile, n_background + (n_guide - n_background) * waveguide)
    profile = np.maximum(profile, n_background + (n_interface - n_background) * interface)
    return profile


def solve_scalar_modes(
    params: DomainParams,
    num_modes: int = 4,
    grid_n: int | None = None,
) -> ModeSolveResult:
    """Solve a reduced scalar eigenproblem for the current photonic geometry.

    The operator is roughly ``nabla_perp^2 + k^2 n_eff(x, y)^2`` with Dirichlet
    boundaries. The largest algebraic eigenvalues are displayed as guided or
    cavity-confined candidate modes.
    """
    n = int(grid_n or min(params.grid_n, 96))
    n = max(12, n)
    xs, ys, _ = make_grid(n, params.radius_clip)
    X, Y = np.meshgrid(xs, ys)
    grid = Grid2D(
        x=xs,
        y=ys,
        X=X,
        Y=Y,
        dx=float(xs[1] - xs[0]),
        dy=float(ys[1] - ys[0]),
        units=params.unit_system.units,
    )

    n_eff = effective_index_profile(grid, params)
    laplacian = _dirichlet_laplacian_2d(n, grid.dx, grid.dy)
    potential = diags((params.k * n_eff.ravel()) ** 2, offsets=0, format="csr")
    operator = laplacian + potential

    mode_count = max(1, min(int(num_modes), n * n - 2))
    eigenvalues, eigenvectors = eigsh(operator, k=mode_count, which="LA")
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    modes = []
    for idx in range(mode_count):
        psi = eigenvectors[:, idx].reshape((n, n)).astype(np.complex128)
        psi = _normalize_mode(psi, grid.dx, grid.dy)
        beta_eff = float(np.sqrt(max(eigenvalues[idx], 0.0)))
        modes.append(
            ComplexField2D(
                grid=grid,
                psi=psi,
                metadata={
                    "mode_index": idx,
                    "beta_squared": float(eigenvalues[idx]),
                    "beta_eff": beta_eff,
                    "model_level": "reduced_photonic_reference",
                    "kernel_kind": "scalar_mode_solver",
                    "physical_status": "reduced scalar eigenmode model; not full-vector Maxwell",
                    "effective_index": n_eff,
                    "params": params.__dict__,
                },
            )
        )

    return ModeSolveResult(modes=modes, eigenvalues=eigenvalues)


def solve_poly_robin_modes(
    params: DomainParams,
    source: QDSource | None = None,
    num_modes: int = 4,
    grid_n: int | None = None,
) -> ModeSolveResult:
    """Solve reduced cavity/waveguide modes on the polyharmonic Robin domain.

    The transverse operator is the same masked Robin finite-volume operator
    used by the forced Poly Robin response. Its lowest Robin-domain modes are
    then interpreted with an effective-index longitudinal propagation estimate.
    """
    source = source or QDSource()
    n = int(grid_n or min(params.grid_n, 72))
    n = max(12, n)
    xs, ys, _ = make_grid(n, params.radius_clip)
    X, Y = np.meshgrid(xs, ys)
    grid = Grid2D(
        x=xs,
        y=ys,
        X=X,
        Y=Y,
        dx=float(xs[1] - xs[0]),
        dy=float(ys[1] - ys[0]),
        units=params.unit_system.units,
    )
    ifields = interface_fields(grid.X, grid.Y, params)
    mask = PolyharmonicRobinKernel._design_domain_mask(grid.X, grid.Y, params, ifields)
    if str(getattr(params, "poly_solver_kind", "analytic_arc")) == "analytic_arc":
        return _solve_poly_robin_analytic_arc_modes(params, source, grid, ifields, mask, num_modes)

    h = 0.5 * (abs(grid.dx) + abs(grid.dy))
    robin_operator = PolyharmonicRobinKernel._build_robin_operator(
        mask,
        h,
        params.robin_alpha,
        params.robin_beta,
    )
    unknowns = int(robin_operator.rows.size)
    if unknowns < 3:
        return ModeSolveResult(
            modes=[],
            eigenvalues=np.array([], dtype=float),
            model_level="reduced_photonic_reference",
            physical_status="polyharmonic Robin domain has too few unknowns for mode solving",
        )

    mode_count = max(1, min(int(num_modes), unknowns - 2))
    eigenvalues, eigenvectors = eigsh(robin_operator.matrix, k=mode_count, which="SM")
    order = np.argsort(eigenvalues)
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    n_eff = effective_index_profile(grid, params)
    qd_env = np.exp(-((grid.X - source.x) ** 2 + (grid.Y - source.y) ** 2) / max(source.size, 1e-9) ** 2)
    cavity = cavity_mask(grid.X, grid.Y, params).astype(float)
    waveguide = np.clip(ifields["waveguide_env"], 0.0, 1.0)
    interface = np.clip(ifields["interface_env"], 0.0, 1.0)

    modes: list[ComplexField2D] = []
    for idx in range(mode_count):
        envelope = np.zeros(grid.shape, dtype=float)
        envelope[robin_operator.rows, robin_operator.cols] = np.real(eigenvectors[:, idx])
        max_idx = np.unravel_index(int(np.argmax(np.abs(envelope))), envelope.shape)
        if envelope[max_idx] < 0.0:
            envelope *= -1.0
        channels = PolyharmonicRobinKernel.channel_maps(
            grid.X,
            grid.Y,
            PolyharmonicRobinKernel._normalize_signed(envelope),
            params,
            source,
            waveguide,
            interface,
            qd_env,
            mask,
        )
        phase = np.exp(1j * params.k * grid.X)
        psi = _normalize_mode(envelope.astype(np.complex128) * phase, grid.dx, grid.dy)
        intensity = np.abs(psi) ** 2
        weighted_total = float(np.sum(intensity) * grid.dx * grid.dy) + 1e-12
        n_mode = float(np.sqrt(np.sum((n_eff**2) * intensity) * grid.dx * grid.dy / weighted_total))
        transverse_lambda = float(max(eigenvalues[idx], 0.0))
        beta_eff = float(np.sqrt(max((params.k * n_mode) ** 2 - transverse_lambda, 0.0)))
        transmitted = float(np.sum(channels["transmitted_power"]) * grid.dx * grid.dy)
        reflected = float(np.sum(channels["reflected_power"]) * grid.dx * grid.dy)
        modes.append(
            ComplexField2D(
                grid=grid,
                psi=psi,
                metadata={
                    "mode_index": idx,
                    "transverse_lambda": transverse_lambda,
                    "beta_squared": beta_eff**2,
                    "beta_eff": beta_eff,
                    "n_eff_mode": n_mode,
                    "model_level": "reduced_photonic_reference",
                    "kernel_kind": "poly_robin_mode_solver",
                    "physical_status": (
                        "reduced masked Robin cavity/waveguide eigenmode; "
                        "not full-vector Maxwell"
                    ),
                    "effective_index": n_eff,
                    "domain_mask": mask.astype(float),
                    "boundary_density": robin_operator.boundary.astype(float),
                    "incident_component": channels["incident_component"],
                    "transmitted_component": channels["transmitted_component"],
                    "reflected_component": channels["reflected_component"],
                    "cavity_component": channels["cavity_component"],
                    "incident_power": channels["incident_power"],
                    "transmitted_power": channels["transmitted_power"],
                    "reflected_power": channels["reflected_power"],
                    "directional_power": channels["directional_power"],
                    "transmission": transmitted / (transmitted + reflected + 1e-12),
                    "reflection": reflected / (transmitted + reflected + 1e-12),
                    "cavity_participation": float(np.sum(intensity * cavity) * grid.dx * grid.dy / weighted_total),
                    "guide_participation": float(np.sum(intensity * waveguide) * grid.dx * grid.dy / weighted_total),
                    "interface_participation": float(np.sum(intensity * interface) * grid.dx * grid.dy / weighted_total),
                    "qd_overlap": float(np.sum(intensity * qd_env) * grid.dx * grid.dy / weighted_total),
                    "params": params.__dict__,
                },
            )
        )

    return ModeSolveResult(
        modes=modes,
        eigenvalues=eigenvalues,
        model_level="reduced_photonic_reference",
        physical_status="polyharmonic Robin masked eigenmode model; not full-vector Maxwell",
    )


def _solve_poly_robin_analytic_arc_modes(
    params: DomainParams,
    source: QDSource,
    grid: Grid2D,
    ifields: dict,
    mask: np.ndarray,
    num_modes: int,
) -> ModeSolveResult:
    flat_mask = np.asarray(mask, dtype=bool).ravel()
    active = np.flatnonzero(flat_mask)
    unknowns = int(active.size)
    if unknowns < 3:
        return ModeSolveResult(
            modes=[],
            eigenvalues=np.array([], dtype=float),
            model_level="reduced_photonic_reference",
            physical_status="analytic arc Robin domain has too few unknowns for mode solving",
        )

    z_flat = (grid.X + 1j * grid.Y).ravel()
    chart_weights = PolyharmonicRobinKernel._analytic_arc_chart_weights(grid.X, grid.Y, params, ifields)
    flat_weights = {name: np.asarray(values).ravel() for name, values in chart_weights.items()}
    active_weights = {name: values[active] for name, values in flat_weights.items()}
    kernel = PolyharmonicRobinKernel._analytic_arc_kernel(
        z_flat[active],
        z_flat[active],
        params,
        active_weights,
        active_weights,
    )
    operator = (-abs(grid.dx * grid.dy) / np.pi) * kernel
    operator = 0.5 * (operator + operator.T)
    eigenvalues, eigenvectors = np.linalg.eigh(operator)
    mode_count = max(1, min(int(num_modes), unknowns))
    order = np.argsort(np.abs(eigenvalues))[::-1][:mode_count]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]

    n_eff = effective_index_profile(grid, params)
    qd_env = np.exp(-((grid.X - source.x) ** 2 + (grid.Y - source.y) ** 2) / max(source.size, 1e-9) ** 2)
    cavity = cavity_mask(grid.X, grid.Y, params).astype(float)
    waveguide = np.clip(ifields["waveguide_env"], 0.0, 1.0)
    interface = np.clip(ifields["interface_env"], 0.0, 1.0)
    soft_domain = np.clip(
        np.exp(-((np.sqrt(grid.X * grid.X + grid.Y * grid.Y) / max(params.cavity_radius, 1e-9)) ** 6))
        + waveguide
        + interface,
        0.0,
        1.0,
    )

    modes: list[ComplexField2D] = []
    previous_display_modes: list[np.ndarray] = []
    for idx in range(mode_count):
        envelope = np.zeros(grid.shape, dtype=float)
        envelope.ravel()[active] = np.real(eigenvectors[:, idx])
        max_idx = np.unravel_index(int(np.argmax(np.abs(envelope))), envelope.shape)
        if envelope[max_idx] < 0.0:
            envelope *= -1.0
        display_envelope = PolyharmonicRobinKernel._project_potential_full_grid(
            grid.X,
            grid.Y,
            envelope,
            mask,
            params,
            grid.dx,
            grid.dy,
        )
        normalized_envelope = PolyharmonicRobinKernel._normalize_signed(display_envelope * soft_domain)
        channels = PolyharmonicRobinKernel.channel_maps(
            grid.X,
            grid.Y,
            normalized_envelope,
            params,
            source,
            waveguide,
            interface,
            qd_env,
            soft_domain,
        )
        phase = np.exp(1j * params.k * grid.X)
        psi = _normalize_mode(normalized_envelope.astype(np.complex128) * phase, grid.dx, grid.dy)
        psi = _orthogonalize_against(psi, previous_display_modes, grid.dx, grid.dy)
        previous_display_modes.append(psi.copy())
        intensity = np.abs(psi) ** 2
        weighted_total = float(np.sum(intensity) * grid.dx * grid.dy) + 1e-12
        n_mode = float(np.sqrt(np.sum((n_eff**2) * intensity) * grid.dx * grid.dy / weighted_total))
        green_eigenvalue = float(eigenvalues[idx])
        transverse_lambda = float(1.0 / max(abs(green_eigenvalue), 1e-12))
        beta_eff = float(np.sqrt(max((params.k * n_mode) ** 2 - transverse_lambda, 0.0)))
        transmitted = float(np.sum(channels["transmitted_power"]) * grid.dx * grid.dy)
        reflected = float(np.sum(channels["reflected_power"]) * grid.dx * grid.dy)
        modes.append(
            ComplexField2D(
                grid=grid,
                psi=psi,
                metadata={
                    "mode_index": idx,
                    "arc_operator_eigenvalue": green_eigenvalue,
                    "green_operator_eigenvalue": green_eigenvalue,
                    "transverse_lambda": transverse_lambda,
                    "beta_squared": beta_eff**2,
                    "beta_eff": beta_eff,
                    "n_eff_mode": n_mode,
                    "model_level": "reduced_photonic_reference",
                    "kernel_kind": "poly_robin_mode_solver",
                    "poly_solver_kind": "analytic_arc",
                    "physical_status": (
                        "analytic circular-arc Robin convolution eigenmode with smooth full-grid arc projection; "
                        "not full-vector Maxwell"
                    ),
                    "effective_index": n_eff,
                    "domain_mask": mask.astype(float),
                    "display_domain": soft_domain.astype(float),
                    "mode_envelope_masked": envelope,
                    "mode_envelope_display": normalized_envelope,
                    "boundary_density": PolyharmonicRobinKernel._analytic_arc_boundary_density(
                        grid.X,
                        grid.Y,
                        params,
                        ifields,
                    ).astype(float),
                    "incident_component": channels["incident_component"],
                    "transmitted_component": channels["transmitted_component"],
                    "reflected_component": channels["reflected_component"],
                    "cavity_component": channels["cavity_component"],
                    "incident_power": channels["incident_power"],
                    "transmitted_power": channels["transmitted_power"],
                    "reflected_power": channels["reflected_power"],
                    "directional_power": channels["directional_power"],
                    "transmission": transmitted / (transmitted + reflected + 1e-12),
                    "reflection": reflected / (transmitted + reflected + 1e-12),
                    "cavity_participation": float(np.sum(intensity * cavity) * grid.dx * grid.dy / weighted_total),
                    "guide_participation": float(np.sum(intensity * waveguide) * grid.dx * grid.dy / weighted_total),
                    "interface_participation": float(np.sum(intensity * interface) * grid.dx * grid.dy / weighted_total),
                    "qd_overlap": float(np.sum(intensity * qd_env) * grid.dx * grid.dy / weighted_total),
                    "params": params.__dict__,
                },
            )
        )

    return ModeSolveResult(
        modes=modes,
        eigenvalues=eigenvalues,
        model_level="reduced_photonic_reference",
        physical_status="analytic circular-arc Robin convolution mode model; not full-vector Maxwell",
    )


def _dirichlet_laplacian_2d(n: int, dx: float, dy: float):
    main_x = -2.0 * np.ones(n) / dx**2
    off_x = np.ones(n - 1) / dx**2
    lx = diags([off_x, main_x, off_x], offsets=[-1, 0, 1], format="csr")
    main_y = -2.0 * np.ones(n) / dy**2
    off_y = np.ones(n - 1) / dy**2
    ly = diags([off_y, main_y, off_y], offsets=[-1, 0, 1], format="csr")
    return kron(eye(n, format="csr"), lx, format="csr") + kron(ly, eye(n, format="csr"), format="csr")


def _normalize_mode(psi: np.ndarray, dx: float, dy: float) -> np.ndarray:
    norm = np.sqrt(np.sum(np.abs(psi) ** 2) * dx * dy)
    if norm <= 1e-15:
        return psi
    return psi / norm


def _orthogonalize_against(
    psi: np.ndarray,
    previous: list[np.ndarray],
    dx: float,
    dy: float,
) -> np.ndarray:
    """Keep smoothed display modes linearly independent after arc projection.

    The analytic arc projection removes the hard mask used by the dense
    eigenproblem, but it is not itself an orthogonal map. A small Gram-Schmidt
    pass preserves the mode-set contract while keeping the displayed fields
    smooth.
    """

    out = np.asarray(psi, dtype=np.complex128).copy()
    for basis in previous:
        denom = np.vdot(basis, basis)
        if abs(denom) <= 1e-30:
            continue
        out = out - (np.vdot(basis, out) / denom) * basis
    return _normalize_mode(out, dx, dy)

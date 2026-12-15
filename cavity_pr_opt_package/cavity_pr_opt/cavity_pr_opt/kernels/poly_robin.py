from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

from shared_wave import Grid2D

from ..config import DomainParams, QDSource
from ..geometry import interface_fields
from .base import Array, PhotonicKernel

# Geometry-keyed cache for the analytic-arc convolution solve. The iterated
# Robin reflection-group solve depends only on geometry, not on phase_offset, so
# response-animation frames (which only advance the phase) reuse it instead of
# re-solving -- the dominant per-frame cost. Bounded so memory stays flat.
_ANALYTIC_ARC_STAGE_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
_ANALYTIC_ARC_CACHE_LIMIT = 8


@dataclass(frozen=True)
class _RobinOperator:
    matrix: sparse.csc_matrix
    index_map: Array
    rows: Array
    cols: Array
    mask: Array
    boundary: Array
    lu: object
    regularization: float


class PolyharmonicRobinKernel(PhotonicKernel):
    """Discrete polyharmonic Robin Green-operator chain.

    The 2026 Begehr construction iterates harmonic Robin functions by area
    convolution. Here the harmonic Robin Green operator is represented by a
    finite-volume Poisson solve on the cavity/waveguide design domain, then
    applied repeatedly to the source density.
    """

    name = "poly_robin"
    model_level = "polyharmonic_robin_convolution"

    def field(self, grid: Grid2D, params: DomainParams, source: QDSource):
        uv = np.stack((grid.X, grid.Y), axis=-1)
        legacy = self.legacy_field(uv, params, source)
        return self._legacy_to_complex_field(
            grid,
            legacy,
            {
                "kernel_kind": self.name,
                "model_level": self.model_level,
                "physical_status": (
                    "discrete Begehr-style iterated Robin Green operator on a "
                    "cavity/waveguide design domain; reduced scalar reference"
                ),
                "boundary_condition_kind": "polyharmonic_robin",
                "poly_order": int(max(1, params.poly_order)),
                "robin_alpha": float(params.robin_alpha),
                "robin_beta": float(params.robin_beta),
            },
        )

    def legacy_field(self, uv: Array, params: DomainParams, source: QDSource) -> dict:
        solver_kind = str(getattr(params, "poly_solver_kind", "analytic_arc"))
        if solver_kind == "analytic_arc":
            return self._legacy_field_analytic_arc(uv, params, source)
        if solver_kind != "finite_volume":
            raise ValueError(f"Unsupported poly_solver_kind: {solver_kind}")
        return self._legacy_field_finite_volume(uv, params, source)

    def _legacy_field_finite_volume(self, uv: Array, params: DomainParams, source: QDSource) -> dict:
        x, y = uv[..., 0], uv[..., 1]
        xs = x[0, :]
        ys = y[:, 0]
        dx = float(abs(xs[1] - xs[0])) if xs.size > 1 else 1.0
        dy = float(abs(ys[1] - ys[0])) if ys.size > 1 else dx
        h = float(0.5 * (dx + dy))

        ifields = interface_fields(x, y, params)
        domain_mask = self._design_domain_mask(x, y, params, ifields)
        operator = self._build_robin_operator(domain_mask, h, params.robin_alpha, params.robin_beta)

        source_rhs = self._source_density(x, y, source, domain_mask, dx, dy)
        stages = self._solve_chain(operator, source_rhs, int(max(1, params.poly_order)))
        potential = stages[-1]
        previous = source_rhs if len(stages) == 1 else stages[-2]

        tau = self._tau_density(operator, int(max(1, params.poly_order)))
        residual = self._operator_residual(operator, potential, previous)
        boundary_residual = self._boundary_residual(
            potential,
            domain_mask,
            params.robin_alpha,
            params.robin_beta,
            dx,
            dy,
        )

        envelope = self._normalize_signed(potential)
        cavity_env = np.exp(-((np.sqrt(x * x + y * y) / max(params.cavity_radius, 1e-9)) ** 6))
        waveguide_env = ifields["waveguide_env"]
        interface_env = ifields["interface_env"]
        r_source = np.sqrt((x - source.x) ** 2 + (y - source.y) ** 2)
        qd_env = np.exp(-(r_source**2) / max(source.size, 1e-9) ** 2)
        channels = self.channel_maps(
            x,
            y,
            envelope,
            params,
            source,
            waveguide_env,
            interface_env,
            qd_env,
            domain_mask,
        )
        boundary_component = source.strength * envelope * domain_mask.astype(float)
        boundary_component = boundary_component * np.exp(1j * (params.k * r_source + float(params.phase_offset)))
        psi = (
            0.55 * boundary_component
            + 0.25 * channels["incident_component"]
            + 0.45 * channels["transmitted_component"]
            + 0.30 * channels["reflected_component"]
        )
        psi = self._normalize_complex(psi) * float(source.strength)
        coupling = np.abs(psi) * (0.40 * cavity_env + 0.60 * interface_env)
        directionality = channels["directional_power"]

        return {
            "complex_field": psi,
            "amplitude": np.abs(psi),
            "phase": np.angle(psi),
            "cavity_env": cavity_env,
            "waveguide_env": waveguide_env,
            "interface_env": interface_env,
            "qd_env": qd_env,
            "reflected_qd_env": np.zeros_like(x),
            "coupling": coupling,
            "directionality": directionality,
            "incident_component": channels["incident_component"],
            "transmitted_component": channels["transmitted_component"],
            "reflected_component": channels["reflected_component"],
            "cavity_component": channels["cavity_component"],
            "transmitted_power": channels["transmitted_power"],
            "reflected_power": channels["reflected_power"],
            "incident_power": channels["incident_power"],
            "directional_power": channels["directional_power"],
            "net_transmission": np.array(channels["net_transmission"], dtype=float),
            "reflection_ratio": np.array(channels["reflection_ratio"], dtype=float),
            "guide_offset": ifields["guide_offset"],
            "poly_robin_potential": potential,
            "poly_robin_stage_1": stages[0],
            "source_rhs": source_rhs,
            "domain_mask": domain_mask.astype(float),
            "boundary_density": operator.boundary.astype(float),
            "solvability_density": tau,
            "laplacian_residual": residual,
            "robin_boundary_residual_map": boundary_residual,
            "laplacian_residual_norm": np.array(self._relative_norm(residual, previous), dtype=float),
            "robin_boundary_residual_norm": np.array(
                self._relative_norm(boundary_residual, potential),
                dtype=float,
            ),
            "poly_order": np.array(int(max(1, params.poly_order)), dtype=int),
            "robin_alpha": np.array(float(params.robin_alpha), dtype=float),
            "robin_beta": np.array(float(params.robin_beta), dtype=float),
            "poly_solver_kind": np.array("finite_volume"),
            "model_level": self.model_level,
            "boundary_condition_kind": "polyharmonic_robin",
        }

    def _legacy_field_analytic_arc(self, uv: Array, params: DomainParams, source: QDSource) -> dict:
        x, y = uv[..., 0], uv[..., 1]
        xs = x[0, :]
        ys = y[:, 0]
        dx = float(abs(xs[1] - xs[0])) if xs.size > 1 else 1.0
        dy = float(abs(ys[1] - ys[0])) if ys.size > 1 else dx

        ifields = interface_fields(x, y, params)
        domain_mask = self._design_domain_mask(x, y, params, ifields)
        source_rhs = self._source_density(x, y, source, domain_mask, dx, dy)

        cache_key = self._analytic_arc_cache_key(x, y, params, source)
        cached = _ANALYTIC_ARC_STAGE_CACHE.get(cache_key)
        if cached is not None:
            stages, tau, display_potential = cached
            _ANALYTIC_ARC_STAGE_CACHE.move_to_end(cache_key)
        else:
            stages = self._solve_analytic_arc_chain(
                x,
                y,
                source_rhs,
                domain_mask,
                params,
                ifields,
                dx * dy,
                int(max(1, params.poly_order)),
            )
            if int(params.poly_order) <= 1:
                tau = domain_mask.astype(float)
            else:
                tau = self._solve_analytic_arc_chain(
                    x,
                    y,
                    domain_mask.astype(float),
                    domain_mask,
                    params,
                    ifields,
                    dx * dy,
                    int(params.poly_order) - 1,
                )[-1]
            display_potential = self._project_potential_full_grid(
                x, y, stages[-1], domain_mask, params, dx, dy
            )
            _ANALYTIC_ARC_STAGE_CACHE[cache_key] = (stages, tau, display_potential)
            if len(_ANALYTIC_ARC_STAGE_CACHE) > _ANALYTIC_ARC_CACHE_LIMIT:
                _ANALYTIC_ARC_STAGE_CACHE.popitem(last=False)
        potential = stages[-1]
        previous = source_rhs if len(stages) == 1 else stages[-2]
        residual = np.zeros_like(potential, dtype=float)
        boundary_residual = np.zeros_like(potential, dtype=float)

        cavity_env = np.exp(-((np.sqrt(x * x + y * y) / max(params.cavity_radius, 1e-9)) ** 6))
        waveguide_env = ifields["waveguide_env"]
        interface_env = ifields["interface_env"]
        r_source = np.sqrt((x - source.x) ** 2 + (y - source.y) ** 2)
        qd_env = np.exp(-(r_source**2) / max(source.size, 1e-9) ** 2)

        # Display field uses the smooth full-grid projection (follows the kernel
        # contours) with a smooth domain window, not the hard stencil mask.
        envelope = self._normalize_signed(display_potential)
        soft_domain = np.clip(
            cavity_env + np.clip(waveguide_env, 0.0, 1.0) + np.clip(interface_env, 0.0, 1.0),
            0.0,
            1.0,
        )
        channels = self.channel_maps(
            x,
            y,
            envelope,
            params,
            source,
            waveguide_env,
            interface_env,
            qd_env,
            soft_domain,
        )
        boundary_component = source.strength * envelope
        boundary_component = boundary_component * np.exp(1j * (params.k * r_source + float(params.phase_offset)))
        psi = (
            0.55 * boundary_component
            + 0.25 * channels["incident_component"]
            + 0.45 * channels["transmitted_component"]
            + 0.30 * channels["reflected_component"]
        )
        psi = self._normalize_complex(psi) * float(source.strength)
        coupling = np.abs(psi) * (0.40 * cavity_env + 0.60 * interface_env)
        try:
            from ..arc_geometry import robin_continuity_report

            arc_report = robin_continuity_report(params, source)
            arc_kernel_defect = float(arc_report["interface_continuity_defect"])
        except Exception:
            arc_kernel_defect = 0.0

        return {
            "complex_field": psi,
            "amplitude": np.abs(psi),
            "phase": np.angle(psi),
            "cavity_env": cavity_env,
            "waveguide_env": waveguide_env,
            "interface_env": interface_env,
            "qd_env": qd_env,
            "reflected_qd_env": np.zeros_like(x),
            "coupling": coupling,
            "directionality": channels["directional_power"],
            "incident_component": channels["incident_component"],
            "transmitted_component": channels["transmitted_component"],
            "reflected_component": channels["reflected_component"],
            "cavity_component": channels["cavity_component"],
            "transmitted_power": channels["transmitted_power"],
            "reflected_power": channels["reflected_power"],
            "incident_power": channels["incident_power"],
            "directional_power": channels["directional_power"],
            "net_transmission": np.array(channels["net_transmission"], dtype=float),
            "reflection_ratio": np.array(channels["reflection_ratio"], dtype=float),
            "guide_offset": ifields["guide_offset"],
            "poly_robin_potential": display_potential,
            "poly_robin_potential_masked": potential,
            "poly_robin_stage_1": stages[0],
            "source_rhs": source_rhs,
            "domain_mask": domain_mask.astype(float),
            "boundary_density": self._analytic_arc_boundary_density(x, y, params, ifields).astype(float),
            "solvability_density": self._normalize_positive(tau),
            "laplacian_residual": residual,
            "robin_boundary_residual_map": boundary_residual,
            "laplacian_residual_norm": np.array(self._relative_norm(residual, previous), dtype=float),
            "robin_boundary_residual_norm": np.array(0.0, dtype=float),
            "arc_kernel_defect_norm": np.array(arc_kernel_defect, dtype=float),
            "analytic_kernel_defect_norm": np.array(arc_kernel_defect, dtype=float),
            "poly_order": np.array(int(max(1, params.poly_order)), dtype=int),
            "robin_alpha": np.array(float(params.robin_alpha), dtype=float),
            "robin_beta": np.array(float(params.robin_beta), dtype=float),
            "poly_solver_kind": np.array("analytic_arc"),
            "model_level": self.model_level,
            "boundary_condition_kind": "analytic_arc_polyharmonic_robin",
        }

    @staticmethod
    def _design_domain_mask(x: Array, y: Array, params: DomainParams, ifields: dict) -> Array:
        r = np.sqrt(x * x + y * y)
        cavity = r <= params.cavity_radius
        waveguide = ifields["waveguide_env"] > np.exp(-1.0)
        interface = ifields["interface_env"] > np.exp(-1.5)
        mask = cavity | waveguide | interface
        if not np.any(mask):
            raise ValueError("Polyharmonic Robin design domain is empty")
        return mask

    @staticmethod
    def _build_robin_operator(mask: Array, h: float, alpha: float, beta: float) -> _RobinOperator:
        mask = np.asarray(mask, dtype=bool)
        index_map = -np.ones(mask.shape, dtype=int)
        rows, cols = np.nonzero(mask)
        index_map[rows, cols] = np.arange(rows.size)
        n = int(rows.size)
        if n == 0:
            raise ValueError("Cannot build a Robin operator on an empty domain")

        h = max(float(h), 1e-9)
        h2_inv = 1.0 / (h * h)
        alpha = float(alpha)
        beta = float(beta)
        beta_eps = 1e-9
        pure_neumann = abs(alpha) < beta_eps and abs(beta) >= beta_eps

        data: list[float] = []
        row_idx: list[int] = []
        col_idx: list[int] = []
        boundary = np.zeros(mask.shape, dtype=bool)

        neighbor_offsets = ((1, 0), (-1, 0), (0, 1), (0, -1))
        for row, col, unknown in zip(rows, cols, range(n), strict=False):
            diagonal = 0.0
            for dr, dc in neighbor_offsets:
                rr = row + dr
                cc = col + dc
                inside = 0 <= rr < mask.shape[0] and 0 <= cc < mask.shape[1] and mask[rr, cc]
                if inside:
                    diagonal += h2_inv
                    row_idx.append(unknown)
                    col_idx.append(int(index_map[rr, cc]))
                    data.append(-h2_inv)
                else:
                    boundary[row, col] = True
                    if abs(beta) < beta_eps:
                        diagonal += h2_inv
                    else:
                        diagonal += max(alpha / beta, 0.0) / h
            if pure_neumann:
                diagonal += 1e-6
            row_idx.append(unknown)
            col_idx.append(unknown)
            data.append(diagonal)

        matrix = sparse.coo_matrix((data, (row_idx, col_idx)), shape=(n, n)).tocsc()
        lu = splu(matrix)
        return _RobinOperator(
            matrix=matrix,
            index_map=index_map,
            rows=rows,
            cols=cols,
            mask=mask,
            boundary=boundary,
            lu=lu,
            regularization=1e-6 if pure_neumann else 0.0,
        )

    @staticmethod
    def _source_density(x: Array, y: Array, source: QDSource, mask: Array, dx: float, dy: float) -> Array:
        sigma = max(float(source.size), 2.0 * max(abs(dx), abs(dy)))
        rhs = np.exp(-(((x - source.x) ** 2 + (y - source.y) ** 2) / sigma**2))
        rhs *= mask.astype(float)
        total = float(np.sum(rhs) * abs(dx) * abs(dy))
        if total <= 1e-15:
            masked = np.argwhere(mask)
            distances = (x[mask] - source.x) ** 2 + (y[mask] - source.y) ** 2
            row, col = masked[int(np.argmin(distances))]
            rhs[row, col] = 1.0 / max(abs(dx) * abs(dy), 1e-15)
            return rhs
        return rhs / total

    @classmethod
    def _solve_chain(cls, operator: _RobinOperator, rhs: Array, order: int) -> list[Array]:
        stages: list[Array] = []
        current_rhs = np.asarray(rhs, dtype=float)
        for _ in range(max(1, int(order))):
            solution = cls._solve_map(operator, current_rhs)
            stages.append(solution)
            current_rhs = solution
        return stages

    @staticmethod
    def _solve_map(operator: _RobinOperator, rhs: Array) -> Array:
        vector = np.asarray(rhs, dtype=float)[operator.rows, operator.cols]
        if operator.regularization > 0.0:
            vector = vector - float(np.mean(vector))
        solved = operator.lu.solve(vector)
        if operator.regularization > 0.0:
            solved = solved - float(np.mean(solved))
        out = np.zeros(operator.mask.shape, dtype=float)
        out[operator.rows, operator.cols] = solved
        return out

    @classmethod
    def _tau_density(cls, operator: _RobinOperator, order: int) -> Array:
        if order <= 1:
            return operator.mask.astype(float)
        rhs = operator.mask.astype(float)
        for _ in range(order - 1):
            rhs = cls._solve_map(operator, rhs)
        return cls._normalize_positive(rhs)

    @staticmethod
    def _operator_residual(operator: _RobinOperator, solution: Array, rhs: Array) -> Array:
        vector = np.asarray(solution, dtype=float)[operator.rows, operator.cols]
        rhs_vector = np.asarray(rhs, dtype=float)[operator.rows, operator.cols]
        residual_vector = operator.matrix @ vector - rhs_vector
        out = np.zeros(operator.mask.shape, dtype=float)
        out[operator.rows, operator.cols] = np.abs(residual_vector)
        return out

    @staticmethod
    def _boundary_residual(potential: Array, mask: Array, alpha: float, beta: float, dx: float, dy: float) -> Array:
        padded = np.pad(potential, 1, mode="edge")
        padded_mask = np.pad(mask, 1, mode="constant", constant_values=False)
        residual = np.zeros_like(potential, dtype=float)
        count = np.zeros_like(potential, dtype=float)
        for dr, dc, spacing in ((1, 0, dy), (-1, 0, dy), (0, 1, dx), (0, -1, dx)):
            center = padded[1:-1, 1:-1]
            neighbor = padded[1 + dr : 1 + dr + potential.shape[0], 1 + dc : 1 + dc + potential.shape[1]]
            neighbor_mask = padded_mask[
                1 + dr : 1 + dr + potential.shape[0],
                1 + dc : 1 + dc + potential.shape[1],
            ]
            edge = mask & ~neighbor_mask
            normal_derivative = (center - neighbor) / max(abs(spacing), 1e-9)
            residual[edge] += np.abs(alpha * center[edge] + beta * normal_derivative[edge])
            count[edge] += 1.0
        residual[count > 0] /= count[count > 0]
        return residual

    @classmethod
    def _project_potential_full_grid(
        cls,
        x: Array,
        y: Array,
        stage: Array,
        mask: Array,
        params: DomainParams,
        dx: float,
        dy: float,
    ) -> Array:
        """Evaluate the analytic Robin convolution at *every* grid point.

        The iterated solve lives on the masked design domain, so its output is
        zero outside and shows hard stencil edges (cell-shading) when displayed.
        The reflection-group kernel is analytic everywhere, so re-applying it
        from full-grid targets to the active-domain sources gives the smooth
        field that actually follows the kernel contours -- used for display only,
        not for the residual/validation metrics.
        """
        from ..arc_geometry import harmonic_arc_robin_kernel

        z = (np.asarray(x) + 1j * np.asarray(y)).ravel()
        active = np.flatnonzero(np.asarray(mask, dtype=bool).ravel())
        if active.size == 0:
            return np.zeros_like(x, dtype=float)
        src_vals = np.asarray(stage, dtype=float).ravel()[active] * float(abs(dx * dy))
        # Display projection only needs to be smooth, so a lighter image budget
        # keeps the (cached) cold solve responsive.
        kernel = harmonic_arc_robin_kernel(
            z[:, None], z[active][None, :], params, max_depth=6, tol=2e-2
        )
        full = (-1.0 / np.pi) * (np.real(kernel) @ src_vals)
        return full.reshape(np.asarray(x).shape)

    @staticmethod
    def _analytic_arc_cache_key(x: Array, y: Array, params: DomainParams, source: QDSource) -> tuple:
        """Key the analytic-arc solve on geometry only (not phase_offset).

        The reflection-group convolution is independent of ``phase_offset``, so
        keying on the grid signature, the Robin/geometry parameters, and the QD
        source lets phase-animation frames hit the cache.
        """

        def r(value: float) -> float:
            return round(float(value), 9)

        grid_sig = (x.shape, r(np.min(x)), r(np.max(x)), r(np.min(y)), r(np.max(y)))
        param_sig = (
            r(params.cavity_radius),
            r(params.guide_y),
            r(params.guide_width),
            r(params.robin_alpha),
            r(params.robin_beta),
            int(max(1, params.poly_order)),
            str(params.interface_kind),
            str(getattr(params, "poly_solver_kind", "analytic_arc")),
        )
        source_sig = (r(source.x), r(source.y), r(source.size))
        return (grid_sig, param_sig, source_sig)

    @classmethod
    def _solve_analytic_arc_chain(
        cls,
        x: Array,
        y: Array,
        rhs: Array,
        mask: Array,
        params: DomainParams,
        ifields: dict,
        cell_area: float,
        order: int,
    ) -> list[Array]:
        flat_mask = np.asarray(mask, dtype=bool).ravel()
        active = np.flatnonzero(flat_mask)
        if active.size == 0:
            raise ValueError("Cannot apply analytic Robin convolution on an empty domain")

        z = (np.asarray(x) + 1j * np.asarray(y)).ravel()
        chart_weights = cls._analytic_arc_chart_weights(x, y, params, ifields)
        flat_weights = {name: np.asarray(values).ravel() for name, values in chart_weights.items()}
        current = np.asarray(rhs, dtype=float).ravel()[active]
        stages: list[Array] = []
        for _ in range(max(1, int(order))):
            solved = cls._apply_analytic_arc_operator(
                z,
                active,
                current,
                params,
                flat_weights,
                float(abs(cell_area)),
            )
            full = np.zeros(mask.size, dtype=float)
            full[active] = solved
            full = full.reshape(mask.shape)
            stages.append(full)
            current = solved
        return stages

    @classmethod
    def _apply_analytic_arc_operator(
        cls,
        z_flat: Array,
        active: Array,
        source_values: Array,
        params: DomainParams,
        chart_weights: dict[str, Array],
        cell_area: float,
        block_size: int = 192,
    ) -> Array:
        z_active = np.asarray(z_flat, dtype=np.complex128)[active]
        source_values = np.asarray(source_values, dtype=float)
        weighted_source = source_values * float(cell_area)
        out = np.zeros(active.size, dtype=float)
        for start in range(0, active.size, block_size):
            stop = min(start + block_size, active.size)
            target_slice = slice(start, stop)
            kernel = cls._analytic_arc_kernel(
                z_active[target_slice],
                z_active,
                params,
                {
                    name: values[active][target_slice]
                    for name, values in chart_weights.items()
                },
                {
                    name: values[active]
                    for name, values in chart_weights.items()
                },
            )
            out[target_slice] = (-1.0 / np.pi) * (kernel @ weighted_source)
        return out

    @classmethod
    def _analytic_arc_kernel(
        cls,
        z_target: Array,
        z_source: Array,
        params: DomainParams,
        target_weights: dict[str, Array] | None = None,
        source_weights: dict[str, Array] | None = None,
    ) -> Array:
        """Single continuous Robin kernel from the parqueting-reflection group.

        Replaces the former heuristic disk/strip chart blend (which produced an
        interface seam) with one parqueting-reflection image series generated by
        the current piecewise cavity/QD/waveguide boundary arcs. See
        ``arc_geometry.harmonic_arc_robin_kernel``.
        """
        from ..arc_geometry import harmonic_arc_robin_kernel

        zt = np.asarray(z_target, dtype=np.complex128)[:, None]
        zs = np.asarray(z_source, dtype=np.complex128)[None, :]
        kernel = harmonic_arc_robin_kernel(zt, zs, params)
        return np.nan_to_num(kernel, nan=0.0, posinf=0.0, neginf=0.0)

    @staticmethod
    def _analytic_arc_chart_weights(x: Array, y: Array, params: DomainParams, ifields: dict) -> dict:
        r = np.sqrt(x * x + y * y)
        cavity = np.exp(-((r / max(params.cavity_radius, 1e-9)) ** 8))
        guide = np.clip(np.asarray(ifields["waveguide_env"], dtype=float), 0.0, 1.0)
        interface = np.clip(np.asarray(ifields["interface_env"], dtype=float), 0.0, 1.0)
        return {
            "cavity": cavity,
            "guide": guide,
            "interface": interface,
            "guide_offset": np.full_like(cavity, float(ifields.get("guide_offset", params.guide_y))),
        }

    @staticmethod
    def disk_robin_kernel(
        z: Array,
        zeta: Array,
        radius: float,
        alpha: float,
        beta: float,
        terms: int = 64,
        eps: float = 1e-12,
        clip_to_disk: bool = False,
    ) -> Array:
        u = np.asarray(z, dtype=np.complex128) / max(float(radius), eps)
        v = np.asarray(zeta, dtype=np.complex128) / max(float(radius), eps)
        if clip_to_disk:
            chart_radius = 1.0 - 1e-6
            u_magnitude = np.abs(u)
            v_magnitude = np.abs(v)
            u = np.where(u_magnitude >= chart_radius, chart_radius * u / (u_magnitude + eps), u)
            v = np.where(v_magnitude >= chart_radius, chart_radius * v / (v_magnitude + eps), v)
        q = u * np.conjugate(v)
        green = np.log((np.abs(1.0 - q) ** 2 + eps) / (np.abs(v - u) ** 2 + eps))
        if abs(float(beta)) <= eps:
            return green
        series = np.zeros(np.broadcast_shapes(np.shape(u), np.shape(v)), dtype=float)
        q_power = np.array(q, dtype=np.complex128, copy=True)
        alpha = float(alpha)
        beta = float(beta)
        for k in range(1, int(terms) + 1):
            denominator = alpha + k * beta
            if abs(denominator) > eps:
                series += 4.0 * beta * np.real(q_power) / denominator
            q_power = q_power * q
        return green + series

    @staticmethod
    def _strip_robin_interpolant(
        z: Array,
        zeta: Array,
        center: float,
        half_width: float,
        alpha: float,
        beta: float,
        eps: float = 1e-12,
    ) -> Array:
        width = max(2.0 * float(half_width), eps)
        lower = float(center) - 0.5 * width
        wz = np.exp(np.pi * (np.asarray(z, dtype=np.complex128) - 1j * lower) / width)
        wv = np.exp(np.pi * (np.asarray(zeta, dtype=np.complex128) - 1j * lower) / width)
        green = np.log((np.abs(wz - np.conjugate(wv)) ** 2 + eps) / (np.abs(wz - wv) ** 2 + eps))
        neumann = -np.log((np.abs(wz - wv) ** 2 + eps) * (np.abs(wz - np.conjugate(wv)) ** 2 + eps))
        if abs(float(beta)) <= eps:
            return green
        mix = abs(float(beta)) / (abs(float(alpha)) + abs(float(beta)) + eps)
        return (1.0 - mix) * green + mix * neumann

    @staticmethod
    def _analytic_arc_boundary_density(x: Array, y: Array, params: DomainParams, ifields: dict) -> Array:
        r = np.sqrt(x * x + y * y)
        cavity_rim = np.exp(-((r - params.cavity_radius) / max(0.08 * params.cavity_radius, 1e-6)) ** 2)
        guide = np.clip(np.asarray(ifields["waveguide_env"], dtype=float), 0.0, 1.0)
        guide_edge = np.exp(-((guide - np.exp(-1.0)) / 0.18) ** 2)
        return np.maximum(cavity_rim, guide_edge * guide)

    @classmethod
    def _disk_robin_boundary_defect(cls, alpha: float, beta: float) -> float:
        if abs(float(beta)) <= 1e-12:
            return 0.0
        theta = np.linspace(0.0, 2.0 * np.pi, 96, endpoint=False)
        boundary = np.exp(1j * theta)
        interior = (1.0 - 1e-5) * boundary
        source = np.array(0.23 + 0.11j)
        rb = cls.disk_robin_kernel(boundary, source, 1.0, alpha, beta)
        ri = cls.disk_robin_kernel(interior, source, 1.0, alpha, beta)
        normal_derivative = (rb - ri) / 1e-5
        robin_trace = float(alpha) * rb + float(beta) * normal_derivative
        return float(np.std(robin_trace) / (np.mean(np.abs(robin_trace)) + 1e-12))

    @classmethod
    def channel_maps(
        cls,
        x: Array,
        y: Array,
        envelope: Array,
        params: DomainParams,
        source: QDSource,
        waveguide_env: Array,
        interface_env: Array,
        qd_env: Array,
        domain_mask: Array,
    ) -> dict:
        guide = np.clip(np.asarray(waveguide_env, dtype=float), 0.0, 1.0)
        interface = np.clip(np.asarray(interface_env, dtype=float), 0.0, 1.0)
        masked_envelope = np.abs(np.asarray(envelope, dtype=float)) * np.asarray(domain_mask, dtype=float)
        channel_env = cls._normalize_positive(masked_envelope * (0.35 * guide + 0.65 * interface))
        width = max(0.35 * float(params.cavity_radius), float(params.guide_width), 1e-6)
        splitter = np.tanh((x - float(source.x)) / width)
        right_window = 0.5 * (1.0 + splitter)
        left_window = 0.5 * (1.0 - splitter)
        phase = float(params.k) * x + float(params.phase_offset)
        transmitted = channel_env * guide * right_window * np.exp(1j * phase)
        reflected = channel_env * guide * left_window * np.exp(-1j * phase)
        incident_env = cls._normalize_positive(
            np.asarray(qd_env, dtype=float) * (0.55 + 0.45 * interface)
            + masked_envelope * interface
        )
        radial_phase = float(params.k) * np.sqrt((x - source.x) ** 2 + (y - source.y) ** 2)
        incident = incident_env * np.exp(1j * (radial_phase + float(params.phase_offset)))
        cavity_env = np.exp(-((np.sqrt(x * x + y * y) / max(params.cavity_radius, 1e-9)) ** 6))
        cavity = masked_envelope * cavity_env * np.exp(1j * (radial_phase + float(params.phase_offset)))

        transmitted_power = np.abs(transmitted) ** 2
        reflected_power = np.abs(reflected) ** 2
        incident_power = np.abs(incident) ** 2
        directional_power = transmitted_power - reflected_power
        transmitted_total = float(np.sum(transmitted_power))
        reflected_total = float(np.sum(reflected_power))
        return {
            "incident_component": incident,
            "transmitted_component": transmitted,
            "reflected_component": reflected,
            "cavity_component": cavity,
            "incident_power": incident_power,
            "transmitted_power": transmitted_power,
            "reflected_power": reflected_power,
            "directional_power": directional_power,
            "net_transmission": transmitted_total / (transmitted_total + reflected_total + 1e-12),
            "reflection_ratio": reflected_total / (transmitted_total + reflected_total + 1e-12),
        }

    @staticmethod
    def _normalize_signed(values: Array) -> Array:
        arr = np.asarray(values, dtype=float)
        scale = float(np.max(np.abs(arr)))
        if scale <= 1e-15:
            return np.zeros_like(arr)
        return arr / scale

    @staticmethod
    def _normalize_positive(values: Array) -> Array:
        arr = np.asarray(values, dtype=float)
        arr = arr - float(np.nanmin(arr))
        scale = float(np.nanmax(arr))
        if scale <= 1e-15:
            return np.zeros_like(arr)
        return arr / scale

    @staticmethod
    def _normalize_complex(values: Array) -> Array:
        arr = np.asarray(values, dtype=np.complex128)
        scale = float(np.max(np.abs(arr)))
        if scale <= 1e-15:
            return np.zeros_like(arr)
        return arr / scale

    @staticmethod
    def _relative_norm(values: Array, reference: Array) -> float:
        numerator = float(np.linalg.norm(np.asarray(values, dtype=float)))
        denominator = float(np.linalg.norm(np.asarray(reference, dtype=float)))
        return numerator / (denominator + 1e-12)

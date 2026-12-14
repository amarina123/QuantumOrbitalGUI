"""Adapter for reduced 3D cavity/waveguide supermodes."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import linear_sum_assignment


def _ensure_local_packages() -> None:
    root = Path(__file__).resolve().parents[2]
    cavity_path = root / "cavity_pr_opt_package" / "cavity_pr_opt"
    if cavity_path.exists() and str(cavity_path) not in sys.path:
        sys.path.insert(0, str(cavity_path))


_ensure_local_packages()

from cavity_pr_opt.benchmarks import (
    REDUCED_PREVIEW_BACKEND,
    VECTOR_PML_BACKEND,
    CoupledCavityMode2D,
    CoupledCavitySolverConfig,
    CoupledCavitySolverReport,
    CoupledCavityVolumeParams,
    available_coupled_cavity_backends,
    reconstruct_coupled_cavity_field,
    reconstruct_vector_pml_field,
    solve_coupled_cavity_modes,
    solve_vector_pml_modes,
)


class CoupledCavity3DAdapter:
    def __init__(self) -> None:
        self._previous_result = None

    @staticmethod
    def build_params(params: dict | None = None) -> CoupledCavityVolumeParams:
        values = params or {}
        allowed = set(CoupledCavityVolumeParams.__dataclass_fields__)
        unknown = sorted(set(values) - allowed)
        if unknown:
            raise ValueError(
                "Unknown coupled-cavity parameter(s): " + ", ".join(unknown)
            )
        return CoupledCavityVolumeParams(**values)

    @staticmethod
    def build_solver_config(
        solver_config: CoupledCavitySolverConfig | dict | None = None,
    ) -> CoupledCavitySolverConfig:
        if solver_config is None:
            return CoupledCavitySolverConfig()
        if isinstance(solver_config, CoupledCavitySolverConfig):
            return solver_config
        if not isinstance(solver_config, dict):
            raise TypeError("solver_config must be a mapping or solver config")
        allowed = set(CoupledCavitySolverConfig.__dataclass_fields__)
        unknown = sorted(set(solver_config) - allowed)
        if unknown:
            raise ValueError(
                "Unknown coupled-cavity solver setting(s): "
                + ", ".join(unknown)
            )
        return CoupledCavitySolverConfig(**solver_config)

    @staticmethod
    def available_backends():
        return available_coupled_cavity_backends()

    def solve(
        self,
        params: dict | None = None,
        num_modes: int = 6,
        *,
        solver_config: CoupledCavitySolverConfig | dict | None = None,
    ):
        physical_params = self.build_params(params)
        config = self.build_solver_config(solver_config)
        requested_modes = max(1, int(num_modes))
        if config.backend_id == REDUCED_PREVIEW_BACKEND:
            tracking_pool = min(
                max(2 * requested_modes, requested_modes),
                24,
            )
            result = solve_coupled_cavity_modes(
                physical_params,
                num_modes=tracking_pool,
            )
            result.solver_config = config
            result.solver_report = CoupledCavitySolverReport.from_config(
                config
            )
        elif config.backend_id == VECTOR_PML_BACKEND:
            # The eigensolver already builds a larger candidate subspace.
            # Restrict reciprocal port factorisations to the modes the user
            # requested; each output mode otherwise requires another driven
            # complex-frequency solve at its own real resonance.
            tracking_pool = requested_modes
            result = self._solve_vector_with_convergence(
                physical_params,
                config,
                tracking_pool,
            )
        else:
            raise ValueError(
                f"Unsupported coupled-cavity backend: {config.backend_id}"
            )
        self._track_against_previous(result)
        result.modes = result.modes[:requested_modes]
        for index, mode in enumerate(result.modes):
            mode.mode_index = index
        self._previous_result = result
        return result

    def reconstruct(self, params: dict, mode: CoupledCavityMode2D):
        physical_params = self.build_params(params)
        if getattr(mode, "solver_backend", REDUCED_PREVIEW_BACKEND) == VECTOR_PML_BACKEND:
            return reconstruct_vector_pml_field(physical_params, mode)
        return reconstruct_coupled_cavity_field(physical_params, mode)

    def _solve_vector_with_convergence(
        self,
        physical_params: CoupledCavityVolumeParams,
        config: CoupledCavitySolverConfig,
        tracking_pool: int,
    ):
        level_results = [
            solve_vector_pml_modes(
                physical_params,
                num_modes=tracking_pool,
                solver_config=config,
                grid_level=level,
            )
            for level in range(config.convergence_levels)
        ]
        for previous, current in zip(
            level_results[:-1],
            level_results[1:],
            strict=True,
        ):
            self._align_result_to_previous(previous, current)
        final = level_results[-1]
        final.solver_config = config
        self._attach_convergence_reports(level_results, final, config)
        return final

    def _track_against_previous(self, result) -> None:
        previous = self._previous_result
        if previous is None or not previous.modes or not result.modes:
            return
        if getattr(previous, "backend_id", None) != getattr(
            result,
            "backend_id",
            None,
        ):
            return
        self._align_result_to_previous(previous, result)

    def _align_result_to_previous(self, previous, result) -> None:
        overlap = np.empty((len(previous.modes), len(result.modes)), dtype=float)
        comparison_x = previous.modes[0].x
        comparison_y = previous.modes[0].y
        vector_backend = (
            getattr(result, "backend_id", None) == VECTOR_PML_BACKEND
        )
        new_comparison_fields = [
            (
                self._vector_mode_on_grid(
                    mode,
                    comparison_x,
                    comparison_y,
                )
                if vector_backend
                else self._mode_on_grid(
                    mode,
                    comparison_x,
                    comparison_y,
                )
            )
            for mode in result.modes
        ]
        for old_index, old_mode in enumerate(previous.modes):
            old_vector = (
                np.asarray(old_mode.electric_xy).ravel()
                if vector_backend
                else old_mode.psi.ravel()
            )
            old_norm = float(np.vdot(old_vector, old_vector).real)
            for new_index, new_field in enumerate(new_comparison_fields):
                new_vector = new_field.ravel()
                new_norm = float(np.vdot(new_vector, new_vector).real)
                overlap[old_index, new_index] = float(
                    abs(np.vdot(old_vector, new_vector)) ** 2
                    / (old_norm * new_norm + 1e-15)
                )

        old_indices, new_indices = linear_sum_assignment(-overlap)
        matched_by_old = sorted(
            zip(old_indices, new_indices, strict=True),
            key=lambda match: int(match[0]),
        )
        ordered = []
        used_new_indices: set[int] = set()
        for old_index, new_index in matched_by_old:
            score = float(overlap[old_index, new_index])
            if score < 0.15:
                continue
            mode = result.modes[int(new_index)]
            old_mode = previous.modes[int(old_index)]
            comparison_field = new_comparison_fields[int(new_index)]
            old_comparison_vector = (
                np.asarray(old_mode.electric_xy).ravel()
                if vector_backend
                else old_mode.psi.ravel()
            )
            phase = np.angle(
                np.vdot(
                    old_comparison_vector,
                    comparison_field.ravel(),
                )
            )
            mode.psi = mode.psi * np.exp(-1j * phase)
            if vector_backend:
                mode.electric_xy = (
                    mode.electric_xy * np.exp(-1j * phase)
                )
                mode.magnetic_hz = (
                    mode.magnetic_hz * np.exp(-1j * phase)
                )
                mode.local_electric = tuple(
                    value * np.exp(-1j * phase)
                    for value in mode.local_electric
                )
            mode.tracking_overlap = score
            ordered.append(mode)
            used_new_indices.add(int(new_index))
        ordered.extend(
            mode
            for index, mode in enumerate(result.modes)
            if index not in used_new_indices
        )
        for index, mode in enumerate(ordered):
            mode.mode_index = index
            suffix = mode.label.partition("(")[2]
            prefix = (
                "Vector-PML QD mode"
                if getattr(mode, "solver_backend", "") == VECTOR_PML_BACKEND
                else "QD-screened cavity mode"
            )
            mode.label = (
                f"{prefix} {index + 1}"
                + (f" ({suffix}" if suffix else "")
            )
        result.modes = ordered

    @staticmethod
    def _attach_convergence_reports(
        level_results,
        final,
        config: CoupledCavitySolverConfig,
    ) -> None:
        metric_names = (
            "k_mode",
            "q_loaded",
            "q_external",
            "q_radiation",
            "g",
            "directionality",
        )
        all_passed = config.convergence_levels > 1
        mode_summaries = []
        common_count = min(len(result.modes) for result in level_results)
        for mode_index in range(common_count):
            history = []
            for level, result in enumerate(level_results):
                mode = result.modes[mode_index]
                selected = mode.selection_report["selected_transition"]
                history.append(
                    {
                        "level": level,
                        "grid_n": config.grid_n_for_level(level),
                        "k_mode": mode.k_mode,
                        "q_loaded": mode.quality_factors["q_loaded"],
                        "q_external": mode.quality_factors["q_external"],
                        "q_radiation": mode.quality_factors["q_radiation"],
                        "g": selected.get("g_field_ghz", 0.0),
                        "directionality": selected.get(
                            "directionality_field_estimate",
                            float("nan"),
                        ),
                        "directionality_available": bool(
                            selected.get("directionality_available", False)
                        ),
                        "raw_flux_q_disagreement_fraction": (
                            mode.quality_factors[
                                "raw_flux_q_disagreement_fraction"
                            ]
                        ),
                        "tracking_overlap": mode.tracking_overlap,
                    }
                )
            relative_changes = {}
            if len(history) > 1:
                previous = history[-2]
                current = history[-1]
                for metric in metric_names:
                    current_value = float(current[metric])
                    previous_value = float(previous[metric])
                    if metric == "directionality" and not (
                        current["directionality_available"]
                        and previous["directionality_available"]
                    ):
                        relative_changes[metric] = None
                    elif np.isinf(current_value) and np.isinf(previous_value):
                        relative_changes[metric] = 0.0
                    elif not (
                        np.isfinite(current_value)
                        and np.isfinite(previous_value)
                    ):
                        relative_changes[metric] = float("inf")
                    else:
                        denominator = max(
                            abs(current_value),
                            abs(previous_value),
                            1e-12,
                        )
                        relative_changes[metric] = float(
                            abs(current_value - previous_value)
                            / denominator
                        )
            checked_changes = [
                value
                for value in relative_changes.values()
                if value is not None
            ]
            tracking_overlap = history[-1]["tracking_overlap"]
            passed = bool(
                len(history) > 1
                and checked_changes
                and all(
                    np.isfinite(value)
                    and value <= config.convergence_tolerance
                    for value in checked_changes
                )
                and history[-1][
                    "raw_flux_q_disagreement_fraction"
                ]
                <= max(0.10, config.convergence_tolerance)
                and (
                    tracking_overlap is None
                    or float(tracking_overlap)
                    >= max(0.50, 1.0 - 3.0 * config.convergence_tolerance)
                )
            )
            all_passed = all_passed and passed
            report = {
                "passed": passed,
                "tolerance": config.convergence_tolerance,
                "history": history,
                "relative_changes": relative_changes,
                "solver_config": {
                    field_name: getattr(config, field_name)
                    for field_name in config.__dataclass_fields__
                },
            }
            final.modes[mode_index].convergence_report = report
            mode_summaries.append(report)
        final.solver_report.converged = (
            bool(all_passed)
            if config.convergence_levels > 1
            else None
        )
        final.solver_report.convergence = {
            "levels": config.convergence_levels,
            "tolerance": config.convergence_tolerance,
            "modes": mode_summaries,
        }
        if config.convergence_levels == 1:
            if not any(
                "single" in warning.lower()
                for warning in final.solver_report.warnings
            ):
                final.solver_report.warnings.append(
                    "single solve only; enable two or three levels to assess discretization"
                )
        elif not all_passed:
            final.solver_report.warnings.append(
                "one or more vector modes failed the configured refinement gate"
            )

    @staticmethod
    def _mode_on_grid(
        mode: CoupledCavityMode2D,
        target_x: np.ndarray,
        target_y: np.ndarray,
    ) -> np.ndarray:
        if (
            mode.psi.shape == (len(target_x), len(target_y))
            and np.array_equal(mode.x, target_x)
            and np.array_equal(mode.y, target_y)
        ):
            return mode.psi
        target_x_grid, target_y_grid = np.meshgrid(
            target_x,
            target_y,
            indexing="ij",
        )
        points = np.column_stack(
            (target_x_grid.ravel(), target_y_grid.ravel())
        )
        real_interpolator = RegularGridInterpolator(
            (mode.x, mode.y),
            np.real(mode.psi),
            bounds_error=False,
            fill_value=0.0,
        )
        imag_interpolator = RegularGridInterpolator(
            (mode.x, mode.y),
            np.imag(mode.psi),
            bounds_error=False,
            fill_value=0.0,
        )
        values = real_interpolator(points) + 1j * imag_interpolator(points)
        return values.reshape((len(target_x), len(target_y)))

    @staticmethod
    def _vector_mode_on_grid(
        mode,
        target_x: np.ndarray,
        target_y: np.ndarray,
    ) -> np.ndarray:
        if (
            mode.electric_xy.shape[:2]
            == (len(target_x), len(target_y))
            and np.array_equal(mode.x, target_x)
            and np.array_equal(mode.y, target_y)
        ):
            return mode.electric_xy
        components = []
        target_x_grid, target_y_grid = np.meshgrid(
            target_x,
            target_y,
            indexing="ij",
        )
        points = np.column_stack(
            (target_x_grid.ravel(), target_y_grid.ravel())
        )
        for component in range(2):
            values = mode.electric_xy[..., component]
            real_interpolator = RegularGridInterpolator(
                (mode.x, mode.y),
                np.real(values),
                bounds_error=False,
                fill_value=0.0,
            )
            imag_interpolator = RegularGridInterpolator(
                (mode.x, mode.y),
                np.imag(values),
                bounds_error=False,
                fill_value=0.0,
            )
            components.append(
                (
                    real_interpolator(points)
                    + 1j * imag_interpolator(points)
                ).reshape((len(target_x), len(target_y)))
            )
        return np.stack(components, axis=-1)

"""Adapter from cavity_pr_opt photonic response models into GUI data contracts."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


def _ensure_local_packages() -> None:
    root = Path(__file__).resolve().parents[2]
    cavity_root = root / "cavity_pr_opt_package" / "cavity_pr_opt"
    shared_root = root / "shared_wave"
    for path in (cavity_root, shared_root):
        if path.exists() and str(path) not in sys.path:
            sys.path.insert(0, str(path))


_ensure_local_packages()

from cavity_pr_opt.arc_geometry import arc_descriptors, robin_continuity_report
from cavity_pr_opt.config import DomainParams, QDSource, SweepSpec
from cavity_pr_opt.geometry import apply_projection_with_weights, interface_fields, make_grid
from cavity_pr_opt.kernels import field_from_params
from cavity_pr_opt.metrics import compute_metric_bundle, run_sweep
from cavity_pr_opt.modes import solve_poly_robin_modes, solve_scalar_modes
from cavity_pr_opt.visualization import observable_image
from shared_wave import ComplexField2D, Grid2D


class CavityPRAdapter:
    def build_params(self, params: dict | None = None) -> tuple[DomainParams, QDSource]:
        params = params or {}
        domain_keys = set(DomainParams.__dataclass_fields__)
        source_map = {
            "qd_x": "x",
            "qd_y": "y",
            "qd_size": "size",
            "qd_strength": "strength",
        }
        domain_kwargs = {key: value for key, value in params.items() if key in domain_keys}
        source_kwargs = {
            target: params[key]
            for key, target in source_map.items()
            if key in params
        }
        return DomainParams(**domain_kwargs), QDSource(**source_kwargs)

    def generate_field(self, params: dict | None = None) -> ComplexField2D:
        domain, source = self.build_params(params)
        xs, ys, uv = make_grid(domain.grid_n, domain.radius_clip)
        _, weights = apply_projection_with_weights(
            uv,
            domain.projection,
            use_jacobian=domain.use_projection_jacobian,
        )
        legacy = field_from_params(uv, domain, source, use_kernel=domain.kernel_kind != "heuristic")
        X, Y = np.meshgrid(xs, ys)
        grid = Grid2D(
            x=xs,
            y=ys,
            X=X,
            Y=Y,
            dx=float(xs[1] - xs[0]),
            dy=float(ys[1] - ys[0]),
            units=domain.unit_system.units,
        )
        metadata = {
            "params": domain.__dict__,
            "source": source.__dict__,
            "projection_area_weights": weights,
            "display_grid_kind": "physical_xy",
            "projection": domain.projection,
            "model_level": legacy.get("model_level", domain.model_level),
            "kernel_kind": domain.kernel_kind,
            "maps": {key: value for key, value in legacy.items() if key != "complex_field"},
        }
        return ComplexField2D(grid=grid, psi=legacy["complex_field"], metadata=metadata)

    def solve_modes(self, params: dict | None = None, num_modes: int = 4) -> list[ComplexField2D]:
        domain, source = self.build_params(params)
        if domain.kernel_kind == "poly_robin":
            result = solve_poly_robin_modes(domain, source, num_modes=num_modes, grid_n=min(domain.grid_n, 56))
        else:
            result = solve_scalar_modes(domain, num_modes=num_modes, grid_n=min(domain.grid_n, 72))
        return result.modes

    def compute_metrics(self, field: ComplexField2D) -> dict:
        domain = field.metadata["params"]
        params = DomainParams(**{key: value for key, value in domain.items() if key in DomainParams.__dataclass_fields__})
        legacy = {
            "complex_field": field.psi,
            **field.metadata.get("maps", {}),
        }
        metrics = compute_metric_bundle(
            legacy,
            field.grid.x,
            field.grid.y,
            params,
            area_weights=field.metadata.get("projection_area_weights"),
        )
        metrics.update(self._arc_validation(params, field.metadata.get("source")))
        return metrics

    def arc_report(self, params: dict | None = None) -> dict:
        """Analytic Begehr arc-continuity validation for a parameter set."""
        domain, source = self.build_params(params)
        return self._arc_validation(domain, source.__dict__)

    @staticmethod
    def _arc_validation(domain: DomainParams, source: dict | None) -> dict:
        """Per-arc Robin continuity defects, interface blend defect, QD overlap,
        and symbolic arc descriptors -- surfaced for the math panel."""
        src = QDSource(**{k: v for k, v in (source or {}).items() if k in QDSource.__dataclass_fields__})
        try:
            report = robin_continuity_report(domain, src)
            descriptors = arc_descriptors(domain)
        except Exception:
            return {}
        return {
            "arc_cavity_defect": report["cavity_arc_defect"],
            "arc_max_defect": report["max_arc_defect"],
            "arc_interface_continuity_defect": report["interface_continuity_defect"],
            "arc_legacy_blend_defect": report["legacy_blend_defect"],
            "arc_reflection_images": report["reflection_images"],
            "arc_reflection_converged": report["reflection_converged"],
            "arc_reflectivity": report["reflectivity"],
            "arc_qd_guide_overlap": report["qd_guide_overlap"],
            "arc_per_defect": report["per_arc_defect"],
            "arc_descriptors": [
                {
                    "name": d.name,
                    "role": d.role,
                    "curve_latex": d.curve_latex,
                    "curve_plain": d.curve_plain,
                    "reflection_latex": d.reflection_latex,
                    "reflection_plain": d.reflection_plain,
                }
                for d in descriptors
            ],
        }

    def run_sweep(self, params: dict | None, sweep: dict | None) -> dict:
        domain, source = self.build_params(params)
        sweep_spec = SweepSpec(**(sweep or {}))
        return run_sweep(domain, source, sweep_spec, use_kernel=domain.kernel_kind != "heuristic")

    def observable(self, field: ComplexField2D, mode: str) -> np.ndarray:
        mode_key = mode.lower()
        if field.metadata.get("kernel_kind") == "scalar_mode_solver":
            if mode_key in {"hsv phase/intensity", "allowed mode"}:
                return observable_image({"complex_field": field.psi, "coupling": np.abs(field.psi)}, mode="hsv")
            if mode_key == "intensity":
                return field.intensity
            if mode_key == "phase":
                return field.phase
        if field.metadata.get("kernel_kind") == "poly_robin_mode_solver":
            if mode_key in {"hsv phase/intensity", "allowed mode"}:
                return observable_image({"complex_field": field.psi, "coupling": np.abs(field.psi)}, mode="hsv")
            if mode_key == "intensity":
                return field.intensity
            if mode_key == "phase":
                return field.phase
            if mode_key == "domain mask":
                return self._field_map(field, "domain_mask")
            if mode_key == "transmitted mode":
                return self._field_map(field, "transmitted_power")
            if mode_key == "reflected mode":
                return self._field_map(field, "reflected_power")
            if mode_key == "incident mode":
                return self._field_map(field, "incident_power")
            if mode_key == "directional channel power":
                return self._field_map(field, "directional_power")
        if mode_key == "hsv phase/intensity":
            return observable_image({"complex_field": field.psi, **field.metadata.get("maps", {})}, mode="hsv")
        if mode_key == "intensity":
            return field.intensity
        if mode_key == "phase":
            return field.phase
        if mode_key == "guided emission":
            return field.metadata.get("maps", {}).get("guided_wave_env", field.intensity)
        if mode_key == "directionality":
            return field.metadata.get("maps", {}).get("directionality", np.zeros(field.grid.shape))
        if mode_key == "interface overlap":
            return field.metadata.get("maps", {}).get("interface_env", np.zeros(field.grid.shape))
        if mode_key == "incident mode":
            return np.abs(self._field_map(field, "incident_component")) ** 2
        if mode_key == "transmitted mode":
            return np.abs(self._field_map(field, "transmitted_component")) ** 2
        if mode_key == "reflected mode":
            return np.abs(self._field_map(field, "reflected_component")) ** 2
        if mode_key == "directional channel power":
            return self._field_map(field, "directional_power")
        if mode_key == "poly robin potential":
            return field.metadata.get("maps", {}).get("poly_robin_potential", field.amplitude)
        if mode_key == "robin boundary residual":
            return field.metadata.get("maps", {}).get("robin_boundary_residual_map", np.zeros(field.grid.shape))
        if mode_key == "solvability density":
            return field.metadata.get("maps", {}).get("solvability_density", np.zeros(field.grid.shape))
        if mode_key == "source density":
            return field.metadata.get("maps", {}).get("source_rhs", np.zeros(field.grid.shape))
        if mode_key == "domain mask":
            return field.metadata.get("maps", {}).get("domain_mask", np.zeros(field.grid.shape))
        raise ValueError(f"Unsupported photonic observable mode: {mode}")

    @staticmethod
    def _field_map(field: ComplexField2D, name: str) -> np.ndarray:
        maps = field.metadata.get("maps", {})
        if name in maps:
            return maps[name]
        if name in field.metadata:
            return field.metadata[name]
        return np.zeros(field.grid.shape, dtype=float)

    def geometry_masks(self, field: ComplexField2D) -> dict:
        params = DomainParams(**{
            key: value
            for key, value in field.metadata["params"].items()
            if key in DomainParams.__dataclass_fields__
        })
        return interface_fields(field.grid.X, field.grid.Y, params)

    def overlay_spec(self, field: ComplexField2D, title: str | None = None) -> dict:
        params = field.metadata.get("params", {})
        source = field.metadata.get("source", {})
        if not source:
            source = {"x": params.get("qd_x", 0.18), "y": params.get("qd_y", 0.0)}
        return {
            "title": title or self._overlay_title(field),
            "x_min": float(field.grid.x.min()),
            "x_max": float(field.grid.x.max()),
            "y_min": float(field.grid.y.min()),
            "y_max": float(field.grid.y.max()),
            "cavity_radius": float(params.get("cavity_radius", 1.1)),
            "guide_y": float(params.get("guide_y", -1.28)),
            "guide_width": float(params.get("guide_width", 0.20)),
            "qd_x": float(source.get("x", params.get("qd_x", 0.18))),
            "qd_y": float(source.get("y", params.get("qd_y", 0.0))),
            "interface_kind": params.get("interface_kind", "sidecoupled_unidirectional"),
            "kernel_kind": field.metadata.get("kernel_kind", params.get("kernel_kind", "parqueting")),
            "model_level": field.metadata.get("model_level", params.get("model_level", "kernel_inspired")),
        }

    @staticmethod
    def _overlay_title(field: ComplexField2D) -> str:
        if field.metadata.get("kernel_kind") == "scalar_mode_solver":
            idx = field.metadata.get("mode_index", 0) + 1
            beta = field.metadata.get("beta_eff", 0.0)
            return f"Reduced scalar mode {idx}  beta={beta:.3f}"
        if field.metadata.get("kernel_kind") == "poly_robin_mode_solver":
            idx = field.metadata.get("mode_index", 0) + 1
            beta = field.metadata.get("beta_eff", 0.0)
            reflection = field.metadata.get("reflection", 0.0)
            transmission = field.metadata.get("transmission", 0.0)
            return f"Poly Robin mode {idx}  beta={beta:.3f}  T/R={transmission:.2f}/{reflection:.2f}"
        return f"Photonic response: {field.metadata.get('kernel_kind', 'unknown')}"

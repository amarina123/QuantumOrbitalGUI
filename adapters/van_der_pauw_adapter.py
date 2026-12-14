"""GUI adapter for the reduced Van der Pauw thin-film benchmark."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import hsv_to_rgb


def _ensure_local_packages() -> None:
    root = Path(__file__).resolve().parents[2]
    for path in (root / "cavity_pr_opt_package" / "cavity_pr_opt", root / "shared_wave"):
        if path.exists() and str(path) not in sys.path:
            sys.path.insert(0, str(path))


_ensure_local_packages()

from cavity_pr_opt.benchmarks import VanDerPauwParams, van_der_pauw_field
from shared_wave import ComplexField2D


class VanDerPauwAdapter:
    def generate_field(self, params: dict | None = None) -> ComplexField2D:
        values = params or {}
        allowed = set(VanDerPauwParams.__dataclass_fields__)
        model_params = VanDerPauwParams(**{key: value for key, value in values.items() if key in allowed})
        return van_der_pauw_field(model_params)

    @staticmethod
    def metrics(field: ComplexField2D) -> dict:
        result = field.metadata["result"]
        diagnostics = field.metadata["diagnostics"]
        return {
            "solver_backend": result["params"].get("solver_backend", "sheet"),
            "sheet_resistance_true": float(result["sheet_resistance_true"]),
            "sheet_resistance_extracted": float(result["sheet_resistance_extracted"]),
            "resistivity": float(result["resistivity"]),
            "resistivity_extracted": float(result["resistivity_extracted"]),
            "resistance_a": float(result["resistance_a"]),
            "resistance_b": float(result["resistance_b"]),
            "raw_sheet_resistance_extracted": float(result["raw_sheet_resistance_extracted"]),
            "raw_resistance_a": float(result["raw_resistance_a"]),
            "raw_resistance_b": float(result["raw_resistance_b"]),
            "finite_contact_correction_factor": float(result["finite_contact_correction_factor"]),
            "vdp_residual": float(result["vdp_residual"]),
            "vdp_iterations": int(result["vdp_iterations"]),
            "vdp_correction_factor": float(result["vdp_correction_factor"]),
            "hall_resistance": float(result["hall_resistance"]),
            "hall_coefficient_extracted": float(result["hall_coefficient_extracted"]),
            "carrier_density": float(result["carrier_density"]),
            "sheet_carrier_density": float(result["sheet_carrier_density"]),
            "hall_mobility": float(result["hall_mobility"]),
            "finite_contact_error": float(result["finite_contact_error"]),
            "resistivity_recovery_error": float(result["resistivity_recovery_error"]),
            "resistance_symmetry_error": float(result["resistance_symmetry_error"]),
            "equal_square_resistance_error": float(result["equal_square_resistance_error"]),
            "vdp_validation_pass": bool(result["vdp_validation_pass"]),
            "current_balance_error": float(result["current_balance_error"]),
            "case_pde_residual": float(diagnostics["case_pde_residual"]),
            "case_current_balance_error": float(diagnostics["case_current_balance_error"]),
            "gl_relaxation_residual": float(diagnostics.get("gl_relaxation_residual", 0.0)),
            "gl_mean_order": float(diagnostics.get("gl_mean_order", 0.0)),
            "gl_superconducting_fraction": float(diagnostics.get("gl_superconducting_fraction", 0.0)),
            "gl_percolates_lr": float(diagnostics.get("gl_percolates_lr", 0.0)),
            "gl_percolates_tb": float(diagnostics.get("gl_percolates_tb", 0.0)),
            "gl_effective_conductance_mean": float(diagnostics.get("gl_effective_conductance_mean", 0.0)),
            "gl_weak_link_fraction": float(diagnostics.get("gl_weak_link_fraction", 0.0)),
            "gl_weak_link_axis_bias": float(diagnostics.get("gl_weak_link_axis_bias", 0.0)),
            "gl_gauge_phase_gradient_rms": float(diagnostics.get("gl_gauge_phase_gradient_rms", 0.0)),
            "gl_raw_phase_wrap_fraction": float(diagnostics.get("gl_raw_phase_wrap_fraction", 0.0)),
            "gl_phase_jump_fraction": float(diagnostics.get("gl_phase_jump_fraction", 0.0)),
            "gl_phase_jump_max": float(diagnostics.get("gl_phase_jump_max", 0.0)),
            "gl_vorticity_abs_sum": float(diagnostics.get("gl_vorticity_abs_sum", 0.0)),
            "gl_vorticity_net": float(diagnostics.get("gl_vorticity_net", 0.0)),
            "gl_magnetic_bz_mean": float(diagnostics.get("gl_magnetic_bz_mean", 0.0)),
            "gl_london_residual_rms": float(diagnostics.get("gl_london_residual_rms", 0.0)),
            "gl_josephson_current_rms": float(diagnostics.get("gl_josephson_current_rms", 0.0)),
        }

    def observable(self, field: ComplexField2D, mode: str) -> np.ndarray:
        maps = field.metadata["maps"]
        mode_key = mode.lower()
        zeros = np.zeros(field.grid.shape, dtype=float)
        if mode_key == "electric potential":
            return maps["potential"]
        if mode_key == "source / sink contacts":
            return self._signed_rgb(maps["source_density"])
        if mode_key == "contact weights":
            return maps["contact_weights"]
        if mode_key == "electric field magnitude":
            return np.hypot(maps["electric_x"], maps["electric_y"])
        if mode_key == "sheet current density":
            return maps["sheet_current_norm"]
        if mode_key == "current vector rgb":
            return self._vector_rgb(maps["sheet_current_x"], maps["sheet_current_y"])
        if mode_key == "joule heating":
            return maps["joule_areal_power"]
        if mode_key == "hall transverse current":
            longitudinal = np.asarray(maps["sheet_current_x"], dtype=float)
            transverse = np.asarray(maps["sheet_current_y"], dtype=float)
            scale = np.percentile(np.hypot(longitudinal, transverse), 99) + 1e-30
            return self._signed_rgb(transverse / scale)
        if mode_key == "gl order |psi|":
            return maps.get("gl_order_abs", zeros)
        if mode_key == "gl phase":
            return maps.get("gl_order_phase", zeros)
        if mode_key == "gl phase unwrapped":
            return maps.get("gl_order_phase_unwrapped", zeros)
        if mode_key == "gl phase jump":
            return maps.get("gl_phase_jump", zeros)
        if mode_key == "gl vorticity":
            return maps.get("gl_vorticity", zeros)
        if mode_key == "gl alpha / disorder":
            return maps.get("gl_alpha", zeros)
        if mode_key == "gl weak links":
            return maps.get("gl_weak_links", zeros)
        if mode_key == "gl effective conductance":
            return maps.get("gl_effective_conductance", zeros)
        if mode_key == "gl free energy":
            return maps.get("gl_free_energy_density", zeros)
        if mode_key == "gl vector potential rgb":
            return self._vector_rgb(
                maps.get("gl_vector_potential_x", zeros),
                maps.get("gl_vector_potential_y", zeros),
            )
        if mode_key == "gl magnetic bz":
            return maps.get("gl_magnetic_bz", zeros)
        if mode_key == "gl gauge phase gradient":
            return self._vector_rgb(
                maps.get("gl_gauge_phase_gradient_x", zeros),
                maps.get("gl_gauge_phase_gradient_y", zeros),
            )
        if mode_key == "gl supercurrent rgb":
            return self._vector_rgb(maps.get("gl_supercurrent_x", zeros), maps.get("gl_supercurrent_y", zeros))
        if mode_key == "josephson link current":
            return self._vector_rgb(
                maps.get("gl_josephson_current_x", zeros),
                maps.get("gl_josephson_current_y", zeros),
            )
        if mode_key == "gl london residual":
            return maps.get("gl_london_residual", zeros)
        raise ValueError(f"Unsupported Van der Pauw observable mode: {mode}")

    @staticmethod
    def overlay_spec(field: ComplexField2D) -> dict:
        params = field.metadata["params"]
        result = field.metadata["result"]
        config = field.metadata["lead_configuration"]
        return {
            "overlay_kind": "van_der_pauw",
            "title": "Van der Pauw sheet solve",
            "x_min": float(field.grid.x.min()),
            "x_max": float(field.grid.x.max()),
            "y_min": float(field.grid.y.min()),
            "y_max": float(field.grid.y.max()),
            "contact_centers": field.metadata["contact_centers"],
            "contact_radius": float(field.metadata["contact_radius"]),
            "lead_case": int(config["case"]),
            "current_positive": config["current_positive"],
            "current_negative": config["current_negative"],
            "voltage_positive": config["voltage_positive"],
            "voltage_negative": config["voltage_negative"],
            "sheet_resistance_true": float(result["sheet_resistance_true"]),
            "sheet_resistance_extracted": float(result["sheet_resistance_extracted"]),
            "raw_sheet_resistance_extracted": float(result["raw_sheet_resistance_extracted"]),
            "resistance_a": float(result["resistance_a"]),
            "resistance_b": float(result["resistance_b"]),
            "raw_resistance_a": float(result["raw_resistance_a"]),
            "raw_resistance_b": float(result["raw_resistance_b"]),
            "finite_contact_correction_factor": float(result["finite_contact_correction_factor"]),
            "vdp_residual": float(result["vdp_residual"]),
            "finite_contact_error": float(result["finite_contact_error"]),
            "resistivity_recovery_error": float(result["resistivity_recovery_error"]),
            "resistance_symmetry_error": float(result["resistance_symmetry_error"]),
            "equal_square_resistance_error": float(result["equal_square_resistance_error"]),
            "vdp_validation_pass": bool(result["vdp_validation_pass"]),
            "hall_coefficient_extracted": float(result["hall_coefficient_extracted"]),
            "magnetic_field": float(params["magnetic_field"]),
            "model_level": field.metadata["model_level"],
            "solver_backend": params.get("solver_backend", "sheet"),
        }

    @staticmethod
    def _signed_rgb(values: np.ndarray) -> np.ndarray:
        arr = np.nan_to_num(np.asarray(values, dtype=float))
        scale = float(np.percentile(np.abs(arr), 99))
        normalized = np.clip(arr / (scale + 1e-30), -1.0, 1.0)
        positive = np.clip(normalized, 0.0, 1.0)
        negative = np.clip(-normalized, 0.0, 1.0)
        rgb = np.zeros((*arr.shape, 3), dtype=float)
        rgb[..., 0] = 0.95 * positive
        rgb[..., 1] = 0.15 + 0.65 * negative + 0.25 * positive
        rgb[..., 2] = 0.95 * negative
        return rgb

    @staticmethod
    def _vector_rgb(x_values: np.ndarray, y_values: np.ndarray) -> np.ndarray:
        x_arr = np.nan_to_num(np.asarray(x_values, dtype=float))
        y_arr = np.nan_to_num(np.asarray(y_values, dtype=float))
        magnitude = np.hypot(x_arr, y_arr)
        hue = (np.arctan2(y_arr, x_arr) + np.pi) / (2.0 * np.pi)
        value = np.clip(magnitude / (np.percentile(magnitude, 99) + 1e-30), 0.0, 1.0)
        saturation = np.ones_like(value)
        return hsv_to_rgb(np.stack((hue, saturation, value), axis=-1))

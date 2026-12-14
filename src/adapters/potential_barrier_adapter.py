"""GUI adapter for analytic scalar potential-barrier scattering."""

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

from cavity_pr_opt.benchmarks import PotentialBarrierParams, potential_barrier_field
from shared_wave import ComplexField2D


class PotentialBarrierAdapter:
    def generate_field(self, params: dict | None = None) -> ComplexField2D:
        values = params or {}
        allowed = set(PotentialBarrierParams.__dataclass_fields__)
        model_params = PotentialBarrierParams(**{key: value for key, value in values.items() if key in allowed})
        return potential_barrier_field(model_params)

    @staticmethod
    def metrics(field: ComplexField2D) -> dict:
        coefficients = field.metadata["coefficients"]
        power = coefficients["power"]
        interfaces = coefficients["interfaces"]
        return {
            "R": float(coefficients["R"]),
            "T": float(coefficients["T"]),
            "energy_balance_error": float(coefficients["energy_balance_error"]),
            "P_incident": float(power["incident"]),
            "P_reflected": float(power["reflected"]),
            "P_slab_forward": float(power["slab_forward"]),
            "P_slab_backward": float(power["slab_backward"]),
            "P_slab_net": float(power["slab_net"]),
            "P_transmitted": float(power["transmitted"]),
            "left_E_residual": float(interfaces["left"]["E_residual"]),
            "left_H_residual": float(interfaces["left"]["H_residual"]),
            "right_E_residual": float(interfaces["right"]["E_residual"]),
            "right_H_residual": float(interfaces["right"]["H_residual"]),
            "array_backend_used": coefficients.get("array_backend_used", "numpy"),
        }

    def observable(self, field: ComplexField2D, mode: str, phase_offset: float = 0.0) -> np.ndarray:
        rotated = field.psi * np.exp(-1j * float(phase_offset))
        mode_key = mode.lower()
        if mode_key in {"instantaneous wavefunction", "instantaneous e field"}:
            return self._signed_rgb(np.real(rotated))
        if mode_key in {"instantaneous derivative", "instantaneous h field"}:
            derivative = field.metadata["derivative_field"] * np.exp(-1j * float(phase_offset))
            return self._signed_rgb(np.real(derivative))
        if mode_key in {"probability density", "intensity"}:
            return np.abs(field.psi) ** 2
        if mode_key == "phase":
            return np.angle(rotated)
        if mode_key == "potential":
            return field.metadata["maps"]["potential"]
        if mode_key == "hsv phase/intensity":
            amplitude = np.abs(field.psi)
            value = amplitude / (np.percentile(amplitude, 99) + 1e-12)
            hue = (np.angle(rotated) + np.pi) / (2.0 * np.pi)
            saturation = np.ones_like(value)
            return hsv_to_rgb(
                np.stack(
                    (
                        np.clip(hue, 0.0, 1.0),
                        saturation,
                        np.clip(value, 0.0, 1.0),
                    ),
                    axis=-1,
                )
            )
        component_names = {
            "incident component": ("incident", "left_mask"),
            "reflected component": ("reflected", "left_mask"),
            "transmitted component": ("transmitted", "right_mask"),
        }
        if mode_key in component_names:
            component_name, mask_name = component_names[mode_key]
            component = field.metadata["maps"][component_name] * np.exp(-1j * float(phase_offset))
            mask = field.metadata["maps"][mask_name]
            return self._signed_rgb(np.where(mask, np.real(component), 0.0))
        if mode_key in {"probability current (conserved)", "net power flux (conserved)"}:
            return self._current_rgb(field)
        if mode_key in {"directional current components", "directional power components"}:
            return self._directional_current_rgb(field)
        raise ValueError(f"Unsupported potential-barrier observable mode: {mode}")

    @staticmethod
    def overlay_spec(field: ComplexField2D) -> dict:
        params = field.metadata["params"]
        coefficients = field.metadata["coefficients"]
        half_width = 0.5 * float(params["barrier_width"])
        center = float(params["barrier_center"])
        return {
            "overlay_kind": "potential_barrier",
            "title": "Plane wave / potential barrier",
            "x_min": float(field.grid.x.min()),
            "x_max": float(field.grid.x.max()),
            "y_min": float(field.grid.y.min()),
            "y_max": float(field.grid.y.max()),
            "barrier_left": center - half_width,
            "barrier_right": center + half_width,
            "energy": float(params["energy"]),
            "potential_left": float(params["potential_left"]),
            "potential_barrier": float(params["potential_barrier"]),
            "potential_right": float(params["potential_right"]),
            "R": float(coefficients["R"]),
            "T": float(coefficients["T"]),
            "energy_balance_error": float(coefficients["energy_balance_error"]),
            "power": coefficients["power"],
            "interfaces": coefficients["interfaces"],
            "array_backend_used": coefficients.get("array_backend_used", "numpy"),
            "model_level": field.metadata["model_level"],
        }

    @staticmethod
    def _signed_rgb(values: np.ndarray) -> np.ndarray:
        arr = np.nan_to_num(np.asarray(values, dtype=float))
        scale = float(np.percentile(np.abs(arr), 99))
        normalized = np.clip(arr / (scale + 1e-12), -1.0, 1.0)
        positive = np.clip(normalized, 0.0, 1.0)
        negative = np.clip(-normalized, 0.0, 1.0)
        rgb = np.zeros((*arr.shape, 3), dtype=float)
        rgb[..., 0] = positive
        rgb[..., 1] = 0.25 * positive + 0.55 * negative
        rgb[..., 2] = negative
        return rgb

    @staticmethod
    def _current_rgb(field: ComplexField2D) -> np.ndarray:
        current = np.asarray(field.metadata["maps"]["probability_current_density"], dtype=float)
        normalized = np.clip(current, -1.0, 1.0)
        rgb = np.zeros((*current.shape, 3), dtype=float)
        rgb[..., 1] = np.clip(normalized, 0.0, 1.0)
        rgb[..., 0] = np.clip(-normalized, 0.0, 1.0)
        rgb[..., 2] = 0.15 + 0.35 * np.abs(normalized)
        return rgb

    @staticmethod
    def _directional_current_rgb(field: ComplexField2D) -> np.ndarray:
        maps = field.metadata["maps"]
        power = field.metadata["coefficients"]["power"]
        forward = np.zeros(field.grid.shape, dtype=float)
        backward = np.zeros(field.grid.shape, dtype=float)
        forward[maps["left_mask"]] = power["incident"]
        backward[maps["left_mask"]] = power["reflected"]
        forward[maps["barrier_mask"]] = power["slab_forward"]
        backward[maps["barrier_mask"]] = power["slab_backward"]
        forward[maps["right_mask"]] = power["transmitted"]

        scale = max(float(power["incident"]), 1e-12)
        rgb = np.zeros((*field.grid.shape, 3), dtype=float)
        rgb[..., 0] = np.clip(backward / scale, 0.0, 1.0)
        rgb[..., 1] = np.clip(forward / scale, 0.0, 1.0)
        rgb[..., 2] = 0.12 * np.clip((forward - backward) / scale, 0.0, 1.0)
        return rgb

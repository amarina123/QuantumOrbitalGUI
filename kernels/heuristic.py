from __future__ import annotations

import numpy as np

from shared_wave import Grid2D

from ..config import DomainParams, QDSource
from ..geometry import interface_fields
from .base import Array, PhotonicKernel


def cavity_qd_transport_heuristic(uv: Array, p: DomainParams, s: QDSource) -> dict:
    x, y = uv[..., 0], uv[..., 1]
    qx, qy = s.x, s.y
    r_c = np.sqrt(x*x + y*y)
    theta = np.arctan2(y, x)
    r_qd = np.sqrt((x - qx) ** 2 + (y - qy) ** 2)

    cavity_env = np.exp(-((r_c / p.cavity_radius) ** 6))
    qd_env = np.exp(-(r_qd**2) / (s.size**2))
    ifields = interface_fields(x, y, p)
    waveguide_env = ifields["waveguide_env"]
    interface_env = ifields["interface_env"]
    guide_offset = float(ifields["guide_offset"])

    eps = 1e-9
    x_inv = (p.cavity_radius**2) * x / (x*x + y*y + eps)
    y_inv = (p.cavity_radius**2) * y / (x*x + y*y + eps)
    r_qd_inv = np.sqrt((x_inv - qx) ** 2 + (y_inv - qy) ** 2)
    reflected_qd_env = np.exp(-(r_qd_inv**2) / (0.14**2))

    right_bias = 0.5 * (1.0 + np.tanh(2.8 * (x - 0.05)))
    angular_bias = 0.5 * (1.0 + 0.8 * np.cos(theta - 0.15))
    unidirectional_weight = np.clip(0.35 + 0.65 * right_bias * angular_bias, 0.0, 1.0)

    optical_path = np.sqrt((x - qx) ** 2 + (1.55 * (y - qy)) ** 2)
    phase = p.k * optical_path - 0.65 * reflected_qd_env + 1.2 * interface_env

    coupling = np.exp(-1.8 * r_qd) * cavity_env * (0.20 + 0.80 * interface_env)
    coupling *= (0.55 + 0.45 * unidirectional_weight)

    amplitude = cavity_env * (0.22 + 0.68 * qd_env + 0.42 * reflected_qd_env)
    amplitude += 0.95 * interface_env * (0.35 + 0.65 * unidirectional_weight)
    amplitude *= (0.65 + 0.35 * np.exp(-0.55 * np.maximum(x, 0.0)))

    right_channel = np.exp(-(((x - 1.55) / 0.95) ** 2 + ((y - guide_offset) / max(p.guide_width, 0.12)) ** 2))
    left_channel = np.exp(-(((x + 1.55) / 1.0) ** 2 + ((y - guide_offset) / max(p.guide_width, 0.12)) ** 2))
    directionality = coupling * (1.25 * right_channel - 0.35 * left_channel) * unidirectional_weight
    complex_field = s.strength * amplitude * np.exp(1j * phase)

    return {
        "complex_field": complex_field,
        "amplitude": amplitude,
        "phase": np.angle(complex_field),
        "cavity_env": cavity_env,
        "waveguide_env": waveguide_env,
        "interface_env": interface_env,
        "qd_env": qd_env,
        "reflected_qd_env": reflected_qd_env,
        "coupling": coupling,
        "directionality": directionality,
        "guide_offset": np.array(guide_offset, dtype=float),
        "model_level": "visualization_heuristic",
    }


class HeuristicCavityWaveguideKernel(PhotonicKernel):
    name = "heuristic"
    model_level = "visualization_heuristic"

    def field(self, grid: Grid2D, params: DomainParams, source: QDSource):
        uv = np.stack((grid.X, grid.Y), axis=-1)
        legacy = self.legacy_field(uv, params, source)
        return self._legacy_to_complex_field(
            grid,
            legacy,
            {
                "kernel_kind": self.name,
                "model_level": self.model_level,
                "physical_status": "qualitative visualization heuristic",
            },
        )

    def legacy_field(self, uv: Array, params: DomainParams, source: QDSource) -> dict:
        return cavity_qd_transport_heuristic(uv, params, source)

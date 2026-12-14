from __future__ import annotations

import numpy as np

from shared_wave import ComplexField2D, Grid2D

from ..config import DomainParams, QDSource
from .base import PhotonicKernel


def coupled_mode_amplitude(
    omega: np.ndarray | float,
    omega0: float = 1.0,
    kappa_i: float = 0.08,
    kappa_e: float = 0.16,
    s_in: complex = 1.0,
) -> np.ndarray:
    return np.sqrt(kappa_e) * s_in / (1j * (omega0 - omega) + 0.5 * (kappa_i + kappa_e))


def coupled_mode_transmission(
    omega: np.ndarray | float,
    omega0: float = 1.0,
    kappa_i: float = 0.08,
    kappa_e: float = 0.16,
) -> np.ndarray:
    denom = 1j * (omega - omega0) + 0.5 * (kappa_i + kappa_e)
    return np.abs(1.0 - kappa_e / denom) ** 2


class CoupledModeReferenceModel(PhotonicKernel):
    name = "coupled_mode_reference"
    model_level = "reduced_photonic_reference"

    def field(self, grid: Grid2D, params: DomainParams, source: QDSource) -> ComplexField2D:
        guide_env = np.exp(-((grid.Y - params.guide_y) / max(params.guide_width, 1e-6)) ** 2)
        cavity_env = np.exp(-((np.sqrt(grid.X**2 + grid.Y**2) - params.cavity_radius) / 0.25) ** 2)
        amplitude = coupled_mode_amplitude(params.k, omega0=5.0)
        psi = amplitude * (0.35 * cavity_env + 0.65 * guide_env * np.exp(1j * params.k * grid.X))
        return ComplexField2D(
            grid=grid,
            psi=psi,
            metadata={
                "kernel_kind": self.name,
                "model_level": self.model_level,
                "physical_status": "coupled-mode reference surface, not a full spatial EM solve",
                "source": source.__dict__,
            },
        )

    def legacy_field(self, uv, params: DomainParams, source: QDSource) -> dict:
        x, y = uv[..., 0], uv[..., 1]
        guide_env = np.exp(-((y - params.guide_y) / max(params.guide_width, 1e-6)) ** 2)
        cavity_env = np.exp(-((np.sqrt(x**2 + y**2) - params.cavity_radius) / 0.25) ** 2)
        amplitude = coupled_mode_amplitude(params.k, omega0=5.0)
        psi = amplitude * (0.35 * cavity_env + 0.65 * guide_env * np.exp(1j * params.k * x))
        coupling = np.abs(psi) * cavity_env * guide_env
        return {
            "complex_field": psi,
            "amplitude": np.abs(psi),
            "phase": np.angle(psi),
            "cavity_env": cavity_env,
            "waveguide_env": guide_env,
            "interface_env": cavity_env * guide_env,
            "qd_env": np.exp(-((x - source.x) ** 2 + (y - source.y) ** 2) / source.size**2),
            "reflected_qd_env": np.zeros_like(x),
            "coupling": coupling,
            "directionality": guide_env * np.tanh(x),
            "guide_offset": np.array(params.guide_y, dtype=float),
            "model_level": self.model_level,
        }

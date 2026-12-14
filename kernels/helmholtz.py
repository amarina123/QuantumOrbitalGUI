from __future__ import annotations

import numpy as np
from scipy.special import hankel1

from shared_wave import Grid2D

from ..config import DomainParams, QDSource
from ..geometry import interface_fields
from .base import Array, PhotonicKernel


def helmholtz_green_2d(r: Array, k: float, eps: float = 1e-9) -> Array:
    """2D scalar Helmholtz Green function (i/4) H_0^(1)(k r)."""
    return 0.25j * hankel1(0, k * np.maximum(r, eps))


def helmholtz_free_asymptotic(r: Array, k: float, eps: float = 1e-9) -> Array:
    """Asymptotic outgoing-wave placeholder exp(i k r)/sqrt(r)."""
    return np.exp(1j * k * r) / np.sqrt(np.maximum(r, eps))


class Helmholtz2DGreenKernel(PhotonicKernel):
    name = "helmholtz_2d"
    model_level = "reduced_photonic_reference"

    def field(self, grid: Grid2D, params: DomainParams, source: QDSource):
        uv = np.stack((grid.X, grid.Y), axis=-1)
        legacy = self.legacy_field(uv, params, source)
        return self._legacy_to_complex_field(
            grid,
            legacy,
            {
                "kernel_kind": self.name,
                "model_level": self.model_level,
                "physical_status": "scalar 2D Helmholtz Green reference, regularized near source",
            },
        )

    def legacy_field(self, uv: Array, params: DomainParams, source: QDSource) -> dict:
        x, y = uv[..., 0], uv[..., 1]
        r_source = np.sqrt((x - source.x) ** 2 + (y - source.y) ** 2)
        ifields = interface_fields(x, y, params)
        cavity_env = np.exp(-((np.sqrt(x*x + y*y) / params.cavity_radius) ** 6))
        waveguide_env = ifields["waveguide_env"]
        interface_env = ifields["interface_env"]
        psi = source.strength * helmholtz_green_2d(r_source, params.k)
        psi *= 0.55 * cavity_env + 0.45 * interface_env + 0.25 * waveguide_env
        coupling = np.abs(psi) * interface_env
        return {
            "complex_field": psi,
            "amplitude": np.abs(psi),
            "phase": np.angle(psi),
            "cavity_env": cavity_env,
            "waveguide_env": waveguide_env,
            "interface_env": interface_env,
            "qd_env": np.exp(-(r_source**2) / source.size**2),
            "reflected_qd_env": np.zeros_like(x),
            "coupling": coupling,
            "directionality": coupling * np.tanh(x),
            "guide_offset": ifields["guide_offset"],
            "model_level": self.model_level,
        }

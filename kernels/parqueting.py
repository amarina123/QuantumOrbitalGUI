from __future__ import annotations

import numpy as np

from shared_wave import Grid2D

from ..config import DomainParams, QDSource
from ..geometry import interface_fields
from .base import Array, PhotonicKernel
from .helmholtz import helmholtz_green_2d


class ParquetingReflectionKernel(PhotonicKernel):
    """Symmetry-motivated reflection/image kernel.

    This is a reduced exploratory model, not a validated Maxwell solver.
    """

    name = "parqueting"
    model_level = "kernel_inspired"

    def __init__(self, params: DomainParams | None = None, source: QDSource | None = None):
        self.p = params
        self.s = source

    def field(self, grid: Grid2D, params: DomainParams, source: QDSource):
        uv = np.stack((grid.X, grid.Y), axis=-1)
        legacy = self.legacy_field(uv, params, source)
        return self._legacy_to_complex_field(
            grid,
            legacy,
            {
                "kernel_kind": self.name,
                "model_level": self.model_level,
                "physical_status": "symmetry-motivated reduced model; requires benchmark validation",
                "boundary_condition_kind": params.boundary_condition_kind,
            },
        )

    def legacy_field(self, uv: Array, params: DomainParams, source: QDSource) -> dict:
        return ParquetingKernel(params, source).field_from_kernel(uv)


class ParquetingKernel:
    """Compatibility class for the original parqueting API."""

    def __init__(self, params: DomainParams, source: QDSource):
        self.p = params
        self.s = source

    def _G_disc(self, z: Array, zeta: complex) -> Array:
        """Radius-aware disk Green-function-like term via unit-disk rescaling."""
        radius = max(float(self.p.cavity_radius), 1e-12)
        z_unit = z / radius
        zeta_unit = complex(zeta) / radius
        num = 1.0 - np.conjugate(z_unit) * zeta_unit
        den = zeta_unit - z_unit
        return np.log(np.abs(num / (den + 1e-15)) ** 2 + 1e-15)

    def _N_disc_placeholder(self, z: Array, zeta: complex) -> Array:
        """
        Placeholder Neumann-like term. This is not a rigorous Neumann Green
        function. Use only for exploratory weighting until replaced by a
        boundary-correct kernel.
        """
        return -self._G_disc(z, zeta)

    def _N_disc_toy(self, z: Array, zeta: complex) -> Array:
        return self._N_disc_placeholder(z, zeta)

    def _helmholtz_free(self, z: Array, zeta: complex, k: float) -> Array:
        r = np.abs(z - zeta)
        return helmholtz_green_2d(r, k)

    def _z_circle_image(self, zeta: complex) -> complex:
        return (self.p.cavity_radius**2) / np.conjugate(zeta + 1e-15)

    def _z_reflect_horizontal(self, zeta: complex, y_ref: float) -> complex:
        return complex(zeta.real, 2.0 * y_ref - zeta.imag)

    def _z_reflect_vertical(self, zeta: complex, x_ref: float) -> complex:
        return complex(2.0 * x_ref - zeta.real, zeta.imag)

    def kernel_first(self, z: Array) -> Array:
        interface_kind = self.p.interface_kind
        zeta = complex(self.s.x, self.s.y)
        lam = self.p.robin_lambda
        eta_img = self.p.eta_img
        eta_guide = self.p.eta_guide
        k = self.p.k

        G0 = self._G_disc(z, zeta)
        N0 = self._N_disc_placeholder(z, zeta)
        zeta_c = self._z_circle_image(zeta)
        Gc = self._G_disc(z, zeta_c)

        if interface_kind == "through_cavity":
            zeta_g = self._z_reflect_horizontal(zeta, 0.0)
            Gg = self._helmholtz_free(z, zeta_g, k)
        elif interface_kind == "sidecoupled_unidirectional":
            zeta_g = self._z_reflect_horizontal(zeta, self.p.guide_y)
            Gg = self._helmholtz_free(z, zeta_g, k)
        elif interface_kind == "tapered_collector":
            zeta_g = self._z_reflect_horizontal(zeta, self.p.guide_y + 0.45)
            zeta_v = self._z_reflect_vertical(zeta, 0.75)
            Gg = 0.65 * self._helmholtz_free(z, zeta_g, k) + 0.35 * self._helmholtz_free(z, zeta_v, k)
        elif interface_kind == "arc_coupler":
            theta_shift = -0.55
            radius = self.p.cavity_radius + 0.22
            zeta_arc = complex(radius * np.cos(theta_shift), radius * np.sin(theta_shift))
            Gg = 0.75 * self._helmholtz_free(z, zeta_arc, k) + 0.25 * self._G_disc(z, zeta_arc)
        elif interface_kind == "evanescent_notch":
            zeta_v = self._z_reflect_vertical(zeta, self.p.cavity_radius + 0.18)
            zeta_g = self._z_reflect_horizontal(zeta, 0.0)
            Gg = 0.75 * self._helmholtz_free(z, zeta_v, k) + 0.25 * self._helmholtz_free(z, zeta_g, k)
        else:
            raise ValueError(f"Unsupported interface_kind: {interface_kind}")

        return (1.0 - lam) * G0 + lam * N0 + eta_img * Gc + eta_guide * Gg

    def field_from_kernel(self, uv: Array) -> dict:
        x, y = uv[..., 0], uv[..., 1]
        z = x + 1j * y
        r = np.sqrt(x*x + y*y)
        r_qd = np.sqrt((x - self.s.x) ** 2 + (y - self.s.y) ** 2)
        qd_env = np.exp(-(r_qd**2) / (self.s.size**2))
        cavity_env = np.exp(-((r / self.p.cavity_radius) ** 4))
        ifields = interface_fields(x, y, self.p)
        waveguide_env = ifields["waveguide_env"]
        interface_env = ifields["interface_env"]
        guide_offset = float(ifields["guide_offset"])
        reflected_qd_env = np.exp(-(np.abs(z - self._z_circle_image(complex(self.s.x, self.s.y))) ** 2) / (0.14**2))
        K = self.kernel_first(z)
        complex_field = self.s.strength * (0.25 + 0.75 * qd_env) * np.exp(0.15 * K.astype(np.complex128))
        amplitude = np.abs(complex_field)
        theta = np.arctan2(y, x)
        right_bias = 0.5 * (1.0 + np.tanh(2.5 * x))
        angular_bias = 0.5 * (1.0 + 0.8 * np.cos(theta - 0.15))
        unidirectional_weight = np.clip(0.35 + 0.65 * right_bias * angular_bias, 0.0, 1.0)
        coupling = cavity_env * (0.35 + 0.65 * qd_env) * (0.25 + 0.75 * interface_env)
        coupling *= (0.55 + 0.45 * unidirectional_weight)
        right_channel = np.exp(-(((x - 1.55) / 0.95) ** 2 + ((y - guide_offset) / max(self.p.guide_width, 0.12)) ** 2))
        left_channel = np.exp(-(((x + 1.55) / 1.0) ** 2 + ((y - guide_offset) / max(self.p.guide_width, 0.12)) ** 2))
        directionality = coupling * (1.25 * right_channel - 0.35 * left_channel) * unidirectional_weight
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
            "model_level": "kernel_inspired",
            "boundary_condition_kind": self.p.boundary_condition_kind,
        }

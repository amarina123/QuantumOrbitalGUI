from __future__ import annotations

import numpy as np

from shared_wave import Grid2D

from ..config import DomainParams, QDSource
from ..geometry import interface_fields
from .base import Array, PhotonicKernel
from .helmholtz import helmholtz_green_2d


def _normalized_complex(field: Array, eps: float = 1e-12) -> Array:
    scale = float(np.nanmax(np.abs(field)))
    if scale <= eps:
        return field
    return field / scale


def _direction_weights(interface_kind: str) -> tuple[float, float]:
    if interface_kind == "sidecoupled_unidirectional":
        return 1.0, 0.22
    if interface_kind == "tapered_collector":
        return 0.88, 0.35
    if interface_kind == "arc_coupler":
        return 0.70, 0.55
    if interface_kind == "evanescent_notch":
        return 0.62, 0.48
    return 0.72, 0.72


def _guide_envelope(waveguide_env: Array) -> Array:
    env = np.nan_to_num(np.asarray(waveguide_env, dtype=float))
    max_env = float(np.nanmax(env))
    if max_env <= 1e-12:
        return np.zeros_like(env)
    return np.sqrt(np.clip(env / max_env, 0.0, 1.0))


def _guide_path_coordinate(x: Array, y: Array, p: DomainParams, s: QDSource) -> tuple[Array, float]:
    kind = p.interface_kind
    guide_width = max(float(p.guide_width), 1e-6)
    if kind in {"through_cavity", "sidecoupled_unidirectional", "tapered_collector"}:
        return x - s.x, 0.30 + guide_width
    if kind == "arc_coupler":
        radius = max(float(p.cavity_radius), 1e-9) + 0.22
        target_theta = -0.55
        theta = np.arctan2(y, x)
        return radius * np.angle(np.exp(1j * (theta - target_theta))), 0.28
    if kind == "evanescent_notch":
        launch_x = max(float(p.cavity_radius), 1e-9) + 0.16
        return x - launch_x, 0.22 + guide_width
    return x - s.x, 0.30 + guide_width


def qd_guided_emission_field(uv: Array, p: DomainParams, s: QDSource) -> dict:
    """Scalar QD-emission plus guided-mode ansatz.

    This is a reduced exploratory model: a regularized outgoing 2D source is
    coupled into counter-propagating guided waves through the selected interface
    envelope. It is meant to expose mode/coupling structure in the GUI, not to
    replace full-vector electromagnetic simulation.
    """
    x, y = uv[..., 0], uv[..., 1]
    r = np.sqrt(x*x + y*y)
    r_source = np.sqrt((x - s.x) ** 2 + (y - s.y) ** 2)
    ifields = interface_fields(x, y, p)
    waveguide_env = ifields["waveguide_env"]
    interface_env = ifields["interface_env"]
    rim_env = ifields["rim_env"]
    guide_offset = float(ifields["guide_offset"])

    radius = max(float(p.cavity_radius), 1e-9)
    guide_width = max(float(p.guide_width), 1e-6)
    k = max(float(p.k), 1e-9)
    source_size = max(float(s.size), 1e-6)
    phase_offset = float(getattr(p, "phase_offset", 0.0))

    cavity_env = np.exp(-((r / radius) ** 6))
    qd_env = np.exp(-(r_source**2) / source_size**2)
    regularized_r = np.sqrt(r_source**2 + (0.65 * source_size) ** 2)
    qd_emit = _normalized_complex(helmholtz_green_2d(regularized_r, k))
    qd_component = qd_emit * np.exp(-1j * phase_offset) * (0.72 * cavity_env + 0.28 * rim_env)

    guide_mode_env = _guide_envelope(waveguide_env)
    path_coordinate, gate_scale = _guide_path_coordinate(x, y, p, s)
    right_weight, left_weight = _direction_weights(p.interface_kind)
    right_gate = 0.5 * (1.0 + np.tanh(path_coordinate / gate_scale))
    left_gate = 0.5 * (1.0 + np.tanh(-path_coordinate / gate_scale))
    right_guided_wave = (
        right_weight
        * right_gate
        * guide_mode_env
        * np.exp(1j * (k * path_coordinate - 0.55 * phase_offset))
    )
    left_guided_wave = (
        left_weight
        * left_gate
        * guide_mode_env
        * np.exp(-1j * (k * path_coordinate + 0.55 * phase_offset))
    )

    interface_drive = 0.25 + 0.75 * float(np.nanmax(interface_env))
    source_cavity_drive = 0.35 + 0.65 * np.exp(-((np.sqrt(s.x**2 + s.y**2) / radius) ** 4))
    guided_component = p.eta_guide * interface_drive * source_cavity_drive * (right_guided_wave + left_guided_wave)

    rim_feedback = p.eta_img * rim_env * np.exp(1j * k * (r - radius))
    complex_field = s.strength * (0.68 * qd_component + guided_component + 0.18 * rim_feedback)
    amplitude = np.abs(complex_field)
    guided_wave_env = np.abs(guided_component) ** 2
    coupling = np.abs(qd_component) * (0.30 + 0.70 * interface_env) + np.sqrt(guided_wave_env)
    directionality = (np.abs(right_guided_wave) ** 2 - np.abs(left_guided_wave) ** 2) * guide_mode_env

    return {
        "complex_field": complex_field,
        "amplitude": amplitude,
        "phase": np.angle(complex_field),
        "cavity_env": cavity_env,
        "waveguide_env": waveguide_env,
        "guide_mode_env": guide_mode_env,
        "guide_path_coordinate": path_coordinate,
        "interface_env": interface_env,
        "qd_env": qd_env,
        "qd_emission_env": np.abs(qd_component) ** 2,
        "guided_wave_env": guided_wave_env,
        "right_guided_wave": right_guided_wave,
        "left_guided_wave": left_guided_wave,
        "reflected_qd_env": rim_env,
        "coupling": coupling,
        "directionality": directionality,
        "guide_offset": np.array(guide_offset, dtype=float),
        "model_level": "reduced_photonic_reference",
        "physical_status": "scalar guided-emission ansatz; not full-vector Maxwell",
    }


class GuidedEmissionKernel(PhotonicKernel):
    name = "guided_emission"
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
                "physical_status": legacy["physical_status"],
                "source": source.__dict__,
            },
        )

    def legacy_field(self, uv: Array, params: DomainParams, source: QDSource) -> dict:
        return qd_guided_emission_field(uv, params, source)

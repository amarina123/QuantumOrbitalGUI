from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from shared_wave import ComplexField2D, Grid2D


@dataclass(frozen=True)
class PlaneWaveBarrierParams:
    """Normalized scalar EM parameters for a dielectric slab at normal incidence."""

    n_left: float = 1.0
    n_barrier: float = 2.0
    n_right: float = 1.0
    wavelength: float = 1.0
    barrier_center: float = 0.0
    barrier_width: float = 0.8
    x_extent: float = 4.0
    y_extent: float = 2.0
    grid_nx: int = 320
    grid_ny: int = 160

    def __post_init__(self) -> None:
        if min(self.n_left, self.n_barrier, self.n_right) <= 0:
            raise ValueError("Refractive indices must be positive")
        if self.wavelength <= 0:
            raise ValueError("wavelength must be positive")
        if self.barrier_width <= 0:
            raise ValueError("barrier_width must be positive")
        if self.x_extent <= 0 or self.y_extent <= 0:
            raise ValueError("domain extents must be positive")
        if self.grid_nx < 4 or self.grid_ny < 4:
            raise ValueError("grid sizes must be at least 4")
        if abs(self.barrier_center) + 0.5 * self.barrier_width >= self.x_extent:
            raise ValueError("dielectric slab must fit inside the x domain")


def solve_slab_coefficients(params: PlaneWaveBarrierParams) -> dict[str, complex | float]:
    """Solve tangential E and H continuity at both slab interfaces.

    The media are assumed lossless, isotropic, and nonmagnetic. At normal
    incidence their normalized wave admittance is proportional to refractive
    index, so H/H_inc = (n/n_left) (E_forward - E_backward).
    """
    k0 = 2.0 * np.pi / params.wavelength
    k1 = k0 * params.n_left
    k2 = k0 * params.n_barrier
    k3 = k0 * params.n_right
    width = params.barrier_width
    forward = np.exp(1j * k2 * width)
    backward = np.exp(-1j * k2 * width)

    matrix = np.array(
        [
            [1.0, -1.0, -1.0, 0.0],
            [-k1, -k2, k2, 0.0],
            [0.0, forward, backward, -1.0],
            [0.0, k2 * forward, -k2 * backward, -k3],
        ],
        dtype=np.complex128,
    )
    rhs = np.array([-1.0, -k1, 0.0, 0.0], dtype=np.complex128)
    reflection_amplitude, internal_forward, internal_backward, transmission_amplitude = np.linalg.solve(matrix, rhs)

    reflection = float(abs(reflection_amplitude) ** 2)
    transmission = float((k3 / k1) * abs(transmission_amplitude) ** 2)
    slab_forward_power = float((k2 / k1) * abs(internal_forward) ** 2)
    slab_backward_power = float((k2 / k1) * abs(internal_backward) ** 2)

    e_left_outer = 1.0 + reflection_amplitude
    e_left_inner = internal_forward + internal_backward
    h_left_outer = 1.0 - reflection_amplitude
    h_left_inner = (params.n_barrier / params.n_left) * (internal_forward - internal_backward)

    e_right_inner = internal_forward * forward + internal_backward * backward
    e_right_outer = transmission_amplitude
    h_right_inner = (params.n_barrier / params.n_left) * (
        internal_forward * forward - internal_backward * backward
    )
    h_right_outer = (params.n_right / params.n_left) * transmission_amplitude

    return {
        "r": reflection_amplitude,
        "a": internal_forward,
        "b": internal_backward,
        "t": transmission_amplitude,
        "R": reflection,
        "T": transmission,
        "energy_balance_error": float(abs(1.0 - reflection - transmission)),
        "power": {
            "incident": 1.0,
            "reflected": reflection,
            "slab_forward": slab_forward_power,
            "slab_backward": slab_backward_power,
            "slab_net": slab_forward_power - slab_backward_power,
            "transmitted": transmission,
        },
        "interfaces": {
            "left": {
                "E_outer": e_left_outer,
                "E_inner": e_left_inner,
                "H_outer_normalized": h_left_outer,
                "H_inner_normalized": h_left_inner,
                "E_residual": float(abs(e_left_outer - e_left_inner)),
                "H_residual": float(abs(h_left_outer - h_left_inner)),
            },
            "right": {
                "E_inner": e_right_inner,
                "E_outer": e_right_outer,
                "H_inner_normalized": h_right_inner,
                "H_outer_normalized": h_right_outer,
                "E_residual": float(abs(e_right_inner - e_right_outer)),
                "H_residual": float(abs(h_right_inner - h_right_outer)),
            },
        },
        "k_left": float(k1),
        "k_barrier": float(k2),
        "k_right": float(k3),
    }


def plane_wave_barrier_field(params: PlaneWaveBarrierParams) -> ComplexField2D:
    """Return the complex scalar electric-field phasor across a dielectric slab."""
    coefficients = solve_slab_coefficients(params)
    x = np.linspace(-params.x_extent, params.x_extent, params.grid_nx)
    y = np.linspace(-params.y_extent, params.y_extent, params.grid_ny)
    X, Y = np.meshgrid(x, y)
    grid = Grid2D(
        x=x,
        y=y,
        X=X,
        Y=Y,
        dx=float(x[1] - x[0]),
        dy=float(y[1] - y[0]),
        units="normalized",
    )

    left_edge = params.barrier_center - 0.5 * params.barrier_width
    right_edge = params.barrier_center + 0.5 * params.barrier_width
    left_mask = X < left_edge
    barrier_mask = (X >= left_edge) & (X <= right_edge)
    right_mask = X > right_edge

    r = complex(coefficients["r"])
    a = complex(coefficients["a"])
    b = complex(coefficients["b"])
    t = complex(coefficients["t"])
    k1 = float(coefficients["k_left"])
    k2 = float(coefficients["k_barrier"])
    k3 = float(coefficients["k_right"])

    incident = np.exp(1j * k1 * (X - left_edge))
    reflected = r * np.exp(-1j * k1 * (X - left_edge))
    internal_forward = a * np.exp(1j * k2 * (X - left_edge))
    internal_backward = b * np.exp(-1j * k2 * (X - left_edge))
    transmitted = t * np.exp(1j * k3 * (X - right_edge))

    psi = np.zeros_like(X, dtype=np.complex128)
    psi[left_mask] = (incident + reflected)[left_mask]
    psi[barrier_mask] = (internal_forward + internal_backward)[barrier_mask]
    psi[right_mask] = transmitted[right_mask]

    magnetic_incident = incident
    magnetic_reflected = -reflected
    magnetic_internal_forward = (params.n_barrier / params.n_left) * internal_forward
    magnetic_internal_backward = -(params.n_barrier / params.n_left) * internal_backward
    magnetic_transmitted = (params.n_right / params.n_left) * transmitted
    magnetic_field = np.zeros_like(X, dtype=np.complex128)
    magnetic_field[left_mask] = (magnetic_incident + magnetic_reflected)[left_mask]
    magnetic_field[barrier_mask] = (
        magnetic_internal_forward + magnetic_internal_backward
    )[barrier_mask]
    magnetic_field[right_mask] = magnetic_transmitted[right_mask]

    metadata = {
        "model_level": "reduced_photonic_reference",
        "kernel_kind": "plane_wave_dielectric_slab",
        "physical_status": "scalar normal-incidence dielectric-slab benchmark",
        "params": asdict(params),
        "coefficients": coefficients,
        "magnetic_field_normalized": magnetic_field,
        "maps": {
            "incident": incident,
            "reflected": reflected,
            "internal_forward": internal_forward,
            "internal_backward": internal_backward,
            "transmitted": transmitted,
            "magnetic_incident": magnetic_incident,
            "magnetic_reflected": magnetic_reflected,
            "magnetic_internal_forward": magnetic_internal_forward,
            "magnetic_internal_backward": magnetic_internal_backward,
            "magnetic_transmitted": magnetic_transmitted,
            "left_mask": left_mask,
            "barrier_mask": barrier_mask,
            "right_mask": right_mask,
        },
    }
    return ComplexField2D(grid=grid, psi=psi, metadata=metadata)

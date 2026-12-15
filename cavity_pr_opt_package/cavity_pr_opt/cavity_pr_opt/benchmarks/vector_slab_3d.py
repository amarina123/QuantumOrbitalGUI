from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .plane_wave_barrier import PlaneWaveBarrierParams, solve_slab_coefficients


@dataclass(frozen=True)
class VectorSlab3DParams:
    """Normalized 3D Maxwell field for a nonmagnetic dielectric slab."""

    n_left: float = 1.0
    n_barrier: float = 2.0
    n_right: float = 1.0
    wavelength: float = 1.0
    barrier_center: float = 0.0
    barrier_width: float = 0.8
    x_extent: float = 4.0
    transverse_extent: float = 1.25
    grid_nx: int = 241
    grid_ny: int = 5
    grid_nz: int = 5
    polarization_angle_deg: float = 0.0

    def __post_init__(self) -> None:
        PlaneWaveBarrierParams(
            n_left=self.n_left,
            n_barrier=self.n_barrier,
            n_right=self.n_right,
            wavelength=self.wavelength,
            barrier_center=self.barrier_center,
            barrier_width=self.barrier_width,
            x_extent=self.x_extent,
            y_extent=self.transverse_extent,
            grid_nx=max(self.grid_nx, 4),
            grid_ny=max(self.grid_ny, 4),
        )
        if self.transverse_extent <= 0:
            raise ValueError("transverse_extent must be positive")
        if self.grid_nx < 8 or self.grid_ny < 2 or self.grid_nz < 2:
            raise ValueError("3D field grid must be at least 8 x 2 x 2")


@dataclass
class EMVectorField3D:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    electric: np.ndarray
    magnetic_h: np.ndarray
    magnetic_b: np.ndarray
    poynting: np.ndarray
    metadata: dict

    def __post_init__(self) -> None:
        expected = (len(self.x), len(self.y), len(self.z), 3)
        for name in ("electric", "magnetic_h", "magnetic_b", "poynting"):
            values = np.asarray(getattr(self, name))
            if values.shape != expected:
                raise ValueError(f"{name} shape {values.shape} does not match {expected}")
            setattr(self, name, values)

    @property
    def shape(self) -> tuple[int, int, int]:
        return len(self.x), len(self.y), len(self.z)

    def instantaneous(self, field_name: str, phase_offset: float) -> np.ndarray:
        values = getattr(self, field_name)
        if np.iscomplexobj(values):
            return np.real(values * np.exp(-1j * float(phase_offset)))
        return np.asarray(values, dtype=float)


def vector_slab_field_3d(params: VectorSlab3DParams) -> EMVectorField3D:
    """Construct exact time-harmonic E/H/B phasors for normal incidence.

    Propagation is along +x. The electric polarization lies in the yz plane at
    ``polarization_angle_deg`` measured from +y toward +z. Media are isotropic,
    lossless, and nonmagnetic. H and B are stored in incident-normalized units;
    they are therefore numerically equal while retaining distinct field labels.
    """

    scalar_params = PlaneWaveBarrierParams(
        n_left=params.n_left,
        n_barrier=params.n_barrier,
        n_right=params.n_right,
        wavelength=params.wavelength,
        barrier_center=params.barrier_center,
        barrier_width=params.barrier_width,
        x_extent=params.x_extent,
        y_extent=params.transverse_extent,
        grid_nx=params.grid_nx,
        grid_ny=max(params.grid_ny, 4),
    )
    coefficients = solve_slab_coefficients(scalar_params)

    x = np.linspace(-params.x_extent, params.x_extent, params.grid_nx)
    y = np.linspace(-params.transverse_extent, params.transverse_extent, params.grid_ny)
    z = np.linspace(-params.transverse_extent, params.transverse_extent, params.grid_nz)

    left_edge = params.barrier_center - 0.5 * params.barrier_width
    right_edge = params.barrier_center + 0.5 * params.barrier_width
    left_mask = x < left_edge
    slab_mask = (x >= left_edge) & (x <= right_edge)
    right_mask = x > right_edge

    r = complex(coefficients["r"])
    a = complex(coefficients["a"])
    b = complex(coefficients["b"])
    t = complex(coefficients["t"])
    k1 = float(coefficients["k_left"])
    k2 = float(coefficients["k_barrier"])
    k3 = float(coefficients["k_right"])

    incident = np.exp(1j * k1 * (x - left_edge))
    reflected = r * np.exp(-1j * k1 * (x - left_edge))
    slab_forward = a * np.exp(1j * k2 * (x - left_edge))
    slab_backward = b * np.exp(-1j * k2 * (x - left_edge))
    transmitted = t * np.exp(1j * k3 * (x - right_edge))

    electric_scalar = np.zeros_like(x, dtype=np.complex128)
    magnetic_scalar = np.zeros_like(x, dtype=np.complex128)
    electric_scalar[left_mask] = incident[left_mask] + reflected[left_mask]
    magnetic_scalar[left_mask] = incident[left_mask] - reflected[left_mask]
    electric_scalar[slab_mask] = slab_forward[slab_mask] + slab_backward[slab_mask]
    magnetic_scalar[slab_mask] = (params.n_barrier / params.n_left) * (
        slab_forward[slab_mask] - slab_backward[slab_mask]
    )
    electric_scalar[right_mask] = transmitted[right_mask]
    magnetic_scalar[right_mask] = (params.n_right / params.n_left) * transmitted[right_mask]

    angle = np.deg2rad(params.polarization_angle_deg)
    electric_direction = np.array([0.0, np.cos(angle), np.sin(angle)])
    magnetic_direction = np.array([0.0, -np.sin(angle), np.cos(angle)])

    broadcast_shape = (params.grid_nx, params.grid_ny, params.grid_nz)
    electric_scalar_3d = np.broadcast_to(electric_scalar[:, None, None], broadcast_shape)
    magnetic_scalar_3d = np.broadcast_to(magnetic_scalar[:, None, None], broadcast_shape)
    electric = electric_scalar_3d[..., None] * electric_direction
    magnetic_h = magnetic_scalar_3d[..., None] * magnetic_direction
    magnetic_b = magnetic_h.copy()

    poynting_x = np.real(electric_scalar_3d * np.conjugate(magnetic_scalar_3d))
    poynting = np.zeros((*broadcast_shape, 3), dtype=float)
    poynting[..., 0] = poynting_x

    metadata = {
        "model_level": "analytic_maxwell_reference",
        "physical_status": (
            "exact normal-incidence time-harmonic slab solution for lossless "
            "isotropic nonmagnetic media"
        ),
        "units": "incident-normalized",
        "params": asdict(params),
        "coefficients": coefficients,
        "electric_direction": electric_direction,
        "magnetic_direction": magnetic_direction,
        "propagation_direction": np.array([1.0, 0.0, 0.0]),
        "regions": {
            "left_mask_x": left_mask,
            "slab_mask_x": slab_mask,
            "right_mask_x": right_mask,
        },
        "components": {
            "incident": incident,
            "reflected": reflected,
            "slab_forward": slab_forward,
            "slab_backward": slab_backward,
            "transmitted": transmitted,
        },
    }
    return EMVectorField3D(
        x=x,
        y=y,
        z=z,
        electric=electric,
        magnetic_h=magnetic_h,
        magnetic_b=magnetic_b,
        poynting=poynting,
        metadata=metadata,
    )

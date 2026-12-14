"""Projection-kernel operators for state-field to observable maps."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import map_coordinates


def observable_component(volume: np.ndarray, component: str = "magnitude") -> np.ndarray:
    """Map a complex or real state volume to a real observable field."""
    arr = np.asarray(volume)
    if component == "magnitude":
        return np.abs(arr)
    if component == "intensity":
        return np.abs(arr) ** 2
    if component == "phase":
        return np.angle(arr)
    if component == "real":
        return np.real(arr)
    if component == "imaginary":
        return np.imag(arr)
    raise ValueError(f"Unknown observable component: {component}")


class ProjectionKernel:
    """Base operator P_Gamma[F](u, v)."""

    output_dimension = 2

    def project(self, volume: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @staticmethod
    def _require_volume(volume: np.ndarray) -> np.ndarray:
        arr = np.asarray(volume)
        if arr.ndim != 3:
            raise ValueError(f"Projection kernels expect 3D input, got shape {arr.shape}")
        return arr


@dataclass
class CentralSliceProjection(ProjectionKernel):
    axis: int = 2
    component: str = "magnitude"
    index: int | None = None

    def project(self, volume: np.ndarray) -> np.ndarray:
        arr = self._require_volume(volume)
        field = observable_component(arr, self.component)
        axis = _validate_axis(self.axis)
        index = field.shape[axis] // 2 if self.index is None else self.index
        return np.take(field, index, axis=axis)


@dataclass
class RayProjection(ProjectionKernel):
    axis: int = 2
    component: str = "intensity"
    spacing: float = 1.0

    def project(self, volume: np.ndarray) -> np.ndarray:
        arr = self._require_volume(volume)
        axis = _validate_axis(self.axis)
        field = observable_component(arr, self.component)
        return np.sum(field, axis=axis) * self.spacing


@dataclass
class FFTProjection(ProjectionKernel):
    output_dimension: int = 2
    axis: int = 2

    def project(self, volume: np.ndarray) -> np.ndarray:
        arr = self._require_volume(volume)
        transformed = np.fft.fftshift(np.fft.fftn(arr))
        magnitude = np.log1p(np.abs(transformed))
        if self.output_dimension == 3:
            return magnitude
        if self.output_dimension == 2:
            return CentralSliceProjection(axis=self.axis, component="magnitude").project(magnitude)
        raise ValueError("FFTProjection output_dimension must be 2 or 3")


@dataclass
class FisheyeProjection(ProjectionKernel):
    component: str = "magnitude"
    axis: int = 2

    def project(self, volume: np.ndarray) -> np.ndarray:
        arr = self._require_volume(volume)
        image = CentralSliceProjection(axis=self.axis, component=self.component).project(arr)
        height, width = image.shape
        yy, xx = np.indices((height, width), dtype=float)
        x_norm = 2.0 * (xx / max(width - 1, 1)) - 1.0
        y_norm = 2.0 * (yy / max(height - 1, 1)) - 1.0
        radius = np.sqrt(x_norm**2 + y_norm**2)
        angle = np.arctan2(y_norm, x_norm)

        source_radius = np.clip(radius**2, 0.0, 1.0)
        source_x = (source_radius * np.cos(angle) + 1.0) * 0.5 * (width - 1)
        source_y = (source_radius * np.sin(angle) + 1.0) * 0.5 * (height - 1)
        coords = np.vstack([source_y.ravel(), source_x.ravel()])
        warped = map_coordinates(image, coords, order=1, mode="constant", cval=0.0)
        warped = warped.reshape(image.shape)
        warped[radius > 1.0] = 0.0
        return warped


@dataclass
class EquirectangularProjection(ProjectionKernel):
    component: str = "intensity"
    output_shape: tuple[int, int] = (96, 192)
    samples: int = 48

    def project(self, volume: np.ndarray) -> np.ndarray:
        arr = self._require_volume(volume)
        field = observable_component(arr, self.component)
        grid = tuple(np.linspace(-1.0, 1.0, size) for size in field.shape)
        interpolator = RegularGridInterpolator(
            grid,
            field,
            bounds_error=False,
            fill_value=0.0,
        )

        height, width = self.output_shape
        theta_vals = np.linspace(-np.pi, np.pi, width, endpoint=False)
        phi_vals = np.linspace(-np.pi / 2.0, np.pi / 2.0, height)
        s_vals = np.linspace(-np.sqrt(3.0), np.sqrt(3.0), self.samples)
        projection = np.zeros((height, width), dtype=float)

        for row, phi in enumerate(phi_vals):
            cos_phi = np.cos(phi)
            for col, theta in enumerate(theta_vals):
                direction = np.array(
                    [
                        cos_phi * np.cos(theta),
                        np.sin(phi),
                        cos_phi * np.sin(theta),
                    ]
                )
                points = s_vals[:, None] * direction[None, :]
                values = interpolator(points)
                projection[row, col] = np.trapz(values, s_vals)

        return projection


def _validate_axis(axis: int) -> int:
    if axis not in (0, 1, 2):
        raise ValueError("axis must be 0, 1, or 2")
    return axis


def kernel_for_name(name: str, component: str = "magnitude") -> ProjectionKernel:
    normalized = name.strip().lower()
    if normalized == "central slice":
        return CentralSliceProjection(component=component)
    if normalized == "ray projection":
        return RayProjection(component="intensity" if component == "magnitude" else component)
    if normalized == "fft":
        return FFTProjection(output_dimension=2)
    if normalized == "fisheye":
        return FisheyeProjection(component=component)
    if normalized == "equirectangular":
        return EquirectangularProjection(component="intensity" if component == "magnitude" else component)
    raise ValueError(f"Unknown projection kernel: {name}")

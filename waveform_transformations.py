"""Compatibility wrapper around projection-kernel operators."""

from __future__ import annotations

import numpy as np

from projection.projection_kernels import (
    CentralSliceProjection,
    EquirectangularProjection,
    FisheyeProjection,
    FFTProjection,
    RayProjection,
)


class WaveformTransformations:
    """Legacy facade for projection methods.

    Projection data must be supplied explicitly via ``volume=`` or refreshed via
    ``update_volume``. The class no longer keeps an initial interpolator that can
    silently become stale after simulation updates.
    """

    def __init__(
        self,
        waveform: np.ndarray | None = None,
        wavevector=None,
        rgb_waveform=None,
        x=None,
        y=None,
        z=None,
    ):
        self.reference_waveform = None if waveform is None else np.asarray(waveform)
        self.current_volume = None if waveform is None else np.asarray(waveform)
        self.wavevector = wavevector
        self.rgb_waveform = rgb_waveform
        self.x = x
        self.y = y
        self.z = z

    def update_volume(self, volume: np.ndarray) -> None:
        self.current_volume = np.asarray(volume)

    @staticmethod
    def apply_gamma(waveform: np.ndarray, gamma: float) -> np.ndarray:
        clipped = np.clip(np.asarray(waveform), a_min=0, a_max=None)
        return clipped**gamma

    @staticmethod
    def rotation_matrix(yaw: float, pitch: float, roll: float) -> np.ndarray:
        cy, sy = np.cos(yaw), np.sin(yaw)
        cp, sp = np.cos(pitch), np.sin(pitch)
        cr, sr = np.cos(roll), np.sin(roll)
        r_yaw = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
        r_pitch = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
        r_roll = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        return r_yaw @ r_pitch @ r_roll

    def central_slice(self, volume: np.ndarray | None = None, component: str = "magnitude") -> np.ndarray:
        return CentralSliceProjection(component=component).project(self._resolve_volume(volume))

    def ray_projection(self, volume: np.ndarray | None = None, component: str = "intensity") -> np.ndarray:
        return RayProjection(component=component).project(self._resolve_volume(volume))

    def fft_projection(self, volume: np.ndarray | None = None, output_dimension: int = 2) -> np.ndarray:
        return FFTProjection(output_dimension=output_dimension).project(self._resolve_volume(volume))

    def spherical_projection_waveform(self, volume: np.ndarray | None = None) -> np.ndarray:
        return EquirectangularProjection().project(self._resolve_volume(volume))

    def project_fisheye_to_spherical(self, data: np.ndarray | None = None, **_) -> np.ndarray:
        volume = self._resolve_volume(data)
        return FisheyeProjection().project(volume)

    def project_spherical_to_equirectangular(self, data: np.ndarray | None = None, **_) -> np.ndarray:
        volume = self._resolve_volume(data)
        return EquirectangularProjection().project(volume)

    def _resolve_volume(self, volume: np.ndarray | None) -> np.ndarray:
        if volume is not None:
            return np.asarray(volume)
        if self.current_volume is None:
            raise ValueError("No current volume is available; pass volume= or call update_volume().")
        return self.current_volume

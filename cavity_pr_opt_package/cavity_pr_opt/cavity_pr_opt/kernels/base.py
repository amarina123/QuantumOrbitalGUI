from __future__ import annotations

import numpy as np

from shared_wave import ComplexField2D, Grid2D

from ..config import DomainParams, QDSource

Array = np.ndarray


class PhotonicKernel:
    name: str = "photonic_kernel"
    model_level: str = "kernel_inspired"

    def field(self, grid: Grid2D, params: DomainParams, source: QDSource) -> ComplexField2D:
        raise NotImplementedError

    def legacy_field(self, uv: Array, params: DomainParams, source: QDSource) -> dict:
        raise NotImplementedError

    @staticmethod
    def _legacy_to_complex_field(grid: Grid2D, legacy: dict, metadata: dict) -> ComplexField2D:
        meta = dict(metadata)
        meta.update({k: v for k, v in legacy.items() if k != "complex_field"})
        return ComplexField2D(grid=grid, psi=legacy["complex_field"], metadata=meta)

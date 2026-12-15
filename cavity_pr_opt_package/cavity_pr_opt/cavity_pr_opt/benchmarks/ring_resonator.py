from __future__ import annotations

import numpy as np

from ..config import DomainParams, QDSource
from ..kernels import ParquetingKernel


def resonance_order_estimate(p: DomainParams) -> float:
    wavelength_eff_model = 2.0 * np.pi / max(p.k, 1e-12)
    return float(2.0 * np.pi * p.cavity_radius / wavelength_eff_model)


def circle_image_radius(p: DomainParams, s: QDSource) -> float:
    image = ParquetingKernel(p, s)._z_circle_image(complex(s.x, s.y))
    return float(abs(image))


def boundary_kernel_values(p: DomainParams, s: QDSource, samples: int = 64) -> np.ndarray:
    theta = np.linspace(0.0, 2.0 * np.pi, samples, endpoint=False)
    z = p.cavity_radius * np.exp(1j * theta)
    return ParquetingKernel(p, s)._G_disc(z, complex(s.x, s.y))

"""Analytic hydrogenic orbital basis functions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import eval_genlaguerre, factorial

try:
    from scipy.special import sph_harm_y
except ImportError:  # pragma: no cover - compatibility with older SciPy.
    sph_harm_y = None
    from scipy.special import sph_harm


@dataclass(frozen=True)
class OrbitalIndex:
    n: int
    l: int
    m: int

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError("n must be >= 1")
        if self.l < 0 or self.l > self.n - 1:
            raise ValueError("l must satisfy 0 <= l <= n - 1")
        if self.m < -self.l or self.m > self.l:
            raise ValueError("m must satisfy -l <= m <= l")
        if self.k < 0:
            raise ValueError("k must be >= 0")

    @property
    def k(self) -> int:
        return self.n - self.l - 1


def circular_state(n: int) -> OrbitalIndex:
    """Return the circular hydrogenic state (n, n - 1, n - 1)."""
    return OrbitalIndex(n=n, l=n - 1, m=n - 1)


def hydrogenic_orbital(
    n: int,
    l: int,
    m: int,
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    a0: float = 1.0,
) -> np.ndarray:
    """Evaluate psi_nlm = R_nl(r) Y_l^m(theta, phi) on a Cartesian grid."""
    index = OrbitalIndex(n=n, l=l, m=m)
    if a0 <= 0:
        raise ValueError("a0 must be positive")
    if x.shape != y.shape or x.shape != z.shape:
        raise ValueError("x, y, and z must have matching shapes")

    r = np.sqrt(x**2 + y**2 + z**2)
    polar = np.arccos(np.clip(z / np.where(r == 0, 1.0, r), -1.0, 1.0))
    azimuth = np.arctan2(y, x)

    rho = 2.0 * r / (index.n * a0)
    laguerre_order = index.n - index.l - 1
    radial_norm = np.sqrt(
        (2.0 / (index.n * a0)) ** 3
        * factorial(laguerre_order, exact=False)
        / (2.0 * index.n * factorial(index.n + index.l, exact=False))
    )
    radial = (
        radial_norm
        * np.exp(-rho / 2.0)
        * rho**index.l
        * eval_genlaguerre(laguerre_order, 2 * index.l + 1, rho)
    )

    if sph_harm_y is not None:
        angular = sph_harm_y(index.l, index.m, polar, azimuth)
    else:
        angular = sph_harm(index.m, index.l, azimuth, polar)
    psi = radial * angular
    return np.nan_to_num(psi.astype(np.complex128), copy=False)


def normalize_wavefunction(
    psi: np.ndarray,
    x: np.ndarray | None = None,
    y: np.ndarray | None = None,
    z: np.ndarray | None = None,
) -> np.ndarray:
    """Normalize a sampled wavefunction using grid spacing when available."""
    volume_element = 1.0
    if x is not None and y is not None and z is not None and psi.ndim == 3:
        dx = _axis_spacing(x, axis=0)
        dy = _axis_spacing(y, axis=1)
        dz = _axis_spacing(z, axis=2)
        volume_element = abs(dx * dy * dz)

    norm = np.sqrt(np.sum(np.abs(psi) ** 2) * volume_element)
    if norm <= 1e-15:
        return psi
    return psi / norm


def _axis_spacing(values: np.ndarray, axis: int) -> float:
    if values.shape[axis] < 2:
        return 1.0
    slicer_a = [0] * values.ndim
    slicer_b = [0] * values.ndim
    slicer_b[axis] = 1
    return float(values[tuple(slicer_b)] - values[tuple(slicer_a)])

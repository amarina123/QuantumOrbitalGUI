from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid2D:
    x: np.ndarray
    y: np.ndarray
    X: np.ndarray
    Y: np.ndarray
    dx: float
    dy: float
    units: str = "normalized"

    @property
    def shape(self) -> tuple[int, int]:
        return self.X.shape


def make_grid2d(n: int, radius_clip: float, units: str = "normalized") -> Grid2D:
    if n < 2:
        raise ValueError("n must be >= 2")
    x = np.linspace(-radius_clip, radius_clip, n)
    y = np.linspace(-radius_clip, radius_clip, n)
    X, Y = np.meshgrid(x, y)
    return Grid2D(
        x=x,
        y=y,
        X=X,
        Y=Y,
        dx=float(x[1] - x[0]),
        dy=float(y[1] - y[0]),
        units=units,
    )

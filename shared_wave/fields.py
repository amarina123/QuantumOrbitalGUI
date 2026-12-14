from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .grids import Grid2D


@dataclass
class ComplexField2D:
    grid: Grid2D
    psi: np.ndarray
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.psi.shape != self.grid.shape:
            raise ValueError(f"psi shape {self.psi.shape} does not match grid shape {self.grid.shape}")
        self.psi = np.asarray(self.psi, dtype=np.complex128)

    @property
    def intensity(self) -> np.ndarray:
        return np.abs(self.psi) ** 2

    @property
    def amplitude(self) -> np.ndarray:
        return np.abs(self.psi)

    @property
    def phase(self) -> np.ndarray:
        return np.angle(self.psi)

    def observable(self, name: str) -> "Observable2D":
        key = name.lower()
        if key == "intensity":
            values = self.intensity
            units = "arb."
        elif key == "phase":
            values = self.phase
            units = "rad"
        elif key == "amplitude":
            values = self.amplitude
            units = "arb."
        elif key == "real":
            values = np.real(self.psi)
            units = "arb."
        elif key == "imaginary":
            values = np.imag(self.psi)
            units = "arb."
        else:
            raise ValueError(f"Unsupported observable: {name}")
        return Observable2D(grid=self.grid, values=values, name=key, units=units, metadata=dict(self.metadata))


@dataclass
class Observable2D:
    grid: Grid2D
    values: np.ndarray
    name: str
    units: str = "arb."
    metadata: dict | None = None

    def __post_init__(self) -> None:
        if self.values.shape != self.grid.shape:
            raise ValueError(f"values shape {self.values.shape} does not match grid shape {self.grid.shape}")
        self.values = np.asarray(self.values)

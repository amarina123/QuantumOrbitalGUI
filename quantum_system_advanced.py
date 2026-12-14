"""Dimensionless numerical toy model for wavefunction evolution.

Analytic orbital generation is the preferred path for orbital visualization.
This class remains as a small pedagogical evolution mode with hbar = m = 1 and
renormalization after each explicit step.
"""

from __future__ import annotations

import numpy as np

from simulation.orbital_basis import normalize_wavefunction


class QuantumSystemAdvanced:
    """A dimensionless Schrödinger-style toy system on a Cartesian grid."""

    def __init__(
        self,
        grid_size: int = 50,
        dt: float = 1e-3,
        oscillator_strength: float = 4.0,
        t_max_steps: int = 1000,
        use_memmap: bool = False,
        memmap_path: str = "psi_memmap.dat",
    ):
        if isinstance(grid_size, (list, tuple, np.ndarray)):
            if len(grid_size) != 1:
                raise ValueError(f"grid_size should be an int, got {grid_size}")
            grid_size = int(grid_size[0])
        if grid_size < 3:
            raise ValueError("grid_size must be >= 3")
        if dt <= 0:
            raise ValueError("dt must be positive")

        self.grid_size = int(grid_size)
        self.dt = float(dt)
        self.hbar = 1.0
        self.mass = 1.0
        self.oscillator_strength = float(oscillator_strength)
        self.spacing = np.array([2.0 / (self.grid_size - 1)] * 3, dtype=float)
        self.grid_spacing = float(self.spacing[0])

        coords = np.linspace(-1.0, 1.0, self.grid_size)
        self.x, self.y, self.z = np.meshgrid(coords, coords, coords, indexing="ij")
        self.grid = np.stack((self.x, self.y, self.z), axis=-1)

        radius_squared = self.x**2 + self.y**2 + self.z**2
        self.V = 0.5 * self.oscillator_strength * radius_squared
        self.potential = self.V
        self.psi = np.exp(-radius_squared / 0.18).astype(np.complex128)
        self.normalize()

        self.t_step = 0
        self.t_max_steps = int(t_max_steps)
        self.use_memmap = bool(use_memmap)
        self._memmap = None
        self._memmap_index = 0
        self.psi_history: list[np.ndarray] = []
        if self.use_memmap:
            self._memmap = np.memmap(
                memmap_path,
                dtype="complex128",
                mode="w+",
                shape=(self.t_max_steps, self.grid_size, self.grid_size, self.grid_size),
            )
            self._record_history()

    def laplacian(self, psi: np.ndarray) -> np.ndarray:
        dx2 = self.grid_spacing**2
        return (
            np.roll(psi, 1, axis=0)
            + np.roll(psi, -1, axis=0)
            + np.roll(psi, 1, axis=1)
            + np.roll(psi, -1, axis=1)
            + np.roll(psi, 1, axis=2)
            + np.roll(psi, -1, axis=2)
            - 6.0 * psi
        ) / dx2

    def hamiltonian(self, psi: np.ndarray) -> np.ndarray:
        return -0.5 * self.laplacian(psi) + self.V * psi

    def step(self, record: bool = True) -> np.ndarray:
        """Advance one explicit dimensionless step and renormalize."""
        self.psi = self.psi - 1j * self.dt * self.hamiltonian(self.psi)
        self.normalize()
        self.t_step += 1
        if record:
            self._record_history()
        return self.psi

    def run_simulation(self, num_steps: int = 100) -> list[np.ndarray]:
        if not self.use_memmap:
            self.psi_history = []
        for _ in range(num_steps):
            self.step(record=True)
        return self.psi_history

    def normalize(self) -> None:
        self.psi = normalize_wavefunction(self.psi, self.x, self.y, self.z)

    def norm(self, psi: np.ndarray | None = None) -> float:
        field = self.psi if psi is None else psi
        volume_element = abs(np.prod(self.spacing))
        return float(np.sqrt(np.sum(np.abs(field) ** 2) * volume_element))

    def get_time_slice(self, t_index: int) -> np.ndarray:
        if self.use_memmap and self._memmap is not None:
            if 0 <= t_index < min(self._memmap_index, self.t_max_steps):
                return self._memmap[t_index]
            raise IndexError("Requested memmap time slice out of bounds.")
        return self.psi_history[t_index]

    def cleanup(self) -> None:
        if self._memmap is not None:
            self._memmap.flush()

    def _record_history(self) -> None:
        snapshot = self.psi.copy()
        if self.use_memmap and self._memmap is not None:
            if self._memmap_index < self.t_max_steps:
                self._memmap[self._memmap_index] = snapshot
                self._memmap_index += 1
            return
        self.psi_history.append(snapshot)

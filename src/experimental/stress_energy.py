"""
Experimental tensor-field diagnostic. Not currently coupled to the orbital
simulation or projection pipeline.
"""

from __future__ import annotations

import numpy as np
from numba import njit


class StressEnergyTensor:
    def __init__(
        self,
        rho_id,
        rho_cd,
        four_velocity,
        metric_tensor,
        ricci_scalar,
        gravitational_potential,
        vector_potential,
    ):
        self.rho_id = rho_id
        self.rho_cd = rho_cd
        self.u = four_velocity
        self.g = metric_tensor
        self.R = ricci_scalar
        self.Phi = gravitational_potential
        self.A_mu = vector_potential

    def compute_F_mn(self, grid_spacing):
        _, nx, ny, nz = self.A_mu.shape
        f_mn = np.zeros((4, 4, nx, ny, nz))
        spatial_axes = [0, 1, 2]

        for mu in range(4):
            for nu in range(4):
                if mu == nu:
                    continue
                if mu == 0 or nu == 0:
                    continue
                d_a_mu = np.gradient(self.A_mu[mu], grid_spacing, axis=spatial_axes[nu - 1])
                d_a_nu = np.gradient(self.A_mu[nu], grid_spacing, axis=spatial_axes[mu - 1])
                f_mn[mu, nu] = d_a_mu - d_a_nu
        return f_mn

    def compute(self, grid_spacing=1.0):
        f_mn = self.compute_F_mn(grid_spacing)
        tensor = np.zeros((4, 4))

        for mu in range(4):
            for nu in range(4):
                contraction = np.sum(f_mn[mu] * f_mn[nu])
                energy_density = 0.5 * self.g[mu, nu] * np.sum(f_mn**2)
                energy_density += self.g[mu, nu] * np.sum(self.Phi)
                tensor[mu, nu] = contraction - energy_density
        return tensor


@njit
def kinetic_energy_density(psi_real, dx, dy, dz):
    """Dimensionless kinetic-energy-density diagnostic for real fields."""
    nx, ny, nz = psi_real.shape
    density = np.zeros_like(psi_real)
    for i in range(1, nx - 1):
        for j in range(1, ny - 1):
            for k in range(1, nz - 1):
                laplacian = (
                    (psi_real[i + 1, j, k] - 2 * psi_real[i, j, k] + psi_real[i - 1, j, k])
                    / dx**2
                    + (psi_real[i, j + 1, k] - 2 * psi_real[i, j, k] + psi_real[i, j - 1, k])
                    / dy**2
                    + (psi_real[i, j, k + 1] - 2 * psi_real[i, j, k] + psi_real[i, j, k - 1])
                    / dz**2
                )
                density[i, j, k] = -0.5 * psi_real[i, j, k] * laplacian
    return density

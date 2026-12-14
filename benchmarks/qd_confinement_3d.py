"""Deterministic reduced-basis model for three-dimensional QD confinement.

The model is intentionally small enough for interactive use.  It diagonalizes
an anisotropic harmonic-confinement Hamiltonian in a Cartesian oscillator
basis, then evaluates electric-dipole matrix elements directly.  A
dimensionless irregularity term mixes the separable basis while preserving a
Hermitian Hamiltonian.  This makes the ideal selection rules and their gradual
relaxation explicit without pretending to be a multiband k.p calculation.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np


_HBAR = 1.054_571_817e-34
_ELECTRON_MASS = 9.109_383_7139e-31
_ELECTRON_VOLT = 1.602_176_634e-19


@dataclass(frozen=True)
class QDConfinement3DParams:
    """Inputs for the reduced three-dimensional confinement Hamiltonian."""

    length_x_nm: float = 18.0
    length_y_nm: float = 15.0
    length_z_nm: float = 4.0
    effective_mass_ratio: float = 0.067
    irregularity: float = 0.08
    azimuth_deg: float = 0.0
    tilt_deg: float = 0.0
    basis_order: int = 3
    transition_count: int = 63

    def __post_init__(self) -> None:
        lengths = (self.length_x_nm, self.length_y_nm, self.length_z_nm)
        if min(lengths) <= 0.0:
            raise ValueError("QD confinement lengths must be positive")
        if self.effective_mass_ratio <= 0.0:
            raise ValueError("effective_mass_ratio must be positive")
        if not 0.0 <= self.irregularity <= 1.0:
            raise ValueError("irregularity must lie in [0, 1]")
        if not -89.0 <= self.tilt_deg <= 89.0:
            raise ValueError("tilt_deg must lie between -89 and 89 degrees")
        if not 2 <= self.basis_order <= 6:
            raise ValueError("basis_order must lie between 2 and 6")
        if self.transition_count < 3:
            raise ValueError("transition_count must be at least 3")


@dataclass(frozen=True)
class QDEnvelopeTransition:
    """One numerically evaluated envelope transition from the ground state."""

    state_index: int
    energy_mev: float
    dipole_nm: tuple[complex, complex, complex]
    oscillator_components: tuple[float, float, float]
    oscillator_strength: float
    parity_expectation: float
    dipole_active: bool
    dominant_axis: str


@dataclass(frozen=True)
class QDConfinement3DResult:
    """Eigenstate and transition summary used by the cavity coupling layer."""

    params: QDConfinement3DParams
    energies_mev: tuple[float, ...]
    transitions: tuple[QDEnvelopeTransition, ...]
    principal_axes: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ]
    anisotropy_xy: float
    confinement_energy_mev: float
    oscillator_sum_xyz: tuple[float, float, float]
    orthogonality_error: float
    hamiltonian_residual: float
    model_level: str = "reduced_3d_effective_mass_basis"
    physical_status: str = (
        "anisotropic single-band envelope model with deterministic Hermitian "
        "irregularity mixing; not a strain-resolved multiband k.p calculation"
    )


def solve_qd_confinement_3d(
    params: QDConfinement3DParams,
) -> QDConfinement3DResult:
    """Solve the reduced QD Hamiltonian and calculate dipole selection rules."""

    order = int(params.basis_order)
    one_dimensional_size = order + 1
    identity = np.eye(one_dimensional_size)
    number = np.diag(np.arange(one_dimensional_size, dtype=float))
    ladder = np.diag(np.sqrt(np.arange(1, one_dimensional_size, dtype=float)), 1)

    oscillator_lengths_nm = 0.5 * np.array(
        [params.length_x_nm, params.length_y_nm, params.length_z_nm],
        dtype=float,
    )
    mass = params.effective_mass_ratio * _ELECTRON_MASS
    oscillator_energies_mev = (
        _HBAR**2
        / (mass * (oscillator_lengths_nm * 1e-9) ** 2)
        / (_ELECTRON_VOLT * 1e-3)
    )

    x_1d = [
        length / np.sqrt(2.0) * (ladder + ladder.T)
        for length in oscillator_lengths_nm
    ]
    x_operator = np.kron(np.kron(x_1d[0], identity), identity)
    y_operator = np.kron(np.kron(identity, x_1d[1]), identity)
    z_operator = np.kron(np.kron(identity, identity), x_1d[2])
    coordinate_operators = (x_operator, y_operator, z_operator)

    nx_operator = np.kron(np.kron(number, identity), identity)
    ny_operator = np.kron(np.kron(identity, number), identity)
    nz_operator = np.kron(np.kron(identity, identity), number)
    hamiltonian = (
        oscillator_energies_mev[0] * nx_operator
        + oscillator_energies_mev[1] * ny_operator
        + oscillator_energies_mev[2] * nz_operator
    )

    normalized_coordinates = tuple(
        operator / max(length, 1e-15)
        for operator, length in zip(
            coordinate_operators,
            oscillator_lengths_nm,
            strict=True,
        )
    )
    xn, yn, zn = normalized_coordinates
    irregularity_scale = float(np.mean(oscillator_energies_mev[:2]))
    even_mixing = (
        0.14 * (xn @ yn)
        + 0.07 * (xn @ zn)
        - 0.05 * (yn @ zn)
    )
    inversion_breaking = (
        0.035 * (xn @ xn @ yn)
        - 0.028 * (yn @ yn @ xn)
        + 0.020 * (xn @ yn @ zn)
    )
    hamiltonian = hamiltonian + (
        params.irregularity
        * irregularity_scale
        * (even_mixing + inversion_breaking)
    )
    hamiltonian = 0.5 * (hamiltonian + hamiltonian.conjugate().T)

    raw_energies, eigenvectors = np.linalg.eigh(hamiltonian)
    energies = np.asarray(raw_energies - raw_energies[0], dtype=float)
    eigenvectors = _fix_eigenvector_phases(eigenvectors)

    rotation = _principal_axis_rotation(params.azimuth_deg, params.tilt_deg)
    parity_diagonal = np.array(
        [
            (-1.0) ** (nx_value + ny_value + nz_value)
            for nx_value, ny_value, nz_value in product(
                range(one_dimensional_size),
                repeat=3,
            )
        ],
        dtype=float,
    )
    parity_operator = np.diag(parity_diagonal)
    ground = eigenvectors[:, 0]
    transition_limit = min(
        int(params.transition_count),
        eigenvectors.shape[1] - 1,
    )
    transitions: list[QDEnvelopeTransition] = []
    oscillator_sum = np.zeros(3, dtype=float)
    for state_index in range(1, transition_limit + 1):
        excited = eigenvectors[:, state_index]
        dipole_principal = np.array(
            [
                np.vdot(ground, operator @ excited)
                for operator in coordinate_operators
            ],
            dtype=np.complex128,
        )
        dipole_lab = rotation @ dipole_principal
        energy_mev = float(energies[state_index])
        oscillator_components = _oscillator_strength_components(
            energy_mev,
            dipole_lab,
            mass,
        )
        oscillator_sum += oscillator_components
        oscillator_strength = float(np.sum(oscillator_components))
        dominant_axis = ("x", "y", "z")[int(np.argmax(oscillator_components))]
        parity = float(np.real(np.vdot(excited, parity_operator @ excited)))
        transitions.append(
            QDEnvelopeTransition(
                state_index=state_index,
                energy_mev=energy_mev,
                dipole_nm=tuple(complex(value) for value in dipole_lab),
                oscillator_components=tuple(
                    float(value) for value in oscillator_components
                ),
                oscillator_strength=oscillator_strength,
                parity_expectation=parity,
                dipole_active=bool(oscillator_strength > 1e-6),
                dominant_axis=dominant_axis,
            )
        )

    gram = eigenvectors.conjugate().T @ eigenvectors
    orthogonality_error = float(
        np.linalg.norm(gram - np.eye(gram.shape[0]), ord=np.inf)
    )
    eigen_residual = (
        hamiltonian @ eigenvectors
        - eigenvectors * raw_energies[None, :]
    )
    hamiltonian_residual = float(
        np.linalg.norm(eigen_residual)
        / (np.linalg.norm(hamiltonian @ eigenvectors) + 1e-15)
    )
    lengths = np.array(
        [params.length_x_nm, params.length_y_nm, params.length_z_nm],
        dtype=float,
    )
    anisotropy_xy = float((lengths[0] - lengths[1]) / (lengths[0] + lengths[1]))
    confinement_energy_mev = float(0.5 * np.sum(oscillator_energies_mev))
    axes = tuple(
        tuple(float(value) for value in rotation[:, index])
        for index in range(3)
    )
    return QDConfinement3DResult(
        params=params,
        energies_mev=tuple(float(value) for value in energies),
        transitions=tuple(transitions),
        principal_axes=axes,
        anisotropy_xy=anisotropy_xy,
        confinement_energy_mev=confinement_energy_mev,
        oscillator_sum_xyz=tuple(float(value) for value in oscillator_sum),
        orthogonality_error=orthogonality_error,
        hamiltonian_residual=hamiltonian_residual,
    )


def _principal_axis_rotation(azimuth_deg: float, tilt_deg: float) -> np.ndarray:
    azimuth = np.deg2rad(float(azimuth_deg))
    tilt = np.deg2rad(float(tilt_deg))
    in_plane_u = np.array([np.cos(azimuth), np.sin(azimuth), 0.0])
    in_plane_v = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
    vertical = np.array([0.0, 0.0, 1.0])
    u_axis = np.cos(tilt) * in_plane_u - np.sin(tilt) * vertical
    v_axis = in_plane_v
    w_axis = np.sin(tilt) * in_plane_u + np.cos(tilt) * vertical
    return np.column_stack((u_axis, v_axis, w_axis))


def _oscillator_strength_components(
    energy_mev: float,
    dipole_nm: np.ndarray,
    mass: float,
) -> np.ndarray:
    energy_joule = max(float(energy_mev), 0.0) * 1e-3 * _ELECTRON_VOLT
    dipole_metre = np.abs(np.asarray(dipole_nm, dtype=np.complex128)) * 1e-9
    return (
        2.0
        * mass
        * energy_joule
        * dipole_metre**2
        / (_HBAR**2 + 1e-300)
    )


def _fix_eigenvector_phases(eigenvectors: np.ndarray) -> np.ndarray:
    fixed = np.asarray(eigenvectors, dtype=np.complex128).copy()
    for column in range(fixed.shape[1]):
        vector = fixed[:, column]
        peak = int(np.argmax(np.abs(vector)))
        phase = np.angle(vector[peak])
        vector *= np.exp(-1j * phase)
        if np.real(vector[peak]) < 0.0:
            vector *= -1.0
    return fixed

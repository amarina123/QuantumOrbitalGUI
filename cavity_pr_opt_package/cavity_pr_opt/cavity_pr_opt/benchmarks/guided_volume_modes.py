from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import eigsh

from .vector_slab_3d import EMVectorField3D


@dataclass(frozen=True)
class GuidedVolumeParams:
    """Normalized weak-guidance parameters for a step-index dielectric core."""

    n_core: float = 1.50
    n_cladding: float = 1.44
    wavelength: float = 1.0
    core_radius: float = 1.40
    transverse_extent: float = 3.0
    propagation_length: float = 6.0
    grid_n: int = 51
    grid_nx: int = 101
    polarization_angle_deg: float = 0.0
    qd_y: float = 0.0
    qd_z: float = 0.0

    def __post_init__(self) -> None:
        if self.n_core <= self.n_cladding:
            raise ValueError("n_core must be greater than n_cladding for guided modes")
        if self.n_cladding <= 0 or self.wavelength <= 0:
            raise ValueError("indices and wavelength must be positive")
        if self.core_radius <= 0:
            raise ValueError("core_radius must be positive")
        if self.transverse_extent <= 1.2 * self.core_radius:
            raise ValueError("transverse_extent must leave cladding around the core")
        if self.propagation_length <= 0:
            raise ValueError("propagation_length must be positive")
        if self.grid_n < 25 or self.grid_nx < 16:
            raise ValueError("guided-volume grids are too small")
        if abs(self.qd_y) > self.transverse_extent or abs(self.qd_z) > self.transverse_extent:
            raise ValueError("QD position must lie inside the transverse domain")

    @property
    def k0(self) -> float:
        return 2.0 * np.pi / self.wavelength

    @property
    def v_number(self) -> float:
        return self.k0 * self.core_radius * np.sqrt(self.n_core**2 - self.n_cladding**2)


@dataclass
class GuidedMode2D:
    mode_index: int
    y: np.ndarray
    z: np.ndarray
    psi: np.ndarray
    index_profile: np.ndarray
    beta: float
    n_eff: float
    confinement: float
    effective_area: float
    qd_overlap: float
    residual: float
    label: str


@dataclass
class GuidedModeSolveResult:
    params: GuidedVolumeParams
    modes: list[GuidedMode2D]
    candidate_eigenvalues: np.ndarray
    model_level: str = "reduced_photonic_reference"
    physical_status: str = (
        "weak-guidance scalar transverse eigenmodes with Maxwell-consistent "
        "Faraday reconstruction; not a full-vector eigenmode solve"
    )


def solve_guided_volume_modes(
    params: GuidedVolumeParams,
    num_modes: int = 6,
) -> GuidedModeSolveResult:
    """Solve scalar LP-like modes and retain states between the light lines."""

    n = int(params.grid_n)
    y = np.linspace(-params.transverse_extent, params.transverse_extent, n)
    z = np.linspace(-params.transverse_extent, params.transverse_extent, n)
    dy = float(y[1] - y[0])
    dz = float(z[1] - z[0])
    Y, Z = np.meshgrid(y, z, indexing="ij")
    core_mask = Y**2 + Z**2 <= params.core_radius**2
    index_profile = np.where(core_mask, params.n_core, params.n_cladding)

    interior_n = n - 2
    laplacian = _dirichlet_laplacian_2d(interior_n, dy, dz)
    interior_index = index_profile[1:-1, 1:-1]
    operator = laplacian + diags(
        (params.k0 * interior_index.ravel()) ** 2,
        offsets=0,
        format="csr",
    )

    requested = max(1, int(num_modes))
    candidate_count = min(max(requested + 8, 12), operator.shape[0] - 2)
    eigenvalues, eigenvectors = eigsh(operator, k=candidate_count, which="LA")
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.asarray(eigenvalues[order], dtype=float)
    eigenvectors = eigenvectors[:, order]

    cladding_line = (params.k0 * params.n_cladding) ** 2
    core_line = (params.k0 * params.n_core) ** 2
    modes: list[GuidedMode2D] = []

    for candidate_index, eigenvalue in enumerate(eigenvalues):
        if eigenvalue <= cladding_line or eigenvalue >= core_line * (1.0 + 1e-8):
            continue

        psi = np.zeros((n, n), dtype=np.complex128)
        psi[1:-1, 1:-1] = eigenvectors[:, candidate_index].reshape((interior_n, interior_n))
        psi = _normalize_mode(psi, dy, dz)
        psi = _fix_global_phase(psi)
        beta = float(np.sqrt(eigenvalue))
        intensity = np.abs(psi) ** 2
        confinement = float(np.sum(intensity[core_mask]) * dy * dz)
        effective_area = float(1.0 / (np.sum(intensity**2) * dy * dz + 1e-15))
        qd_overlap = _sample_normalized_intensity(intensity, y, z, params.qd_y, params.qd_z)

        interior_vector = psi[1:-1, 1:-1].ravel()
        residual_vector = operator @ interior_vector - eigenvalue * interior_vector
        residual = float(
            np.linalg.norm(residual_vector)
            / (abs(eigenvalue) * np.linalg.norm(interior_vector) + 1e-15)
        )
        mode_index = len(modes)
        modes.append(
            GuidedMode2D(
                mode_index=mode_index,
                y=y,
                z=z,
                psi=psi,
                index_profile=index_profile,
                beta=beta,
                n_eff=beta / params.k0,
                confinement=confinement,
                effective_area=effective_area,
                qd_overlap=qd_overlap,
                residual=residual,
                label=f"LP-like mode {mode_index + 1}",
            )
        )
        if len(modes) >= requested:
            break

    return GuidedModeSolveResult(
        params=params,
        modes=modes,
        candidate_eigenvalues=eigenvalues,
    )


def reconstruct_guided_mode_field(
    params: GuidedVolumeParams,
    mode: GuidedMode2D,
) -> EMVectorField3D:
    """Extrude a transverse mode and reconstruct E, H/B, and Poynting fields.

    The dominant transverse E field uses the requested polarization. A small
    longitudinal E component enforces the scalar divergence constraint. B is
    then computed from curl(E)/(i omega), so Faraday's law is satisfied by
    construction on the sampled grid. This remains a weak-guidance reduced
    model rather than a full-vector eigenmode solution.
    """

    x = np.linspace(
        -0.5 * params.propagation_length,
        0.5 * params.propagation_length,
        params.grid_nx,
    )
    phase = np.exp(1j * mode.beta * x)[:, None, None]
    angle = np.deg2rad(params.polarization_angle_deg)
    c = float(np.cos(angle))
    s = float(np.sin(angle))
    dy = float(mode.y[1] - mode.y[0])
    dz = float(mode.z[1] - mode.z[0])

    dpsi_dy, dpsi_dz = np.gradient(mode.psi, dy, dz, edge_order=2)
    transverse_divergence = c * dpsi_dy + s * dpsi_dz
    ex = 1j * transverse_divergence / max(mode.beta, 1e-12)

    electric = np.empty((len(x), len(mode.y), len(mode.z), 3), dtype=np.complex128)
    electric[..., 0] = phase * ex[None, ...]
    electric[..., 1] = phase * (c * mode.psi)[None, ...]
    electric[..., 2] = phase * (s * mode.psi)[None, ...]

    dx = float(x[1] - x[0])
    d_ex_dx, d_ex_dy, d_ex_dz = np.gradient(electric[..., 0], dx, dy, dz, edge_order=2)
    d_ey_dx, d_ey_dy, d_ey_dz = np.gradient(electric[..., 1], dx, dy, dz, edge_order=2)
    d_ez_dx, d_ez_dy, d_ez_dz = np.gradient(electric[..., 2], dx, dy, dz, edge_order=2)
    del d_ex_dx, d_ey_dy, d_ez_dz

    curl_e = np.empty_like(electric)
    curl_e[..., 0] = d_ez_dy - d_ey_dz
    curl_e[..., 1] = d_ex_dz - d_ez_dx
    curl_e[..., 2] = d_ey_dx - d_ex_dy
    magnetic_b = curl_e / (1j * params.k0)
    magnetic_h = magnetic_b.copy()
    poynting = 0.5 * np.real(np.cross(electric, np.conjugate(magnetic_h)))

    peak_e = float(np.max(np.linalg.norm(electric, axis=-1)))
    if peak_e > 1e-15:
        electric = electric / peak_e
        magnetic_h = magnetic_h / peak_e
        magnetic_b = magnetic_b / peak_e
        poynting = poynting / peak_e**2

    metadata = {
        "model_level": "reduced_photonic_reference",
        "physical_status": (
            "weak-guidance scalar LP-like eigenmode extruded in 3D; "
            "B reconstructed from Faraday's law"
        ),
        "units": "mode-normalized",
        "geometry_kind": "step_index_core",
        "params": asdict(params),
        "mode_index": mode.mode_index,
        "mode_label": mode.label,
        "beta": mode.beta,
        "n_eff": mode.n_eff,
        "confinement": mode.confinement,
        "effective_area": mode.effective_area,
        "qd_overlap": mode.qd_overlap,
        "eigen_residual": mode.residual,
        "transverse_mode": mode.psi,
        "index_profile": mode.index_profile,
        "electric_direction": np.array([0.0, c, s]),
        "propagation_direction": np.array([1.0, 0.0, 0.0]),
    }
    return EMVectorField3D(
        x=x,
        y=mode.y,
        z=mode.z,
        electric=electric,
        magnetic_h=magnetic_h,
        magnetic_b=magnetic_b,
        poynting=poynting,
        metadata=metadata,
    )


def _dirichlet_laplacian_2d(n: int, dy: float, dz: float):
    main_y = -2.0 * np.ones(n) / dy**2
    off_y = np.ones(n - 1) / dy**2
    ly = diags([off_y, main_y, off_y], offsets=[-1, 0, 1], format="csr")
    main_z = -2.0 * np.ones(n) / dz**2
    off_z = np.ones(n - 1) / dz**2
    lz = diags([off_z, main_z, off_z], offsets=[-1, 0, 1], format="csr")
    return kron(eye(n, format="csr"), ly, format="csr") + kron(
        lz,
        eye(n, format="csr"),
        format="csr",
    )


def _normalize_mode(psi: np.ndarray, dy: float, dz: float) -> np.ndarray:
    norm = float(np.sqrt(np.sum(np.abs(psi) ** 2) * dy * dz))
    if norm <= 1e-15:
        return psi
    return psi / norm


def _fix_global_phase(psi: np.ndarray) -> np.ndarray:
    peak_index = np.unravel_index(int(np.argmax(np.abs(psi))), psi.shape)
    phase = np.angle(psi[peak_index])
    rotated = psi * np.exp(-1j * phase)
    if np.real(rotated[peak_index]) < 0:
        rotated = -rotated
    return rotated


def _sample_normalized_intensity(
    intensity: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    qd_y: float,
    qd_z: float,
) -> float:
    iy = int(np.argmin(np.abs(y - qd_y)))
    iz = int(np.argmin(np.abs(z - qd_z)))
    return float(intensity[iy, iz] / (np.max(intensity) + 1e-15))


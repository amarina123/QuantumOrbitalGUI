from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import eigsh

from ..config import DomainParams
from ..geometry import cavity_mask, interface_fields
from .qd_cavity_coupling import (
    TRANSITION_LABELS,
    analyze_qd_cavity_mode,
)
from .qd_confinement_3d import (
    QDConfinement3DParams,
    solve_qd_confinement_3d,
)
from .coupled_cavity_solver import (
    REDUCED_PREVIEW_BACKEND,
    CoupledCavitySolverConfig,
    CoupledCavitySolverReport,
)
from .vector_slab_3d import EMVectorField3D


@dataclass(frozen=True)
class CoupledCavityVolumeParams:
    """Reduced 2.5D cavity/waveguide and 3D-QD parameters."""

    interface_kind: str = "sidecoupled_unidirectional"
    cavity_radius: float = 1.1
    guide_y: float = -1.28
    guide_width: float = 0.20
    k_target: float = 5.0
    n_background: float = 1.0
    n_device: float = 2.1
    radius_clip: float = 3.0
    slab_thickness: float = 0.55
    vertical_extent: float = 1.0
    grid_n: int = 81
    grid_nz: int = 17
    qd_x: float = 0.18
    qd_y: float = 0.0
    qd_z: float = 0.0
    qd_transition: str = "bright_x"
    qd_confinement_x_nm: float = 18.0
    qd_confinement_y_nm: float = 15.0
    qd_confinement_z_nm: float = 4.0
    qd_effective_mass_ratio: float = 0.067
    qd_axis_azimuth_deg: float = 0.0
    qd_tilt_deg: float = 0.0
    qd_irregularity: float = 0.08
    qd_dipole_debye: float = 25.0
    qd_detuning_ghz: float = 0.0
    qd_linewidth_ghz: float = 1.0
    roughness_rms_nm: float = 1.5
    roughness_correlation_nm: float = 40.0
    material_loss_tangent: float = 2e-6
    q_radiation_reference: float = 250_000.0
    q_scattering_reference: float = 1_000_000.0
    q_external_reference: float = 45_000.0

    def __post_init__(self) -> None:
        if self.interface_kind not in {
            "through_cavity",
            "sidecoupled_unidirectional",
            "tapered_collector",
            "arc_coupler",
            "evanescent_notch",
        }:
            raise ValueError(f"Unsupported interface kind: {self.interface_kind}")
        if self.cavity_radius <= 0 or self.guide_width <= 0:
            raise ValueError("cavity radius and guide width must be positive")
        if self.k_target <= 0:
            raise ValueError("k_target must be positive")
        if self.n_device <= self.n_background or self.n_background <= 0:
            raise ValueError("n_device must be greater than positive n_background")
        if self.radius_clip <= 1.2 * self.cavity_radius:
            raise ValueError("radius_clip must leave background around the cavity")
        if self.slab_thickness <= 0 or self.vertical_extent <= 0.5 * self.slab_thickness:
            raise ValueError("vertical_extent must contain the finite slab thickness")
        if self.grid_n < 25 or self.grid_nz < 5:
            raise ValueError("coupled-volume grids are too small")
        if max(abs(self.qd_x), abs(self.qd_y)) > self.radius_clip or abs(self.qd_z) > self.vertical_extent:
            raise ValueError("QD position must lie inside the modeled volume")
        if self.qd_transition not in TRANSITION_LABELS:
            raise ValueError(f"Unsupported QD transition: {self.qd_transition}")
        if min(
            self.qd_confinement_x_nm,
            self.qd_confinement_y_nm,
            self.qd_confinement_z_nm,
        ) <= 0:
            raise ValueError("QD confinement lengths must be positive")
        if self.qd_effective_mass_ratio <= 0:
            raise ValueError("QD effective mass must be positive")
        if not -89.0 <= self.qd_tilt_deg <= 89.0:
            raise ValueError("QD tilt must lie between -89 and 89 degrees")
        if not 0.0 <= self.qd_irregularity <= 1.0:
            raise ValueError("QD irregularity must lie in [0, 1]")
        if self.qd_dipole_debye < 0 or self.qd_linewidth_ghz <= 0:
            raise ValueError("QD dipole must be nonnegative and linewidth positive")
        if self.roughness_rms_nm < 0 or self.roughness_correlation_nm <= 0:
            raise ValueError("roughness RMS must be nonnegative and correlation positive")
        if self.material_loss_tangent < 0:
            raise ValueError("material loss tangent must be nonnegative")
        if min(
            self.q_radiation_reference,
            self.q_scattering_reference,
            self.q_external_reference,
        ) <= 0:
            raise ValueError("reference Q values must be positive")


@dataclass
class CoupledCavityMode2D:
    mode_index: int
    x: np.ndarray
    y: np.ndarray
    psi: np.ndarray
    index_profile: np.ndarray
    cavity_mask: np.ndarray
    guide_mask: np.ndarray
    interface_weight: np.ndarray
    k_mode: float
    cavity_fraction: float
    guide_fraction: float
    interface_fraction: float
    device_fraction: float
    hybridization: float
    coupling_score: float
    effective_area: float
    effective_volume: float
    qd_overlap: float
    quality_factors: dict[str, float | str]
    selection_report: dict[str, object]
    architecture_screening_score: float
    directionality_prior: float
    residual: float
    label: str
    tracking_overlap: float | None = None

    @property
    def directionality_value(self) -> float:
        return float(self.directionality_prior)

    @property
    def directionality_kind(self) -> str:
        return "reciprocal_polarization_prior"


@dataclass
class CoupledCavitySolveResult:
    params: CoupledCavityVolumeParams
    modes: list[CoupledCavityMode2D]
    candidate_eigenvalues: np.ndarray
    backend_id: str = REDUCED_PREVIEW_BACKEND
    solver_config: CoupledCavitySolverConfig = field(
        default_factory=CoupledCavitySolverConfig
    )
    solver_report: CoupledCavitySolverReport = field(
        default_factory=lambda: CoupledCavitySolverReport.from_config(
            CoupledCavitySolverConfig()
        )
    )
    model_level: str = "reduced_photonic_reference"
    physical_status: str = (
        "closed finite-box scalar resonances plus reduced 3D confinement and "
        "calibrated CMT loss channels; not a full-vector open-boundary Maxwell/QNM solve"
    )


def solve_coupled_cavity_modes(
    params: CoupledCavityVolumeParams,
    num_modes: int = 6,
) -> CoupledCavitySolveResult:
    """Solve finite-box scalar Helmholtz resonances near ``k_target``."""

    n = int(params.grid_n)
    x = np.linspace(-params.radius_clip, params.radius_clip, n)
    y = np.linspace(-params.radius_clip, params.radius_clip, n)
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])
    X, Y = np.meshgrid(x, y, indexing="ij")

    domain = DomainParams(
        cavity_radius=params.cavity_radius,
        guide_y=params.guide_y,
        guide_width=params.guide_width,
        interface_kind=params.interface_kind,
        radius_clip=params.radius_clip,
        grid_n=n,
        k=params.k_target,
    )
    cavity = cavity_mask(X, Y, domain)
    fields = interface_fields(X, Y, domain)
    guide_env = np.clip(fields["waveguide_env"], 0.0, 1.0)
    interface_env = np.clip(fields["interface_env"], 0.0, 1.0)
    device_profile = np.maximum.reduce(
        (cavity.astype(float), guide_env, interface_env)
    )
    index_profile = params.n_background + (params.n_device - params.n_background) * device_profile

    interior_n = n - 2
    stiffness = _negative_dirichlet_laplacian_2d(interior_n, dx, dy)
    mass = diags(index_profile[1:-1, 1:-1].ravel() ** 2, offsets=0, format="csr")
    requested = max(1, int(num_modes))
    candidate_count = min(max(3 * requested, 16), stiffness.shape[0] - 2)
    eigenvalues, eigenvectors = eigsh(
        stiffness,
        k=candidate_count,
        M=mass,
        sigma=params.k_target**2,
        which="LM",
    )

    order = np.argsort(np.abs(eigenvalues - params.k_target**2))
    eigenvalues = np.asarray(eigenvalues[order], dtype=float)
    eigenvectors = eigenvectors[:, order]
    guide_mask = (guide_env > 0.30) & ~cavity
    interface_mask = interface_env > 0.08
    device_mask = cavity | guide_mask | interface_mask

    confinement = solve_qd_confinement_3d(
        QDConfinement3DParams(
            length_x_nm=params.qd_confinement_x_nm,
            length_y_nm=params.qd_confinement_y_nm,
            length_z_nm=params.qd_confinement_z_nm,
            effective_mass_ratio=params.qd_effective_mass_ratio,
            irregularity=params.qd_irregularity,
            azimuth_deg=params.qd_axis_azimuth_deg,
            tilt_deg=params.qd_tilt_deg,
        )
    )
    candidates = []
    for candidate_index, eigenvalue in enumerate(eigenvalues):
        if eigenvalue <= 0:
            continue
        psi = np.zeros((n, n), dtype=np.complex128)
        psi[1:-1, 1:-1] = eigenvectors[:, candidate_index].reshape((interior_n, interior_n))
        psi = _normalize_mode(psi, dx, dy)
        psi = _fix_global_phase(psi)
        intensity = np.abs(psi) ** 2

        cavity_fraction = float(np.sum(intensity[cavity]) * dx * dy)
        guide_fraction = float(np.sum(intensity[guide_mask]) * dx * dy)
        interface_fraction = float(np.sum(intensity * interface_env) * dx * dy)
        device_fraction = float(np.sum(intensity[device_mask]) * dx * dy)
        hybridization = float(
            2.0 * np.sqrt(cavity_fraction * guide_fraction)
            / (cavity_fraction + guide_fraction + 1e-15)
        )
        interface_scale = interface_fraction / (device_fraction + 1e-15)
        coupling_score = float(
            device_fraction
            * (0.35 + 0.65 * hybridization)
            * (0.55 + 0.45 * min(interface_scale * 4.0, 1.0))
        )
        electric_energy_density = index_profile**2 * intensity
        effective_area = float(
            np.sum(electric_energy_density)
            * dx
            * dy
            / (np.max(electric_energy_density) + 1e-15)
        )
        effective_volume = float(0.5 * effective_area * params.slab_thickness)
        qd_overlap_xy = _sample_normalized_intensity(intensity, x, y, params.qd_x, params.qd_y)
        vertical_qd = _vertical_qd_overlap(params)
        qd_overlap = float(qd_overlap_xy * vertical_qd)
        interior_vector = psi[1:-1, 1:-1].ravel()
        residual_vector = stiffness @ interior_vector - eigenvalue * (mass @ interior_vector)
        residual = float(
            np.linalg.norm(residual_vector)
            / (abs(eigenvalue) * np.linalg.norm(mass @ interior_vector) + 1e-15)
        )
        if device_fraction < 0.04:
            continue
        selection_report = analyze_qd_cavity_mode(
            params,
            confinement,
            k_mode=float(np.sqrt(eigenvalue)),
            cavity_fraction=cavity_fraction,
            guide_fraction=guide_fraction,
            interface_fraction=interface_fraction,
            device_fraction=device_fraction,
            hybridization=hybridization,
            effective_volume_um3=effective_volume,
            qd_overlap=qd_overlap,
        )
        selected_transition = selection_report["selected_transition"]
        candidates.append(
            {
                "psi": psi,
                "k_mode": float(np.sqrt(eigenvalue)),
                "cavity_fraction": cavity_fraction,
                "guide_fraction": guide_fraction,
                "interface_fraction": interface_fraction,
                "device_fraction": device_fraction,
                "hybridization": hybridization,
                "coupling_score": coupling_score,
                "effective_area": effective_area,
                "effective_volume": effective_volume,
                "qd_overlap": qd_overlap,
                "quality_factors": selection_report["quality_factors"],
                "selection_report": selection_report,
                "architecture_screening_score": selection_report[
                    "architecture_screening_score"
                ],
                "directionality_prior": selected_transition["directionality_prior"],
                "residual": residual,
                "detuning": float(abs(np.sqrt(eigenvalue) - params.k_target)),
            }
        )

    candidates.sort(
        key=lambda item: (
            -item["architecture_screening_score"],
            -item["coupling_score"],
            item["detuning"],
        )
    )
    modes = []
    for mode_index, candidate in enumerate(candidates[:requested]):
        modes.append(
            CoupledCavityMode2D(
                mode_index=mode_index,
                x=x,
                y=y,
                psi=candidate["psi"],
                index_profile=index_profile,
                cavity_mask=cavity,
                guide_mask=guide_mask,
                interface_weight=interface_env,
                k_mode=candidate["k_mode"],
                cavity_fraction=candidate["cavity_fraction"],
                guide_fraction=candidate["guide_fraction"],
                interface_fraction=candidate["interface_fraction"],
                device_fraction=candidate["device_fraction"],
                hybridization=candidate["hybridization"],
                coupling_score=candidate["coupling_score"],
                effective_area=candidate["effective_area"],
                effective_volume=candidate["effective_volume"],
                qd_overlap=candidate["qd_overlap"],
                quality_factors=candidate["quality_factors"],
                selection_report=candidate["selection_report"],
                architecture_screening_score=candidate[
                    "architecture_screening_score"
                ],
                directionality_prior=candidate["directionality_prior"],
                residual=candidate["residual"],
                label=(
                    f"QD-screened cavity mode {mode_index + 1} "
                    f"({TRANSITION_LABELS[params.qd_transition]})"
                ),
            )
        )

    return CoupledCavitySolveResult(
        params=params,
        modes=modes,
        candidate_eigenvalues=eigenvalues,
    )


def reconstruct_coupled_cavity_field(
    params: CoupledCavityVolumeParams,
    mode: CoupledCavityMode2D,
) -> EMVectorField3D:
    """Lift a circuit-plane TE-like scalar mode into a finite 3D slab."""

    z = np.linspace(-params.vertical_extent, params.vertical_extent, params.grid_nz)
    half_thickness = 0.5 * params.slab_thickness
    vertical = np.zeros_like(z)
    inside = np.abs(z) <= half_thickness
    vertical[inside] = np.cos(0.5 * np.pi * z[inside] / max(half_thickness, 1e-12))

    scalar = mode.psi[:, :, None] * vertical[None, None, :]
    electric = np.zeros((*scalar.shape, 3), dtype=np.complex128)
    electric[..., 2] = scalar

    dx = float(mode.x[1] - mode.x[0])
    dy = float(mode.y[1] - mode.y[0])
    dz = float(z[1] - z[0])
    d_ez_dx, d_ez_dy, _ = np.gradient(electric[..., 2], dx, dy, dz, edge_order=2)
    curl_e = np.zeros_like(electric)
    curl_e[..., 0] = d_ez_dy
    curl_e[..., 1] = -d_ez_dx
    magnetic_b = curl_e / (1j * mode.k_mode)
    magnetic_h = magnetic_b.copy()
    poynting = 0.5 * np.real(np.cross(electric, np.conjugate(magnetic_h)))

    peak_e = float(np.max(np.linalg.norm(electric, axis=-1)))
    if peak_e > 1e-15:
        electric /= peak_e
        magnetic_b /= peak_e
        magnetic_h /= peak_e
        poynting /= peak_e**2

    transverse_spacing = float(mode.x[1] - mode.x[0])
    guide_points_across_width = float(
        params.guide_width / max(transverse_spacing, 1e-15)
    )
    if guide_points_across_width < 4.0:
        mesh_status = "under_resolved_preview"
    elif guide_points_across_width < 8.0:
        mesh_status = "screening_resolution"
    else:
        mesh_status = "refinement_still_required"
    metadata = {
        "model_level": "reduced_photonic_reference",
        "solver_backend": REDUCED_PREVIEW_BACKEND,
        "physical_status": (
            "closed scalar effective-index cavity/waveguide preview with a "
            "Faraday reconstruction; Q and selection outputs are reduced CMT "
            "estimates, not full-vector open-boundary Maxwell/QNM results"
        ),
        "units": "mode-normalized",
        "geometry_kind": "coupled_cavity_waveguide",
        "params": asdict(params),
        "mode_index": mode.mode_index,
        "mode_label": mode.label,
        "k_mode": mode.k_mode,
        "detuning": mode.k_mode - params.k_target,
        "cavity_fraction": mode.cavity_fraction,
        "guide_fraction": mode.guide_fraction,
        "interface_fraction": mode.interface_fraction,
        "device_fraction": mode.device_fraction,
        "hybridization": mode.hybridization,
        "coupling_score": mode.coupling_score,
        "architecture_screening_score": mode.architecture_screening_score,
        "effective_area": mode.effective_area,
        "effective_volume": mode.effective_volume,
        "qd_overlap": mode.qd_overlap,
        "qd_overlap_model": "scalar_normalized_intensity_with_vertical_average",
        "quality_factors": mode.quality_factors,
        "selection_report": mode.selection_report,
        "selected_transition": mode.selection_report["selected_transition"],
        "directionality_prior": mode.directionality_prior,
        "tracking_overlap": mode.tracking_overlap,
        "mesh_status": mesh_status,
        "transverse_spacing_um": transverse_spacing,
        "guide_points_across_width": guide_points_across_width,
        "cavity_points_across_diameter": float(
            2.0 * params.cavity_radius / max(transverse_spacing, 1e-15)
        ),
        "eigen_residual": mode.residual,
        "plane_mode": mode.psi,
        "index_profile": mode.index_profile,
        "cavity_mask": mode.cavity_mask,
        "guide_mask": mode.guide_mask,
        "interface_weight": mode.interface_weight,
    }
    return EMVectorField3D(
        x=mode.x,
        y=mode.y,
        z=z,
        electric=electric,
        magnetic_h=magnetic_h,
        magnetic_b=magnetic_b,
        poynting=poynting,
        metadata=metadata,
    )


def _negative_dirichlet_laplacian_2d(n: int, dx: float, dy: float):
    main_x = 2.0 * np.ones(n) / dx**2
    off_x = -np.ones(n - 1) / dx**2
    lx = diags([off_x, main_x, off_x], offsets=[-1, 0, 1], format="csr")
    main_y = 2.0 * np.ones(n) / dy**2
    off_y = -np.ones(n - 1) / dy**2
    ly = diags([off_y, main_y, off_y], offsets=[-1, 0, 1], format="csr")
    return kron(eye(n, format="csr"), lx, format="csr") + kron(
        ly,
        eye(n, format="csr"),
        format="csr",
    )


def _normalize_mode(psi: np.ndarray, dx: float, dy: float) -> np.ndarray:
    norm = float(np.sqrt(np.sum(np.abs(psi) ** 2) * dx * dy))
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
    x: np.ndarray,
    y: np.ndarray,
    qd_x: float,
    qd_y: float,
) -> float:
    normalized = np.asarray(intensity, dtype=float) / (
        np.max(intensity) + 1e-15
    )
    qd_x = float(np.clip(qd_x, x[0], x[-1]))
    qd_y = float(np.clip(qd_y, y[0], y[-1]))
    ix_hi = int(np.clip(np.searchsorted(x, qd_x), 1, len(x) - 1))
    iy_hi = int(np.clip(np.searchsorted(y, qd_y), 1, len(y) - 1))
    ix_lo = ix_hi - 1
    iy_lo = iy_hi - 1
    tx = float((qd_x - x[ix_lo]) / (x[ix_hi] - x[ix_lo]))
    ty = float((qd_y - y[iy_lo]) / (y[iy_hi] - y[iy_lo]))
    value = (
        (1.0 - tx) * (1.0 - ty) * normalized[ix_lo, iy_lo]
        + tx * (1.0 - ty) * normalized[ix_hi, iy_lo]
        + (1.0 - tx) * ty * normalized[ix_lo, iy_hi]
        + tx * ty * normalized[ix_hi, iy_hi]
    )
    return float(np.clip(value, 0.0, 1.0))


def _vertical_qd_overlap(params: CoupledCavityVolumeParams) -> float:
    half_thickness = 0.5 * params.slab_thickness
    sigma_z = max(params.qd_confinement_z_nm * 1e-3 / 2.355, 1e-6)
    samples = np.linspace(
        params.qd_z - 4.0 * sigma_z,
        params.qd_z + 4.0 * sigma_z,
        81,
    )
    probability = np.exp(-0.5 * ((samples - params.qd_z) / sigma_z) ** 2)
    vertical_field = np.zeros_like(samples)
    inside = np.abs(samples) <= half_thickness
    vertical_field[inside] = np.cos(
        0.5
        * np.pi
        * samples[inside]
        / max(half_thickness, 1e-12)
    )
    spacings = np.diff(samples)
    weighted_field = probability * vertical_field**2
    numerator = np.sum(
        0.5 * (weighted_field[:-1] + weighted_field[1:]) * spacings
    )
    denominator = np.sum(
        0.5 * (probability[:-1] + probability[1:]) * spacings
    )
    return float(np.clip(numerator / (denominator + 1e-15), 0.0, 1.0))

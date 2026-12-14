"""Backend contract for coupled cavity/QD/waveguide solvers."""

from __future__ import annotations

from dataclasses import dataclass, field


REDUCED_PREVIEW_BACKEND = "reduced_preview"
VECTOR_PML_BACKEND = "vector_pml_2p5d"


@dataclass(frozen=True)
class CoupledCavityBackendDescriptor:
    backend_id: str
    label: str
    fidelity_level: str
    q_source: str
    coupling_source: str
    directionality_source: str
    available: bool = True


BACKEND_DESCRIPTORS = {
    REDUCED_PREVIEW_BACKEND: CoupledCavityBackendDescriptor(
        backend_id=REDUCED_PREVIEW_BACKEND,
        label="Reduced calibrated preview",
        fidelity_level="screening",
        q_source="calibrated_cmt",
        coupling_source="scalar_overlap_and_polarization_prior",
        directionality_source="reciprocal_polarization_prior",
    ),
    VECTOR_PML_BACKEND: CoupledCavityBackendDescriptor(
        backend_id=VECTOR_PML_BACKEND,
        label="TE effective-index QNM + PML (2.5D)",
        fidelity_level="open_boundary_2p5d_te_reference",
        q_source="complex_eigenfrequency_and_pre_pml_flux_partition",
        coupling_source=(
            "physical_region_energy_normalized_local_te_field_estimate"
        ),
        directionality_source="solved_reciprocal_port_fields",
    ),
}


@dataclass(frozen=True)
class CoupledCavitySolverConfig:
    """Numerical controls kept separate from physical device parameters."""

    backend_id: str = REDUCED_PREVIEW_BACKEND
    vector_grid_n: int = 81
    pml_thickness_um: float = 0.65
    pml_strength: float = 3.0
    pml_order: int = 3
    flux_buffer_cells: int = 2
    convergence_levels: int = 1
    convergence_grid_step: int = 20
    convergence_tolerance: float = 0.08
    eigensolver_tolerance: float = 1e-8
    eigensolver_maxiter: int = 3500

    def __post_init__(self) -> None:
        if self.backend_id not in BACKEND_DESCRIPTORS:
            raise ValueError(f"Unsupported cavity backend: {self.backend_id}")
        if self.vector_grid_n < 25:
            raise ValueError("vector_grid_n must be at least 25")
        if self.pml_thickness_um <= 0.0:
            raise ValueError("pml_thickness_um must be positive")
        if self.pml_strength <= 0.0:
            raise ValueError("pml_strength must be positive")
        if not 2 <= self.pml_order <= 6:
            raise ValueError("pml_order must lie in [2, 6]")
        if self.flux_buffer_cells < 1:
            raise ValueError("flux_buffer_cells must be positive")
        if not 1 <= self.convergence_levels <= 3:
            raise ValueError("convergence_levels must lie in [1, 3]")
        if self.convergence_grid_step < 4:
            raise ValueError("convergence_grid_step must be at least 4")
        if not 0.0 < self.convergence_tolerance < 1.0:
            raise ValueError("convergence_tolerance must lie in (0, 1)")
        if self.eigensolver_tolerance <= 0.0:
            raise ValueError("eigensolver_tolerance must be positive")
        if self.eigensolver_maxiter < 100:
            raise ValueError("eigensolver_maxiter must be at least 100")

    def grid_n_for_level(self, level: int) -> int:
        if not 0 <= level < self.convergence_levels:
            raise ValueError("convergence level is outside the configured range")
        value = self.vector_grid_n + level * self.convergence_grid_step
        return value if value % 2 == 1 else value + 1

    def pml_cells(self, radius_clip: float, grid_n: int) -> int:
        spacing = 2.0 * float(radius_clip) / max(int(grid_n) - 1, 1)
        return max(3, int(round(self.pml_thickness_um / spacing)))


@dataclass
class CoupledCavitySolverReport:
    """Backend provenance and validation state delivered to the GUI."""

    backend_id: str
    backend_label: str
    fidelity_level: str
    q_source: str
    coupling_source: str
    directionality_source: str
    converged: bool | None
    convergence: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    fidelity_gates: list[str] = field(default_factory=list)

    @classmethod
    def from_config(
        cls,
        config: CoupledCavitySolverConfig,
    ) -> "CoupledCavitySolverReport":
        descriptor = BACKEND_DESCRIPTORS[config.backend_id]
        return cls(
            backend_id=descriptor.backend_id,
            backend_label=descriptor.label,
            fidelity_level=descriptor.fidelity_level,
            q_source=descriptor.q_source,
            coupling_source=descriptor.coupling_source,
            directionality_source=descriptor.directionality_source,
            converged=None if config.convergence_levels == 1 else False,
            fidelity_gates=[
                "mesh/PML/domain convergence",
                "independent full-3D vector or measured reference",
                "normalized reciprocal port-mode validation",
            ],
        )


def available_coupled_cavity_backends() -> tuple[CoupledCavityBackendDescriptor, ...]:
    return tuple(BACKEND_DESCRIPTORS.values())

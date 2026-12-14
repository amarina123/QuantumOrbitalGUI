"""Calibrated N-rail mesh assembled from physical directional couplers."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from .addressable_mesh import (
    AddressableMZICell,
    AddressableMeshProgram,
    PHASE_SHIFTERS_PER_MZI,
)
from .addressable_mesh_physics import (
    AddressableMeshPhysicalProgram,
    addressable_mesh_physical_report,
    build_addressable_mesh_physical_program,
)
from .integrated_mzi import (
    begehr_robin_mzi_q_calibration,
    calibrated_waveguide_geometry,
    phase_shifter_response,
    waveguide_material_response,
)


def _phase_weights(mode_count: int, profile: str) -> np.ndarray:
    """Return relative heater weights while preserving the two-rail MZI limit."""

    if mode_count < 1:
        raise ValueError("mode_count must be positive")
    if profile == "common":
        return np.ones(mode_count, dtype=float)
    if profile == "alternating":
        return (np.arange(mode_count) % 2 == 0).astype(float)
    if profile == "quadratic" and mode_count > 2:
        coordinate = np.linspace(-1.0, 1.0, mode_count)
        weights = coordinate**2
        weights -= float(np.min(weights))
        return weights / (float(np.max(weights)) + 1e-15)
    return np.linspace(1.0, 0.0, mode_count)


@dataclass(frozen=True)
class IntegratedDirectionalMeshProgram(AddressableMeshProgram):
    """Ideal N-rail lattice with two DC stacks around one phase stage."""

    split_layer: int = 1
    arm_phase: float = 0.0
    phase_profile: str = "linear"
    coupler_1_coupling: float = math.pi / 4.0
    coupler_1_length: float = 1.0
    coupler_2_coupling: float = math.pi / 4.0
    coupler_2_length: float = 1.0

    def interstage_matrix(self, phase_override: float | None = None) -> np.ndarray:
        phase = self.arm_phase if phase_override is None else float(phase_override)
        return np.diag(np.exp(1j * phase * _phase_weights(self.num_modes, self.phase_profile)))

    def stage_matrices(
        self,
        feedback_phase: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        first_cells = tuple(cell for cell in self.cells if cell.layer < self.split_layer)
        second_cells = tuple(cell for cell in self.cells if cell.layer >= self.split_layer)
        first = self._cell_stack(first_cells, 0.0)
        second = self._cell_stack(second_cells, 0.0)
        phase = self.interstage_matrix(self.arm_phase + float(feedback_phase))
        return second @ phase @ first, first, second, phase

    def transfer_matrix(self, feedback_phase: float = 0.0) -> np.ndarray:
        return self.stage_matrices(feedback_phase)[0]

    def settings_rows(self) -> tuple[dict[str, object], ...]:
        rows = super().settings_rows()
        enriched: list[dict[str, object]] = []
        for row, cell in zip(rows, self.cells, strict=True):
            first_stack = cell.layer < self.split_layer
            enriched.append(
                {
                    **row,
                    "component": "directional_coupler",
                    "stack": "DC1" if first_stack else "DC2",
                    "coupling": (
                        self.coupler_1_coupling
                        if first_stack
                        else self.coupler_2_coupling
                    ),
                    "interaction_length": (
                        self.coupler_1_length
                        if first_stack
                        else self.coupler_2_length
                    ),
                    "reflectivity": float(np.sin(cell.mixing_angle) ** 2),
                }
            )
        return tuple(enriched)


@dataclass(frozen=True)
class IntegratedDirectionalMeshPhysicalProgram(AddressableMeshPhysicalProgram):
    """Passive physical realization of an integrated directional-coupler lattice."""

    program: IntegratedDirectionalMeshProgram
    base_interstage_diagonal: tuple[complex, ...] = ()
    phase_weights: tuple[float, ...] = ()
    arm_lengths: tuple[float, ...] = ()
    arm_q_report: dict[str, object] | None = None
    thermo_optic_phase: float = 0.0
    crossing_count: int = 0
    component_kind: str = "directional_coupler"

    @property
    def split_layer(self) -> int:
        return int(self.program.split_layer)

    def interstage_matrix(self, phase_override: float | None = None) -> np.ndarray:
        phase = self.program.arm_phase if phase_override is None else float(phase_override)
        base = np.asarray(self.base_interstage_diagonal, dtype=np.complex128)
        weights = np.asarray(self.phase_weights, dtype=float)
        return np.diag(base * np.exp(1j * phase * weights))

    def stage_matrices(
        self,
        feedback_phase: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        first = np.eye(self.num_modes, dtype=np.complex128)
        second = np.eye(self.num_modes, dtype=np.complex128)
        for layer in self.layer_indices():
            if layer < self.split_layer:
                first = self.layer_matrix(layer, 0.0) @ first
            else:
                second = self.layer_matrix(layer, 0.0) @ second
        phase = self.interstage_matrix(self.program.arm_phase + float(feedback_phase))
        return second @ phase @ first, first, second, phase

    def transfer_matrix(self, feedback_phase: float = 0.0) -> np.ndarray:
        return self.stage_matrices(feedback_phase)[0]

    def settings_rows(self) -> tuple[dict[str, object], ...]:
        rows = super().settings_rows()
        ideal_rows = self.program.settings_rows()
        return tuple(
            {
                **row,
                "component": "directional_coupler",
                "stack": ideal["stack"],
                "coupling": ideal["coupling"],
                "reflectivity": float(
                    np.sin(float(row.get("theta_physical", row["theta"]))) ** 2
                ),
            }
            for row, ideal in zip(rows, ideal_rows, strict=True)
        )


def create_integrated_directional_mesh_program(
    num_modes: int,
    *,
    layer_count: int = 0,
    coupler_1_coupling: float,
    coupler_1_length: float,
    coupler_2_coupling: float,
    coupler_2_length: float,
    arm_phase: float,
    phase_profile: str = "linear",
) -> IntegratedDirectionalMeshProgram:
    """Create an alternating N-rail DC lattice with nonempty pre/post stacks."""

    num_modes = int(num_modes)
    if num_modes < 2:
        raise ValueError("an integrated directional-coupler mesh needs at least two rails")
    layers = max(2, int(layer_count) if layer_count > 0 else num_modes)
    split_layer = max(1, min(layers - 1, layers // 2))
    cells: list[AddressableMZICell] = []
    for layer in range(layers):
        start_pair = 0 if num_modes == 2 else layer % 2
        first_stack = layer < split_layer
        coupling = coupler_1_coupling if first_stack else coupler_2_coupling
        length = coupler_1_length if first_stack else coupler_2_length
        mixing_angle = float(coupling) * float(length)
        for upper in range(start_pair, num_modes - 1, 2):
            index = len(cells)
            cells.append(
                AddressableMZICell(
                    index=index,
                    layer=layer,
                    upper_mode=upper,
                    lower_mode=upper + 1,
                    mixing_angle=mixing_angle,
                    phase=0.0,
                    mixing_group=layer,
                    phase_group=layers + layer,
                )
            )
    return IntegratedDirectionalMeshProgram(
        num_modes=num_modes,
        cells=tuple(cells),
        output_phases=tuple(0.0 for _ in range(num_modes)),
        output_phase_groups=tuple(2 * layers + mode for mode in range(num_modes)),
        layout_kind="clements",
        addressing="fabrication_shared",
        split_layer=split_layer,
        arm_phase=float(arm_phase),
        phase_profile=phase_profile,
        coupler_1_coupling=float(coupler_1_coupling),
        coupler_1_length=float(coupler_1_length),
        coupler_2_coupling=float(coupler_2_coupling),
        coupler_2_length=float(coupler_2_length),
    )


def build_integrated_directional_mesh_physical_program(
    program: IntegratedDirectionalMeshProgram,
    *,
    propagation_beta: float,
    arm_length: float,
    arm_length_difference: float,
    propagation_loss: float,
    phase_shifter_length: float,
    guide_width: float,
    coupling_gap: float,
    n_core: float,
    n_cladding: float,
    wavelength: float,
    fabrication_width_bias: float = 0.0,
    fabrication_gap_bias: float = 0.0,
    fabrication_coupling_scale: float = 1.0,
    thermo_optic_coeff: float = 0.0,
    phase_shifter_temperature_delta: float = 0.0,
    material_loss_db_per_length: float = 0.0,
    sidewall_loss_db_per_length_per_width: float = 0.0,
    coupler_insertion_loss_db: float = 0.0,
    bend_loss_db: float = 0.0,
    crossing_loss_db: float = 0.0,
    crossing_count: int = 0,
    begehr_robin_enabled: bool = True,
    begehr_robin_loss_coupling: float = 0.0,
    begehr_robin_alpha: float = 1.0,
    begehr_robin_beta: float = 0.25,
    begehr_poly_order: int = 3,
    begehr_grid_n: int = 32,
) -> IntegratedDirectionalMeshPhysicalProgram:
    """Calibrate each DC and the shared N-rail propagation/phase section."""

    interaction_lengths = tuple(
        program.coupler_1_length
        if cell.layer < program.split_layer
        else program.coupler_2_length
        for cell in program.cells
    )
    nominal_coupling = max(
        1e-9,
        0.5 * (abs(program.coupler_1_coupling) + abs(program.coupler_2_coupling)),
    )
    calibrated_geometry = calibrated_waveguide_geometry(
        guide_width=guide_width,
        coupling_gap=coupling_gap,
        fabrication_width_bias=fabrication_width_bias,
        fabrication_gap_bias=fabrication_gap_bias,
    )
    material = waveguide_material_response(
        n_core=n_core,
        n_cladding=n_cladding,
        wavelength=wavelength,
        guide_width=calibrated_geometry["guide_width"],
        coupling_gap=calibrated_geometry["coupling_gap"],
        propagation_beta=propagation_beta,
        material_loss_db_per_length=material_loss_db_per_length,
        sidewall_loss_db_per_length_per_width=sidewall_loss_db_per_length_per_width,
    )
    q_report = begehr_robin_mzi_q_calibration(
        enabled=begehr_robin_enabled,
        guide_width=calibrated_geometry["guide_width"],
        coupling_gap=calibrated_geometry["coupling_gap"],
        propagation_beta=float(material["calibrated_propagation_beta"]),
        n_eff=float(material["n_eff"]),
        group_index=float(material["group_index"]),
        wavelength=wavelength,
        arm_length=arm_length,
        alpha=begehr_robin_alpha,
        beta=begehr_robin_beta,
        poly_order=begehr_poly_order,
        grid_n=begehr_grid_n,
        fabrication_width_bias=fabrication_width_bias,
        fabrication_gap_bias=fabrication_gap_bias,
        material_loss_db_per_length=material_loss_db_per_length,
        sidewall_loss_db_per_length_per_width=sidewall_loss_db_per_length_per_width,
        bend_loss_db=bend_loss_db,
        crossing_loss_db=crossing_loss_db,
        crossing_count=crossing_count,
    )
    calibrated = build_addressable_mesh_physical_program(
        program,
        coupler_coupling=nominal_coupling,
        propagation_beta=propagation_beta,
        arm_length=arm_length,
        phase_shifter_length=phase_shifter_length,
        propagation_loss=propagation_loss,
        guide_width=guide_width,
        coupling_gap=coupling_gap,
        n_core=n_core,
        n_cladding=n_cladding,
        wavelength=wavelength,
        fabrication_width_bias=fabrication_width_bias,
        fabrication_gap_bias=fabrication_gap_bias,
        fabrication_coupling_scale=fabrication_coupling_scale,
        thermo_optic_coeff=thermo_optic_coeff,
        phase_shifter_temperature_delta=phase_shifter_temperature_delta,
        material_loss_db_per_length=material_loss_db_per_length,
        sidewall_loss_db_per_length_per_width=sidewall_loss_db_per_length_per_width,
        coupler_insertion_loss_db=coupler_insertion_loss_db,
        bend_loss_db=bend_loss_db,
        crossing_loss_db=crossing_loss_db,
        crossing_count=crossing_count,
        begehr_robin_enabled=begehr_robin_enabled,
        begehr_robin_loss_coupling=begehr_robin_loss_coupling,
        begehr_robin_alpha=begehr_robin_alpha,
        begehr_robin_beta=begehr_robin_beta,
        begehr_poly_order=begehr_poly_order,
        begehr_grid_n=begehr_grid_n,
        cell_interaction_lengths=interaction_lengths,
        component_kind="directional_coupler",
        couplers_per_cell=1.0,
        bends_per_cell=2.0,
        include_cell_thermo_phase=False,
        shared_q_report=q_report,
    )
    weights = _phase_weights(program.num_modes, program.phase_profile)
    thermo = phase_shifter_response(
        thermo_optic_coeff=thermo_optic_coeff,
        temperature_delta=phase_shifter_temperature_delta,
        length=phase_shifter_length,
        wavelength=wavelength,
    )
    rail_coordinate = np.linspace(1.0, -1.0, program.num_modes)
    arm_lengths = arm_length + 0.5 * arm_length_difference * rail_coordinate
    distributed_loss = (
        max(0.0, float(propagation_loss))
        + float(material["loss_neper_per_length"])
        + max(0.0, float(begehr_robin_loss_coupling))
        * float(q_report.get("loss_neper_per_length", 0.0))
    )
    beta = float(material["calibrated_propagation_beta"])
    base = np.exp(
        -0.5 * distributed_loss * arm_lengths
        + 1j * (beta * arm_lengths + float(thermo["phase_shift"]) * weights)
    )
    return IntegratedDirectionalMeshPhysicalProgram(
        program=program,
        cells=calibrated.cells,
        base_interstage_diagonal=tuple(complex(value) for value in base),
        phase_weights=tuple(float(value) for value in weights),
        arm_lengths=tuple(float(value) for value in arm_lengths),
        arm_q_report=dict(q_report),
        thermo_optic_phase=float(thermo["phase_shift"]),
        crossing_count=max(0, int(crossing_count)),
    )


def integrated_directional_mesh_report(
    physical_program: IntegratedDirectionalMeshPhysicalProgram,
) -> dict[str, object]:
    """Return dimensionality, passivity, cell calibration, and phase diagnostics."""

    report = addressable_mesh_physical_report(physical_program)
    settings = physical_program.settings_rows()
    layer_count = len(physical_program.layer_indices())
    report.update(
        {
            "module": "integrated_directional_coupler_mesh",
            "layout_kind": "alternating_directional_coupler_lattice",
            "addressing": "shared fabrication, fixed topology",
            "num_modes": physical_program.num_modes,
            "layer_count": layer_count,
            "split_layer": physical_program.split_layer,
            "cell_count": len(settings),
            "directional_coupler_count": len(settings),
            "phase_shifter_count": PHASE_SHIFTERS_PER_MZI * len(settings),
            "phase_shifters_per_mzi": PHASE_SHIFTERS_PER_MZI,
            "settings": settings,
            "phase_weights": physical_program.phase_weights,
            "arm_lengths": physical_program.arm_lengths,
            "arm_phase_matrix": physical_program.interstage_matrix(),
            "arm_q_report": physical_program.arm_q_report or {},
            "thermo_optic_phase": physical_program.thermo_optic_phase,
            "crossing_count": physical_program.crossing_count,
            "transfer_matrix": physical_program.transfer_matrix(),
            "genuine_n_rail": True,
            "physical_interpretation": (
                "Every QD rail propagates through one shared N-dimensional device. "
                "Pairwise 2x2 directional-coupler blocks are embedded without reducing "
                "the source to a two-rail surrogate."
            ),
        }
    )
    return report

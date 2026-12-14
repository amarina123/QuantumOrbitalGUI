"""Calibrated physical layer for independently addressable MZI meshes."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from shared_wave import ComplexField2D, Grid2D

from .addressable_mesh import (
    AddressableMeshProgram,
    PHASE_SHIFTERS_PER_MZI,
    mzi_cell_matrix,
)
from .integrated_mzi import (
    begehr_robin_mzi_q_calibration,
    calibrated_waveguide_geometry,
    phase_shifter_response,
    vector_maxwell_envelope_2d,
    waveguide_material_response,
)


def _db_to_neper_power(loss_db: float) -> float:
    return float(max(0.0, loss_db) * math.log(10.0) / 10.0)


@dataclass(frozen=True)
class AddressableCellPhysicalCalibration:
    index: int
    layer: int
    upper_mode: int
    lower_mode: int
    mixing_group: int
    phase_group: int
    programmed_mixing_angle: float
    physical_mixing_angle: float
    programmed_phase: float
    thermo_optic_phase: float
    common_propagation_phase: float
    interaction_length: float
    path_length: float
    amplitude_transmission: float
    component_loss_db: float
    geometry: dict[str, float]
    material: dict[str, object]
    q_report: dict[str, object]


@dataclass(frozen=True)
class AddressableMeshPhysicalProgram:
    """Physical contraction associated with a lossless addressable program.

    The ideal program remains available through ``program``. Loss and imperfect
    fabrication are applied only in this physical layer, so a caller can inspect
    ideal unitarity separately from the open-system device transfer.
    """

    program: AddressableMeshProgram
    cells: tuple[AddressableCellPhysicalCalibration, ...]

    @property
    def num_modes(self) -> int:
        return self.program.num_modes

    def cell_matrix(
        self,
        cell: AddressableCellPhysicalCalibration,
        feedback_phase: float = 0.0,
    ) -> np.ndarray:
        first_phase_group = min(
            (entry.phase_group for entry in self.cells),
            default=-1,
        )
        programmed_phase = cell.programmed_phase
        if cell.phase_group == first_phase_group:
            programmed_phase += float(feedback_phase)
        bounded_phase = self.program._physical_phase(programmed_phase)
        active_phase = bounded_phase + cell.thermo_optic_phase
        common_phase = np.exp(1j * cell.common_propagation_phase)
        return (
            cell.amplitude_transmission
            * common_phase
            * mzi_cell_matrix(cell.physical_mixing_angle, active_phase)
        )

    def layer_indices(self) -> tuple[int, ...]:
        return tuple(sorted({cell.layer for cell in self.cells}))

    def layer_matrix(self, layer: int, feedback_phase: float = 0.0) -> np.ndarray:
        transfer = np.eye(self.num_modes, dtype=np.complex128)
        for cell in self.cells:
            if cell.layer != int(layer):
                continue
            embedded = np.eye(self.num_modes, dtype=np.complex128)
            indices = np.ix_(
                (cell.upper_mode, cell.lower_mode),
                (cell.upper_mode, cell.lower_mode),
            )
            embedded[indices] = self.cell_matrix(cell, feedback_phase)
            transfer = embedded @ transfer
        return transfer

    def output_matrix(self) -> np.ndarray:
        phases = [
            self.program._physical_phase(value)
            for value in self.program.output_phases
        ]
        return np.diag(np.exp(1j * np.asarray(phases, dtype=float)))

    def transfer_matrix(self, feedback_phase: float = 0.0) -> np.ndarray:
        transfer = np.eye(self.num_modes, dtype=np.complex128)
        for layer in self.layer_indices():
            transfer = self.layer_matrix(layer, feedback_phase) @ transfer
        return self.output_matrix() @ transfer

    def stage_matrices(
        self,
        feedback_phase: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        layer_indices = self.layer_indices()
        split = max(1, len(layer_indices) // 2)
        first = np.eye(self.num_modes, dtype=np.complex128)
        second = np.eye(self.num_modes, dtype=np.complex128)
        for index, layer in enumerate(layer_indices):
            if index < split:
                first = self.layer_matrix(layer, feedback_phase) @ first
            else:
                second = self.layer_matrix(layer, feedback_phase) @ second
        output = self.output_matrix()
        second = output @ second
        phase = np.eye(self.num_modes, dtype=np.complex128)
        return second @ first, first, second, phase

    def settings_rows(self) -> tuple[dict[str, object], ...]:
        rows: list[dict[str, object]] = []
        for cell in self.cells:
            boundary = dict(cell.q_report.get("piecewise_polyrobin_report", {}))
            physical_matrix = self.cell_matrix(cell)
            rows.append(
                {
                    "cell": cell.index + 1,
                    "layer": cell.layer + 1,
                    "modes": (cell.upper_mode + 1, cell.lower_mode + 1),
                    "theta": cell.programmed_mixing_angle,
                    "phi": self.program._physical_phase(cell.programmed_phase),
                    "theta_physical": cell.physical_mixing_angle,
                    "phi_physical": (
                        self.program._physical_phase(cell.programmed_phase)
                        + cell.thermo_optic_phase
                    ),
                    "theta_group": cell.mixing_group,
                    "phi_group": cell.phase_group,
                    "geometry": dict(cell.geometry),
                    "material": dict(cell.material),
                    "interaction_length": cell.interaction_length,
                    "path_length": cell.path_length,
                    "component_loss_db": cell.component_loss_db,
                    "amplitude_transmission": cell.amplitude_transmission,
                    "power_transmission": cell.amplitude_transmission**2,
                    "physical_scattering_matrix": physical_matrix,
                    "lossless_scattering_matrix": mzi_cell_matrix(
                        cell.programmed_mixing_angle,
                        self.program._physical_phase(cell.programmed_phase),
                    ),
                    "boundary_residual": float(boundary.get("boundary_residual", 0.0)),
                    "boundary_condition_residual": float(
                        boundary.get("boundary_condition_residual", 0.0)
                    ),
                    "q_loaded": float(cell.q_report.get("q_loaded", math.inf)),
                    "qd_guide_overlap": float(
                        cell.q_report.get("qd_guide_overlap", 0.0)
                    ),
                    "polyrobin_context": dict(
                        cell.q_report.get("polyrobin_context", {})
                    ),
                }
            )
        return tuple(rows)


def build_addressable_mesh_physical_program(
    program: AddressableMeshProgram,
    *,
    coupler_coupling: float,
    propagation_beta: float,
    arm_length: float,
    phase_shifter_length: float,
    propagation_loss: float,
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
    cell_interaction_lengths: tuple[float, ...] = (),
    component_kind: str = "mzi_cell",
    couplers_per_cell: float = 2.0,
    bends_per_cell: float = 2.0,
    include_cell_thermo_phase: bool = True,
    shared_q_report: dict[str, object] | None = None,
) -> AddressableMeshPhysicalProgram:
    """Calibrate every MZI cell from the common fabrication/material process."""

    if cell_interaction_lengths and len(cell_interaction_lengths) != len(program.cells):
        raise ValueError("cell_interaction_lengths must contain one value per mesh cell")
    if any(float(value) < 0.0 for value in cell_interaction_lengths):
        raise ValueError("cell interaction lengths must be nonnegative")
    if couplers_per_cell < 0.0 or bends_per_cell < 0.0:
        raise ValueError("component multiplicities must be nonnegative")
    if component_kind not in {"mzi_cell", "directional_coupler"}:
        raise ValueError("unsupported physical mesh component kind")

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
    calibrated_beta = float(material["calibrated_propagation_beta"])
    dimension_coupling_scale = float(material["dimension_coupling_scale"])
    thermo = phase_shifter_response(
        thermo_optic_coeff=thermo_optic_coeff,
        temperature_delta=phase_shifter_temperature_delta,
        length=phase_shifter_length,
        wavelength=wavelength,
    )
    nominal_kappa = max(abs(float(coupler_coupling)), 1e-9)
    layers = max(1, max((cell.layer for cell in program.cells), default=-1) + 1)
    layer_pitch_length = max(float(arm_length) / max(layers, 1), 0.05)
    cell_count = max(len(program.cells), 1)
    calibrations: list[AddressableCellPhysicalCalibration] = []

    for cell in program.cells:
        interaction_length = (
            max(float(cell_interaction_lengths[cell.index]), 0.05)
            if cell_interaction_lengths
            else max(abs(cell.mixing_angle) / nominal_kappa, 0.05)
        )
        if component_kind == "directional_coupler":
            path_length = interaction_length
        else:
            path_length = max(
                layer_pitch_length,
                2.0 * interaction_length + max(float(phase_shifter_length), 0.0),
            )
        local_crossings = 1 if cell.index < max(0, int(crossing_count)) else 0
        q_report = (
            dict(shared_q_report)
            if shared_q_report is not None
            else begehr_robin_mzi_q_calibration(
                enabled=begehr_robin_enabled,
                guide_width=calibrated_geometry["guide_width"],
                coupling_gap=calibrated_geometry["coupling_gap"],
                propagation_beta=calibrated_beta,
                n_eff=float(material["n_eff"]),
                group_index=float(material["group_index"]),
                wavelength=wavelength,
                arm_length=path_length,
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
                crossing_count=local_crossings,
            )
        )
        distributed_crossing_db = (
            max(0.0, float(crossing_loss_db))
            * max(0, int(crossing_count))
            / cell_count
        )
        component_loss_db = (
            float(couplers_per_cell) * max(0.0, float(coupler_insertion_loss_db))
            + float(bends_per_cell) * max(0.0, float(bend_loss_db))
            + distributed_crossing_db
        )
        distributed_loss = (
            max(0.0, float(propagation_loss))
            + float(material["loss_neper_per_length"])
            + max(0.0, float(begehr_robin_loss_coupling))
            * float(q_report.get("loss_neper_per_length", 0.0))
        )
        amplitude_transmission = float(
            np.exp(-0.5 * distributed_loss * path_length)
            * 10.0 ** (-component_loss_db / 20.0)
        )
        physical_theta = float(cell.mixing_angle) * max(
            0.0,
            float(fabrication_coupling_scale),
        ) * dimension_coupling_scale
        geometry = {
            **calibrated_geometry,
            "component_kind": component_kind,
            "interaction_length": float(interaction_length),
            "phase_shifter_length": float(max(phase_shifter_length, 0.0)),
            "path_length": float(path_length),
            "layer_pitch_length": float(layer_pitch_length),
        }
        calibrations.append(
            AddressableCellPhysicalCalibration(
                index=cell.index,
                layer=cell.layer,
                upper_mode=cell.upper_mode,
                lower_mode=cell.lower_mode,
                mixing_group=cell.mixing_group,
                phase_group=cell.phase_group,
                programmed_mixing_angle=float(cell.mixing_angle),
                physical_mixing_angle=physical_theta,
                programmed_phase=float(cell.phase),
                thermo_optic_phase=(
                    float(thermo["phase_shift"])
                    if include_cell_thermo_phase
                    else 0.0
                ),
                common_propagation_phase=float(calibrated_beta * path_length),
                interaction_length=float(interaction_length),
                path_length=float(path_length),
                amplitude_transmission=amplitude_transmission,
                component_loss_db=float(component_loss_db),
                geometry=geometry,
                material=dict(material),
                q_report=dict(q_report),
            )
        )
    return AddressableMeshPhysicalProgram(program=program, cells=tuple(calibrations))


def addressable_mesh_physical_report(
    physical_program: AddressableMeshPhysicalProgram,
) -> dict[str, object]:
    physical_transfer = physical_program.transfer_matrix()
    singular_values = np.linalg.svd(physical_transfer, compute_uv=False)
    ideal_transfer = physical_program.program.transfer_matrix()
    identity = np.eye(physical_program.num_modes)
    settings = physical_program.settings_rows()
    total_component_loss = float(sum(row["component_loss_db"] for row in settings))
    transmissions = np.asarray(
        [row["power_transmission"] for row in settings],
        dtype=float,
    )
    return {
        "physical_transfer_matrix": physical_transfer,
        "ideal_transfer_matrix": ideal_transfer,
        "settings": settings,
        "physical_unitarity_residual": float(
            np.linalg.norm(
                physical_transfer.conj().T @ physical_transfer - identity,
                ord="fro",
            )
        ),
        "ideal_unitarity_residual": float(
            np.linalg.norm(ideal_transfer.conj().T @ ideal_transfer - identity, ord="fro")
        ),
        "physical_passivity_residual": float(
            max(0.0, (float(singular_values[0]) if singular_values.size else 0.0) - 1.0)
        ),
        "physical_power_transmission_bounds": (
            float(singular_values[-1] ** 2) if singular_values.size else 0.0,
            float(singular_values[0] ** 2) if singular_values.size else 0.0,
        ),
        "mean_cell_power_transmission": (
            float(np.mean(transmissions)) if transmissions.size else 1.0
        ),
        "minimum_cell_power_transmission": (
            float(np.min(transmissions)) if transmissions.size else 1.0
        ),
        "total_component_loss_db": total_component_loss,
        "physical_interpretation": (
            "The ideal mesh remains unitary. The calibrated device transfer is a passive "
            "contraction when material, boundary, bend, crossing, or coupler loss is enabled."
        ),
    }


def _aggregate_q_report(
    settings: tuple[dict[str, object], ...],
    cells: tuple[AddressableCellPhysicalCalibration, ...],
) -> dict[str, object]:
    if not cells:
        return {"enabled": False, "q_loaded": math.inf, "cell_count": 0}
    reports = [cell.q_report for cell in cells]
    finite_loaded = [
        float(report.get("q_loaded", math.inf))
        for report in reports
        if np.isfinite(float(report.get("q_loaded", math.inf)))
        and float(report.get("q_loaded", 0.0)) > 0.0
    ]
    boundary_limiting_index = int(
        np.argmax([float(row.get("boundary_residual", 0.0)) for row in settings])
    )
    boundary_limiting = reports[boundary_limiting_index]
    q_candidates = [
        float(report.get("q_loaded", math.inf))
        if float(report.get("q_loaded", math.inf)) > 0.0
        else math.inf
        for report in reports
    ]
    q_limiting_index = int(np.argmin(q_candidates))

    def minimum_q(key: str) -> float:
        values = [
            float(report.get(key, math.inf))
            for report in reports
            if np.isfinite(float(report.get(key, math.inf)))
            and float(report.get(key, 0.0)) > 0.0
        ]
        return min(values) if values else math.inf

    inverse_sum = sum(1.0 / value for value in finite_loaded)
    contexts: list[dict[str, object]] = []
    context_keys: set[tuple[tuple[str, object], ...]] = set()
    for report in reports:
        context = dict(report.get("polyrobin_context", {}))
        key = tuple(sorted(context.items()))
        if context and key not in context_keys:
            contexts.append(context)
            context_keys.add(key)
    return {
        "enabled": any(bool(report.get("enabled", False)) for report in reports),
        "kernel": "per_cell_begehr_polyharmonic_robin",
        "boundary_condition": "segmented_cellwise_analytic_arc_polyharmonic_robin",
        "q_loaded": minimum_q("q_loaded"),
        "q_intrinsic": minimum_q("q_intrinsic"),
        "q_external": minimum_q("q_external"),
        "network_equivalent_serial_q": (
            1.0 / inverse_sum if inverse_sum > 0.0 else math.inf
        ),
        "q_aggregation": "limiting-cell Q; serial inverse-Q sum reported separately",
        "loss_neper_per_length": float(
            np.mean([float(report.get("loss_neper_per_length", 0.0)) for report in reports])
        ),
        "omega0": float(reports[q_limiting_index].get("omega0", 0.0)),
        "stored_energy_proxy": float(
            sum(float(report.get("stored_energy_proxy", 0.0)) for report in reports)
        ),
        "intrinsic_power_loss_proxy": float(
            sum(float(report.get("intrinsic_power_loss_proxy", 0.0)) for report in reports)
        ),
        "external_power_loss_proxy": float(
            sum(float(report.get("external_power_loss_proxy", 0.0)) for report in reports)
        ),
        "polyrobin_power_loss_proxy": float(
            sum(float(report.get("polyrobin_power_loss_proxy", 0.0)) for report in reports)
        ),
        "boundary_flux_loss_proxy": float(
            sum(float(report.get("boundary_flux_loss_proxy", 0.0)) for report in reports)
        ),
        "robin_residual_loss_proxy": float(
            sum(float(report.get("robin_residual_loss_proxy", 0.0)) for report in reports)
        ),
        "max_arc_defect": float(
            max(float(report.get("max_arc_defect", 0.0)) for report in reports)
        ),
        "qd_guide_overlap": float(
            np.mean([float(report.get("qd_guide_overlap", 0.0)) for report in reports])
        ),
        "piecewise_polyrobin_report": dict(
            boundary_limiting.get("piecewise_polyrobin_report", {})
        ),
        "polyrobin_context": dict(
            boundary_limiting.get("polyrobin_context", {})
        ),
        "polyrobin_contexts": tuple(contexts),
        "limiting_cell": q_limiting_index + 1,
        "boundary_limiting_cell": boundary_limiting_index + 1,
        "cell_count": len(cells),
        "cell_q_loaded": tuple(float(row.get("q_loaded", math.inf)) for row in settings),
        "cell_boundary_residuals": tuple(
            float(row.get("boundary_residual", 0.0)) for row in settings
        ),
        "formula": (
            "Q_cell^-1=Q_i^-1+Q_e^-1; Q_mesh is reported as the limiting cell, "
            "with Q_serial^-1=sum_c Q_cell,c^-1"
        ),
    }


def reconstruct_addressable_mesh_field(
    *,
    input_amplitudes: np.ndarray,
    physical_program: AddressableMeshPhysicalProgram,
    propagation_beta: float,
    guide_separation: float,
    guide_width: float,
    grid_nx: int,
    grid_ny: int,
) -> ComplexField2D:
    """Reconstruct one calibrated N-rail field and cellwise residual reports."""

    inputs = np.asarray(input_amplitudes, dtype=np.complex128)
    if inputs.shape != (physical_program.num_modes,):
        raise ValueError("input_amplitudes must contain one value per mesh mode")
    channel_count = physical_program.num_modes
    component_kind = str(getattr(physical_program, "component_kind", "mzi_cell"))
    integrated_directional = component_kind == "directional_coupler"
    x = np.linspace(0.0, 12.0, max(160, int(grid_nx)))
    requested_separation = max(float(guide_separation), 0.1)
    y_extent = max(1.6, 0.5 * requested_separation * max(channel_count - 1, 1) + 0.7)
    y = np.linspace(-y_extent, y_extent, max(80, int(grid_ny)))
    X, Y = np.meshgrid(x, y)
    centers = np.linspace(
        -0.5 * requested_separation * max(channel_count - 1, 0),
        0.5 * requested_separation * max(channel_count - 1, 0),
        channel_count,
    )
    if channel_count == 1:
        centers[:] = 0.0
    spacing = float(np.min(np.diff(centers))) if channel_count > 1 else requested_separation
    width = max(0.045, min(float(guide_width), 0.34 * abs(spacing)))
    layer_indices = physical_program.layer_indices()
    coupler_columns = (
        tuple(np.linspace(2.4, 9.0, len(layer_indices)))
        if layer_indices
        else ()
    )
    output_phase_column = 9.7
    transition_width = max(0.18, min(0.42, 1.65 / max(len(layer_indices), 1)))
    interstage_builder = getattr(physical_program, "interstage_matrix", None)
    split_layer = getattr(physical_program, "split_layer", None)
    has_interstage = callable(interstage_builder) and split_layer is not None
    split_index = (
        sum(layer < int(split_layer) for layer in layer_indices)
        if has_interstage
        else len(layer_indices)
    )
    if has_interstage and 0 < split_index < len(coupler_columns):
        interstage_column = float(
            0.5 * (coupler_columns[split_index - 1] + coupler_columns[split_index])
        )
    elif has_interstage and coupler_columns:
        interstage_column = float(coupler_columns[-1] + 0.45)
    else:
        interstage_column = output_phase_column
    phase_columns = (interstage_column,) if has_interstage else (output_phase_column,)

    def smooth_switch(center: float, half_width: float) -> np.ndarray:
        coordinate = np.clip(
            (x - (center - half_width)) / max(2.0 * half_width, 1e-15),
            0.0,
            1.0,
        )
        return coordinate * coordinate * (3.0 - 2.0 * coordinate)

    def smooth_bump(center: float, half_width: float) -> np.ndarray:
        coordinate = np.clip(
            (x - (center - half_width)) / max(2.0 * half_width, 1e-15),
            0.0,
            1.0,
        )
        active = ((x >= center - half_width) & (x <= center + half_width)).astype(float)
        return active * np.sin(np.pi * coordinate) ** 2

    stage_amplitudes = np.repeat(inputs[:, np.newaxis], x.size, axis=1)
    current = inputs.copy()
    for layer_position, (layer, column) in enumerate(
        zip(layer_indices, coupler_columns, strict=False)
    ):
        if has_interstage and layer_position == split_index:
            phased_state = interstage_builder() @ current
            phase_mix = smooth_switch(interstage_column, 0.28)
            stage_amplitudes = (
                (1.0 - phase_mix)[np.newaxis, :] * stage_amplitudes
                + phase_mix[np.newaxis, :] * phased_state[:, np.newaxis]
            )
            current = phased_state
        next_state = physical_program.layer_matrix(layer) @ current
        mix = smooth_switch(float(column), transition_width)
        stage_amplitudes = (
            (1.0 - mix)[np.newaxis, :] * stage_amplitudes
            + mix[np.newaxis, :] * next_state[:, np.newaxis]
        )
        current = next_state
    if has_interstage and split_index >= len(layer_indices):
        phased_state = interstage_builder() @ current
        phase_mix = smooth_switch(interstage_column, 0.28)
        stage_amplitudes = (
            (1.0 - phase_mix)[np.newaxis, :] * stage_amplitudes
            + phase_mix[np.newaxis, :] * phased_state[:, np.newaxis]
        )
        current = phased_state
    outputs = physical_program.output_matrix() @ current
    output_mix = smooth_switch(output_phase_column, 0.28)
    stage_amplitudes = (
        (1.0 - output_mix)[np.newaxis, :] * stage_amplitudes
        + output_mix[np.newaxis, :] * outputs[:, np.newaxis]
    )

    paths = np.repeat(centers[:, np.newaxis], x.size, axis=1)
    for layer, column in zip(layer_indices, coupler_columns, strict=False):
        bend = 0.46 * smooth_bump(float(column), transition_width)
        for cell in physical_program.cells:
            if cell.layer != layer:
                continue
            separation = centers[cell.lower_mode] - centers[cell.upper_mode]
            paths[cell.upper_mode] += separation * bend
            paths[cell.lower_mode] -= separation * bend

    calibrated_betas = [
        float(cell.material.get("calibrated_propagation_beta", propagation_beta))
        for cell in physical_program.cells
    ]
    field_beta = float(np.mean(calibrated_betas)) if calibrated_betas else float(propagation_beta)
    carrier = np.exp(1j * field_beta * x)
    psi = np.zeros((y.size, x.size), dtype=np.complex128)
    guide_mask = np.zeros_like(psi, dtype=bool)
    occupation_density = np.zeros_like(psi.real)
    profiles: list[np.ndarray] = []
    for mode in range(channel_count):
        profile = np.exp(
            -0.5 * ((Y - paths[mode][np.newaxis, :]) / width) ** 2
        )
        profiles.append(profile)
        guide_mask |= profile >= np.exp(-0.5 * 2.2**2)
        psi += stage_amplitudes[mode][np.newaxis, :] * carrier[np.newaxis, :] * profile
        occupation_density += np.abs(stage_amplitudes[mode])[np.newaxis, :] ** 2 * profile

    for layer, column in zip(layer_indices, coupler_columns, strict=False):
        window = np.exp(-0.5 * ((X - float(column)) / max(0.16, transition_width)) ** 2)
        fraction = smooth_switch(float(column), transition_width)[np.newaxis, :]
        local_x = int(np.argmin(np.abs(x - float(column))))
        for cell in physical_program.cells:
            if cell.layer != layer:
                continue
            upper = cell.upper_mode
            lower = cell.lower_mode
            upper_path = paths[upper][np.newaxis, :]
            lower_path = paths[lower][np.newaxis, :]
            down_path = upper_path + (lower_path - upper_path) * fraction
            up_path = lower_path + (upper_path - lower_path) * fraction
            down_profile = np.exp(-0.5 * ((Y - down_path) / width) ** 2)
            up_profile = np.exp(-0.5 * ((Y - up_path) / width) ** 2)
            mixed = physical_program.cell_matrix(cell) @ stage_amplitudes[
                [upper, lower], local_x
            ]
            psi += (
                0.72
                * carrier[np.newaxis, :]
                * window
                * (mixed[0] * down_profile + mixed[1] * up_profile)
            )

    vector = vector_maxwell_envelope_2d(
        psi,
        x,
        y,
        beta=field_beta,
        guide_mask=guide_mask,
        n_eff=float(physical_program.cells[0].material["n_eff"]) if physical_program.cells else 1.0,
        n_cladding=float(physical_program.cells[0].material["n_cladding"]) if physical_program.cells else 1.0,
    )
    settings = [dict(row) for row in physical_program.settings_rows()]
    cell_maxwell_residuals: list[float] = []
    column_by_layer = dict(zip(layer_indices, coupler_columns, strict=False))
    for row in settings:
        column = float(column_by_layer[int(row["layer"]) - 1])
        x_indices = np.flatnonzero(np.abs(x - column) <= max(0.42, 1.3 * transition_width))
        upper = int(row["modes"][0]) - 1
        lower = int(row["modes"][1]) - 1
        local_center_min = min(paths[upper, x_indices].min(), paths[lower, x_indices].min())
        local_center_max = max(paths[upper, x_indices].max(), paths[lower, x_indices].max())
        y_indices = np.flatnonzero(
            (y >= local_center_min - 3.0 * width)
            & (y <= local_center_max + 3.0 * width)
        )
        if x_indices.size >= 7 and y_indices.size >= 7:
            local = vector_maxwell_envelope_2d(
                psi[np.ix_(y_indices, x_indices)],
                x[x_indices],
                y[y_indices],
                beta=field_beta,
                guide_mask=guide_mask[np.ix_(y_indices, x_indices)],
                n_eff=float(row["material"]["n_eff"]),
                n_cladding=float(row["material"]["n_cladding"]),
            )["report"]
        else:
            local = dict(vector["report"])
        row["maxwell_report"] = local
        row["maxwell_residual"] = float(local["maxwell_equation_residual"])
        cell_maxwell_residuals.append(row["maxwell_residual"])

    vector_report = dict(vector["report"])
    full_mesh_residual = float(vector_report["maxwell_equation_residual"])
    worst_cell_residual = max(cell_maxwell_residuals, default=0.0)
    vector_report.update(
        {
            "solver": (
                "integrated_directional_mesh_cellwise_te_maxwell_reconstruction"
                if integrated_directional
                else "addressable_mesh_cellwise_te_maxwell_reconstruction"
            ),
            "full_mesh_equation_residual": full_mesh_residual,
            "worst_cell_equation_residual": worst_cell_residual,
            "maxwell_equation_residual": max(full_mesh_residual, worst_cell_residual),
            "maxwell_residual_proxy": max(full_mesh_residual, worst_cell_residual),
            "cell_maxwell_residuals": tuple(cell_maxwell_residuals),
            "worst_cell": (
                int(np.argmax(cell_maxwell_residuals)) + 1
                if cell_maxwell_residuals
                else None
            ),
            "aggregation": "maximum of full-mesh and local cell curl/interface residuals",
            "status": (
                "N-rail effective-mode field with a local curl/interface audit at every "
                + (
                    "physical directional coupler"
                    if integrated_directional
                    else "programmed MZI cell"
                )
                + "; still not an open-boundary FEM/FDTD solve"
            ),
        }
    )
    q_report = _aggregate_q_report(tuple(settings), physical_program.cells)
    arm_q_report = dict(getattr(physical_program, "arm_q_report", None) or {})
    if arm_q_report:
        cell_q = float(q_report.get("q_loaded", math.inf))
        arm_q = float(arm_q_report.get("q_loaded", math.inf))
        q_report["cell_limited_q_loaded"] = cell_q
        q_report["arm_q_loaded"] = arm_q
        q_report["q_loaded"] = min(cell_q, arm_q)
        q_report["arm_q_report"] = arm_q_report
    material = dict(physical_program.cells[0].material) if physical_program.cells else {}
    physical_report = addressable_mesh_physical_report(physical_program)
    reflectivities = [
        float(np.sin(float(row["theta_physical"])) ** 2)
        for row in settings
    ]
    split = max(1, len(reflectivities) // 2)
    effective_reflectivities = (
        float(np.mean(reflectivities[:split])) if reflectivities else 0.0,
        float(np.mean(reflectivities[split:])) if reflectivities[split:] else 0.0,
    )
    dominant_output = int(np.argmax(np.abs(outputs) ** 2)) if outputs.size else 0
    collapsed_density = np.zeros_like(occupation_density)
    final_switch = smooth_switch(output_phase_column, 0.28)
    output_power = float(np.sum(np.abs(outputs) ** 2))
    for mode, profile in enumerate(profiles):
        weight = np.abs(stage_amplitudes[mode]) ** 2 * (1.0 - final_switch)
        if mode == dominant_output:
            weight += final_switch * output_power
        collapsed_density += weight[np.newaxis, :] * profile

    coupler_mask = np.zeros_like(guide_mask)
    for column in coupler_columns:
        coupler_mask |= guide_mask & (np.abs(X - float(column)) <= transition_width)
    phase_shifter_mask = np.zeros_like(guide_mask)
    phase_profile_threshold = np.exp(-0.5 * 1.45**2)
    phase_half_length = 0.15
    phase_offset = transition_width + phase_half_length + 0.06
    phase_shifter_elements: list[dict[str, object]] = []
    for cell in physical_program.cells:
        column = float(column_by_layer[cell.layer])
        locations = (
            ("input", "upper", cell.upper_mode, -1.0),
            ("input", "lower", cell.lower_mode, -1.0),
            ("output", "upper", cell.upper_mode, 1.0),
            ("output", "lower", cell.lower_mode, 1.0),
        )
        if len(locations) != PHASE_SHIFTERS_PER_MZI:
            raise RuntimeError("MZI phase-shifter layout is inconsistent")
        for side, arm, mode, direction in locations:
            center = column + direction * phase_offset
            phase_shifter_elements.append(
                {
                    "cell_index": int(cell.index),
                    "layer": int(cell.layer) + 1,
                    "side": side,
                    "arm": arm,
                    "mode": int(mode) + 1,
                    "center_x": float(center),
                    "x_region": (
                        float(center - phase_half_length),
                        float(center + phase_half_length),
                    ),
                }
            )
            profile = profiles[mode]
            phase_shifter_mask |= (
                (profile >= phase_profile_threshold)
                & (np.abs(X - float(center)) <= phase_half_length)
            )
    phase_shifter_centers = tuple(
        float(element["center_x"]) for element in phase_shifter_elements
    )
    phase_shifter_regions = tuple(
        element["x_region"] for element in phase_shifter_elements
    )
    if not phase_shifter_elements:
        center = float(phase_columns[0])
        phase_shifter_mask |= (
            guide_mask & (np.abs(X - center) <= phase_half_length)
        )
        phase_shifter_centers = (center,)
        phase_shifter_regions = (
            (center - phase_half_length, center + phase_half_length),
        )

    grid = Grid2D(
        x=x,
        y=y,
        X=X,
        Y=Y,
        dx=float(x[1] - x[0]),
        dy=float(y[1] - y[0]),
        units="normalized device length",
    )
    return ComplexField2D(
        grid=grid,
        psi=psi,
        metadata={
            "model_level": (
                "calibrated_integrated_directional_mesh_reference"
                if integrated_directional
                else "calibrated_addressable_mesh_reference"
            ),
            "field_kind": (
                "integrated_directional_mesh_n_rail_scalar_envelope"
                if integrated_directional
                else "addressable_mesh_n_rail_scalar_envelope"
            ),
            "vector_field_kind": (
                "integrated_directional_mesh_cellwise_te_vector_field"
                if integrated_directional
                else "addressable_mesh_cellwise_te_vector_field"
            ),
            "component_kind": component_kind,
            "channel_centers": centers,
            "channel_paths": paths,
            "guide_mask": guide_mask,
            "coupler_mask": coupler_mask,
            "phase_shifter_mask": phase_shifter_mask,
            "upper_center": paths[0],
            "lower_center": paths[min(1, channel_count - 1)],
            "coupler_columns": coupler_columns,
            "phase_columns": phase_columns,
            "phase_shifter_centers": phase_shifter_centers,
            "phase_shifter_regions": phase_shifter_regions,
            "phase_shifter_elements": tuple(phase_shifter_elements),
            "phase_shifter_layout": "four_per_mzi_two_per_side",
            "coupler_regions": tuple(
                (float(column - transition_width), float(column + transition_width))
                for column in coupler_columns
            ),
            "phase_region": (phase_columns[0] - 0.28, phase_columns[0] + 0.28),
            "amplitudes_along_x": stage_amplitudes,
            "occupation_density": occupation_density,
            "collapsed_occupation_density": collapsed_density,
            "electric_field": vector["electric"],
            "magnetic_h": vector["magnetic_h"],
            "magnetic_b": vector["magnetic_b"],
            "poynting": vector["poynting"],
            "vector_maxwell_report": vector_report,
            "waveguide_mode_report": {
                **dict(material.get("mode_report", {})),
                "solver": (
                    "integrated_directional_mesh_effective_index_cell_solver"
                    if integrated_directional
                    else "addressable_mesh_effective_index_cell_solver"
                ),
                "cell_count": len(settings),
            },
            "fabrication_geometry": (
                dict(settings[0]["geometry"])
                if integrated_directional and settings
                else tuple(dict(row["geometry"]) for row in settings)
            ),
            "cell_fabrication_geometries": tuple(
                dict(row["geometry"]) for row in settings
            ),
            "phase_shifter_response": {
                "phase_shift": (
                    float(getattr(physical_program, "thermo_optic_phase", 0.0))
                    if has_interstage
                    else float(np.mean([row["phi_physical"] for row in settings]))
                    if settings
                    else 0.0
                ),
                "phase_weights": tuple(
                    float(value)
                    for value in getattr(physical_program, "phase_weights", ())
                ),
                "programmed_arm_phase": float(
                    getattr(physical_program.program, "arm_phase", 0.0)
                ),
                "programmed_phase_range": (
                    float(min(row["phi_physical"] for row in settings)),
                    float(max(row["phi_physical"] for row in settings)),
                )
                if settings
                else (0.0, 0.0),
            },
            "loss_dispersion_report": {
                **material,
                "network_component_loss_db": physical_report["total_component_loss_db"],
                "mean_cell_power_transmission": physical_report[
                    "mean_cell_power_transmission"
                ],
                "minimum_cell_power_transmission": physical_report[
                    "minimum_cell_power_transmission"
                ],
            },
            "component_scattering": (
                {
                    "kind": "embedded_directional_coupler_cells",
                    "crossing_count": int(
                        getattr(physical_program, "crossing_count", 0)
                    ),
                    "cells": tuple(
                        {
                            "cell": row["cell"],
                            "modes": row["modes"],
                            "stack": row.get("stack"),
                            "matrix": row["physical_scattering_matrix"],
                            "loss_db": row["component_loss_db"],
                        }
                        for row in settings
                    ),
                }
                if integrated_directional
                else tuple(
                    {
                        "cell": row["cell"],
                        "modes": row["modes"],
                        "matrix": row["physical_scattering_matrix"],
                        "loss_db": row["component_loss_db"],
                    }
                    for row in settings
                )
            ),
            "begehr_robin_q_report": q_report,
            "addressable_cell_reports": tuple(settings),
            "addressable_mesh_physical_report": physical_report,
            "integrated_directional_coupler_reports": (
                tuple(settings) if integrated_directional else ()
            ),
            "integrated_directional_mesh_physical_report": (
                physical_report if integrated_directional else {}
            ),
            "effective_reflectivities": effective_reflectivities,
            "physical_status": (
                "calibrated N-rail integrated directional-coupler lattice with per-cell "
                "scattering, loss, Polyrobin/Q, and local Maxwell/interface residuals"
                if integrated_directional
                else "calibrated N-rail addressable mesh with per-cell scattering, loss, "
                "Polyrobin/Q, and local Maxwell/interface residuals"
            ),
        },
    )

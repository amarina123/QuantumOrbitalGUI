"""Independently addressable rectangular MZI mesh programs."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np


PHASE_SHIFTERS_PER_MZI = 4


@dataclass(frozen=True)
class AddressableMZICell:
    index: int
    layer: int
    upper_mode: int
    lower_mode: int
    mixing_angle: float
    phase: float
    mixing_group: int
    phase_group: int


@dataclass(frozen=True)
class AddressableMeshProgram:
    """A lossless mesh program with explicit cell settings and control groups."""

    num_modes: int
    cells: tuple[AddressableMZICell, ...]
    output_phases: tuple[float, ...]
    output_phase_groups: tuple[int, ...]
    layout_kind: str = "clements"
    addressing: str = "independent"
    phase_limit: float = math.pi
    phase_quantization: float = 0.0

    def transfer_matrix(self, feedback_phase: float = 0.0) -> np.ndarray:
        transfer = self._cell_stack(self.cells, feedback_phase)
        output = np.diag(
            np.exp(1j * np.asarray([self._physical_phase(value) for value in self.output_phases]))
        )
        return output @ transfer

    def stage_matrices(
        self,
        feedback_phase: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return full, first-half, second-half, and identity phase stages."""

        layer_count = max((cell.layer for cell in self.cells), default=-1) + 1
        split_layer = max(1, layer_count // 2)
        first_cells = tuple(cell for cell in self.cells if cell.layer < split_layer)
        second_cells = tuple(cell for cell in self.cells if cell.layer >= split_layer)
        first = self._cell_stack(first_cells, feedback_phase)
        output = np.diag(
            np.exp(1j * np.asarray([self._physical_phase(value) for value in self.output_phases]))
        )
        second = output @ self._cell_stack(second_cells, feedback_phase)
        phase = np.eye(self.num_modes, dtype=np.complex128)
        return second @ first, first, second, phase

    def perturbed_group(self, group: int, delta: float) -> "AddressableMeshProgram":
        cells = tuple(
            replace(
                cell,
                mixing_angle=cell.mixing_angle + delta
                if cell.mixing_group == group
                else cell.mixing_angle,
                phase=cell.phase + delta if cell.phase_group == group else cell.phase,
            )
            for cell in self.cells
        )
        output_phases = tuple(
            phase + delta if phase_group == group else phase
            for phase, phase_group in zip(self.output_phases, self.output_phase_groups)
        )
        return replace(self, cells=cells, output_phases=output_phases)

    def control_groups(self) -> tuple[int, ...]:
        groups = {
            *(cell.mixing_group for cell in self.cells),
            *(cell.phase_group for cell in self.cells),
            *self.output_phase_groups,
        }
        return tuple(sorted(groups))

    def settings_rows(self) -> tuple[dict[str, object], ...]:
        return tuple(
            {
                "cell": cell.index + 1,
                "layer": cell.layer + 1,
                "modes": (cell.upper_mode + 1, cell.lower_mode + 1),
                "theta": cell.mixing_angle,
                "phi": self._physical_phase(cell.phase),
                "theta_group": cell.mixing_group,
                "phi_group": cell.phase_group,
            }
            for cell in self.cells
        )

    def _physical_phase(self, value: float) -> float:
        limited = float(np.clip(value, -self.phase_limit, self.phase_limit))
        if self.phase_quantization > 0.0:
            limited = self.phase_quantization * round(limited / self.phase_quantization)
        return limited

    def _cell_stack(
        self,
        cells: tuple[AddressableMZICell, ...],
        feedback_phase: float,
    ) -> np.ndarray:
        transfer = np.eye(self.num_modes, dtype=np.complex128)
        first_phase_group = min((cell.phase_group for cell in self.cells), default=-1)
        for cell in cells:
            phase = cell.phase
            if cell.phase_group == first_phase_group:
                phase += float(feedback_phase)
            block = mzi_cell_matrix(cell.mixing_angle, self._physical_phase(phase))
            embedded = np.eye(self.num_modes, dtype=np.complex128)
            indices = np.ix_(
                (cell.upper_mode, cell.lower_mode),
                (cell.upper_mode, cell.lower_mode),
            )
            embedded[indices] = block
            transfer = embedded @ transfer
        return transfer


def mzi_cell_matrix(mixing_angle: float, phase: float) -> np.ndarray:
    """Return a Gerry-Knight-compatible addressable two-mode unitary."""

    theta = float(mixing_angle)
    phi = float(phase)
    return np.array(
        [
            [np.exp(1j * phi) * np.cos(theta), 1j * np.sin(theta)],
            [1j * np.exp(1j * phi) * np.sin(theta), np.cos(theta)],
        ],
        dtype=np.complex128,
    )


def rectangular_mesh_cells(num_modes: int, layer_count: int = 0) -> tuple[tuple[int, int, int], ...]:
    """Return ``(layer, upper, lower)`` cells for a Clements-style scaffold."""

    num_modes = int(num_modes)
    if num_modes < 1:
        raise ValueError("num_modes must be positive")
    layers = int(layer_count) if layer_count > 0 else num_modes
    cells: list[tuple[int, int, int]] = []
    for layer in range(layers):
        for upper in range(layer % 2, num_modes - 1, 2):
            cells.append((layer, upper, upper + 1))
    return tuple(cells)


def reck_mesh_cells(num_modes: int, layer_count: int = 0) -> tuple[tuple[int, int, int], ...]:
    """Return a sequential nearest-neighbor Reck triangular scaffold."""

    num_modes = int(num_modes)
    if num_modes < 1:
        raise ValueError("num_modes must be positive")
    cells: list[tuple[int, int, int]] = []
    layer = 0
    for column in range(num_modes - 1):
        for upper in range(num_modes - 2, column - 1, -1):
            cells.append((layer, upper, upper + 1))
            layer += 1
    if layer_count > 0:
        cells = cells[: int(layer_count)]
    return tuple(cells)


def create_addressable_mesh_program(
    num_modes: int,
    *,
    layer_count: int = 0,
    addressing: str = "independent",
    phase_scale: float = 0.0,
    phase_profile: str = "linear",
    mixing_angles: tuple[float, ...] = (),
    cell_phases: tuple[float, ...] = (),
    output_phases: tuple[float, ...] = (),
    phase_limit: float = math.pi,
    phase_quantization: float = 0.0,
    layout_kind: str = "clements",
) -> AddressableMeshProgram:
    """Create an explicit program while retaining useful generated defaults."""

    if addressing not in {"independent", "layer_shared", "global_shared"}:
        raise ValueError("unsupported addressable mesh grouping")
    if layout_kind not in {"clements", "reck"}:
        raise ValueError("unsupported mesh layout")
    layout = (
        reck_mesh_cells(num_modes, layer_count)
        if layout_kind == "reck"
        else rectangular_mesh_cells(num_modes, layer_count)
    )
    cell_count = len(layout)
    layers = max((layer for layer, _, _ in layout), default=-1) + 1
    if mixing_angles and len(mixing_angles) != cell_count:
        raise ValueError("mixing_angles must contain one value per MZI cell")
    if cell_phases and len(cell_phases) != cell_count:
        raise ValueError("cell_phases must contain one value per MZI cell")
    if output_phases and len(output_phases) != num_modes:
        raise ValueError("output_phases must contain one value per mode")

    cell_axis = np.linspace(-1.0, 1.0, max(cell_count, 1))
    if phase_profile == "alternating":
        pattern = np.where(np.arange(cell_count) % 2 == 0, 1.0, -1.0)
    elif phase_profile == "quadratic":
        pattern = cell_axis**2 - float(np.mean(cell_axis**2))
    elif phase_profile == "common":
        pattern = np.ones(cell_count)
    else:
        pattern = cell_axis
    theta_values = np.asarray(
        mixing_angles if mixing_angles else np.full(cell_count, np.pi / 4.0),
        dtype=float,
    )
    phi_values = np.asarray(
        cell_phases if cell_phases else float(phase_scale) * pattern,
        dtype=float,
    )
    output_axis = np.linspace(-1.0, 1.0, num_modes) if num_modes > 1 else np.zeros(1)
    output_values = np.asarray(
        output_phases if output_phases else float(phase_scale) * output_axis,
        dtype=float,
    )

    if addressing == "independent":
        theta_groups = np.arange(cell_count)
        phi_groups = cell_count + np.arange(cell_count)
        output_groups = 2 * cell_count + np.arange(num_modes)
    elif addressing == "layer_shared":
        theta_groups = np.asarray([layer for layer, _, _ in layout], dtype=int)
        phi_groups = layers + theta_groups
        output_groups = 2 * layers + np.arange(num_modes)
        for layer in range(layers):
            indices = np.flatnonzero(theta_groups == layer)
            if indices.size:
                theta_values[indices] = float(np.mean(theta_values[indices]))
                phi_values[indices] = float(np.mean(phi_values[indices]))
    else:
        theta_groups = np.zeros(cell_count, dtype=int)
        phi_groups = np.ones(cell_count, dtype=int)
        output_groups = np.full(num_modes, 2, dtype=int)
        if cell_count:
            theta_values[:] = float(np.mean(theta_values))
            phi_values[:] = float(np.mean(phi_values))
        output_values[:] = float(np.mean(output_values))

    cells = tuple(
        AddressableMZICell(
            index=index,
            layer=layer,
            upper_mode=upper,
            lower_mode=lower,
            mixing_angle=float(theta_values[index]),
            phase=float(phi_values[index]),
            mixing_group=int(theta_groups[index]),
            phase_group=int(phi_groups[index]),
        )
        for index, (layer, upper, lower) in enumerate(layout)
    )
    return AddressableMeshProgram(
        num_modes=num_modes,
        cells=cells,
        output_phases=tuple(float(value) for value in output_values),
        output_phase_groups=tuple(int(value) for value in output_groups),
        layout_kind=layout_kind,
        addressing=addressing,
        phase_limit=float(phase_limit),
        phase_quantization=float(phase_quantization),
    )


def addressable_mesh_report(program: AddressableMeshProgram) -> dict[str, object]:
    """Return local reachability and exact branchwise-unitarity diagnostics."""

    transfer = program.transfer_matrix()
    identity = np.eye(program.num_modes)
    unitarity_residual = float(np.linalg.norm(transfer.conj().T @ transfer - identity, ord="fro"))
    columns = []
    step = 1e-6
    for group in program.control_groups():
        plus = program.perturbed_group(group, step).transfer_matrix()
        minus = program.perturbed_group(group, -step).transfer_matrix()
        derivative = (plus - minus) / (2.0 * step)
        generator = -1j * transfer.conj().T @ derivative
        generator -= np.trace(generator) * identity / program.num_modes
        columns.append(np.concatenate((generator.real.ravel(), generator.imag.ravel())))
    jacobian = np.column_stack(columns) if columns else np.zeros((2 * program.num_modes**2, 0))
    singular_values = np.linalg.svd(jacobian, compute_uv=False) if columns else np.array([])
    tolerance = 1e-8 * (
        float(singular_values[0]) if singular_values.size else 1.0
    )
    rank = int(np.sum(singular_values > tolerance))
    required_rank = max(0, program.num_modes**2 - 1)
    nonzero = singular_values[singular_values > tolerance]
    condition = (
        float(nonzero[0] / nonzero[-1]) if nonzero.size > 1 else 1.0 if nonzero.size else math.inf
    )
    return {
        "module": "addressable_mesh_program",
        "layout_kind": program.layout_kind,
        "addressing": program.addressing,
        "num_modes": program.num_modes,
        "cell_count": len(program.cells),
        "phase_shifter_count": PHASE_SHIFTERS_PER_MZI * len(program.cells),
        "phase_shifters_per_mzi": PHASE_SHIFTERS_PER_MZI,
        "independent_control_count": len(program.control_groups()),
        "reachable_rank": rank,
        "required_su_rank": required_rank,
        "locally_universal": rank >= required_rank,
        "control_condition_number": condition,
        "unitarity_residual": unitarity_residual,
        "phase_limit": program.phase_limit,
        "phase_quantization": program.phase_quantization,
        "settings": program.settings_rows(),
        "output_phases": program.output_phases,
        "transfer_matrix": transfer,
        "interpretation": (
            "Every programmed branch is unitary. Shared control groups restrict the "
            "reachable tangent space; they do not by themselves violate unitarity."
        ),
    }

"""Target-unitary and GBS programming helpers for addressable MZI meshes."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
from scipy.linalg import expm, logm
from scipy.optimize import least_squares

from .addressable_mesh import (
    AddressableMZICell,
    AddressableMeshProgram,
    mzi_cell_matrix,
    reck_mesh_cells,
    rectangular_mesh_cells,
)
from .residual_convergence import (
    global_phase_aligned_unitary_residual,
    nearest_unitary,
)


@dataclass(frozen=True)
class UnitaryMeshDecomposition:
    method: str
    target_matrix: np.ndarray
    target_unitary: np.ndarray
    realized_unitary: np.ndarray
    layout: tuple[tuple[int, int, int], ...]
    mixing_angles: tuple[float, ...]
    cell_phases: tuple[float, ...]
    output_phases: tuple[float, ...]
    projection_residual: float
    decomposition_residual: float
    iterations: int
    success: bool

    def program(self) -> AddressableMeshProgram:
        """Return the independently addressable lossless compiled program."""

        cell_count = len(self.layout)
        cells = tuple(
            AddressableMZICell(
                index=index,
                layer=layer,
                upper_mode=upper,
                lower_mode=lower,
                mixing_angle=self.mixing_angles[index],
                phase=self.cell_phases[index],
                mixing_group=index,
                phase_group=cell_count + index,
            )
            for index, (layer, upper, lower) in enumerate(self.layout)
        )
        mode_count = self.target_unitary.shape[0]
        return AddressableMeshProgram(
            num_modes=mode_count,
            cells=cells,
            output_phases=self.output_phases,
            output_phase_groups=tuple(2 * cell_count + mode for mode in range(mode_count)),
            layout_kind=self.method,
            addressing="independent",
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "target_matrix": self.target_matrix,
            "target_unitary": self.target_unitary,
            "realized_unitary": self.realized_unitary,
            "layout": self.layout,
            "mixing_angles": self.mixing_angles,
            "cell_phases": self.cell_phases,
            "output_phases": self.output_phases,
            "projection_residual": self.projection_residual,
            "decomposition_residual": self.decomposition_residual,
            "iterations": self.iterations,
            "success": self.success,
            "settings": self.program().settings_rows(),
        }


@dataclass(frozen=True)
class UnitaryPoolAuditReport:
    """Serializable batch audit for a pool of target unitaries."""

    source: str
    tolerance: float
    methods: tuple[str, ...]
    cases: tuple[dict[str, object], ...]
    mode_counts: tuple[int, ...]
    passed: int
    failed: int
    worst_recovery_residual: float
    worst_unitarity_residual: float

    @property
    def success(self) -> bool:
        return self.failed == 0 and bool(self.cases)

    def as_dict(self) -> dict[str, object]:
        return {
            "schema": "mzi_unitary_pool_audit/v1",
            "source": self.source,
            "tolerance": self.tolerance,
            "methods": list(self.methods),
            "mode_counts": list(self.mode_counts),
            "passed": self.passed,
            "failed": self.failed,
            "success": self.success,
            "worst_recovery_residual": self.worst_recovery_residual,
            "worst_unitarity_residual": self.worst_unitarity_residual,
            "cases": list(self.cases),
        }


def deterministic_haar_unitary_pool(
    mode_counts: Iterable[int] = range(3, 9),
    *,
    samples_per_mode: int = 1,
    seed: int = 742_308,
) -> tuple[np.ndarray, ...]:
    """Return a reproducible Haar-unitary regression pool."""

    if samples_per_mode < 1:
        raise ValueError("samples_per_mode must be positive")
    rng = np.random.default_rng(int(seed))
    pool: list[np.ndarray] = []
    for mode_count_value in mode_counts:
        mode_count = int(mode_count_value)
        if mode_count < 1:
            raise ValueError("mode counts must be positive")
        for _ in range(int(samples_per_mode)):
            soft = rng.normal(size=(mode_count, mode_count)) + 1j * rng.normal(
                size=(mode_count, mode_count)
            )
            q_factor, r_factor = np.linalg.qr(soft)
            diagonal = np.diag(r_factor)
            phases = np.where(np.abs(diagonal) > 1e-15, diagonal / np.abs(diagonal), 1.0)
            pool.append(q_factor @ np.diag(np.conjugate(phases)))
    return tuple(pool)


def load_unitary_pool(path: str | Path) -> tuple[np.ndarray, ...]:
    """Load square target matrices from JSON, NPY, or NPZ pool files."""

    pool_path = Path(path).expanduser()
    suffix = pool_path.suffix.lower()
    if suffix == ".npy":
        payloads: Sequence[object] = (np.load(pool_path, allow_pickle=False),)
    elif suffix == ".npz":
        with np.load(pool_path, allow_pickle=False) as archive:
            payloads = tuple(archive[key] for key in sorted(archive.files))
    elif suffix == ".json":
        with pool_path.open("r", encoding="utf-8") as stream:
            decoded = json.load(stream)
        if isinstance(decoded, Mapping):
            decoded = decoded.get("unitaries", decoded.get("matrices", decoded.get("pool", [])))
        payloads = tuple(decoded)
    else:
        raise ValueError("unitary pool must be a .json, .npy, or .npz file")

    matrices: list[np.ndarray] = []
    for payload in payloads:
        array = np.asarray(payload, dtype=np.complex128)
        candidates = (array,) if array.ndim == 2 else tuple(array) if array.ndim == 3 else ()
        for candidate in candidates:
            matrix = np.asarray(candidate, dtype=np.complex128)
            if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 1:
                raise ValueError("every pool entry must be a nonempty square matrix")
            if not np.all(np.isfinite(matrix)):
                raise ValueError("unitary pool contains non-finite values")
            matrices.append(matrix)
    if not matrices:
        raise ValueError("unitary pool contains no square matrices")
    return tuple(matrices)


def validate_unitary_pool(
    matrices: Sequence[np.ndarray],
    *,
    methods: Sequence[str] = ("reck", "clements"),
    tolerance: float = 1e-6,
    source: str = "in-memory pool",
    progress_callback: Callable[[int, int, dict[str, object]], None] | None = None,
) -> UnitaryPoolAuditReport:
    """Decompose every pool target and independently recover its program matrix."""

    normalized_methods = tuple(str(method).strip().lower() for method in methods)
    if not normalized_methods or any(method not in {"reck", "clements"} for method in normalized_methods):
        raise ValueError("methods must contain 'reck' and/or 'clements'")
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")
    targets = tuple(np.asarray(matrix, dtype=np.complex128) for matrix in matrices)
    if not targets:
        raise ValueError("unitary pool is empty")
    total = len(targets) * len(normalized_methods)
    cases: list[dict[str, object]] = []
    for target_index, target in enumerate(targets):
        if target.ndim != 2 or target.shape[0] != target.shape[1]:
            raise ValueError("every unitary pool target must be square")
        projected = nearest_unitary(target)
        for method in normalized_methods:
            started = time.perf_counter()
            decomposition = decompose_unitary(target, method, tolerance=tolerance)
            recovered = decomposition.program().transfer_matrix()
            recovery_residual = global_phase_aligned_unitary_residual(
                recovered, projected, normalized=True
            )
            unitarity_residual = float(
                np.linalg.norm(recovered.conj().T @ recovered - np.eye(target.shape[0]), ord="fro")
                / math.sqrt(target.shape[0])
            )
            passed = bool(
                decomposition.success
                and recovery_residual <= tolerance
                and unitarity_residual <= max(tolerance, 1e-10)
            )
            case: dict[str, object] = {
                "target_index": target_index,
                "mode_count": int(target.shape[0]),
                "method": method,
                "passed": passed,
                "projection_residual": float(decomposition.projection_residual),
                "decomposition_residual": float(decomposition.decomposition_residual),
                "recovery_residual": float(recovery_residual),
                "unitarity_residual": unitarity_residual,
                "iterations": int(decomposition.iterations),
                "elapsed_seconds": float(time.perf_counter() - started),
            }
            cases.append(case)
            if progress_callback is not None:
                progress_callback(len(cases), total, case)
    passed_count = sum(bool(case["passed"]) for case in cases)
    return UnitaryPoolAuditReport(
        source=str(source),
        tolerance=float(tolerance),
        methods=normalized_methods,
        cases=tuple(cases),
        mode_counts=tuple(sorted({int(case["mode_count"]) for case in cases})),
        passed=passed_count,
        failed=len(cases) - passed_count,
        worst_recovery_residual=max(float(case["recovery_residual"]) for case in cases),
        worst_unitarity_residual=max(float(case["unitarity_residual"]) for case in cases),
    )


def run_unitary_mode_regression(
    *,
    mode_counts: Iterable[int] = range(3, 9),
    methods: Sequence[str] = ("reck", "clements"),
    samples_per_mode: int = 1,
    seed: int = 742_308,
    tolerance: float = 1e-6,
    progress_callback: Callable[[int, int, dict[str, object]], None] | None = None,
) -> UnitaryPoolAuditReport:
    """Run the one-click deterministic Haar regression over M=3...8 by default."""

    counts = tuple(int(value) for value in mode_counts)
    pool = deterministic_haar_unitary_pool(
        counts, samples_per_mode=samples_per_mode, seed=seed
    )
    return validate_unitary_pool(
        pool,
        methods=methods,
        tolerance=tolerance,
        source=(
            f"deterministic Haar regression M={min(counts)}...{max(counts)}, "
            f"samples={samples_per_mode}, seed={seed}"
        ),
        progress_callback=progress_callback,
    )


def save_unitary_audit_report(
    report: UnitaryPoolAuditReport,
    path: str | Path,
) -> Path:
    """Persist a batch audit as human-readable JSON."""

    report_path = Path(path).expanduser()
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as stream:
        json.dump(report.as_dict(), stream, indent=2, sort_keys=True)
        stream.write("\n")
    return report_path


def parse_complex_matrix(text: str) -> np.ndarray:
    """Parse a square complex matrix from Python-list or row-oriented text."""

    source = str(text).strip()
    if not source:
        raise ValueError("matrix input is empty")
    normalized = source.replace("I", "j").replace("i", "j")
    matrix: np.ndarray
    if normalized.lstrip().startswith("["):
        try:
            matrix = np.asarray(ast.literal_eval(normalized), dtype=np.complex128)
        except (SyntaxError, ValueError) as exc:
            raise ValueError("matrix list syntax is invalid") from exc
    else:
        rows = [row.strip() for row in normalized.replace(";", "\n").splitlines() if row.strip()]
        parsed_rows = []
        for row in rows:
            tokens = row.replace(",", " ").split()
            try:
                parsed_rows.append([complex(token) for token in tokens])
            except ValueError as exc:
                raise ValueError(f"invalid complex matrix entry in row: {row}") from exc
        try:
            matrix = np.asarray(parsed_rows, dtype=np.complex128)
        except ValueError as exc:
            raise ValueError("matrix rows must have equal length") from exc
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < 1:
        raise ValueError("target matrix must be nonempty and square")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("target matrix entries must be finite")
    return matrix


def format_complex_matrix(matrix: np.ndarray, precision: int = 4) -> str:
    """Format a compact matrix accepted by :func:`parse_complex_matrix`."""

    matrix = np.asarray(matrix, dtype=np.complex128)
    rows = []
    for row in matrix:
        rows.append(
            " ".join(
                f"{value.real:.{precision}f}{value.imag:+.{precision}f}j"
                for value in row
            )
        )
    return "\n".join(rows)


def graph_preset(
    num_modes: int,
    preset: str,
) -> tuple[np.ndarray, np.ndarray | None, str]:
    """Return a target unitary and optional graph adjacency for a named preset."""

    num_modes = int(num_modes)
    if num_modes < 1:
        raise ValueError("num_modes must be positive")
    key = str(preset).strip().lower().replace(" ", "_")
    if key in {"identity", "identity_matrix"}:
        return np.eye(num_modes, dtype=np.complex128), None, "identity"
    if key in {"fourier", "fourier_matrix"}:
        indices = np.arange(num_modes)
        unitary = np.exp(2j * np.pi * np.outer(indices, indices) / num_modes) / np.sqrt(
            num_modes
        )
        return unitary, None, "discrete_fourier"

    adjacency = np.zeros((num_modes, num_modes), dtype=float)
    if key in {"path", "path_graph"}:
        for mode in range(num_modes - 1):
            adjacency[mode, mode + 1] = adjacency[mode + 1, mode] = 1.0
        label = "path_graph_takagi"
    elif key in {"ring", "ring_graph", "cycle", "cycle_graph"}:
        for mode in range(num_modes):
            adjacency[mode, (mode + 1) % num_modes] = 1.0
            adjacency[(mode + 1) % num_modes, mode] = 1.0
        np.fill_diagonal(adjacency, 0.0)
        label = "ring_graph_takagi"
    elif key in {"complete", "complete_graph"}:
        adjacency[:] = 1.0
        np.fill_diagonal(adjacency, 0.0)
        label = "complete_graph_takagi"
    elif key in {"star", "star_graph"}:
        if num_modes > 1:
            adjacency[0, 1:] = 1.0
            adjacency[1:, 0] = 1.0
        label = "star_graph_takagi"
    else:
        raise ValueError(f"unsupported graph preset: {preset}")
    unitary = _real_symmetric_takagi_unitary(adjacency)
    return unitary, adjacency, label


def _real_symmetric_takagi_unitary(matrix: np.ndarray) -> np.ndarray:
    """Return ``U`` such that ``matrix = U diag(s) U.T`` for real symmetric input."""

    eigenvalues, eigenvectors = np.linalg.eigh(np.asarray(matrix, dtype=float))
    phases = np.where(eigenvalues >= 0.0, 1.0 + 0.0j, 1.0j)
    return eigenvectors.astype(np.complex128) @ np.diag(phases)


def gbs_adjacency_matrix(unitary: np.ndarray, squeeze_parameters: np.ndarray) -> np.ndarray:
    """Evaluate ``A = U diag(tanh(r)) U.T``."""

    unitary = np.asarray(unitary, dtype=np.complex128)
    squeezes = np.asarray(squeeze_parameters, dtype=float)
    if unitary.ndim != 2 or unitary.shape[0] != unitary.shape[1]:
        raise ValueError("unitary must be square")
    if squeezes.shape != (unitary.shape[0],):
        raise ValueError("one squeeze parameter is required per unitary mode")
    return unitary @ np.diag(np.tanh(np.clip(squeezes, 0.0, None))) @ unitary.T


def decompose_unitary(
    matrix: np.ndarray,
    method: str = "clements",
    *,
    max_iterations: int = 700,
    tolerance: float = 1e-9,
) -> UnitaryMeshDecomposition:
    """Compile a soft target matrix into Reck or Clements MZI parameters."""

    target_matrix = np.asarray(matrix, dtype=np.complex128)
    target_unitary = nearest_unitary(target_matrix)
    mode_count = target_unitary.shape[0]
    method = str(method).strip().lower()
    if method not in {"reck", "clements"}:
        raise ValueError("method must be 'reck' or 'clements'")
    layout = (
        reck_mesh_cells(mode_count)
        if method == "reck"
        else rectangular_mesh_cells(mode_count, mode_count)
    )
    cell_count = len(layout)
    parameter_count = 2 * cell_count + mode_count
    projection_residual = float(np.linalg.norm(target_matrix - target_unitary, ord="fro"))
    if mode_count == 1:
        output_phase = float(np.angle(target_unitary[0, 0]))
        return UnitaryMeshDecomposition(
            method=method,
            target_matrix=target_matrix,
            target_unitary=target_unitary,
            realized_unitary=np.array([[np.exp(1j * output_phase)]]),
            layout=layout,
            mixing_angles=(),
            cell_phases=(),
            output_phases=(output_phase,),
            projection_residual=projection_residual,
            decomposition_residual=0.0,
            iterations=0,
            success=True,
        )

    if method == "reck":
        parameters = _reck_parameters(target_unitary, layout)
        realized, _ = _mesh_transfer_and_jacobian(
            parameters,
            mode_count,
            layout,
            False,
        )
        cell_count = len(layout)
        mixing_angles = tuple(float(value) for value in parameters[: 2 * cell_count : 2])
        cell_phases = tuple(
            _wrap_phase(value) for value in parameters[1 : 2 * cell_count : 2]
        )
        output_phases = tuple(
            _wrap_phase(value) for value in parameters[2 * cell_count :]
        )
        decomposition = UnitaryMeshDecomposition(
            method=method,
            target_matrix=target_matrix,
            target_unitary=target_unitary,
            realized_unitary=realized,
            layout=layout,
            mixing_angles=mixing_angles,
            cell_phases=cell_phases,
            output_phases=output_phases,
            projection_residual=projection_residual,
            decomposition_residual=global_phase_aligned_unitary_residual(
                realized,
                target_unitary,
                normalized=True,
            ),
            iterations=cell_count,
            success=True,
        )
        wrapped = decomposition.program().transfer_matrix()
        wrapped_residual = global_phase_aligned_unitary_residual(
            wrapped,
            target_unitary,
            normalized=True,
        )
        return UnitaryMeshDecomposition(
            **{
                **decomposition.__dict__,
                "realized_unitary": wrapped,
                "decomposition_residual": wrapped_residual,
                "success": bool(wrapped_residual <= max(tolerance, 1e-8)),
            }
        )

    lower = np.concatenate(
        (
            np.tile(np.array([-np.pi, -8.0 * np.pi]), cell_count),
            np.full(mode_count, -8.0 * np.pi),
        )
    )
    upper = np.concatenate(
        (
            np.tile(np.array([np.pi, 8.0 * np.pi]), cell_count),
            np.full(mode_count, 8.0 * np.pi),
        )
    )

    rng = np.random.default_rng(481 if method == "clements" else 719)
    target_norm = float(np.linalg.norm(target_unitary, ord="fro")) + 1e-15
    active_target = [target_unitary]

    def residual(parameters: np.ndarray) -> np.ndarray:
        realized, _ = _mesh_transfer_and_jacobian(parameters, mode_count, layout, False)
        delta = (realized - active_target[0]) / target_norm
        return np.concatenate((delta.real.ravel(), delta.imag.ravel()))

    def jacobian(parameters: np.ndarray) -> np.ndarray:
        _, derivative = _mesh_transfer_and_jacobian(parameters, mode_count, layout, True)
        return derivative / target_norm

    parameters = np.zeros(parameter_count, dtype=float)
    parameters[: 2 * cell_count : 2] = rng.uniform(
        -0.42 * np.pi,
        0.42 * np.pi,
        cell_count,
    )
    parameters[1 : 2 * cell_count : 2] = rng.uniform(-np.pi, np.pi, cell_count)
    parameters[2 * cell_count :] = rng.uniform(-np.pi, np.pi, mode_count)
    initial_unitary, _ = _mesh_transfer_and_jacobian(
        parameters,
        mode_count,
        layout,
        False,
    )
    generator = logm(target_unitary @ initial_unitary.conj().T)
    path_steps = max(8, min(32, 2 * mode_count + 4))
    total_evaluations = 0
    best = None
    for step in range(1, path_steps + 1):
        fraction = step / path_steps
        active_target[0] = expm(fraction * generator) @ initial_unitary
        candidate = least_squares(
            residual,
            np.clip(parameters, lower + 1e-12, upper - 1e-12),
            jac=jacobian,
            bounds=(lower, upper),
            max_nfev=max(30, int(max_iterations) // path_steps),
            xtol=1e-11,
            ftol=1e-11,
            gtol=1e-11,
            x_scale="jac",
        )
        parameters = np.asarray(candidate.x, dtype=float)
        total_evaluations += int(candidate.nfev)
        best = candidate
    assert best is not None
    active_target[0] = target_unitary
    final_candidate = least_squares(
        residual,
        np.clip(parameters, lower + 1e-12, upper - 1e-12),
        jac=jacobian,
        bounds=(lower, upper),
        max_nfev=max(80, int(max_iterations)),
        xtol=1e-12,
        ftol=1e-12,
        gtol=1e-12,
        x_scale="jac",
    )
    parameters = np.asarray(final_candidate.x, dtype=float)
    total_evaluations += int(final_candidate.nfev)
    realized, _ = _mesh_transfer_and_jacobian(parameters, mode_count, layout, False)
    residual_value = global_phase_aligned_unitary_residual(
        realized,
        target_unitary,
        normalized=True,
    )
    mixing_angles = tuple(float(value) for value in parameters[: 2 * cell_count : 2])
    cell_phases = tuple(_wrap_phase(value) for value in parameters[1 : 2 * cell_count : 2])
    output_phases = tuple(_wrap_phase(value) for value in parameters[2 * cell_count :])
    compiled = UnitaryMeshDecomposition(
        method=method,
        target_matrix=target_matrix,
        target_unitary=target_unitary,
        realized_unitary=realized,
        layout=layout,
        mixing_angles=mixing_angles,
        cell_phases=cell_phases,
        output_phases=output_phases,
        projection_residual=projection_residual,
        decomposition_residual=residual_value,
        iterations=total_evaluations,
        success=bool(residual_value <= max(tolerance, 1e-6)),
    )
    # Re-evaluate wrapped phases through the exact program used by the simulator.
    wrapped_realized = compiled.program().transfer_matrix()
    wrapped_residual = global_phase_aligned_unitary_residual(
        wrapped_realized,
        target_unitary,
        normalized=True,
    )
    return UnitaryMeshDecomposition(
        **{
            **compiled.__dict__,
            "realized_unitary": wrapped_realized,
            "decomposition_residual": wrapped_residual,
            "success": bool(wrapped_residual <= max(tolerance, 1e-6)),
        }
    )


def target_realized_probability_rows(
    target_unitary: np.ndarray,
    realized_unitary: np.ndarray,
    input_amplitudes: np.ndarray,
) -> tuple[dict[str, float | int], ...]:
    """Compare normalized single-particle port probabilities for one input vector."""

    target = np.asarray(target_unitary, dtype=np.complex128)
    realized = np.asarray(realized_unitary, dtype=np.complex128)
    inputs = np.asarray(input_amplitudes, dtype=np.complex128)
    if inputs.shape != (target.shape[1],):
        inputs = np.zeros(target.shape[1], dtype=np.complex128)
        inputs[0] = 1.0
    inputs /= float(np.linalg.norm(inputs)) + 1e-15
    target_probabilities = np.abs(target @ inputs) ** 2
    realized_probabilities = np.abs(realized @ inputs) ** 2
    target_probabilities /= float(np.sum(target_probabilities)) + 1e-15
    realized_probabilities /= float(np.sum(realized_probabilities)) + 1e-15
    return tuple(
        {
            "port": port + 1,
            "target": float(target_probabilities[port]),
            "realized": float(realized_probabilities[port]),
            "residual": float(realized_probabilities[port] - target_probabilities[port]),
        }
        for port in range(target.shape[0])
    )


def _reck_parameters(
    target_unitary: np.ndarray,
    layout: tuple[tuple[int, int, int], ...],
) -> np.ndarray:
    """Triangularize from the right and return exact Reck cell parameters."""

    target = np.asarray(target_unitary, dtype=np.complex128)
    mode_count = target.shape[0]
    work = target.copy()
    cell_values: list[tuple[float, float]] = []
    cell_index = 0
    for row in range(mode_count - 1):
        for upper in range(mode_count - 2, row - 1, -1):
            layout_layer, layout_upper, lower = layout[cell_index]
            del layout_layer
            if layout_upper != upper or lower != upper + 1:
                raise ValueError("Reck layout order does not match triangular elimination")
            left_value = work[row, upper]
            right_value = work[row, lower]
            if abs(right_value) <= 1e-14:
                theta = 0.0
                phase = 0.0
            elif abs(left_value) <= 1e-14:
                theta = 0.5 * np.pi
                phase = 0.0
            else:
                theta = float(np.arctan2(abs(right_value), abs(left_value)))
                phase = float(np.angle(left_value) - np.angle(right_value) + 0.5 * np.pi)
            cell = mzi_cell_matrix(theta, phase)
            embedded = np.eye(mode_count, dtype=np.complex128)
            embedded[np.ix_((upper, lower), (upper, lower))] = cell.conj().T
            work = work @ embedded
            cell_values.append((theta, phase))
            cell_index += 1
    output_phases = np.angle(np.diag(work))
    parameters = np.empty(2 * len(cell_values) + mode_count, dtype=float)
    for index, (theta, phase) in enumerate(cell_values):
        parameters[2 * index] = theta
        parameters[2 * index + 1] = phase
    parameters[2 * len(cell_values) :] = output_phases
    return parameters


def _mesh_transfer_and_jacobian(
    parameters: np.ndarray,
    mode_count: int,
    layout: tuple[tuple[int, int, int], ...],
    compute_jacobian: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    cell_count = len(layout)
    cells = []
    theta_derivatives = []
    phase_derivatives = []
    for index, (_, upper, lower) in enumerate(layout):
        theta = float(parameters[2 * index])
        phase = float(parameters[2 * index + 1])
        value = mzi_cell_matrix(theta, phase)
        exp_phase = np.exp(1j * phase)
        derivative_theta = np.array(
            [
                [-exp_phase * np.sin(theta), 1j * np.cos(theta)],
                [1j * exp_phase * np.cos(theta), -np.sin(theta)],
            ],
            dtype=np.complex128,
        )
        derivative_phase = np.array(
            [
                [1j * exp_phase * np.cos(theta), 0.0],
                [-exp_phase * np.sin(theta), 0.0],
            ],
            dtype=np.complex128,
        )
        embedded = np.eye(mode_count, dtype=np.complex128)
        dtheta = np.zeros((mode_count, mode_count), dtype=np.complex128)
        dphase = np.zeros((mode_count, mode_count), dtype=np.complex128)
        indices = np.ix_((upper, lower), (upper, lower))
        embedded[indices] = value
        dtheta[indices] = derivative_theta
        dphase[indices] = derivative_phase
        cells.append(embedded)
        theta_derivatives.append(dtheta)
        phase_derivatives.append(dphase)

    prefixes = [np.eye(mode_count, dtype=np.complex128)]
    for cell in cells:
        prefixes.append(cell @ prefixes[-1])
    output_phases = np.asarray(parameters[2 * cell_count :], dtype=float)
    output = np.diag(np.exp(1j * output_phases))
    realized = output @ prefixes[-1]
    if not compute_jacobian:
        return realized, None

    post = [np.eye(mode_count, dtype=np.complex128) for _ in cells]
    running = output
    for index in range(cell_count - 1, -1, -1):
        post[index] = running
        running = running @ cells[index]
    complex_columns = []
    for index in range(cell_count):
        complex_columns.append(post[index] @ theta_derivatives[index] @ prefixes[index])
        complex_columns.append(post[index] @ phase_derivatives[index] @ prefixes[index])
    stack = prefixes[-1]
    for mode in range(mode_count):
        derivative_output = np.zeros((mode_count, mode_count), dtype=np.complex128)
        derivative_output[mode, mode] = 1j * np.exp(1j * output_phases[mode])
        complex_columns.append(derivative_output @ stack)
    jacobian = np.column_stack(
        [
            np.concatenate((column.real.ravel(), column.imag.ravel()))
            for column in complex_columns
        ]
    )
    return realized, jacobian


def _wrap_phase(value: float) -> float:
    return float((float(value) + np.pi) % (2.0 * np.pi) - np.pi)

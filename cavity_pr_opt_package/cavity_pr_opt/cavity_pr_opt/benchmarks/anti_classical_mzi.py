"""Fock-basis anti-classical diagnostics for passive MZI networks."""

from __future__ import annotations

from collections.abc import Iterable
import math

import numpy as np

try:
    import sympy as sp
except Exception:  # pragma: no cover - numerical diagnostics remain available.
    sp = None

Occupation = tuple[int, ...]

GERRY_KNIGHT_CONVENTION = (
    "Gerry-Knight symmetric passive convention: "
    "a_j^dagger -> sum_k U[k,j] b_k^dagger, with 50/50 reflection phase i"
)


def _symbolic_hom_parity(
    coupler: np.ndarray,
    numerical_amplitudes: dict[Occupation, complex],
) -> dict[str, object]:
    """Validate the two-mode |1,1> amplitudes against a SymPy expansion."""

    matrix = np.asarray(coupler, dtype=np.complex128)
    if sp is None:
        return {"available": False, "reason": "SymPy unavailable"}
    symbolic_matrix = sp.Matrix(
        [
            [sp.Float(value.real, 16) + sp.I * sp.Float(value.imag, 16) for value in row]
            for row in matrix
        ]
    )
    symbolic_amplitudes = {
        (2, 0): sp.sqrt(2) * symbolic_matrix[0, 0] * symbolic_matrix[0, 1],
        (1, 1): (
            symbolic_matrix[0, 0] * symbolic_matrix[1, 1]
            + symbolic_matrix[1, 0] * symbolic_matrix[0, 1]
        ),
        (0, 2): sp.sqrt(2) * symbolic_matrix[1, 0] * symbolic_matrix[1, 1],
    }
    residuals = {
        state: abs(complex(sp.N(expression, 16)) - complex(numerical_amplitudes[state]))
        for state, expression in symbolic_amplitudes.items()
    }
    return {
        "available": True,
        "expressions": {
            state: str(sp.simplify(expression))
            for state, expression in symbolic_amplitudes.items()
        },
        "max_amplitude_residual": float(max(residuals.values(), default=0.0)),
        "passes": bool(max(residuals.values(), default=0.0) < 1e-12),
    }


def fock_basis(mode_count: int, total_photons: int) -> tuple[Occupation, ...]:
    """Return all occupation vectors with a fixed total photon number."""

    mode_count = int(mode_count)
    total_photons = int(total_photons)
    if mode_count < 1:
        raise ValueError("mode_count must be positive")
    if total_photons < 0:
        raise ValueError("total_photons must be nonnegative")
    if mode_count == 1:
        return ((total_photons,),)

    states: list[Occupation] = []
    for photons_in_first in range(total_photons + 1):
        for tail in fock_basis(mode_count - 1, total_photons - photons_in_first):
            states.append((photons_in_first, *tail))
    return tuple(states)


def fock_transition_amplitudes(
    transfer_matrix: np.ndarray,
    input_occupation: Iterable[int],
) -> dict[Occupation, complex]:
    """Propagate a normalized Fock input through a passive linear network.

    The convention is the Gerry-Knight creation-operator map
    ``a_j^dagger -> sum_k U[k, j] b_k^dagger``.  The returned amplitudes are
    coefficients of normalized output occupations.
    """

    transfer = np.asarray(transfer_matrix, dtype=np.complex128)
    if transfer.ndim != 2 or transfer.shape[0] != transfer.shape[1]:
        raise ValueError("transfer_matrix must be a square matrix")
    mode_count = transfer.shape[0]
    occupation = tuple(int(value) for value in input_occupation)
    if len(occupation) != mode_count:
        raise ValueError("input_occupation length must match transfer size")
    if any(value < 0 for value in occupation):
        raise ValueError("input_occupation cannot contain negative values")

    polynomial: dict[Occupation, complex] = {tuple(0 for _ in range(mode_count)): 1.0 + 0.0j}
    for input_mode, photon_count in enumerate(occupation):
        for _ in range(photon_count):
            next_polynomial: dict[Occupation, complex] = {}
            for output_occupation, coefficient in polynomial.items():
                for output_mode in range(mode_count):
                    updated = list(output_occupation)
                    updated[output_mode] += 1
                    updated_tuple = tuple(updated)
                    next_polynomial[updated_tuple] = (
                        next_polynomial.get(updated_tuple, 0.0 + 0.0j)
                        + coefficient * transfer[output_mode, input_mode]
                    )
            polynomial = next_polynomial

    input_factor = math.prod(math.factorial(value) for value in occupation)
    amplitudes: dict[Occupation, complex] = {}
    for output_occupation, coefficient in polynomial.items():
        output_factor = math.prod(math.factorial(value) for value in output_occupation)
        amplitudes[output_occupation] = coefficient * math.sqrt(output_factor / input_factor)
    return amplitudes


def fock_transition_probabilities(
    transfer_matrix: np.ndarray,
    input_occupation: Iterable[int],
) -> dict[Occupation, float]:
    """Return normalized-output probabilities for a Fock input occupation."""

    amplitudes = fock_transition_amplitudes(transfer_matrix, input_occupation)
    return {occupation: float(abs(amplitude) ** 2) for occupation, amplitude in amplitudes.items()}


def distinguishable_photon_probabilities(
    transfer_matrix: np.ndarray,
    input_occupation: Iterable[int],
) -> dict[Occupation, float]:
    """Classical distinguishable-particle probability model for the same input."""

    transfer = np.asarray(transfer_matrix, dtype=np.complex128)
    occupation = tuple(int(value) for value in input_occupation)
    mode_count = transfer.shape[0]
    labelled_inputs: list[int] = []
    for mode, count in enumerate(occupation):
        labelled_inputs.extend([mode] * count)

    probabilities: dict[Occupation, float] = {tuple(0 for _ in range(mode_count)): 1.0}
    for input_mode in labelled_inputs:
        next_probabilities: dict[Occupation, float] = {}
        port_probabilities = np.abs(transfer[:, input_mode]) ** 2
        for output_occupation, probability in probabilities.items():
            for output_mode, port_probability in enumerate(port_probabilities):
                updated = list(output_occupation)
                updated[output_mode] += 1
                updated_tuple = tuple(updated)
                next_probabilities[updated_tuple] = (
                    next_probabilities.get(updated_tuple, 0.0)
                    + probability * float(port_probability)
                )
        probabilities = next_probabilities
    return probabilities


def _dominant_single_photon_input(input_amplitudes: np.ndarray) -> Occupation:
    mode_count = input_amplitudes.size
    occupation = [0 for _ in range(mode_count)]
    occupation[int(np.argmax(np.abs(input_amplitudes)))] = 1
    return tuple(occupation)


def _source_superposition_distribution(
    transfer_matrix: np.ndarray,
    input_amplitudes: np.ndarray,
) -> tuple[np.ndarray, float]:
    norm = float(np.linalg.norm(input_amplitudes))
    if norm <= 1e-15:
        basis_input = np.zeros(input_amplitudes.size, dtype=np.complex128)
        basis_input[0] = 1.0
        norm = 0.0
    else:
        basis_input = input_amplitudes / norm
    output = transfer_matrix @ basis_input
    probabilities = np.abs(output) ** 2
    total = float(np.sum(probabilities))
    if total > 1e-15:
        probabilities = probabilities / total
    return probabilities.astype(float), norm


def anti_classical_mzi_report(
    transfer_matrix: np.ndarray,
    classical_port_probabilities: np.ndarray,
    input_amplitudes: np.ndarray,
    *,
    max_photons: int = 2,
    first_coupler_matrix: np.ndarray | None = None,
) -> dict[str, object]:
    """Compare Fock-basis propagation against the classical MZI intensity model."""

    transfer = np.asarray(transfer_matrix, dtype=np.complex128)
    input_vector = np.asarray(input_amplitudes, dtype=np.complex128)
    classical_ports = np.asarray(classical_port_probabilities, dtype=float)
    if transfer.ndim != 2 or transfer.shape[0] != transfer.shape[1]:
        raise ValueError("transfer_matrix must be square")
    mode_count = transfer.shape[0]
    if input_vector.shape != (mode_count,):
        raise ValueError("input_amplitudes length must match transfer size")
    if classical_ports.shape != (mode_count,):
        raise ValueError("classical_port_probabilities length must match transfer size")

    max_photons = int(np.clip(max_photons, 1, 6))
    classical_total = float(np.sum(np.clip(classical_ports, 0.0, None)))
    if classical_total > 1e-15:
        classical_distribution = np.clip(classical_ports, 0.0, None) / classical_total
    else:
        classical_distribution = np.full(mode_count, 1.0 / mode_count)

    superposition_distribution, input_norm = _source_superposition_distribution(
        transfer,
        input_vector,
    )
    residual = superposition_distribution - classical_distribution
    single_input = _dominant_single_photon_input(input_vector)
    single_probabilities = fock_transition_probabilities(transfer, single_input)
    single_port_distribution = np.zeros(mode_count, dtype=float)
    for occupation, probability in single_probabilities.items():
        for mode, count in enumerate(occupation):
            single_port_distribution[mode] += count * probability
    single_total = float(np.sum(single_port_distribution))
    if single_total > 1e-15:
        single_port_distribution /= single_total

    two_photon_input = tuple([1, 1, *([0] * max(0, mode_count - 2))]) if mode_count > 1 else (2,)
    quantum_two_amplitudes = fock_transition_amplitudes(transfer, two_photon_input)
    quantum_two = fock_transition_probabilities(transfer, two_photon_input)
    distinguishable_two = distinguishable_photon_probabilities(transfer, two_photon_input)
    coincidence = two_photon_input
    quantum_coincidence = float(quantum_two.get(coincidence, 0.0))
    distinguishable_coincidence = float(distinguishable_two.get(coincidence, 0.0))
    quantum_survival = float(sum(quantum_two.values()))
    distinguishable_survival = float(sum(distinguishable_two.values()))
    if distinguishable_coincidence > 1e-15:
        hom_visibility = 1.0 - quantum_coincidence / distinguishable_coincidence
    else:
        hom_visibility = 0.0
    distinguishability_sweep = tuple(
        {
            "wavepacket_overlap": float(overlap),
            "coincidence_probability": float(
                overlap * quantum_coincidence
                + (1.0 - overlap) * distinguishable_coincidence
            ),
            "survival_probability": float(
                overlap * quantum_survival
                + (1.0 - overlap) * distinguishable_survival
            ),
        }
        for overlap in np.linspace(0.0, 1.0, 5)
    )

    hom_reference: dict[str, object] | None = None
    first_coupler_hom: dict[str, object] | None = None
    if mode_count >= 2:
        balanced_coupler = np.array(
            [[1.0, 1j], [1j, 1.0]],
            dtype=np.complex128,
        ) / np.sqrt(2.0)
        reference_amplitudes = fock_transition_amplitudes(balanced_coupler, (1, 1))
        reference_probabilities = {
            occupation: float(abs(amplitude) ** 2)
            for occupation, amplitude in reference_amplitudes.items()
        }
        hom_reference = {
            "unitary": balanced_coupler,
            "input_occupation": (1, 1),
            "output_amplitudes": reference_amplitudes,
            "output_probabilities": reference_probabilities,
            "coincidence_probability": float(reference_probabilities.get((1, 1), 0.0)),
            "state": "i(|2,0>+|0,2>)/sqrt(2), up to global phase",
            "interpretation": (
                "Indistinguishable |1,1> photons bunch at a balanced coupler; "
                "the |1,1> output amplitude cancels by Hong-Ou-Mandel interference. "
                "In an N-rail mesh this remains the local reference for each active pair."
            ),
        }
        if first_coupler_matrix is not None:
            first_stage = np.asarray(first_coupler_matrix, dtype=np.complex128)
            first_coupler = first_stage[:2, :2]
            first_amplitudes = fock_transition_amplitudes(first_coupler, (1, 1))
            first_probabilities = {
                occupation: float(abs(amplitude) ** 2)
                for occupation, amplitude in first_amplitudes.items()
            }
            first_distinguishable = distinguishable_photon_probabilities(
                first_coupler,
                (1, 1),
            )
            first_quantum_coincidence = float(first_probabilities.get((1, 1), 0.0))
            first_classical_coincidence = float(first_distinguishable.get((1, 1), 0.0))
            first_visibility = (
                1.0 - first_quantum_coincidence / first_classical_coincidence
                if first_classical_coincidence > 1e-15
                else 0.0
            )
            first_coupler_hom = {
                "unitary": first_coupler,
                "full_stage_matrix": first_stage,
                "embedded_modes": (0, 1),
                "input_occupation": (1, 1),
                "output_amplitudes": first_amplitudes,
                "output_probabilities": first_probabilities,
                "distinguishable_probabilities": first_distinguishable,
                "coincidence_probability": first_quantum_coincidence,
                "distinguishable_coincidence_probability": first_classical_coincidence,
                "hom_visibility": float(first_visibility),
                "sympy_parity": _symbolic_hom_parity(
                    first_coupler,
                    first_amplitudes,
                ),
                "mean_top_photons": float(
                    sum(occupation[0] * probability for occupation, probability in first_probabilities.items())
                ),
                "mean_bottom_photons": float(
                    sum(occupation[1] * probability for occupation, probability in first_probabilities.items())
                ),
                "interpretation": (
                    "Joint number statistics in the first active rail pair. Equal "
                    "marginal intensities do not imply a nonzero |1,1> coincidence."
                ),
            }

    return {
        "module": "anti_classical_fock_mzi",
        "convention": GERRY_KNIGHT_CONVENTION,
        "mode_count": mode_count,
        "transfer_unitarity_residual": float(
            np.linalg.norm(transfer.conj().T @ transfer - np.eye(mode_count), ord="fro")
        ),
        "max_photons": max_photons,
        "basis_by_total_photons": {
            photons: fock_basis(mode_count, photons) for photons in range(max_photons + 1)
        },
        "classical_distribution": classical_distribution,
        "source_superposition_single_photon": {
            "input_norm": input_norm,
            "port_distribution": superposition_distribution,
        },
        "dominant_fock_input": {
            "occupation": single_input,
            "transition_probabilities": single_probabilities,
            "port_distribution": single_port_distribution,
        },
        "classical_residuals": {
            "vector": residual,
            "max_abs_probability_residual": float(np.max(np.abs(residual))),
            "l2_probability_residual": float(np.linalg.norm(residual)),
        },
        "two_photon": {
            "input_occupation": two_photon_input,
            "quantum_amplitudes": quantum_two_amplitudes,
            "quantum_probabilities": quantum_two,
            "distinguishable_probabilities": distinguishable_two,
            "coincidence_occupation": coincidence,
            "quantum_coincidence_probability": quantum_coincidence,
            "distinguishable_coincidence_probability": distinguishable_coincidence,
            "quantum_survival_probability": quantum_survival,
            "distinguishable_survival_probability": distinguishable_survival,
            "partial_distinguishability_sweep": distinguishability_sweep,
            "hom_visibility": float(hom_visibility),
            "anti_classicality_score": float(
                max(0.0, distinguishable_coincidence - quantum_coincidence)
            ),
            "state_transformation": (
                "|n_in> -> product_j(sum_k U[k,j] b_k^dagger)^n_j "
                "|0>/sqrt(product_j n_j!)"
            ),
            "balanced_hom_reference": hom_reference,
            "first_coupler_hom": first_coupler_hom,
        },
    }

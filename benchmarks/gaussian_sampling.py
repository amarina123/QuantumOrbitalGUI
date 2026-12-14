"""Bounded exact Gaussian photon-counting probabilities.

The MZI covariance convention is interleaved ``(q_0, p_0, ...)`` with
``[q, p] = i/2`` and vacuum variance ``1/4``.  The Walrus uses grouped
``(q_0, ..., p_0, ...)`` coordinates; all conversions live here so the rest
of the simulator retains one covariance convention.
"""

from __future__ import annotations

import math
from typing import Iterator

import numpy as np
from thewalrus import threshold_detection_prob
from thewalrus.quantum import density_matrix_element


HBAR = 0.5
VACUUM_VARIANCE = 0.25


def _validated_covariance(covariance: np.ndarray) -> np.ndarray:
    covariance = np.asarray(covariance, dtype=float)
    if (
        covariance.ndim != 2
        or covariance.shape[0] != covariance.shape[1]
        or covariance.shape[0] % 2
    ):
        raise ValueError("covariance must be a square matrix of interleaved q,p pairs")
    if not np.all(np.isfinite(covariance)):
        raise ValueError("covariance must be finite")
    return 0.5 * (covariance + covariance.T)


def interleaved_to_xxpp(covariance: np.ndarray) -> np.ndarray:
    """Convert ``(q0,p0,q1,p1,...)`` covariance ordering to ``(q...,p...)``."""

    covariance = _validated_covariance(covariance)
    mode_count = covariance.shape[0] // 2
    order = list(range(0, 2 * mode_count, 2)) + list(range(1, 2 * mode_count, 2))
    return covariance[np.ix_(order, order)]


def covariance_modes(covariance: np.ndarray, modes: tuple[int, ...]) -> np.ndarray:
    """Return a reduced covariance while preserving interleaved ordering."""

    covariance = _validated_covariance(covariance)
    mode_count = covariance.shape[0] // 2
    if len(set(modes)) != len(modes) or any(mode < 0 or mode >= mode_count for mode in modes):
        raise ValueError("modes must be unique covariance mode indices")
    indices = [coordinate for mode in modes for coordinate in (2 * mode, 2 * mode + 1)]
    return covariance[np.ix_(indices, indices)]


def apply_gaussian_loss(
    covariance: np.ndarray,
    efficiencies: float | tuple[float, ...] | np.ndarray,
) -> np.ndarray:
    """Apply independent vacuum-loss channels to every optical mode."""

    covariance = _validated_covariance(covariance)
    mode_count = covariance.shape[0] // 2
    eta = np.asarray(efficiencies, dtype=float)
    if eta.ndim == 0:
        eta = np.full(mode_count, float(eta), dtype=float)
    if eta.shape != (mode_count,) or np.any((eta < 0.0) | (eta > 1.0)):
        raise ValueError("loss efficiencies must contain one value in [0,1] per mode")
    quadrature_eta = np.repeat(eta, 2)
    attenuation = np.diag(np.sqrt(quadrature_eta))
    vacuum_noise = np.diag((1.0 - quadrature_eta) * VACUUM_VARIANCE)
    return attenuation @ covariance @ attenuation.T + vacuum_noise


def apply_gaussian_distinguishability(
    covariance: np.ndarray,
    indistinguishability: float,
) -> np.ndarray:
    """Attenuate inter-mode Gaussian correlations by a photon-overlap factor.

    ``xi=1`` retains the indistinguishable Gaussian state.  ``xi=0`` gives the
    tensor product of its one-mode marginals.  The convex covariance map stays
    physical and isolates loss (local noise) from distinguishability
    (inter-mode coherence), while remaining a second-moment overlap model rather
    than a full spectral Gram-matrix expansion.
    """

    covariance = _validated_covariance(covariance)
    xi = float(indistinguishability)
    if not 0.0 <= xi <= 1.0:
        raise ValueError("indistinguishability must lie in [0,1]")
    if xi >= 1.0:
        return covariance.copy()
    local = np.zeros_like(covariance)
    for mode in range(covariance.shape[0] // 2):
        block = slice(2 * mode, 2 * mode + 2)
        local[block, block] = covariance[block, block]
    return xi * covariance + (1.0 - xi) * local


def normalized_mode_gram_matrix(
    coordinate: np.ndarray,
    modes: np.ndarray,
) -> np.ndarray:
    """Return the complex Gram matrix of measured temporal or spectral modes.

    ``modes[j]`` is a complex wave-packet amplitude sampled on ``coordinate``.
    This accepts frequency-resolved or time-resolved measurements without
    assuming a particular analytic lineshape.
    """

    axis = np.asarray(coordinate, dtype=float)
    values = np.asarray(modes, dtype=np.complex128)
    if axis.ndim != 1 or axis.size < 2 or np.any(np.diff(axis) <= 0.0):
        raise ValueError("coordinate must be a strictly increasing one-dimensional grid")
    if values.ndim != 2 or values.shape[1] != axis.size:
        raise ValueError("modes must have shape (mode_count, coordinate_samples)")
    norms = np.asarray(
        [np.trapezoid(np.abs(mode) ** 2, axis) for mode in values],
        dtype=float,
    )
    if np.any(norms <= 1e-15) or not np.all(np.isfinite(norms)):
        raise ValueError("every measured photon mode must have finite nonzero norm")
    normalized = values / np.sqrt(norms)[:, None]
    gram = np.empty((values.shape[0], values.shape[0]), dtype=np.complex128)
    for first in range(values.shape[0]):
        for second in range(values.shape[0]):
            gram[first, second] = np.trapezoid(
                np.conjugate(normalized[first]) * normalized[second],
                axis,
            )
    return 0.5 * (gram + gram.conj().T)


def validate_distinguishability_gram(
    gram_matrix: np.ndarray,
    mode_count: int,
) -> np.ndarray:
    """Validate and normalize a measured spectral/temporal Gram matrix."""

    gram = np.asarray(gram_matrix, dtype=np.complex128)
    if gram.shape != (int(mode_count), int(mode_count)):
        raise ValueError("distinguishability Gram matrix must match the optical mode count")
    if not np.all(np.isfinite(gram)):
        raise ValueError("distinguishability Gram matrix must be finite")
    hermitian = 0.5 * (gram + gram.conj().T)
    if np.linalg.norm(gram - hermitian, ord="fro") > 1e-9:
        raise ValueError("distinguishability Gram matrix must be Hermitian")
    diagonal = np.real(np.diag(hermitian))
    if np.any(diagonal <= 1e-12):
        raise ValueError("distinguishability Gram diagonal must be positive")
    correlation = hermitian / np.sqrt(np.outer(diagonal, diagonal))
    eigenvalues = np.linalg.eigvalsh(correlation)
    if float(np.min(eigenvalues)) < -1e-9:
        raise ValueError("distinguishability Gram matrix must be positive semidefinite")
    correlation = correlation.copy()
    np.fill_diagonal(correlation, 1.0)
    return correlation


def apply_gaussian_gram_distinguishability(
    covariance: np.ndarray,
    gram_matrix: np.ndarray,
    residual_scalar_overlap: float = 1.0,
) -> np.ndarray:
    """Attenuate each inter-mode covariance block by ``xi |G_ij|^2``.

    The squared Gram magnitude is the pairwise wave-packet indistinguishability
    entering HOM-type correlations.  A residual scalar can represent unmeasured
    degrees of freedom. Local one-mode covariance blocks remain unchanged.
    """

    covariance = _validated_covariance(covariance)
    mode_count = covariance.shape[0] // 2
    gram = validate_distinguishability_gram(gram_matrix, mode_count)
    xi = float(residual_scalar_overlap)
    if not 0.0 <= xi <= 1.0:
        raise ValueError("residual scalar overlap must lie in [0,1]")
    attenuation = np.abs(gram) ** 2
    output = covariance.copy()
    for first in range(mode_count):
        for second in range(mode_count):
            if first == second:
                continue
            first_block = slice(2 * first, 2 * first + 2)
            second_block = slice(2 * second, 2 * second + 2)
            output[first_block, second_block] *= xi * float(attenuation[first, second])
    return 0.5 * (output + output.T)


def gaussian_detector_channel(
    covariance: np.ndarray,
    detector_efficiency: float | tuple[float, ...] | np.ndarray,
    indistinguishability: float = 1.0,
    gram_matrix: np.ndarray | None = None,
) -> np.ndarray:
    """Apply detector loss followed by the Gaussian overlap channel."""

    lossy = apply_gaussian_loss(covariance, detector_efficiency)
    if gram_matrix is not None:
        return apply_gaussian_gram_distinguishability(
            lossy,
            gram_matrix,
            residual_scalar_overlap=indistinguishability,
        )
    return apply_gaussian_distinguishability(lossy, indistinguishability)


def apply_passive_gaussian_transfer(
    covariance: np.ndarray,
    transfer: np.ndarray,
) -> np.ndarray:
    """Propagate an interleaved covariance through a passive linear transfer."""

    covariance = _validated_covariance(covariance)
    transfer = np.asarray(transfer, dtype=np.complex128)
    if transfer.ndim != 2 or transfer.shape[1] != covariance.shape[0] // 2:
        raise ValueError("transfer input dimension must match the covariance modes")
    output_modes, input_modes = transfer.shape
    symplectic = np.zeros((2 * output_modes, 2 * input_modes), dtype=float)
    for output in range(output_modes):
        for input_mode in range(input_modes):
            value = transfer[output, input_mode]
            symplectic[
                2 * output : 2 * output + 2,
                2 * input_mode : 2 * input_mode + 2,
            ] = np.array(
                [[value.real, -value.imag], [value.imag, value.real]],
                dtype=float,
            )
    noise = VACUUM_VARIANCE * (
        np.eye(2 * output_modes) - symplectic @ symplectic.T
    )
    noise = 0.5 * (noise + noise.T)
    eigenvalues, eigenvectors = np.linalg.eigh(noise)
    physical_noise = eigenvectors @ np.diag(np.clip(eigenvalues, 0.0, None)) @ eigenvectors.T
    return symplectic @ covariance @ symplectic.T + physical_noise


def total_photon_patterns(total: int, mode_count: int) -> Iterator[tuple[int, ...]]:
    """Yield weak compositions of ``total`` in deterministic lexicographic order."""

    if mode_count < 1 or total < 0:
        return
    if mode_count == 1:
        yield (int(total),)
        return
    for first in range(total + 1):
        for remainder in total_photon_patterns(total - first, mode_count - 1):
            yield (first,) + remainder


def bounded_total_cutoff(
    mode_count: int,
    requested_cutoff: int,
    max_patterns: int,
) -> tuple[int, int]:
    """Choose the largest total-photon cutoff that fits the pattern budget."""

    requested_cutoff = max(0, int(requested_cutoff))
    max_patterns = max(1, int(max_patterns))
    cutoff = requested_cutoff
    while cutoff > 0 and math.comb(mode_count + cutoff, cutoff) > max_patterns:
        cutoff -= 1
    return cutoff, math.comb(mode_count + cutoff, cutoff)


def gaussian_pnr_probability(
    covariance: np.ndarray,
    occupation: tuple[int, ...] | list[int],
) -> float:
    """Return an exact zero-displacement PNR probability via a repeated hafnian."""

    covariance = _validated_covariance(covariance)
    pattern = tuple(int(value) for value in occupation)
    if len(pattern) != covariance.shape[0] // 2 or any(value < 0 for value in pattern):
        raise ValueError("occupation must contain one nonnegative count per mode")
    grouped = interleaved_to_xxpp(covariance)
    zero_mean = np.zeros(grouped.shape[0], dtype=float)
    probability = density_matrix_element(
        zero_mean,
        grouped,
        list(pattern),
        list(pattern),
        hbar=HBAR,
    )
    return float(np.clip(np.real_if_close(probability).real, 0.0, 1.0))


def gaussian_threshold_probability(
    covariance: np.ndarray,
    click_pattern: tuple[int, ...] | list[int],
) -> float:
    """Return an exact zero-displacement threshold probability via a torontonian."""

    covariance = _validated_covariance(covariance)
    pattern = tuple(int(value) for value in click_pattern)
    if len(pattern) != covariance.shape[0] // 2 or any(value not in (0, 1) for value in pattern):
        raise ValueError("click_pattern must contain one binary value per mode")
    grouped = interleaved_to_xxpp(covariance)
    zero_mean = np.zeros(grouped.shape[0], dtype=float)
    probability = threshold_detection_prob(
        zero_mean,
        grouped,
        list(pattern),
        hbar=HBAR,
    )
    return float(np.clip(np.real_if_close(probability).real, 0.0, 1.0))


def gaussian_probability_report(
    covariance: np.ndarray,
    total_cutoff: int,
    max_pnr_patterns: int = 5000,
    max_threshold_patterns: int = 4096,
) -> dict[str, object]:
    """Compute bounded hafnian PNR and exact or lower-bound click distributions."""

    covariance = _validated_covariance(covariance)
    mode_count = covariance.shape[0] // 2
    effective_cutoff, pattern_count = bounded_total_cutoff(
        mode_count,
        total_cutoff,
        max_pnr_patterns,
    )
    pnr_probabilities: dict[tuple[int, ...], float] = {}
    for total in range(effective_cutoff + 1):
        for pattern in total_photon_patterns(total, mode_count):
            pnr_probabilities[pattern] = gaussian_pnr_probability(covariance, pattern)
    captured_probability = float(sum(pnr_probabilities.values()))
    if captured_probability > 1e-15:
        conditional_pnr = {
            pattern: probability / captured_probability
            for pattern, probability in pnr_probabilities.items()
        }
    else:
        vacuum = (0,) * mode_count
        conditional_pnr = {vacuum: 1.0}
    conditional_means = np.zeros(mode_count, dtype=float)
    for pattern, probability in conditional_pnr.items():
        conditional_means += probability * np.asarray(pattern, dtype=float)
    absolute_means = np.zeros(mode_count, dtype=float)
    for pattern, probability in pnr_probabilities.items():
        absolute_means += probability * np.asarray(pattern, dtype=float)

    threshold_probabilities: dict[tuple[int, ...], float] = {}
    threshold_status = "exact"
    if 2**mode_count <= max_threshold_patterns:
        for encoded in range(2**mode_count):
            pattern = tuple((encoded >> mode) & 1 for mode in range(mode_count))
            threshold_probabilities[pattern] = gaussian_threshold_probability(
                covariance,
                pattern,
            )
    else:
        threshold_status = "captured_pnr_lower_bound"
        for occupation, probability in pnr_probabilities.items():
            click_pattern = tuple(int(number > 0) for number in occupation)
            threshold_probabilities[click_pattern] = (
                threshold_probabilities.get(click_pattern, 0.0) + probability
            )
    threshold_sum = float(sum(threshold_probabilities.values()))
    threshold_exact = threshold_status == "exact"

    return {
        "backend": "thewalrus_hafnian_torontonian",
        "covariance_convention": "interleaved q,p; [q,p]=i/2; vacuum variance=1/4",
        "mode_count": mode_count,
        "requested_total_cutoff": int(total_cutoff),
        "effective_total_cutoff": effective_cutoff,
        "pnr_pattern_count": pattern_count,
        "pnr_probabilities": pnr_probabilities,
        "pnr_conditional_probabilities": conditional_pnr,
        "pnr_captured_probability": captured_probability,
        "pnr_omitted_probability": float(np.clip(1.0 - captured_probability, 0.0, 1.0)),
        "pnr_conditional_means": conditional_means,
        "pnr_absolute_means_within_cutoff": absolute_means,
        "pnr_probability_scope": (
            f"absolute exact probabilities for every outcome with total photons <= {effective_cutoff}"
        ),
        "pnr_conditional_scope": (
            f"separate distribution conditioned on total photons <= {effective_cutoff}"
        ),
        "pnr_normalization": "absolute and conditional distributions are stored separately",
        "threshold_status": threshold_status,
        "threshold_exact": threshold_exact,
        "threshold_probability_scope": (
            "complete exact torontonian threshold distribution"
            if threshold_exact
            else (
                "lower bounds obtained by aggregating absolute captured PNR outcomes; "
                "omitted PNR mass can contribute to any click pattern"
            )
        ),
        "threshold_probabilities": threshold_probabilities,
        "threshold_probability_sum": threshold_sum,
        "threshold_captured_lower_bound": threshold_sum,
        "threshold_unresolved_probability_upper_bound": float(
            np.clip(1.0 - threshold_sum, 0.0, 1.0)
        ),
        "threshold_normalization_error": (
            abs(1.0 - threshold_sum) if threshold_exact else None
        ),
    }


def multimode_pnr_condition(
    covariance: np.ndarray,
    herald_modes: tuple[int, ...],
    herald_pattern: tuple[int, ...],
    target_modes: tuple[int, ...],
    target_total_cutoff: int,
    max_patterns: int = 5000,
) -> dict[str, object]:
    """Condition target-mode PNR statistics on an exact multimode herald pattern."""

    covariance = _validated_covariance(covariance)
    mode_count = covariance.shape[0] // 2
    herald_modes = tuple(int(mode) for mode in herald_modes)
    target_modes = tuple(int(mode) for mode in target_modes)
    herald_pattern = tuple(int(value) for value in herald_pattern)
    if len(herald_modes) != len(herald_pattern):
        raise ValueError("herald pattern must match the herald modes")
    if set(herald_modes) & set(target_modes):
        raise ValueError("herald and target modes must be disjoint")
    if set(herald_modes) | set(target_modes) != set(range(mode_count)):
        raise ValueError("herald and target modes must partition the covariance")

    herald_covariance = covariance_modes(covariance, herald_modes)
    herald_probability = gaussian_pnr_probability(herald_covariance, herald_pattern)
    effective_cutoff, pattern_count = bounded_total_cutoff(
        len(target_modes),
        target_total_cutoff,
        max_patterns,
    )
    joint_probabilities: dict[tuple[int, ...], float] = {}
    conditional_probabilities: dict[tuple[int, ...], float] = {}
    for total in range(effective_cutoff + 1):
        for target_pattern in total_photon_patterns(total, len(target_modes)):
            full_pattern = [0] * mode_count
            for mode, count in zip(herald_modes, herald_pattern):
                full_pattern[mode] = count
            for mode, count in zip(target_modes, target_pattern):
                full_pattern[mode] = count
            joint = gaussian_pnr_probability(covariance, full_pattern)
            joint_probabilities[target_pattern] = joint
            conditional_probabilities[target_pattern] = (
                joint / herald_probability if herald_probability > 1e-15 else 0.0
            )
    captured_conditional = float(sum(conditional_probabilities.values()))
    conditional_means = np.zeros(len(target_modes), dtype=float)
    if captured_conditional > 1e-15:
        for pattern, probability in conditional_probabilities.items():
            conditional_means += (
                probability / captured_conditional * np.asarray(pattern, dtype=float)
            )
    return {
        "backend": "exact_multimode_pnr_hafnian_conditioning",
        "herald_modes": herald_modes,
        "herald_pattern": herald_pattern,
        "target_modes": target_modes,
        "herald_probability": herald_probability,
        "requested_target_cutoff": int(target_total_cutoff),
        "effective_target_cutoff": effective_cutoff,
        "target_pattern_count": pattern_count,
        "joint_probabilities": joint_probabilities,
        "conditional_probabilities": conditional_probabilities,
        "captured_conditional_probability": captured_conditional,
        "omitted_conditional_probability": float(
            np.clip(1.0 - captured_conditional, 0.0, 1.0)
        ),
        "conditional_means_within_cutoff": conditional_means,
        "normalization": (
            "P(target|herald)=P(target,herald)/P(herald); the displayed target "
            "distribution retains its absolute conditional mass within cutoff"
        ),
    }

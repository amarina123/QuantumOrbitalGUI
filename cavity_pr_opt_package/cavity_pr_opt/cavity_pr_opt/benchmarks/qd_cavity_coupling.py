"""QD/cavity/waveguide selection, loss, and coupled-mode reports.

The functions in this module deliberately distinguish calculated quantities
from calibrated reduced-order estimates.  Dipole matrix elements are supplied
by :mod:`qd_confinement_3d`; cavity Q channels are positive, independently
inspectable CMT inputs whose geometry trends are constrained to be physical.
They are not a substitute for complex-frequency full-vector QNM data.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

import numpy as np

from .qd_confinement_3d import (
    QDConfinement3DResult,
    QDEnvelopeTransition,
)


_HBAR = 1.054_571_817e-34
_EPSILON_0 = 8.854_187_8128e-12
_DEBYE = 3.335_64e-30
_SPEED_OF_LIGHT_UM_GHZ = 299_792.458

TRANSITION_LABELS = {
    "bright_x": "X-like envelope surrogate",
    "bright_y": "Y-like envelope surrogate",
    "sigma_plus": "Circular + envelope surrogate",
    "sigma_minus": "Circular - envelope surrogate",
    "z_mixed": "Z-mixed envelope surrogate",
}


def analyze_qd_cavity_mode(
    params: Any,
    confinement: QDConfinement3DResult,
    *,
    k_mode: float,
    cavity_fraction: float,
    guide_fraction: float,
    interface_fraction: float,
    device_fraction: float,
    hybridization: float,
    effective_volume_um3: float,
    qd_overlap: float,
) -> dict[str, Any]:
    """Return loss-channel, selection-rule, and cavity-QED diagnostics."""

    q_report = calibrated_quality_factors(
        params,
        k_mode=k_mode,
        cavity_fraction=cavity_fraction,
        guide_fraction=guide_fraction,
        interface_fraction=interface_fraction,
        device_fraction=device_fraction,
        hybridization=hybridization,
    )
    transitions = _transition_catalog(params, confinement)
    port_polarizations = _reciprocal_port_polarizations(params, hybridization)
    wavelength_um = 2.0 * np.pi / max(float(k_mode), 1e-12)
    frequency_ghz = _SPEED_OF_LIGHT_UM_GHZ / wavelength_um
    cavity_linewidth_ghz = frequency_ghz / q_report["q_loaded"]
    q_report.update(
        {
            "kappa_loaded_ghz": cavity_linewidth_ghz,
            "kappa_intrinsic_ghz": frequency_ghz / q_report["q_intrinsic"],
            "kappa_external_ghz": frequency_ghz / q_report["q_external"],
        }
    )
    emitter_linewidth_ghz = max(
        float(getattr(params, "qd_linewidth_ghz", 1.0)),
        1e-9,
    )
    detuning_ghz = float(getattr(params, "qd_detuning_ghz", 0.0))
    spectral_overlap = float(
        1.0
        / (
            1.0
            + (
                2.0
                * detuning_ghz
                / (cavity_linewidth_ghz + emitter_linewidth_ghz)
            )
            ** 2
        )
    )
    mode_volume_um3 = max(float(effective_volume_um3), 1e-12)
    n_device = max(float(getattr(params, "n_device", 1.0)), 1e-12)
    normalized_mode_volume = mode_volume_um3 / (wavelength_um / n_device) ** 3
    purcell_peak_estimate = float(
        (3.0 / (4.0 * np.pi**2))
        * q_report["q_loaded"]
        / max(normalized_mode_volume, 1e-12)
    )
    waveguide_extraction_estimate = float(
        q_report["waveguide_extraction_estimate"]
    )

    evaluated_transitions: list[dict[str, Any]] = []
    for transition in transitions:
        dipole = np.asarray(transition["dipole_unit"], dtype=np.complex128)
        plus_overlap = _polarization_overlap(
            dipole,
            port_polarizations["plus"],
        )
        minus_overlap = _polarization_overlap(
            dipole,
            port_polarizations["minus"],
        )
        polarization_prior_overlap = float(0.5 * (plus_overlap + minus_overlap))
        oscillator_strength = float(transition["relative_oscillator_strength"])
        scalar_spatial_overlap = float(np.clip(qd_overlap, 0.0, 1.0))
        selection_screening_strength = float(
            np.clip(
                scalar_spatial_overlap
                * polarization_prior_overlap
                * oscillator_strength,
                0.0,
                1.0,
            )
        )
        g_estimate_ghz = _vacuum_rabi_screening_estimate_ghz(
            dipole_debye=float(getattr(params, "qd_dipole_debye", 25.0)),
            frequency_ghz=frequency_ghz,
            refractive_index=n_device,
            mode_volume_um3=mode_volume_um3,
            screening_strength=selection_screening_strength,
        )
        purcell_estimate = float(
            purcell_peak_estimate
            * selection_screening_strength
            * spectral_overlap
        )
        beta_cavity_estimate = float(
            purcell_estimate / (1.0 + purcell_estimate)
        )
        guided_beta_estimate = float(
            beta_cavity_estimate * waveguide_extraction_estimate
        )
        port_sum = plus_overlap + minus_overlap
        if port_sum <= 1e-15:
            plus_fraction = minus_fraction = 0.5
        else:
            plus_fraction = plus_overlap / port_sum
            minus_fraction = minus_overlap / port_sum
        beta_plus_estimate = float(guided_beta_estimate * plus_fraction)
        beta_minus_estimate = float(guided_beta_estimate * minus_fraction)
        directionality_prior = float(
            (plus_overlap - minus_overlap) / (port_sum + 1e-15)
        )
        cooperativity_estimate = float(
            4.0
            * g_estimate_ghz**2
            / (cavity_linewidth_ghz * emitter_linewidth_ghz + 1e-15)
        )
        evaluated_transitions.append(
            {
                **transition,
                "polarization_prior_overlap": polarization_prior_overlap,
                "plus_polarization_prior_overlap": plus_overlap,
                "minus_polarization_prior_overlap": minus_overlap,
                "scalar_spatial_overlap": scalar_spatial_overlap,
                "selection_screening_strength": selection_screening_strength,
                "g_estimate_ghz": g_estimate_ghz,
                "purcell_estimate": purcell_estimate,
                "cooperativity_estimate": cooperativity_estimate,
                "beta_cavity_estimate": beta_cavity_estimate,
                "beta_waveguide_estimate": guided_beta_estimate,
                "beta_plus_estimate": beta_plus_estimate,
                "beta_minus_estimate": beta_minus_estimate,
                "beta_other_estimate": float(
                    max(
                        0.0,
                        1.0 - beta_plus_estimate - beta_minus_estimate,
                    )
                ),
                "directionality_prior": float(
                    np.clip(directionality_prior, -1.0, 1.0)
                ),
                "directionality_status": (
                    "reciprocal polarization-prior screening estimate; not "
                    "a solved port-flux directionality"
                ),
                "intrinsically_allowed_surrogate": bool(
                    oscillator_strength > 1e-6
                ),
                "screening_allowed": bool(selection_screening_strength > 1e-5),
            }
        )

    selected_key = str(getattr(params, "qd_transition", "bright_x"))
    selected = next(
        (
            transition
            for transition in evaluated_transitions
            if transition["key"] == selected_key
        ),
        evaluated_transitions[0],
    )
    confinement_report = {
        "model_level": confinement.model_level,
        "physical_status": confinement.physical_status,
        "anisotropy_xy": confinement.anisotropy_xy,
        "confinement_energy_mev": confinement.confinement_energy_mev,
        "oscillator_sum_xyz": confinement.oscillator_sum_xyz,
        "orthogonality_error": confinement.orthogonality_error,
        "hamiltonian_residual": confinement.hamiltonian_residual,
        "principal_axes": confinement.principal_axes,
        "raw_transitions": [
            _serialize_envelope_transition(transition)
            for transition in confinement.transitions
        ],
    }
    architecture_screening_score = float(
        selected["beta_waveguide_estimate"]
        * (0.5 + 0.5 * abs(selected["directionality_prior"]))
        * np.tanh(max(selected["cooperativity_estimate"], 0.0) / 4.0)
    )
    return {
        "model_level": "calibrated_reduced_order_qd_cavity_cmt",
        "physical_status": (
            "dipoles calculated from a 3D reduced effective-mass basis; Q "
            "channels are calibrated CMT estimates and port polarizations are "
            "screening priors, not open-boundary full-vector Maxwell/QNM outputs"
        ),
        "field_coupling_available": False,
        "coupling_status": (
            "g_estimate uses scalar spatial overlap and a reciprocal "
            "polarization prior because no local solved vector cavity field is available"
        ),
        "quality_factors": q_report,
        "confinement": confinement_report,
        "transitions": evaluated_transitions,
        "selected_transition": selected,
        "selected_transition_key": selected["key"],
        "wavelength_um": wavelength_um,
        "frequency_ghz": frequency_ghz,
        "cavity_linewidth_ghz": cavity_linewidth_ghz,
        "emitter_linewidth_ghz": emitter_linewidth_ghz,
        "detuning_ghz": detuning_ghz,
        "spectral_overlap": spectral_overlap,
        "mode_volume_um3": mode_volume_um3,
        "normalized_mode_volume": normalized_mode_volume,
        "purcell_peak_estimate": purcell_peak_estimate,
        "port_polarization_prior_plus": tuple(
            complex(value) for value in port_polarizations["plus"]
        ),
        "port_polarization_prior_minus": tuple(
            complex(value) for value in port_polarizations["minus"]
        ),
        "architecture_screening_score": architecture_screening_score,
        "fidelity_gate": (
            "Quantitative use requires complex-frequency vector QNM/FDTD "
            "calibration, normalized port fluxes, and mesh/PML convergence."
        ),
    }


def analyze_qd_vector_mode(
    params: Any,
    confinement: QDConfinement3DResult,
    *,
    complex_k: complex,
    local_electric: np.ndarray,
    peak_electric: float,
    electric_energy_integral_um3: float,
    effective_volume_um3: float,
    quality_report: dict[str, Any],
    reciprocal_port_fields: dict[str, np.ndarray] | None = None,
    port_normalization_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Couple envelope dipoles to a solved local complex vector QNM field.

    The electric mode shape is normalized through
    ``integral(epsilon_r |E|^2) dV`` before the zero-point amplitude is
    constructed.  Directional overlaps are only reported when independent
    left- and right-port reciprocal excitations have been solved and
    normalized by their inward pre-PML guided powers.
    """

    transitions = _transition_catalog(params, confinement)
    k_real = max(float(np.real(complex_k)), 1e-12)
    wavelength_um = 2.0 * np.pi / k_real
    frequency_ghz = _SPEED_OF_LIGHT_UM_GHZ / wavelength_um
    angular_frequency = 2.0 * np.pi * frequency_ghz * 1e9
    q_loaded = max(float(quality_report["q_loaded"]), 1e-12)
    cavity_linewidth_ghz = frequency_ghz / q_loaded
    emitter_linewidth_ghz = max(
        float(getattr(params, "qd_linewidth_ghz", 1.0)),
        1e-9,
    )
    detuning_ghz = float(getattr(params, "qd_detuning_ghz", 0.0))
    spectral_overlap = float(
        1.0
        / (
            1.0
            + (
                2.0
                * detuning_ghz
                / (cavity_linewidth_ghz + emitter_linewidth_ghz)
            )
            ** 2
        )
    )
    energy_integral_m3 = (
        max(float(electric_energy_integral_um3), 1e-30) * 1e-18
    )
    zero_point_scale = float(
        np.sqrt(
            _HBAR
            * angular_frequency
            / (2.0 * _EPSILON_0 * energy_integral_m3)
        )
    )
    local_field = np.asarray(local_electric, dtype=np.complex128)
    local_norm = float(np.linalg.norm(local_field))
    local_unit = _unit_complex(local_field)
    peak_field = max(float(peak_electric), 1e-30)
    local_intensity_fraction = float(
        np.clip(local_norm**2 / peak_field**2, 0.0, 1.0)
    )
    normalized_volume = max(float(effective_volume_um3), 1e-30) / (
        wavelength_um / max(float(getattr(params, "n_device", 1.0)), 1e-12)
    ) ** 3
    purcell_peak = float(
        3.0 / (4.0 * np.pi**2) * q_loaded / normalized_volume
    )
    waveguide_extraction_raw = float(
        quality_report.get("waveguide_extraction_fraction", 0.0)
    )
    waveguide_extraction_available = bool(
        np.isfinite(waveguide_extraction_raw)
    )
    waveguide_extraction = (
        float(np.clip(waveguide_extraction_raw, 0.0, 1.0))
        if waveguide_extraction_available
        else 0.0
    )
    fundamental_waveguide_extraction_raw = float(
        quality_report.get(
            "fundamental_waveguide_extraction_fraction",
            waveguide_extraction,
        )
    )
    fundamental_waveguide_extraction = (
        float(
            np.clip(
                fundamental_waveguide_extraction_raw,
                0.0,
                waveguide_extraction,
            )
        )
        if np.isfinite(fundamental_waveguide_extraction_raw)
        else 0.0
    )
    port_normalization_available = bool(
        port_normalization_report is not None
        and port_normalization_report.get("available", False)
    )
    directionality_scope = (
        str(
            (port_normalization_report or {}).get(
                "directionality_scope",
                "validated_guided_port_pair",
            )
        )
        if port_normalization_available
        else "unavailable"
    )
    reciprocal_available = bool(
        port_normalization_available
        and reciprocal_port_fields is not None
        and "plus" in reciprocal_port_fields
        and "minus" in reciprocal_port_fields
    )
    if reciprocal_available:
        reciprocal_plus = np.asarray(
            reciprocal_port_fields["plus"],
            dtype=np.complex128,
        )
        reciprocal_minus = np.asarray(
            reciprocal_port_fields["minus"],
            dtype=np.complex128,
        )
    else:
        reciprocal_plus = reciprocal_minus = np.zeros(
            3,
            dtype=np.complex128,
        )

    evaluated: list[dict[str, Any]] = []
    for transition in transitions:
        dipole_unit = np.asarray(
            transition["dipole_unit"],
            dtype=np.complex128,
        )
        relative_strength = float(
            transition["relative_oscillator_strength"]
        )
        forward_overlap = _polarization_overlap(
            dipole_unit,
            local_unit,
        )
        polarization_overlap = forward_overlap
        selection_field_strength = float(
            np.clip(
                relative_strength
                * local_intensity_fraction
                * polarization_overlap,
                0.0,
                1.0,
            )
        )
        dipole_magnitude = (
            max(float(getattr(params, "qd_dipole_debye", 25.0)), 0.0)
            * _DEBYE
            * np.sqrt(max(relative_strength, 0.0))
        )
        dipole_vector = dipole_magnitude * dipole_unit
        electric_zero_point = zero_point_scale * local_field
        cavity_contraction = np.vdot(dipole_vector, electric_zero_point)
        # Numerical envelope eigenvectors retain tiny off-axis components.
        # Enforce the same normalized polarization floor used by the selection
        # rule so a symmetry-forbidden helicity is exactly dark rather than
        # acquiring a scale-dependent residual after zero-point normalization.
        if polarization_overlap <= 1e-15:
            cavity_contraction = 0.0j
        g_complex_ghz = (
            cavity_contraction
            / _HBAR
            / (2.0 * np.pi * 1e9)
        )
        g_radians_per_second = float(
            abs(cavity_contraction)
            / _HBAR
        )
        g_field_ghz = g_radians_per_second / (2.0 * np.pi * 1e9)
        purcell_field_estimate = float(
            purcell_peak
            * selection_field_strength
            * spectral_overlap
        )
        cooperativity_field_estimate = float(
            4.0
            * g_field_ghz**2
            / (
                cavity_linewidth_ghz * emitter_linewidth_ghz
                + 1e-30
            )
        )
        beta_cavity = float(
            purcell_field_estimate / (1.0 + purcell_field_estimate)
        )
        beta_waveguide = float(beta_cavity * waveguide_extraction)
        beta_fundamental_waveguide = float(
            beta_cavity * fundamental_waveguide_extraction
        )
        beta_higher_order_waveguide = float(
            max(
                beta_waveguide - beta_fundamental_waveguide,
                0.0,
            )
        )
        plus_weight = float(
            abs(np.dot(dipole_unit, reciprocal_plus)) ** 2
        )
        minus_weight = float(
            abs(np.dot(dipole_unit, reciprocal_minus)) ** 2
        )
        directional_sum = plus_weight + minus_weight
        port_field_scale = max(
            float(np.vdot(reciprocal_plus, reciprocal_plus).real),
            float(np.vdot(reciprocal_minus, reciprocal_minus).real),
            1e-300,
        )
        directionality_available = bool(
            reciprocal_available
            and directional_sum > 1e-14 * port_field_scale
        )
        if not directionality_available:
            beta_plus = beta_minus = float("nan")
            beta_other = float("nan")
            directionality = float("nan")
        else:
            beta_plus = (
                beta_fundamental_waveguide
                * plus_weight
                / directional_sum
            )
            beta_minus = (
                beta_fundamental_waveguide
                * minus_weight
                / directional_sum
            )
            beta_other = float(
                max(0.0, 1.0 - beta_plus - beta_minus)
            )
            directionality = (
                plus_weight - minus_weight
            ) / directional_sum
        evaluated.append(
            {
                **transition,
                "local_polarization_overlap": polarization_overlap,
                "reciprocal_port_plus_coupling": plus_weight,
                "reciprocal_port_minus_coupling": minus_weight,
                "local_vector_intensity_fraction": local_intensity_fraction,
                "selection_field_strength": selection_field_strength,
                "g_complex_field_ghz": complex(g_complex_ghz),
                "g_field_ghz": float(g_field_ghz),
                "purcell_field_estimate": purcell_field_estimate,
                "cooperativity_field_estimate": (
                    cooperativity_field_estimate
                ),
                "beta_cavity_field_estimate": beta_cavity,
                "beta_waveguide_field_estimate": beta_waveguide,
                "beta_fundamental_waveguide_field_estimate": (
                    beta_fundamental_waveguide
                ),
                "beta_higher_order_waveguide_field_estimate": (
                    beta_higher_order_waveguide
                ),
                "beta_plus_field_estimate": float(beta_plus),
                "beta_minus_field_estimate": float(beta_minus),
                "beta_other_field_estimate": beta_other,
                "directionality_field_estimate": float(
                    np.clip(directionality, -1.0, 1.0)
                    if np.isfinite(directionality)
                    else np.nan
                ),
                "directionality_available": directionality_available,
                "directionality_status": (
                    "derived from solved reciprocal left/right port fields "
                    "normalized by their inward pre-PML power; directional "
                    "beta values cover only that fundamental channel; scope="
                    + directionality_scope
                    if directionality_available
                    else "unavailable because the reciprocal port pair is "
                    "missing or the transition is orthogonal to both port fields"
                ),
                "intrinsically_allowed_surrogate": bool(
                    relative_strength > 1e-6
                ),
                "field_coupled": bool(
                    selection_field_strength > 1e-8
                ),
            }
        )

    selected_key = str(getattr(params, "qd_transition", "bright_x"))
    selected = next(
        (
            transition
            for transition in evaluated
            if transition["key"] == selected_key
        ),
        evaluated[0],
    )
    architecture_score = float(
        selected["beta_waveguide_field_estimate"]
        * (
            0.5
            + 0.5
            * (
                abs(selected["directionality_field_estimate"])
                if np.isfinite(
                    selected["directionality_field_estimate"]
                )
                else 0.0
            )
        )
        * np.tanh(
            max(
                selected["cooperativity_field_estimate"],
                0.0,
            )
            / 4.0
        )
    )
    return {
        "model_level": "local_vector_qnm_qd_coupling_2p5d",
        "physical_status": (
            "QD envelope dipoles are projected onto a solved, energy-normalized "
            "local complex TE-vector QNM field; directional splitting is only "
            "available from independently solved, power-normalized reciprocal "
            "fundamental left/right port excitations, while total waveguide "
            "extraction includes every detected bound TE lead mode"
        ),
        "field_coupling_available": True,
        "rigorous_qnm_normalization_available": False,
        "absolute_coupling_quantitative": False,
        "port_flux_available": True,
        "directionality_available": bool(
            selected["directionality_available"]
        ),
        "directionality_source": (
            "solved_reciprocal_port_fields"
            if selected["directionality_available"]
            else "unavailable"
        ),
        "directionality_scope": directionality_scope,
        "waveguide_extraction_scope": (
            quality_report.get(
                "external_channel_scope",
                "unspecified_guided_channels",
            )
        ),
        "waveguide_extraction_available": (
            waveguide_extraction_available
        ),
        "coupling_status": (
            "g_field is a physical-region electric-energy-normalized estimate "
            "from d_ge* dot E_zpf at the QD; reciprocal spontaneous-emission "
            "directionality separately uses d_ge dot E_recip; "
            "a rigorous unconjugated PML/QNM normalization and dispersive "
            "derivative norm are not yet available"
        ),
        "coupling_overlap_convention": (
            "absorption/cavity coupling: d_ge_conjugate dot E_positive"
        ),
        "reciprocal_emission_overlap_convention": (
            "spontaneous emission: d_ge dot E_reciprocal"
        ),
        "quality_factors": quality_report,
        "confinement": {
            "model_level": confinement.model_level,
            "physical_status": confinement.physical_status,
            "anisotropy_xy": confinement.anisotropy_xy,
            "confinement_energy_mev": confinement.confinement_energy_mev,
            "oscillator_sum_xyz": confinement.oscillator_sum_xyz,
            "orthogonality_error": confinement.orthogonality_error,
            "hamiltonian_residual": confinement.hamiltonian_residual,
            "principal_axes": confinement.principal_axes,
            "raw_transitions": [
                _serialize_envelope_transition(transition)
                for transition in confinement.transitions
            ],
        },
        "transitions": evaluated,
        "selected_transition": selected,
        "selected_transition_key": selected["key"],
        "wavelength_um": wavelength_um,
        "frequency_ghz": frequency_ghz,
        "cavity_linewidth_ghz": cavity_linewidth_ghz,
        "emitter_linewidth_ghz": emitter_linewidth_ghz,
        "detuning_ghz": detuning_ghz,
        "spectral_overlap": spectral_overlap,
        "mode_volume_um3": float(effective_volume_um3),
        "normalized_mode_volume": normalized_volume,
        "electric_energy_integral_um3": float(
            electric_energy_integral_um3
        ),
        "zero_point_field_scale_v_per_m": zero_point_scale,
        "local_electric_mode_shape": tuple(
            complex(value) for value in local_field
        ),
        "reciprocal_port_normalization": (
            port_normalization_report or {}
        ),
        "architecture_screening_score": architecture_score,
        "fidelity_gate": (
            "Quantitative release still requires three-level mesh/PML/domain "
            "convergence and a full-3D vector or measured reference."
        ),
    }


def calibrated_quality_factors(
    params: Any,
    *,
    k_mode: float,
    cavity_fraction: float,
    guide_fraction: float,
    interface_fraction: float,
    device_fraction: float,
    hybridization: float,
) -> dict[str, float | str]:
    """Construct positive partial-Q channels with physical gap trends.

    The radiation, roughness, and zero-gap waveguide scales are explicit
    calibration inputs.  Rate addition is exact within this CMT layer.
    """

    k_mode = max(float(k_mode), 1e-12)
    wavelength_um = 2.0 * np.pi / k_mode
    n_background = max(float(getattr(params, "n_background", 1.0)), 1e-12)
    n_device = max(float(getattr(params, "n_device", 2.1)), n_background + 1e-9)
    slab_thickness = max(float(getattr(params, "slab_thickness", 0.55)), 1e-9)
    vertical_v = (
        k_mode
        * slab_thickness
        * np.sqrt(max(n_device**2 - n_background**2, 1e-15))
    )
    vertical_confinement = float(1.0 - np.exp(-max(vertical_v, 0.0)))
    cavity_weight = float(np.clip(cavity_fraction, 0.0, 1.0))
    device_weight = float(np.clip(device_fraction, 0.0, 1.0))
    q_radiation_reference = max(
        float(getattr(params, "q_radiation_reference", 250_000.0)),
        1.0,
    )
    q_radiation = float(
        q_radiation_reference
        * (0.20 + 0.80 * cavity_weight)
        * (0.35 + 0.65 * vertical_confinement)
        * (0.65 + 0.35 * device_weight)
    )

    loss_tangent = max(
        float(getattr(params, "material_loss_tangent", 2e-6)),
        0.0,
    )
    loss_participation_proxy = device_weight
    q_absorption = (
        float("inf")
        if loss_tangent == 0.0 or loss_participation_proxy <= 0.0
        else 1.0 / (loss_participation_proxy * loss_tangent)
    )

    roughness_rms_nm = max(
        float(getattr(params, "roughness_rms_nm", 1.5)),
        0.0,
    )
    roughness_correlation_nm = max(
        float(getattr(params, "roughness_correlation_nm", 40.0)),
        1e-9,
    )
    q_scattering_reference = max(
        float(getattr(params, "q_scattering_reference", 1_000_000.0)),
        1.0,
    )
    if roughness_rms_nm == 0.0:
        q_scattering = float("inf")
    else:
        correlation_um = roughness_correlation_nm * 1e-3
        reference_correlation_um = 0.040
        spectrum = 1.0 / (
            1.0 + (2.0 * k_mode * n_device * correlation_um) ** 2
        )
        reference_spectrum = 1.0 / (
            1.0
            + (2.0 * k_mode * n_device * reference_correlation_um) ** 2
        )
        q_scattering = float(
            q_scattering_reference
            / (
                roughness_rms_nm**2
                * max(spectrum / reference_spectrum, 1e-12)
            )
        )

    cavity_radius = max(float(getattr(params, "cavity_radius", 1.1)), 1e-9)
    guide_width = max(float(getattr(params, "guide_width", 0.20)), 1e-9)
    physical_gap_um, gap_model = _interface_gap_proxy_um(
        params,
        cavity_radius=cavity_radius,
        guide_width=guide_width,
    )
    evanescent_decay_um = max(
        wavelength_um
        / (
            2.0
            * np.pi
            * np.sqrt(max(n_device**2 - n_background**2, 1e-15))
        ),
        0.02,
    )
    interface_factor = {
        "sidecoupled_unidirectional": 1.00,
        "through_cavity": 1.20,
        "tapered_collector": 1.35,
        "arc_coupler": 0.85,
        "evanescent_notch": 0.65,
    }.get(str(getattr(params, "interface_kind", "")), 1.0)
    modal_factor = (0.30 + 0.70 * float(np.clip(hybridization, 0.0, 1.0))) ** 2
    participation_factor = float(
        np.clip(
            0.75
            + 2.5 * max(interface_fraction, 0.0)
            + 0.35 * max(guide_fraction, 0.0),
            0.5,
            2.5,
        )
    )
    q_external_reference = max(
        float(getattr(params, "q_external_reference", 45_000.0)),
        1.0,
    )
    q_external = float(
        q_external_reference
        * np.exp(
            np.clip(
                2.0 * physical_gap_um / evanescent_decay_um,
                0.0,
                60.0,
            )
        )
        / max(interface_factor * modal_factor * participation_factor, 1e-12)
    )

    inverse_intrinsic = (
        _inverse_q(q_radiation)
        + _inverse_q(q_absorption)
        + _inverse_q(q_scattering)
    )
    q_intrinsic = _q_from_inverse(inverse_intrinsic)
    inverse_loaded = inverse_intrinsic + _inverse_q(q_external)
    q_loaded = _q_from_inverse(inverse_loaded)
    waveguide_extraction_estimate = float(
        _inverse_q(q_external) / max(inverse_loaded, 1e-300)
    )
    critical_coupling_ratio_estimate = float(q_intrinsic / q_external)
    return {
        "model_level": "calibrated_positive_loss_channels",
        "q_radiation": q_radiation,
        "q_absorption": q_absorption,
        "q_scattering": q_scattering,
        "q_intrinsic": q_intrinsic,
        "q_external": q_external,
        "q_loaded": q_loaded,
        "loss_participation_proxy": loss_participation_proxy,
        "inverse_q_closure_error": float(
            abs(
                _inverse_q(q_loaded)
                - _inverse_q(q_radiation)
                - _inverse_q(q_absorption)
                - _inverse_q(q_scattering)
                - _inverse_q(q_external)
            )
        ),
        "waveguide_extraction_estimate": float(
            np.clip(waveguide_extraction_estimate, 0.0, 1.0)
        ),
        "critical_coupling_ratio_estimate": critical_coupling_ratio_estimate,
        "physical_gap_um": physical_gap_um,
        "gap_model": gap_model,
        "evanescent_decay_um": float(evanescent_decay_um),
        "calibration_uncertainty_fraction": 0.35,
    }


def _transition_catalog(
    params: Any,
    confinement: QDConfinement3DResult,
) -> list[dict[str, Any]]:
    transitions = list(confinement.transitions)
    axes = [
        np.asarray(axis, dtype=float)
        for axis in confinement.principal_axes
    ]
    chosen: list[QDEnvelopeTransition] = []
    for axis in axes:
        remaining = [
            transition
            for transition in transitions
            if transition not in chosen
        ]
        if not remaining:
            remaining = transitions
        selected = max(
            remaining,
            key=lambda transition: _axis_strength(transition, axis),
        )
        chosen.append(selected)

    irregularity = float(np.clip(getattr(params, "qd_irregularity", 0.08), 0.0, 1.0))
    aspect_ratio = float(
        getattr(params, "qd_confinement_z_nm", 4.0)
        / np.sqrt(
            max(
                float(getattr(params, "qd_confinement_x_nm", 18.0))
                * float(getattr(params, "qd_confinement_y_nm", 15.0)),
                1e-12,
            )
        )
    )
    out_of_plane_mixing_weight = float(
        np.clip(0.015 + 0.40 * aspect_ratio + 0.30 * irregularity, 0.0, 0.45)
    )
    dipoles = [_unit_complex(_transition_dipole(transition)) for transition in chosen]
    raw_strengths = np.array(
        [max(transition.oscillator_strength, 0.0) for transition in chosen],
        dtype=float,
    )
    in_plane_reference = max(float(np.max(raw_strengths[:2])), 1e-15)
    relative = np.clip(raw_strengths / in_plane_reference, 0.0, 1.0)
    relative[2] *= out_of_plane_mixing_weight**2

    bright_x = _catalog_entry(
        "bright_x",
        dipoles[0],
        float(relative[0]),
        chosen[0],
        "numerical envelope dipole; ideal Cartesian rule Delta n_x = +/-1",
    )
    bright_y = _catalog_entry(
        "bright_y",
        dipoles[1],
        float(relative[1]),
        chosen[1],
        "numerical envelope dipole; ideal Cartesian rule Delta n_y = +/-1",
    )
    z_mixed = _catalog_entry(
        "z_mixed",
        dipoles[2],
        float(relative[2]),
        chosen[2],
        "z-polarized envelope channel with an empirical out-of-plane mixing weight",
    )
    sigma_plus_dipole, sigma_minus_dipole = _circular_dipoles(
        dipoles[0],
        dipoles[1],
        axes[2],
    )
    circular_strength = float(0.5 * (relative[0] + relative[1]))
    sigma_plus = _catalog_entry(
        "sigma_plus",
        sigma_plus_dipole,
        circular_strength,
        None,
        "circular + surrogate from the two numerical in-plane envelope channels",
    )
    sigma_minus = _catalog_entry(
        "sigma_minus",
        sigma_minus_dipole,
        circular_strength,
        None,
        "circular - reciprocal surrogate of the in-plane envelope channels",
    )
    return [bright_x, bright_y, sigma_plus, sigma_minus, z_mixed]


def _catalog_entry(
    key: str,
    dipole: np.ndarray,
    relative_oscillator_strength: float,
    source_transition: QDEnvelopeTransition | None,
    rule: str,
) -> dict[str, Any]:
    return {
        "key": key,
        "label": TRANSITION_LABELS[key],
        "dipole_unit": tuple(complex(value) for value in _unit_complex(dipole)),
        "relative_oscillator_strength": float(
            np.clip(relative_oscillator_strength, 0.0, 1.0)
        ),
        "envelope_energy_mev": (
            float(source_transition.energy_mev)
            if source_transition is not None
            else None
        ),
        "envelope_state_index": (
            int(source_transition.state_index)
            if source_transition is not None
            else None
        ),
        "parity_expectation": (
            float(source_transition.parity_expectation)
            if source_transition is not None
            else None
        ),
        "selection_rule": rule,
    }


def _reciprocal_port_polarizations(
    params: Any,
    hybridization: float,
) -> dict[str, np.ndarray]:
    qd_x = float(getattr(params, "qd_x", 0.18))
    qd_y = float(getattr(params, "qd_y", 0.0))
    radial = np.array([qd_x, qd_y, 0.0], dtype=float)
    if np.linalg.norm(radial) <= 1e-12:
        radial = np.array([1.0, 0.0, 0.0])
    radial /= np.linalg.norm(radial)
    tangent = np.array([-radial[1], radial[0], 0.0])
    vertical = np.array([0.0, 0.0, 1.0])
    chirality = {
        "sidecoupled_unidirectional": 0.90,
        "through_cavity": 0.20,
        "tapered_collector": 0.72,
        "arc_coupler": 0.62,
        "evanescent_notch": 0.55,
    }.get(str(getattr(params, "interface_kind", "")), 0.35)
    chirality *= 0.30 + 0.70 * float(np.clip(hybridization, 0.0, 1.0))
    vertical_fraction = float(
        np.clip(
            0.12
            * float(getattr(params, "slab_thickness", 0.55))
            / max(float(getattr(params, "cavity_radius", 1.1)), 1e-12),
            0.02,
            0.25,
        )
    )
    plus = _unit_complex(
        radial + 1j * chirality * tangent + vertical_fraction * vertical
    )
    minus = _unit_complex(
        radial - 1j * chirality * tangent + vertical_fraction * vertical
    )
    return {"plus": plus, "minus": minus}


def _vacuum_rabi_screening_estimate_ghz(
    *,
    dipole_debye: float,
    frequency_ghz: float,
    refractive_index: float,
    mode_volume_um3: float,
    screening_strength: float,
) -> float:
    frequency_hz = max(float(frequency_ghz), 0.0) * 1e9
    angular_frequency = 2.0 * np.pi * frequency_hz
    volume_m3 = max(float(mode_volume_um3), 1e-18) * 1e-18
    electric_zero_point = np.sqrt(
        _HBAR
        * angular_frequency
        / (
            2.0
            * _EPSILON_0
            * max(float(refractive_index), 1e-12) ** 2
            * volume_m3
        )
    )
    dipole_coulomb_metre = max(float(dipole_debye), 0.0) * _DEBYE
    g_radians_per_second = (
        dipole_coulomb_metre
        * electric_zero_point
        * np.sqrt(max(float(screening_strength), 0.0))
        / _HBAR
    )
    return float(g_radians_per_second / (2.0 * np.pi * 1e9))


def _axis_strength(
    transition: QDEnvelopeTransition,
    axis: np.ndarray,
) -> float:
    dipole = _transition_dipole(transition)
    return float(
        transition.oscillator_strength
        * abs(np.vdot(axis, dipole)) ** 2
        / (np.vdot(dipole, dipole).real + 1e-15)
    )


def _transition_dipole(
    transition: QDEnvelopeTransition,
) -> np.ndarray:
    return np.asarray(transition.dipole_nm, dtype=np.complex128)


def _circular_dipoles(
    first: np.ndarray,
    second: np.ndarray,
    growth_axis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    u_axis = _unit_complex(first)
    second_orthogonal = second - u_axis * np.vdot(u_axis, second)
    if np.linalg.norm(second_orthogonal) <= 1e-12:
        second_orthogonal = np.cross(np.asarray(growth_axis, dtype=float), np.real(u_axis))
    v_axis = _unit_complex(second_orthogonal)
    handedness = float(
        np.dot(
            np.cross(np.real(u_axis), np.real(v_axis)),
            np.asarray(growth_axis, dtype=float),
        )
    )
    if handedness < 0.0:
        v_axis = -v_axis
    sigma_plus = _unit_complex(u_axis + 1j * v_axis)
    sigma_minus = _unit_complex(u_axis - 1j * v_axis)
    return sigma_plus, sigma_minus


def _polarization_overlap(
    dipole: np.ndarray,
    field_polarization: np.ndarray,
) -> float:
    dipole = _unit_complex(dipole)
    field_polarization = _unit_complex(field_polarization)
    return float(
        np.clip(
            abs(np.vdot(dipole, field_polarization)) ** 2,
            0.0,
            1.0,
        )
    )


def _unit_complex(vector: np.ndarray) -> np.ndarray:
    value = np.asarray(vector, dtype=np.complex128)
    norm = float(np.linalg.norm(value))
    if norm <= 1e-15:
        return np.array([1.0, 0.0, 0.0], dtype=np.complex128)
    return value / norm


def _inverse_q(value: float) -> float:
    if np.isinf(value):
        return 0.0
    return 1.0 / max(float(value), 1e-300)


def _interface_gap_proxy_um(
    params: Any,
    *,
    cavity_radius: float,
    guide_width: float,
) -> tuple[float, str]:
    interface_kind = str(getattr(params, "interface_kind", ""))
    if interface_kind == "sidecoupled_unidirectional":
        guide_y = abs(float(getattr(params, "guide_y", -1.28)))
        return (
            max(guide_y - cavity_radius - guide_width, 0.0),
            "straight_supergaussian_scale_separation",
        )
    if interface_kind == "through_cavity":
        return 0.0, "intersecting_through_guide"
    if interface_kind == "tapered_collector":
        representative_x = 0.55
        centerline = abs(
            -0.82 + 0.10 * np.tanh(1.8 * (representative_x - 0.15))
        )
        local_width = guide_width * (
            0.7 + 0.65 * max(representative_x + 0.4, 0.0)
        )
        return (
            max(centerline - cavity_radius - local_width, 0.0),
            "representative_taper_separation",
        )
    if interface_kind == "arc_coupler":
        return max(0.22 - 0.12, 0.0), "fixed_radial_arc_separation"
    if interface_kind == "evanescent_notch":
        return max(0.16 - 0.22, 0.0), "fixed_notch_separation"
    return 0.0, "unspecified_interface_reference"


def _q_from_inverse(value: float) -> float:
    return float("inf") if value <= 0.0 else float(1.0 / value)


def _serialize_envelope_transition(
    transition: QDEnvelopeTransition,
) -> dict[str, Any]:
    result = asdict(transition)
    result["dipole_nm"] = tuple(complex(value) for value in transition.dipole_nm)
    return result

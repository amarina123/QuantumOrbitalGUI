from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from cavity_pr_opt.benchmarks.coupled_cavity_volume import (
    CoupledCavityVolumeParams,
    solve_coupled_cavity_modes,
)
from cavity_pr_opt.benchmarks.qd_cavity_coupling import (
    analyze_qd_cavity_mode,
    calibrated_quality_factors,
)
from cavity_pr_opt.benchmarks.qd_confinement_3d import (
    QDConfinement3DParams,
    solve_qd_confinement_3d,
)
from adapters.coupled_cavity_3d_adapter import CoupledCavity3DAdapter


def _synthetic_mode_kwargs() -> dict[str, float]:
    return {
        "k_mode": 5.0,
        "cavity_fraction": 0.62,
        "guide_fraction": 0.20,
        "interface_fraction": 0.08,
        "device_fraction": 0.82,
        "hybridization": 0.80,
        "effective_volume_um3": 0.08,
        "qd_overlap": 0.90,
    }


def test_symmetric_confinement_recovers_cartesian_selection_rules_and_trk_sum():
    result = solve_qd_confinement_3d(
        QDConfinement3DParams(irregularity=0.0)
    )
    bright = [
        transition
        for transition in result.transitions
        if transition.oscillator_strength > 1e-8
    ]

    assert len(bright) == 3
    assert {transition.dominant_axis for transition in bright} == {"x", "y", "z"}
    assert all(transition.parity_expectation == pytest.approx(-1.0) for transition in bright)
    assert result.oscillator_sum_xyz == pytest.approx((1.0, 1.0, 1.0), abs=1e-8)
    assert result.orthogonality_error < 1e-12
    assert result.hamiltonian_residual < 1e-12


def test_irregularity_redistributes_but_does_not_create_oscillator_strength():
    ideal = solve_qd_confinement_3d(
        QDConfinement3DParams(irregularity=0.0)
    )
    irregular = solve_qd_confinement_3d(
        QDConfinement3DParams(irregularity=0.30)
    )
    ideal_weak = sum(
        transition.oscillator_strength
        for transition in ideal.transitions
        if transition.parity_expectation > 0.5
    )
    irregular_weak = sum(
        transition.oscillator_strength
        for transition in irregular.transitions
        if transition.parity_expectation > 0.5
    )

    assert ideal_weak < 1e-12
    assert irregular_weak > 1e-5
    assert irregular.oscillator_sum_xyz == pytest.approx(
        ideal.oscillator_sum_xyz,
        abs=5e-6,
    )


def test_calibrated_q_channels_close_and_follow_configured_loss_trends():
    base = CoupledCavityVolumeParams()
    arguments = _synthetic_mode_kwargs()
    arguments.pop("effective_volume_um3")
    arguments.pop("qd_overlap")
    report = calibrated_quality_factors(base, **arguments)
    inverse_sum = sum(
        1.0 / report[name]
        for name in (
            "q_radiation",
            "q_absorption",
            "q_scattering",
            "q_external",
        )
    )

    assert 1.0 / report["q_loaded"] == pytest.approx(inverse_sum, rel=1e-12)
    assert report["q_loaded"] < report["q_intrinsic"]
    assert report["q_loaded"] < report["q_external"]
    assert 0.0 <= report["waveguide_extraction_estimate"] <= 1.0

    rough = calibrated_quality_factors(
        replace(base, roughness_rms_nm=3.0),
        **arguments,
    )
    assert rough["q_scattering"] < report["q_scattering"]
    assert rough["q_loaded"] < report["q_loaded"]

    far_guide = calibrated_quality_factors(
        replace(base, guide_y=-1.55),
        **arguments,
    )
    assert far_guide["physical_gap_um"] > report["physical_gap_um"]
    assert far_guide["q_external"] > report["q_external"]


def test_reciprocal_circular_screening_prior_flips_directional_beta_estimates():
    confinement = solve_qd_confinement_3d(QDConfinement3DParams())
    plus_report = analyze_qd_cavity_mode(
        CoupledCavityVolumeParams(qd_transition="sigma_plus"),
        confinement,
        **_synthetic_mode_kwargs(),
    )
    plus = plus_report["selected_transition"]
    minus_report = analyze_qd_cavity_mode(
        CoupledCavityVolumeParams(qd_transition="sigma_minus"),
        confinement,
        **_synthetic_mode_kwargs(),
    )
    minus = minus_report["selected_transition"]

    assert plus_report["field_coupling_available"] is False
    for q_name in ("q_external", "q_loaded", "kappa_external_ghz"):
        assert plus_report["quality_factors"][q_name] == pytest.approx(
            minus_report["quality_factors"][q_name],
            rel=1e-12,
        )
    assert plus["directionality_prior"] == pytest.approx(
        -minus["directionality_prior"],
        abs=1e-12,
    )
    assert plus["beta_plus_estimate"] == pytest.approx(
        minus["beta_minus_estimate"],
        rel=1e-12,
    )
    assert plus["beta_minus_estimate"] == pytest.approx(
        minus["beta_plus_estimate"],
        rel=1e-12,
    )
    assert plus["beta_plus_estimate"] + plus["beta_minus_estimate"] <= 1.0
    assert -1.0 <= plus["directionality_prior"] <= 1.0


def test_detuning_reduces_screening_purcell_without_changing_g_estimate():
    confinement = solve_qd_confinement_3d(QDConfinement3DParams())
    resonant = analyze_qd_cavity_mode(
        CoupledCavityVolumeParams(qd_transition="sigma_plus", qd_detuning_ghz=0.0),
        confinement,
        **_synthetic_mode_kwargs(),
    )["selected_transition"]
    detuned = analyze_qd_cavity_mode(
        CoupledCavityVolumeParams(qd_transition="sigma_plus", qd_detuning_ghz=200.0),
        confinement,
        **_synthetic_mode_kwargs(),
    )["selected_transition"]

    assert detuned["g_estimate_ghz"] == pytest.approx(
        resonant["g_estimate_ghz"],
        rel=1e-12,
    )
    assert detuned["purcell_estimate"] < resonant["purcell_estimate"]
    assert (
        detuned["beta_waveguide_estimate"]
        < resonant["beta_waveguide_estimate"]
    )


def test_g_screening_estimate_scales_and_vanishes_with_zero_spatial_overlap():
    confinement = solve_qd_confinement_3d(QDConfinement3DParams())
    base = analyze_qd_cavity_mode(
        CoupledCavityVolumeParams(qd_transition="sigma_plus", qd_dipole_debye=20.0),
        confinement,
        **_synthetic_mode_kwargs(),
    )["selected_transition"]
    doubled = analyze_qd_cavity_mode(
        CoupledCavityVolumeParams(qd_transition="sigma_plus", qd_dipole_debye=40.0),
        confinement,
        **_synthetic_mode_kwargs(),
    )["selected_transition"]
    node_arguments = _synthetic_mode_kwargs()
    node_arguments["qd_overlap"] = 0.0
    node = analyze_qd_cavity_mode(
        CoupledCavityVolumeParams(qd_transition="sigma_plus"),
        confinement,
        **node_arguments,
    )["selected_transition"]

    assert doubled["g_estimate_ghz"] == pytest.approx(
        2.0 * base["g_estimate_ghz"],
        rel=1e-12,
    )
    assert node["g_estimate_ghz"] == pytest.approx(0.0, abs=1e-15)
    assert node["purcell_estimate"] == pytest.approx(0.0, abs=1e-15)
    assert node["intrinsically_allowed_surrogate"] is True
    assert node["screening_allowed"] is False
    assert "selection_strength" not in node
    assert "polarization_overlap" not in node


def test_coupled_mode_result_exposes_selection_and_calibrated_q_reports():
    result = solve_coupled_cavity_modes(
        CoupledCavityVolumeParams(grid_n=25, qd_transition="sigma_plus"),
        num_modes=2,
    )

    assert len(result.modes) == 2
    for mode in result.modes:
        selected = mode.selection_report["selected_transition"]
        quality = mode.quality_factors
        assert mode.effective_volume > 0.0
        assert quality["q_loaded"] > 0.0
        assert selected["g_estimate_ghz"] >= 0.0
        assert (
            0.0
            <= selected["beta_plus_estimate"]
            + selected["beta_minus_estimate"]
            <= 1.0
        )
        assert np.isfinite(mode.architecture_screening_score)


def test_adapter_tracks_modes_across_grid_and_qd_parameter_changes():
    adapter = CoupledCavity3DAdapter()
    first = adapter.solve(
        {
            "grid_n": 117,
            "qd_transition": "sigma_plus",
        },
        num_modes=3,
    )
    second = adapter.solve(
        {
            "grid_n": 121,
            "qd_transition": "sigma_minus",
        },
        num_modes=3,
    )

    assert len(first.modes) == len(second.modes) == 3
    assert all(
        mode.tracking_overlap is not None and mode.tracking_overlap > 0.90
        for mode in second.modes
    )

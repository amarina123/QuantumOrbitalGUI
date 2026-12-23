import numpy as np
import pytest

from cavity_pr_opt.benchmarks import (
    apply_gaussian_distinguishability,
    apply_gaussian_gram_distinguishability,
    apply_gaussian_loss,
    addressable_mesh_report,
    MachZehnderQDParams,
    beam_splitter_matrix,
    create_addressable_mesh_program,
    directional_coupler_matrix,
    fit_physical_configuration_to_target,
    fock_basis,
    fock_transition_probabilities,
    global_phase_aligned_unitary_residual,
    gaussian_pnr_probability,
    gaussian_probability_report,
    gaussian_threshold_probability,
    mzi_cell_matrix,
    multimode_pnr_condition,
    nearest_unitary,
    normalized_mode_gram_matrix,
    run_residual_convergence_study,
    source_state_comparison_rows,
    source_state_labels,
    source_state_spec,
    source_state_values,
    source_weighted_fock_cutoff_sweep,
    solve_mach_zehnder_qd,
)
from visualization.mach_zehnder_qd_widget import MachZehnderQDWidget, _InterferometerDiagram


def test_beam_splitter_is_unitary_across_reflectivities():
    identity = np.eye(2)
    for reflectivity in (0.0, 0.15, 0.5, 0.87, 1.0):
        matrix = beam_splitter_matrix(reflectivity)
        np.testing.assert_allclose(matrix.conj().T @ matrix, identity, atol=1e-12, rtol=0)


def test_measured_wave_packets_produce_pairwise_gram_distinguishability_channel():
    coordinate = np.linspace(0.0, 1.0, 1001)
    modes = np.vstack(
        (
            np.sqrt(2.0) * np.sin(np.pi * coordinate),
            np.sqrt(2.0) * np.sin(2.0 * np.pi * coordinate),
        )
    )
    gram = normalized_mode_gram_matrix(coordinate, modes)
    np.testing.assert_allclose(gram, np.eye(2), atol=1e-12, rtol=0)

    r = 0.35
    local = 0.5 * np.cosh(2.0 * r) * np.eye(2)
    cross = 0.5 * np.sinh(2.0 * r) * np.diag((1.0, -1.0))
    covariance = np.block([[local, cross], [cross, local]])
    distinguished = apply_gaussian_gram_distinguishability(covariance, gram)
    np.testing.assert_allclose(distinguished[:2, :2], local, atol=1e-12)
    np.testing.assert_allclose(distinguished[2:, 2:], local, atol=1e-12)
    np.testing.assert_allclose(distinguished[:2, 2:], 0.0, atol=1e-12)


def test_mzi_reports_supplied_spectral_temporal_gram_matrix():
    result = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            num_sources=2,
            source_state="squeezed_gaussian",
            photon_overlap_gram_matrix=((1.0, 0.25), (0.25, 1.0)),
            sampling_shots=32,
        )
    )
    channel = result.output_sampling_report["distinguishability_channel"]
    assert channel["gram_matrix_supplied"] is True
    assert channel["model"] == "measured spectral/temporal Gram attenuation"
    np.testing.assert_allclose(np.asarray(channel["gram_matrix"], dtype=complex), [[1, 0.25], [0.25, 1]])


def test_external_validation_status_does_not_overclaim_proxy_fields():
    result = solve_mach_zehnder_qd(MachZehnderQDParams(sampling_shots=32))
    status = result.external_validation_status
    assert status["classification"] == "reduced effective-mode/proxy model"
    assert status["quantitatively_validated"] is False
    assert status["open_boundary_fem_fdtd_reference_supplied"] is False


def test_addressable_mesh_preserves_unitarity_and_reports_control_constraints():
    for theta, phase in ((0.0, 0.0), (0.37, -0.8), (np.pi / 4.0, 1.2)):
        cell = mzi_cell_matrix(theta, phase)
        np.testing.assert_allclose(cell.conj().T @ cell, np.eye(2), atol=1e-12, rtol=0)

    independent = addressable_mesh_report(
        create_addressable_mesh_program(5, addressing="independent", phase_scale=0.7)
    )
    layer_shared = addressable_mesh_report(
        create_addressable_mesh_program(5, addressing="layer_shared", phase_scale=0.7)
    )
    global_shared = addressable_mesh_report(
        create_addressable_mesh_program(5, addressing="global_shared", phase_scale=0.7)
    )

    assert independent["reachable_rank"] == independent["required_su_rank"] == 24
    assert independent["locally_universal"]
    assert layer_shared["reachable_rank"] < 24
    assert global_shared["reachable_rank"] < layer_shared["reachable_rank"]
    assert max(
        independent["unitarity_residual"],
        layer_shared["unitarity_residual"],
        global_shared["unitarity_residual"],
    ) < 1e-12


def test_addressable_mesh_solver_retains_phase_packets_and_causal_feedforward():
    result = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            circuit_kind="addressable_mesh",
            mesh_addressing="independent",
            arm_phase=0.63,
            mesh_feedforward_enabled=True,
            mesh_feedforward_gain=0.22,
            source_emission_probability=1.0,
            source_multiphoton_fraction=0.25,
            sampling_shots=256,
            sampling_seed=99,
        )
    )

    assert result.transfer_matrix.shape == (5, 5)
    assert result.addressable_mesh_report["locally_universal"]
    assert result.addressable_mesh_report["settings"]
    assert result.output_sampling_report["feedforward_enabled"]
    assert result.output_sampling_report["feedback_phase_sequence"][0] == 0.0
    assert np.any(np.abs(result.output_sampling_report["feedback_phase_sequence"][1:]) > 0.0)
    assert result.output_sampling_report["branch_unitarity_residual"] < 1e-12
    assert result.output_sampling_report["branch_passivity_residual"] < 1e-12
    field_metadata = result.circuit_field.metadata
    assert field_metadata["field_kind"] == "addressable_mesh_n_rail_scalar_envelope"
    assert field_metadata["channel_paths"].shape[0] == result.params.num_sources
    cell_reports = field_metadata["addressable_cell_reports"]
    assert len(cell_reports) == result.addressable_mesh_report["cell_count"]
    assert len(cell_reports) > 0
    for cell in cell_reports:
        assert cell["physical_scattering_matrix"].shape == (2, 2)
        assert cell["geometry"]["guide_width"] > 0.0
        assert cell["geometry"]["coupling_gap"] > 0.0
        assert cell["path_length"] > 0.0
        assert cell["power_transmission"] <= 1.0 + 1e-12
        assert cell["maxwell_residual"] >= 0.0
        assert cell["boundary_residual"] >= 0.0
        assert cell["q_loaded"] > 0.0
    vector = field_metadata["vector_maxwell_report"]
    assert len(vector["cell_maxwell_residuals"]) == len(cell_reports)
    assert vector["maxwell_equation_residual"] >= vector["worst_cell_equation_residual"]
    q_report = field_metadata["begehr_robin_q_report"]
    assert q_report["cell_count"] == len(cell_reports)
    assert q_report["limiting_cell"] in range(1, len(cell_reports) + 1)
    np.testing.assert_allclose(
        result.addressable_mesh_report["physical_transfer_matrix"],
        result.transfer_matrix,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        result.transfer_matrix.conj().T @ result.transfer_matrix,
        np.eye(5),
        atol=1e-12,
    )


def test_addressable_cell_losses_form_a_passive_full_mesh_transfer():
    lossless = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            circuit_kind="addressable_mesh",
            sampling_shots=64,
            field_nx=120,
            field_ny=60,
            wigner_n=41,
            residual_convergence_enabled=False,
        )
    )
    lossy = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            circuit_kind="addressable_mesh",
            sampling_shots=64,
            field_nx=120,
            field_ny=60,
            wigner_n=41,
            residual_convergence_enabled=False,
            material_loss_db_per_length=0.08,
            coupler_insertion_loss_db=0.03,
            bend_loss_db=0.01,
            begehr_robin_loss_coupling=0.05,
        )
    )

    physical = lossy.addressable_mesh_report
    assert lossy.output_power < lossless.output_power
    assert lossy.circuit_loss > 0.0
    assert physical["physical_passivity_residual"] < 1e-12
    assert physical["physical_unitarity_residual"] > 0.0
    assert physical["ideal_unitarity_residual"] < 1e-12
    assert physical["minimum_cell_power_transmission"] < 1.0
    assert all(
        row["power_transmission"] < 1.0
        for row in lossy.circuit_field.metadata["addressable_cell_reports"]
    )


def test_gerry_knight_fock_map_suppresses_balanced_coincidence():
    matrix = beam_splitter_matrix(0.5)
    probabilities = fock_transition_probabilities(matrix, (1, 1))

    assert fock_basis(2, 2) == ((0, 2), (1, 1), (2, 0))
    assert abs(probabilities[(1, 1)]) < 1e-12
    assert abs(probabilities[(2, 0)] - 0.5) < 1e-12
    assert abs(probabilities[(0, 2)] - 0.5) < 1e-12


def test_global_phase_unitary_residual_and_geometry_fit_recover_target():
    target = beam_splitter_matrix(0.73)
    phase_shifted = np.exp(0.41j) * target
    assert global_phase_aligned_unitary_residual(phase_shifted, target) < 1e-12

    soft = 0.82 * target + 0.03 * np.ones((2, 2), dtype=np.complex128)
    projected = nearest_unitary(soft)
    np.testing.assert_allclose(projected.conj().T @ projected, np.eye(2), atol=1e-12, rtol=0)

    current = beam_splitter_matrix(0.12)

    def builder(updates):
        return beam_splitter_matrix(updates["reflectivity"])

    calibrated, report = fit_physical_configuration_to_target(
        {"reflectivity": 0.12},
        target,
        current,
        transfer_builder=builder,
        parameter_bounds={"reflectivity": (0.0, 1.0)},
        max_iterations=40,
    )
    assert report["attempted"] is True
    assert report["final_unitary_residual"] < report["initial_unitary_residual"]
    assert global_phase_aligned_unitary_residual(calibrated, target, normalized=True) < 1e-5


def test_closed_loop_fit_refreshes_physics_for_each_accepted_geometry_update():
    target_phase = 0.7

    def builder(updates):
        return np.diag([np.exp(1j * updates["phase"]), 1.0])

    refresh_calls = []

    def accepted_builder(updates):
        refresh_calls.append(dict(updates))
        transfer = builder(updates)
        defect = abs(updates["phase"] - target_phase)
        return {
            "transfer_matrix": transfer,
            "maxwell_report": {"maxwell_equation_residual": defect},
            "q_report": {"q_loaded": 120.0, "max_arc_defect": 0.002},
            "material_response": {"n_eff": 2.0 + updates["phase"]},
            "scattering_report": {"matrix": transfer},
            "geometry": {"phase": updates["phase"]},
        }

    current = builder({"phase": 0.0})
    target = builder({"phase": target_phase})
    study = run_residual_convergence_study(
        configuration={"phase": 0.0},
        transfer_matrix=current,
        source_state="single_excitation",
        source_amplitudes=np.array([1.0, 0.0]),
        one_body_matrix=np.diag([1.0, 0.0]),
        mean_photon_number=1.0,
        pnr_pattern=(),
        maxwell_report={"maxwell_equation_residual": 0.9},
        q_report={"q_loaded": 40.0, "max_arc_defect": 0.4},
        anti_classical_diagnostics={},
        target_unitary=target,
        fock_cutoffs=(1, 2),
        polyrobin_orders=(1,),
        transfer_builder=builder,
        accepted_update_builder=accepted_builder,
        geometry_parameter_bounds={"phase": (-np.pi, np.pi)},
        measured_scattering_matrix=target,
        fit_max_iterations=30,
        tolerance=1e-5,
    )

    assert refresh_calls
    assert study.geometry_fit["accepted_update_count"] == len(refresh_calls)
    assert study.geometry_fit["physics_recomputed_after_each_accept"] is True
    assert study.maxwell_residual < 1e-5
    assert study.boundary_residual == 0.002
    assert study.geometry_fit["final_material_response"]["n_eff"] > 2.6
    assert study.residual_families["physical"]["measured_scattering_residual"] < 1e-5


def test_source_state_registry_unifies_labels_and_capabilities():
    labels = source_state_labels()
    comparison_rows = source_state_comparison_rows()

    assert labels[0] == "Single-excitation array"
    assert len(comparison_rows) == len(source_state_values())
    assert comparison_rows[-1]["value"] == "heralded_gkp"
    assert "codeword" in comparison_rows[-1]["heralding"]
    assert source_state_spec("Heralded GKP array").value == "heralded_gkp"
    assert source_state_spec("heralded_gkp").gkp is True
    assert source_state_spec("Amplitude-squeezed array").uses_squeeze_db is True
    assert source_state_spec("Coherent array").uses_mean_photons is True
    assert source_state_spec("Squeezed Gaussian array").uses_squeeze_r is True


def test_qd_array_mzi_conserves_collected_power_and_returns_fringe():
    result = solve_mach_zehnder_qd(MachZehnderQDParams())

    assert result.source_modes.shape == (5, 5)
    assert result.collection_matrix.shape == (5, 5)
    assert result.transfer_matrix.shape == (5, 5)
    assert result.phase_scan_port_probabilities.shape == (5, 241)
    np.testing.assert_allclose(
        result.transfer_matrix.conj().T @ result.transfer_matrix,
        np.eye(5),
        atol=1e-12, rtol=0,
    )
    physical = result.integrated_directional_mesh_report
    assert physical["genuine_n_rail"] is True
    assert physical["num_modes"] == 5
    assert physical["layer_count"] == 5
    assert physical["directional_coupler_count"] == 10
    assert result.collected_power <= result.source_power + 1e-12
    assert abs(result.output_power - result.collected_power) < 1e-12
    assert result.network_conservation_error < 1e-12
    assert result.selected_port_visibility > 0.75


def test_anti_classical_report_tracks_residual_from_classical_mzi():
    result = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            source_state="single_excitation",
            anti_classical_max_photons=3,
        )
    )
    report = result.anti_classical_diagnostics
    residuals = report["classical_residuals"]
    two_photon = report["two_photon"]

    assert report["module"] == "anti_classical_fock_mzi"
    assert "Gerry-Knight" in report["convention"]
    assert report["basis_by_total_photons"][3]
    assert residuals["max_abs_probability_residual"] < 1e-12
    assert residuals["l2_probability_residual"] < 1e-12
    assert -1.0 <= two_photon["hom_visibility"] <= 1.0
    assert len(two_photon["partial_distinguishability_sweep"]) == 5
    assert two_photon["partial_distinguishability_sweep"][0][
        "coincidence_probability"
    ] == two_photon["distinguishable_coincidence_probability"]
    assert two_photon["partial_distinguishability_sweep"][-1][
        "coincidence_probability"
    ] == two_photon["quantum_coincidence_probability"]
    hom_reference = two_photon["balanced_hom_reference"]
    assert hom_reference is not None
    assert hom_reference["coincidence_probability"] < 1e-12
    assert abs(hom_reference["output_probabilities"][(2, 0)] - 0.5) < 1e-12
    assert abs(hom_reference["output_probabilities"][(0, 2)] - 0.5) < 1e-12
    first_coupler = two_photon["first_coupler_hom"]
    assert first_coupler is not None
    assert first_coupler["coincidence_probability"] < 1e-12
    assert abs(first_coupler["output_probabilities"][(2, 0)] - 0.5) < 1e-12
    assert abs(first_coupler["output_probabilities"][(0, 2)] - 0.5) < 1e-12
    assert abs(first_coupler["mean_top_photons"] - 1.0) < 1e-12
    assert abs(first_coupler["mean_bottom_photons"] - 1.0) < 1e-12
    assert first_coupler["sympy_parity"]["passes"]
    assert first_coupler["sympy_parity"]["max_amplitude_residual"] < 1e-12


def test_randomized_source_sampling_is_reproducible_and_pnr_resolved():
    params = MachZehnderQDParams(
        source_sampling_mode="random_eigenmode",
        sampling_shots=640,
        sampling_seed=1234,
        source_emission_probability=0.82,
        source_multiphoton_fraction=0.18,
    )
    first = solve_mach_zehnder_qd(params).output_sampling_report
    second = solve_mach_zehnder_qd(params).output_sampling_report

    assert first["occupation_counts"] == second["occupation_counts"]
    assert sum(first["occupation_counts"].values()) == params.sampling_shots
    assert np.count_nonzero(first["sampled_mode_counts"]) > 1
    assert all(sum(occupation) <= 2 for occupation in first["occupation_counts"])
    assert np.all(np.isfinite(first["port_standard_errors"]))
    assert np.all(np.isfinite(first["port_clt_z_scores"]))
    assert "complex source amplitudes" in first["phase_treatment"]


def test_random_relative_phase_sampling_changes_output_statistics_with_seed():
    first = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            source_sampling_mode="random_relative_phase",
            sampling_shots=512,
            sampling_seed=7,
        )
    ).output_sampling_report
    second = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            source_sampling_mode="random_relative_phase",
            sampling_shots=512,
            sampling_seed=8,
        )
    ).output_sampling_report

    assert first["occupation_counts"] != second["occupation_counts"]
    assert not np.array_equal(first["port_mean_counts"], second["port_mean_counts"])


@pytest.mark.parametrize("source_state", source_state_values())
def test_every_source_state_supports_simultaneous_source_modes(source_state):
    params = MachZehnderQDParams(
        num_sources=4,
        circuit_kind="multimode_identity",
        source_state=source_state,
        source_sampling_mode="simultaneous_modes",
        source_mode_indices=(0, 2),
        source_phase_step=0.37,
        sampling_shots=64,
        gaussian_sampling_cutoff=3,
        wigner_n=41,
    )
    result = solve_mach_zehnder_qd(params)
    report = result.output_sampling_report

    assert report["active_source_mode_indices"] == (0, 2)
    assert report["sampling_mode"] == "simultaneous_modes"
    assert np.all(np.isfinite(result.source_amplitudes))
    assert np.all(np.isfinite(result.port_probabilities))
    assert np.count_nonzero(report["sampled_mode_counts"]) == 2
    assert not np.allclose(result.source_amplitudes, result.source_modes[:, 0])
    assert not np.allclose(result.source_amplitudes, result.source_modes[:, 2])
    if source_state in {
        "squeezed_gaussian",
        "amplitude_squeezed_array",
        "heralded_gkp",
    }:
        assert result.input_covariance.shape == (8, 8)
        assert result.gaussian_covariance_derivation[
            "active_source_mode_indices"
        ] == (0, 2)


@pytest.mark.parametrize("source_state", source_state_values())
def test_every_source_state_propagates_on_genuine_integrated_rails(source_state):
    result = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            num_sources=3,
            circuit_kind="integrated_directional_coupler",
            source_state=source_state,
            source_sampling_mode="simultaneous_modes",
            source_mode_indices=(0, 2),
            sampling_shots=32,
            gaussian_sampling_cutoff=2,
            residual_convergence_enabled=False,
            field_nx=100,
            field_ny=50,
            wigner_n=41,
        )
    )

    assert result.collection_matrix.shape == (3, 3)
    assert result.input_amplitudes.shape == (3,)
    assert result.transfer_matrix.shape == (3, 3)
    assert result.output_amplitudes.shape == (3,)
    assert result.port_probabilities.shape == (3,)
    assert result.phase_scan_port_probabilities.shape == (3, 241)
    assert result.circuit_field.metadata["channel_paths"].shape == (
        3,
        result.circuit_field.grid.x.size,
    )
    assert result.circuit_field.grid.x.size >= 100
    assert result.integrated_directional_mesh_report["genuine_n_rail"] is True
    if source_state in {
        "squeezed_gaussian",
        "amplitude_squeezed_array",
        "heralded_gkp",
    }:
        assert result.input_covariance.shape == (6, 6)
        assert result.output_covariance.shape == (6, 6)


def test_integrated_phase_shifter_geometry_is_invariant_across_source_states():
    reference_columns = None
    reference_centers = None
    reference_mask = None
    for source_state in source_state_values():
        result = solve_mach_zehnder_qd(
            MachZehnderQDParams(
                num_sources=3,
                circuit_kind="integrated_directional_coupler",
                source_state=source_state,
                sampling_shots=32,
                gaussian_sampling_cutoff=2,
                residual_convergence_enabled=False,
                field_nx=80,
                field_ny=50,
                wigner_n=41,
            )
        )
        metadata = result.circuit_field.metadata
        columns = tuple(metadata["phase_columns"])
        centers = tuple(metadata["phase_shifter_centers"])
        mask = np.asarray(metadata["phase_shifter_mask"], dtype=bool)

        assert np.any(mask)
        assert np.max(np.sum(mask, axis=0)) < mask.shape[0]
        assert metadata["phase_shifter_layout"] == "four_per_mzi_two_per_side"
        assert len(centers) == 2 * result.params.num_sources * (result.params.num_sources - 1)
        assert len(metadata["phase_shifter_elements"]) == len(centers)
        assert {element["arm"] for element in metadata["phase_shifter_elements"]} == {
            "upper",
            "lower",
        }
        assert {element["side"] for element in metadata["phase_shifter_elements"]} == {
            "input",
            "output",
        }
        assert np.ptp(centers) > 0.2
        if reference_mask is None:
            reference_columns = columns
            reference_centers = centers
            reference_mask = mask
        else:
            assert columns == reference_columns
            assert centers == reference_centers
            np.testing.assert_array_equal(mask, reference_mask)


def test_every_source_state_has_a_moving_wave_packet_envelope():
    coordinate = np.linspace(0.0, 12.0, 241)
    for source_state in source_state_values():
        early = MachZehnderQDWidget._traveling_packet_envelope(
            coordinate,
            0.25 * np.pi,
            source_state,
        )
        late = MachZehnderQDWidget._traveling_packet_envelope(
            coordinate,
            1.25 * np.pi,
            source_state,
        )
        assert early.shape == coordinate.shape
        assert np.all(early > 0.0)
        assert np.max(early) <= 1.0 + 1e-12
        assert np.argmax(late) > np.argmax(early)


def test_residual_convergence_study_converges_source_weighted_fock_for_every_source():
    for source_state in source_state_values():
        result = solve_mach_zehnder_qd(
            MachZehnderQDParams(
                source_state=source_state,
                convergence_fock_cutoff_max=8,
                convergence_poly_order_max=5,
                field_nx=100,
                field_ny=50,
                wigner_n=41,
            )
        )
        study = result.residual_convergence_study
        fock_sweep = study.fock_cutoff_sweep
        poly_sweep = study.polyrobin_order_sweep

        assert {
            "configuration",
            "target_unitary",
            "target_probabilities",
            "fock_cutoff_sweep",
            "polyrobin_order_sweep",
            "maxwell_residual",
            "boundary_residual",
            "fock_residual",
            "recommended_next_parameter",
        } <= set(study.as_dict())
        assert study.configuration["source_state"] == source_state
        assert study.target_unitary.shape == result.transfer_matrix.shape
        assert abs(np.sum(study.target_probabilities) - 1.0) < 1e-12
        assert fock_sweep[-1]["fock_residual"] <= fock_sweep[0]["fock_residual"] + 1e-12
        assert study.fock_residual < 1e-10
        assert poly_sweep[-1]["profile_convergence_residual"] < 1e-12
        assert poly_sweep[-1]["boundary_condition_satisfied"] is True
        assert poly_sweep[-1]["refinement_required"] is False
        assert poly_sweep[-1]["boundary_residual"] < poly_sweep[-1]["regularization_floor"]
        assert poly_sweep[-1]["classification"] == (
            "boundary_satisfied_regularization_floor"
        )
        assert "order_to_order_profile_delta" in poly_sweep[-1]
        assert study.anti_classical_observables["excluded_from_convergence_objective"] is True
        assert result.anti_classical_diagnostics["source_weighted_convergence"][
            "fock_residual"
        ] == study.fock_residual

    assert result.residual_convergence_study.fock_cutoff_sweep[-1][
        "truncation_tail"
    ] > 0.0


def test_full_hafnian_pnr_distance_detects_equal_mean_port_states():
    squeeze_r = 0.55
    input_covariance = 0.25 * np.diag(
        [
            np.exp(-2.0 * squeeze_r),
            np.exp(2.0 * squeeze_r),
            np.exp(2.0 * squeeze_r),
            np.exp(-2.0 * squeeze_r),
        ]
    )
    balanced = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)
    sweep, _, source_model = source_weighted_fock_cutoff_sweep(
        transfer_matrix=np.eye(2, dtype=np.complex128),
        target_unitary=balanced,
        target_probabilities=None,
        source_state="amplitude_squeezed_array",
        source_amplitudes=np.ones(2, dtype=np.complex128),
        one_body_matrix=np.sinh(squeeze_r) ** 2 * np.eye(2),
        mean_photon_number=2.0 * np.sinh(squeeze_r) ** 2,
        pnr_pattern=(),
        cutoffs=(2, 4),
        tolerance=1e-8,
        input_covariance=input_covariance,
    )
    final = sweep[-1]

    assert final["mean_port_residual_legacy"] < 1e-12
    assert final["total_variation_distance"] > 0.2
    assert final["classical_fidelity"] < 0.7
    assert final["hellinger_distance"] > 0.0
    assert final["diagonal_density_matrix_trace_distance"] == pytest.approx(
        final["total_variation_distance"]
    )
    assert final["probability_backend"] == "exact_repeated_hafnian_multimode_pnr"
    assert source_model["full_distribution_comparison"] is True


def test_single_excitation_output_can_have_negative_wigner_core():
    result = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            num_sources=2,
            source_state="single_excitation",
            selected_output_port=1,
            arm_phase=-np.pi / 2.0,
        )
    )

    center = result.wigner[result.params.wigner_n // 2, result.params.wigner_n // 2]
    assert result.port_probabilities[1] > 0.5
    assert center < 0.0
    assert result.wigner_min < 0.0
    assert result.wigner_negativity > 0.0


def test_coherent_output_wigner_is_positive_and_normalized():
    result = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            source_state="coherent",
            mean_photon_number=0.8,
        )
    )
    spacing = result.alpha_real[1] - result.alpha_real[0]
    integral = np.sum(result.wigner) * spacing**2

    assert result.wigner_min >= 0.0
    assert result.wigner_negativity == 0.0
    assert abs(integral - 1.0) < 2e-3


def test_bright_coherent_output_expands_wigner_domain():
    result = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            source_state="coherent",
            mean_photon_number=10.0,
            selected_output_port=1,
        )
    )
    spacing = result.alpha_real[1] - result.alpha_real[0]
    integral = np.sum(result.wigner) * spacing**2

    assert result.alpha_real[-1] > result.params.wigner_extent
    assert result.alpha_real[-1] >= abs(result.detector_amplitude) + 2.0 - 1e-12
    assert abs(integral - 1.0) < 3e-3


def test_directional_coupler_reflectivity_comes_from_coupling_length():
    coupling = 0.63
    length = 1.35
    matrix = directional_coupler_matrix(coupling, length)

    np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(2), atol=1e-12, rtol=0)
    assert abs(abs(matrix[1, 0]) ** 2 - np.sin(coupling * length) ** 2) < 1e-12


def test_integrated_mzi_returns_geometry_backed_complex_field():
    result = solve_mach_zehnder_qd(MachZehnderQDParams())
    field = result.circuit_field

    assert field.psi.shape == (120, 360)
    assert np.iscomplexobj(field.psi)
    assert field.metadata["guide_mask"].shape == field.psi.shape
    assert np.any(field.metadata["coupler_mask"])
    assert np.any(field.metadata["phase_shifter_mask"])
    assert field.metadata["channel_paths"].shape == (5, 360)
    np.testing.assert_allclose(
        field.metadata["effective_reflectivities"],
        [0.5, 0.5],
        atol=1e-12,
    )
    assert field.metadata["vector_field_kind"] == (
        "integrated_directional_mesh_cellwise_te_vector_field"
    )
    assert field.metadata["electric_field"].shape == field.psi.shape + (3,)
    assert field.metadata["magnetic_h"].shape == field.psi.shape + (3,)
    assert field.metadata["poynting"].shape == field.psi.shape + (3,)
    maxwell = field.metadata["vector_maxwell_report"]
    assert maxwell["faraday_curl_residual"] < 1e-12
    assert maxwell["ampere_helmholtz_residual"] >= 0.0
    assert maxwell["interface_continuity_residual"] >= 0.0
    assert maxwell["maxwell_equation_residual"] == maxwell["maxwell_residual_proxy"]
    assert maxwell["grid_convergence_sweep"][-1][
        "discretization_convergence_residual"
    ] < 1e-12
    assert field.metadata["waveguide_mode_report"]["solver"] == (
        "integrated_directional_mesh_effective_index_cell_solver"
    )
    assert field.metadata["loss_dispersion_report"]["n_eff"] > result.params.waveguide_cladding_index
    scattering = field.metadata["component_scattering"]
    assert scattering["kind"] == "embedded_directional_coupler_cells"
    assert len(scattering["cells"]) == 10
    assert all(np.asarray(row["matrix"]).shape == (2, 2) for row in scattering["cells"])


def test_integrated_field_uses_fabrication_phase_and_physical_loss_metadata():
    result = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            fabrication_width_bias=0.02,
            fabrication_gap_bias=-0.01,
            fabrication_coupling_scale=0.95,
            thermo_optic_coeff=1.8e-4,
            phase_shifter_temperature_delta=12.0,
            phase_shifter_length=1.4,
            material_loss_db_per_length=0.2,
            sidewall_loss_db_per_length_per_width=0.01,
            coupler_insertion_loss_db=0.05,
            bend_loss_db=0.02,
            crossing_loss_db=0.01,
            crossing_count=2,
        )
    )
    meta = result.circuit_field.metadata

    assert abs(meta["fabrication_geometry"]["guide_width"] - (result.params.guide_width + 0.02)) < 1e-12
    assert abs(meta["fabrication_geometry"]["coupling_gap"] - (result.params.coupling_gap - 0.01)) < 1e-12
    assert meta["phase_shifter_response"]["phase_shift"] > 0.0
    assert meta["loss_dispersion_report"]["loss_db_per_length"] > 0.0
    assert meta["component_scattering"]["crossing_count"] == 2
    assert result.circuit_loss > 0.0


def test_integrated_mzi_computes_begehr_robin_q_calibration():
    result = solve_mach_zehnder_qd(MachZehnderQDParams())
    q_report = result.circuit_field.metadata["begehr_robin_q_report"]

    assert q_report["enabled"] is True
    assert q_report["kernel"] == "per_cell_begehr_polyharmonic_robin"
    assert q_report["boundary_condition"] == (
        "segmented_cellwise_analytic_arc_polyharmonic_robin"
    )
    assert q_report["q_loaded"] > 0.0
    assert q_report["q_intrinsic"] > 0.0
    assert q_report["q_external"] > 0.0
    assert q_report["max_arc_defect"] >= 0.0
    assert q_report["cell_count"] == 10
    assert q_report["arm_q_loaded"] > 0.0
    assert "Q_cell" in q_report["formula"]
    piecewise = q_report["piecewise_polyrobin_report"]
    assert piecewise["model"] == "piecewise_continuous_polyrobin_convolution"
    assert piecewise["segment_count"] >= 5
    assert piecewise["adaptive_quadrature_points"] > piecewise["segment_count"]
    assert piecewise["boundary_residual"] >= 0.0
    assert piecewise["jump_penalty"] < 1e-10
    assert q_report["polyrobin_power_loss_proxy"] >= 0.0


def test_begehr_robin_q_loss_coupling_can_enter_mzi_loss_budget():
    uncoupled = solve_mach_zehnder_qd(
        MachZehnderQDParams(begehr_robin_loss_coupling=0.0)
    )
    coupled = solve_mach_zehnder_qd(
        MachZehnderQDParams(begehr_robin_loss_coupling=0.4)
    )

    assert coupled.output_power < uncoupled.output_power
    assert coupled.circuit_loss > uncoupled.circuit_loss
    assert coupled.circuit_field.metadata["begehr_robin_q_report"]["loss_neper_per_length"] > 0.0


def test_integrated_propagation_loss_reduces_output_and_closes_power_balance():
    lossless = solve_mach_zehnder_qd(MachZehnderQDParams(propagation_loss=0.0))
    lossy = solve_mach_zehnder_qd(MachZehnderQDParams(propagation_loss=0.18))

    assert lossy.output_power < lossless.output_power
    assert lossy.circuit_loss > 0.0
    assert lossy.network_conservation_error < 1e-12


def test_squeezed_gaussian_detector_wigner_is_positive_and_normalized():
    result = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            source_state="squeezed_gaussian",
            squeeze_parameter=0.9,
            detector_efficiency=0.82,
        )
    )
    spacing = result.alpha_real[1] - result.alpha_real[0]
    integral = np.sum(result.wigner) * spacing**2

    assert result.output_covariance.shape == (10, 10)
    assert result.detector_covariance.shape == (2, 2)
    assert np.linalg.det(result.detector_covariance) >= 1.0 / 16.0 - 1e-12
    assert result.wigner_min >= 0.0
    assert result.wigner_negativity == 0.0
    assert abs(integral - 1.0) < 3e-3


def test_amplitude_squeezed_array_uses_multimode_covariance():
    result = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            circuit_kind="multimode_identity",
            num_sources=4,
            source_state="amplitude_squeezed_array",
            amplitude_squeeze_db=10.0,
            secondary_squeeze_db=8.0,
        )
    )
    spacing = result.alpha_real[1] - result.alpha_real[0]
    integral = np.sum(result.wigner) * spacing**2

    assert result.output_covariance.shape == (8, 8)
    assert result.phase_scan_port_probabilities.shape == (4, 241)
    assert result.wigner_min >= 0.0
    assert result.wigner_negativity == 0.0
    assert abs(integral - 1.0) < 3e-3
    squeeze_profile = np.array(
        result.gaussian_covariance_derivation["source_squeeze_profile"]
    )
    expected_adjacency = (
        result.transfer_matrix
        @ np.diag(np.tanh(squeeze_profile))
        @ result.transfer_matrix.T
    )
    np.testing.assert_allclose(result.gbs_adjacency_matrix, expected_adjacency, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        result.gbs_adjacency_matrix,
        result.gbs_adjacency_matrix.T,
        atol=1e-12, rtol=0,
    )


def test_gbs_tractability_report_tracks_resource_size():
    reference = solve_mach_zehnder_qd(MachZehnderQDParams(source_state="single_excitation"))
    modest = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            circuit_kind="multimode_identity",
            num_sources=4,
            source_state="amplitude_squeezed_array",
            amplitude_squeeze_db=4.0,
            secondary_squeeze_db=3.0,
        )
    )
    brighter = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            circuit_kind="multimode_identity",
            num_sources=8,
            source_state="amplitude_squeezed_array",
            amplitude_squeeze_db=12.0,
            secondary_squeeze_db=10.0,
        )
    )

    assert reference.gbs_tractability["class"] == "not_gbs_resource"
    assert modest.gbs_tractability["resource"] == "gaussian_boson_sampling"
    assert modest.gbs_tractability["covariance_tracking"] is True
    assert modest.gbs_tractability["mode_count"] == 4
    assert modest.gbs_tractability["photon_cutoff"] >= 1
    assert modest.gbs_tractability["exact_subspace_dimension"] >= 1
    assert 0.0 <= modest.gbs_tractability["collision_risk"] <= 1.0
    assert brighter.gbs_tractability["detected_mean_photons"] > modest.gbs_tractability[
        "detected_mean_photons"
    ]
    assert brighter.gbs_tractability["log10_exact_subspace_dimension"] > modest.gbs_tractability[
        "log10_exact_subspace_dimension"
    ]


def test_hafnian_and_torontonian_match_single_mode_squeezed_vacuum():
    squeeze_r = 0.71
    covariance = 0.25 * np.diag(
        [np.exp(-2.0 * squeeze_r), np.exp(2.0 * squeeze_r)]
    )
    expected_vacuum = 1.0 / np.cosh(squeeze_r)
    expected_two = 0.5 * np.tanh(squeeze_r) ** 2 / np.cosh(squeeze_r)

    assert abs(gaussian_pnr_probability(covariance, (0,)) - expected_vacuum) < 1e-12
    assert abs(gaussian_pnr_probability(covariance, (1,))) < 1e-12
    assert abs(gaussian_pnr_probability(covariance, (2,)) - expected_two) < 1e-12
    assert abs(
        gaussian_threshold_probability(covariance, (1,)) - (1.0 - expected_vacuum)
    ) < 1e-12


def test_exact_two_mode_pnr_conditioning_recovers_pair_correlation():
    squeeze_r = 0.56
    cosine = np.cosh(2.0 * squeeze_r)
    sine = np.sinh(2.0 * squeeze_r)
    covariance = 0.25 * np.array(
        [
            [cosine, 0.0, sine, 0.0],
            [0.0, cosine, 0.0, -sine],
            [sine, 0.0, cosine, 0.0],
            [0.0, -sine, 0.0, cosine],
        ]
    )
    expected_pair = np.tanh(squeeze_r) ** 2 / np.cosh(squeeze_r) ** 2

    assert abs(gaussian_pnr_probability(covariance, (1, 1)) - expected_pair) < 1e-12
    assert gaussian_pnr_probability(covariance, (1, 0)) < 1e-12
    conditioned = multimode_pnr_condition(
        covariance,
        herald_modes=(1,),
        herald_pattern=(1,),
        target_modes=(0,),
        target_total_cutoff=3,
    )
    assert abs(conditioned["herald_probability"] - expected_pair) < 1e-12
    assert abs(conditioned["conditional_probabilities"][(1,)] - 1.0) < 1e-12
    assert abs(conditioned["captured_conditional_probability"] - 1.0) < 1e-12


def test_loss_and_distinguishability_channels_are_explicit_and_normalized():
    squeeze_r = 0.48
    cosine = np.cosh(2.0 * squeeze_r)
    sine = np.sinh(2.0 * squeeze_r)
    covariance = 0.25 * np.array(
        [
            [cosine, 0.0, sine, 0.0],
            [0.0, cosine, 0.0, -sine],
            [sine, 0.0, cosine, 0.0],
            [0.0, -sine, 0.0, cosine],
        ]
    )
    vacuum = apply_gaussian_loss(covariance, 0.0)
    np.testing.assert_allclose(vacuum, 0.25 * np.eye(4), atol=1e-12)

    distinguishable = apply_gaussian_distinguishability(covariance, 0.0)
    np.testing.assert_allclose(distinguishable[:2, :2], covariance[:2, :2], atol=1e-12)
    np.testing.assert_allclose(distinguishable[2:, 2:], covariance[2:, 2:], atol=1e-12)
    np.testing.assert_allclose(distinguishable[:2, 2:], 0.0, atol=1e-12)

    report = gaussian_probability_report(
        apply_gaussian_loss(covariance, (0.73, 0.61)),
        total_cutoff=6,
    )
    assert report["backend"] == "thewalrus_hafnian_torontonian"
    assert 0.0 < report["pnr_captured_probability"] <= 1.0
    assert abs(report["threshold_probability_sum"] - 1.0) < 1e-10


def test_array_squeezed_solver_samples_exact_multimode_gaussian_distribution():
    params = MachZehnderQDParams(
        circuit_kind="multimode_identity",
        num_sources=4,
        source_state="amplitude_squeezed_array",
        amplitude_squeeze_db=5.0,
        secondary_squeeze_db=3.0,
        gaussian_sampling_cutoff=5,
        sampling_shots=128,
        sampling_seed=908,
        residual_convergence_enabled=False,
        field_nx=80,
        field_ny=50,
        wigner_n=41,
    )
    first = solve_mach_zehnder_qd(params)
    second = solve_mach_zehnder_qd(params)
    sampling = first.output_sampling_report

    assert sampling["gaussian_probability_backend"] == "thewalrus_hafnian_torontonian"
    assert "effective supermode" not in sampling["photon_number_model"]
    assert sampling["occupation_counts"] == second.output_sampling_report["occupation_counts"]
    assert (
        sum(sampling["occupation_counts"].values())
        + sampling["omitted_outcome_count"]
        == params.sampling_shots
    )
    assert sampling["captured_shots"] == sum(sampling["occupation_counts"].values())
    assert 0.0 < sampling["pnr_captured_probability"] <= 1.0
    assert abs(sampling["threshold_probability_sum"] - 1.0) < 1e-10
    assert first.detected_output_covariance.shape == first.output_covariance.shape
    assert first.gbs_tractability["probability_backend"] == sampling[
        "gaussian_probability_backend"
    ]


def test_gaussian_sampling_tracks_omitted_shots_as_a_distinct_outcome():
    result = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            circuit_kind="multimode_identity",
            num_sources=3,
            source_state="amplitude_squeezed_array",
            amplitude_squeeze_db=10.0,
            secondary_squeeze_db=8.0,
            gaussian_sampling_cutoff=1,
            sampling_shots=512,
            sampling_seed=144,
            residual_convergence_enabled=False,
            field_nx=80,
            field_ny=50,
            wigner_n=41,
        )
    )
    sampling = result.output_sampling_report

    assert sampling["pnr_omitted_probability"] > 0.1
    assert sampling["omitted_outcome_count"] > 0
    assert sampling["captured_shots"] + sampling["omitted_outcome_count"] == 512
    assert sum(sampling["occupation_probabilities"].values()) < 1.0
    assert sum(sampling["occupation_conditional_probabilities"].values()) == pytest.approx(1.0)
    omitted_rows = sampling["shot_occupations"][~sampling["shot_captured_mask"]]
    assert np.all(omitted_rows == -1)


def test_threshold_budget_uses_captured_pnr_lower_bound_instead_of_empty_result():
    squeeze_r = 0.42
    covariance = 0.25 * np.diag(
        [np.exp(-2.0 * squeeze_r), np.exp(2.0 * squeeze_r)] * 3
    )
    report = gaussian_probability_report(
        covariance,
        total_cutoff=4,
        max_threshold_patterns=2,
    )

    assert report["threshold_status"] == "captured_pnr_lower_bound"
    assert report["threshold_exact"] is False
    assert report["threshold_probabilities"]
    assert report["threshold_probability_sum"] == pytest.approx(
        report["pnr_captured_probability"]
    )
    assert report["threshold_unresolved_probability_upper_bound"] == pytest.approx(
        report["pnr_omitted_probability"]
    )
    assert report["threshold_normalization_error"] is None


def test_zero_detector_efficiency_yields_vacuum_exact_gaussian_counts():
    result = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            circuit_kind="multimode_identity",
            num_sources=3,
            source_state="amplitude_squeezed_array",
            detector_efficiency=0.0,
            gaussian_sampling_cutoff=4,
            sampling_shots=64,
            residual_convergence_enabled=False,
            field_nx=80,
            field_ny=50,
            wigner_n=41,
        )
    )
    vacuum = (0, 0, 0)
    sampling = result.output_sampling_report
    assert sampling["occupation_counts"] == {vacuum: result.params.sampling_shots}
    assert abs(sampling["exact_pnr_probabilities"][vacuum] - 1.0) < 1e-12
    assert abs(sampling["threshold_probabilities"][vacuum] - 1.0) < 1e-12


def test_density_matrix_formalism_is_defined_for_all_source_states():
    for source_state in source_state_values():
        params = MachZehnderQDParams(
            circuit_kind="multimode_identity",
            num_sources=4,
            source_state=source_state,
            selected_output_port=1,
            mean_photon_number=0.8,
            squeeze_parameter=0.7,
            amplitude_squeeze_db=7.0,
            secondary_squeeze_db=5.0,
        )
        result = solve_mach_zehnder_qd(params)
        density = result.density_matrix_formalism

        assert density["state"] == source_state
        assert density["representation"]
        assert density["trace"] == np.float64(1.0) or abs(density["trace"] - 1.0) < 1e-12
        assert 0.0 <= density["purity"] <= 1.0 + 1e-12
        assert density["selected_operator"]
        if source_state == "coherent":
            matrix = density["selected_density_matrix"]
            np.testing.assert_allclose(matrix, matrix.conj().T, atol=1e-12)
            assert abs(np.trace(matrix) - 1.0) < 1e-12
            assert density["representation"] == "truncated_fock_density_matrix"
        elif source_state_spec(source_state).single_excitation:
            np.testing.assert_allclose(
                density["selected_density_matrix"],
                np.diag(np.diag(density["selected_density_matrix"])),
                atol=1e-12,
            )
            assert density["representation"] == (
                "nonideal_three_level_fock_density_matrix"
            )
            assert density["selected_density_matrix"].shape == (3, 3)
        elif source_state == "heralded_gkp":
            assert density["representation"] == "conditioned_gkp_gaussian_mixture"
            assert 0.0 <= density["gkp_weight"] <= 1.0
            assert density["background"]["representation"] == "gaussian_covariance_density_operator"
            assert density["fock_basis_expansion"]["count_conditioning"]["total_count"] == sum(
                params.pnr_herald_pattern
            )
        else:
            assert density["representation"] == "gaussian_covariance_density_operator"
            assert density["covariance"].shape == (2, 2)
            assert density["symplectic_eigenvalue"] >= 0.25 - 1e-12
            assert density["fock_basis_expansion"]["kind"] == "squeezed_vacuum_fock_basis"


def test_multimode_covariance_derivation_is_defined_for_all_source_states():
    for source_state in source_state_values():
        result = solve_mach_zehnder_qd(
            MachZehnderQDParams(
                circuit_kind="multimode_identity",
                num_sources=4,
                source_state=source_state,
                selected_output_port=1,
                squeeze_parameter=0.6,
                amplitude_squeeze_db=8.0,
                secondary_squeeze_db=6.0,
            )
        )
        report = result.gaussian_covariance_derivation

        assert report["state"] == source_state
        assert report["kind"]
        assert "loss_channel" in report["equations"]
        if source_state_spec(source_state).single_excitation:
            assert report["output_covariance_shape"] is None
            assert "non_gaussian" in report["kind"]
        else:
            assert report["output_covariance_shape"] == (8, 8)
            assert report["detector_covariance_shape"] == (2, 2)
        if source_state == "coherent":
            assert report["displacement_rule"]
        if source_state == "heralded_gkp":
            assert "gkp_background" in report["equations"]


def test_gkp_herald_pattern_sets_codeword_relation():
    result = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            circuit_kind="multimode_identity",
            num_sources=4,
            source_state="heralded_gkp",
            selected_output_port=3,
            pnr_herald_pattern=(1, 2, 0),
        )
    )
    relation = result.gkp_codeword_herald_relation

    assert relation["total_herald_count"] == 3
    assert relation["herald_parity"] == 1
    assert relation["codeword_bit"] == (3 + 3) % 2
    assert relation["formula"] == "b_code = (k_selected + sum_j n_j) mod 2"
    assert "(2*l + b_code)" in relation["q_peak_formula"]
    assert result.density_matrix_formalism["logical_bit"] == relation["codeword_bit"]


def test_squeezed_fock_expansion_and_photon_subtraction_are_normalized():
    result = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            circuit_kind="multimode_identity",
            num_sources=4,
            source_state="amplitude_squeezed_array",
            amplitude_squeeze_db=9.0,
            secondary_squeeze_db=7.0,
            pnr_herald_pattern=(1, 2),
        )
    )
    fock = result.density_matrix_formalism["fock_basis_expansion"]
    coefficients = fock["coefficients"]
    probabilities = fock["probabilities"]

    assert fock["cutoff"] == len(coefficients)
    assert abs(np.sum(probabilities) - 1.0) < 1e-12
    assert np.allclose(coefficients[1::2], 0.0, atol=1e-12)
    assert fock["retained_probability_before_renormalization"] > 0.99

    one_subtracted = fock["photon_subtracted"][1]
    two_subtracted = fock["photon_subtracted"][2]
    assert one_subtracted["parity"] == "odd"
    assert two_subtracted["parity"] == "even"
    assert abs(np.sum(one_subtracted["probabilities"]) - 1.0) < 1e-12
    assert abs(np.sum(two_subtracted["probabilities"]) - 1.0) < 1e-12
    assert np.allclose(one_subtracted["coefficients"][0::2], 0.0, atol=1e-12)
    assert np.allclose(two_subtracted["coefficients"][1::2], 0.0, atol=1e-12)


def test_heralded_gkp_pnr_pattern_exposes_count_conditioned_fock_proxy():
    result = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            circuit_kind="multimode_identity",
            num_sources=4,
            source_state="heralded_gkp",
            selected_output_port=3,
            pnr_herald_pattern=(1, 2, 0),
        )
    )
    fock = result.density_matrix_formalism["fock_basis_expansion"]
    conditioning = fock["count_conditioning"]
    proxy = conditioning["proxy"]

    assert fock["kind"] == "finite_energy_gkp_with_count_conditioned_squeezed_proxy"
    assert conditioning["pattern"] == (1, 2, 0)
    assert conditioning["total_count"] == 3
    assert proxy["operator"] == "a^3"
    assert proxy["parity"] == "odd"
    assert abs(np.sum(proxy["probabilities"]) - 1.0) < 1e-12


def test_heralded_gkp_source_returns_negative_finite_energy_wigner():
    result = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            circuit_kind="multimode_identity",
            num_sources=4,
            source_state="heralded_gkp",
            amplitude_squeeze_db=10.0,
            secondary_squeeze_db=8.0,
        )
    )
    spacing = result.alpha_real[1] - result.alpha_real[0]
    integral = np.sum(result.wigner) * spacing**2

    assert result.output_covariance.shape == (8, 8)
    assert result.wigner_min < 0.0
    assert result.wigner_negativity > 0.0
    assert abs(integral - 1.0) < 3e-3


def test_gkp_feedforward_preserves_unitary_and_port_probabilities():
    base_params = dict(
        circuit_kind="multimode_identity",
        num_sources=5,
        source_state="heralded_gkp",
        source_phase_step=0.37,
        selected_output_port=2,
        gkp_phase_multiplier=1.3,
    )
    disabled = solve_mach_zehnder_qd(
        MachZehnderQDParams(**base_params, gkp_feedforward_enabled=False)
    )
    enabled = solve_mach_zehnder_qd(
        MachZehnderQDParams(**base_params, gkp_feedforward_enabled=True)
    )

    np.testing.assert_allclose(
        enabled.transfer_matrix.conj().T @ enabled.transfer_matrix,
        np.eye(5),
        atol=1e-12,
    )
    np.testing.assert_allclose(enabled.port_probabilities, disabled.port_probabilities)
    assert np.isfinite(enabled.gkp_feedforward_phase)
    assert enabled.gkp_ideal_comb_spacing == np.sqrt(np.pi / 2.0)


def test_heralded_gkp_pnr_pattern_conditions_wigner_weight():
    low_background = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            circuit_kind="multimode_identity",
            num_sources=4,
            source_state="heralded_gkp",
            selected_output_port=3,
            pnr_herald_pattern=(3, 3, 3),
            pnr_background_probability=1e-12,
        )
    )
    high_background = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            circuit_kind="multimode_identity",
            num_sources=4,
            source_state="heralded_gkp",
            selected_output_port=3,
            pnr_herald_pattern=(3, 3, 3),
            pnr_background_probability=1.0,
        )
    )
    spacing = low_background.alpha_real[1] - low_background.alpha_real[0]
    integral = np.sum(low_background.wigner) * spacing**2

    assert low_background.pnr_herald_modes == (0, 1, 2)
    assert 0.0 <= low_background.pnr_herald_probability <= 1.0
    assert low_background.multimode_pnr_conditioning["backend"] == (
        "exact_multimode_pnr_hafnian_conditioning"
    )
    assert abs(
        low_background.pnr_herald_probability
        - low_background.multimode_pnr_conditioning["herald_probability"]
    ) < 1e-15
    assert low_background.gkp_codeword_herald_relation["conditioning_backend"] == (
        "exact_multimode_pnr_hafnian_conditioning"
    )
    assert 0.0 <= low_background.pnr_herald_weight <= 1.0
    assert low_background.pnr_herald_weight > high_background.pnr_herald_weight
    assert low_background.wigner_negativity >= high_background.wigner_negativity
    assert abs(integral - 1.0) < 3e-3


def test_array_mode_selection_changes_collection_and_output():
    first = solve_mach_zehnder_qd(MachZehnderQDParams(source_mode_index=0))
    third = solve_mach_zehnder_qd(MachZehnderQDParams(source_mode_index=2))

    assert not np.allclose(first.source_amplitudes, third.source_amplitudes)
    assert not np.allclose(first.input_amplitudes, third.input_amplitudes)
    assert not np.allclose(first.port_probabilities, third.port_probabilities)


def test_multimode_mesh_auto_depth_allows_edge_to_edge_transfer():
    shallow = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            num_sources=8,
            circuit_kind="multimode_identity",
            mesh_coupler_layers=2,
        )
    )
    auto_depth = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            num_sources=8,
            circuit_kind="multimode_identity",
            mesh_coupler_layers=0,
        )
    )

    assert shallow.transfer_matrix.shape == (8, 8)
    assert auto_depth.transfer_matrix.shape == (8, 8)
    assert abs(shallow.transfer_matrix[-1, 0]) < 1e-12
    assert abs(auto_depth.transfer_matrix[-1, 0]) > 1e-3
    np.testing.assert_allclose(
        auto_depth.transfer_matrix.conj().T @ auto_depth.transfer_matrix,
        np.eye(8),
        atol=1e-12, rtol=0,
    )


def test_multimode_mesh_auto_count_matches_triangular_mzi_formula():
    for sources in range(2, 9):
        result = solve_mach_zehnder_qd(
            MachZehnderQDParams(
                num_sources=sources,
                circuit_kind="multimode_identity",
                mesh_coupler_layers=0,
            )
        )
        layer_count = _InterferometerDiagram._mesh_layer_count(result)
        mzi_count = _InterferometerDiagram._mesh_mzi_count(sources, layer_count)
        phase_count = _InterferometerDiagram._mesh_phase_shifter_count(
            sources,
            layer_count,
        )

        assert layer_count == sources
        assert mzi_count == sources * (sources - 1) // 2
        assert phase_count == 2 * sources * (sources - 1)


def test_nonideal_single_photon_numbers_are_thinned_before_entering_mzi():
    result = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            source_state="single_excitation",
            source_emission_probability=0.80,
            source_multiphoton_fraction=0.10,
            collection_efficiency=0.75,
            field_nx=100,
            field_ny=50,
            wigner_n=81,
        )
    )
    statistics = result.input_photon_statistics

    np.testing.assert_allclose(
        statistics["source_probabilities"],
        (0.20, 0.72, 0.08),
        atol=1e-12,
    )
    eta = statistics["effective_collection"]
    expected_input = (
        0.20 + 0.72 * (1.0 - eta) + 0.08 * (1.0 - eta) ** 2,
        0.72 * eta + 2.0 * 0.08 * eta * (1.0 - eta),
        0.08 * eta**2,
    )
    np.testing.assert_allclose(
        statistics["mzi_input_probabilities"],
        expected_input,
        atol=1e-12,
    )
    assert abs(statistics["source_mean_photons"] - 0.88) < 1e-12
    assert abs(statistics["mzi_input_mean_photons"] - 0.88 * eta) < 1e-12
    assert abs(sum(statistics["detector_probabilities"]) - 1.0) < 1e-12
    assert abs(result.source_power - 0.88) < 1e-12
    assert abs(result.collected_power - 0.88 * eta) < 1e-12
    assert result.density_matrix_formalism["multiphoton_probability"] > 0.0
    assert abs(statistics["source_g2_zero"] - statistics["mzi_input_g2_zero"]) < 1e-12
    spacing = result.alpha_real[1] - result.alpha_real[0]
    assert abs(float(np.sum(result.wigner) * spacing**2) - 1.0) < 3e-3

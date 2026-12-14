import os
import sys
import time

import numpy as np
import pytest

pytest.importorskip("PyQt6")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from gui.main_window import MainWindow

_APP = QApplication.instance() or QApplication(sys.argv)


def test_mzi_mode_generates_result_and_animates_without_switching_models():
    app = _APP
    window = MainWindow()
    window.mode_combo.setCurrentText("QD Array / Mach-Zehnder Wigner Modes")

    assert window.current_mzi_result is not None
    assert not window.mach_zehnder_qd.isHidden()
    assert window.waveform_scope.isHidden()
    assert window.visualizer.view.isHidden()
    assert np.isfinite(window.current_mzi_result.wigner_min)
    assert window.current_mzi_result.params.circuit_kind == "multimode_identity"
    assert window.current_mzi_result.circuit_field.psi.ndim == 2
    assert window.mzi_circuit_combo.currentText() == "Multimode mesh"
    assert window.mzi_quantum_view_combo.currentText() == "Probability amplitude"
    assert window.mzi_mesh_layers_spin.value() == window.mzi_num_sources_spin.value()
    assert window.mzi_mesh_layers_spin.isReadOnly()

    phase_before = window.mzi_animation_phase
    window.start_simulation()

    assert window.mode_combo.currentText() == "QD Array / Mach-Zehnder Wigner Modes"
    assert window.simulation_running
    assert window.mzi_animation_phase > phase_before
    window.pause_simulation()
    window.close()


def test_mzi_parameter_change_stops_playback_and_recomputes_network():
    app = _APP
    window = MainWindow()
    window.mode_combo.setCurrentText("QD Array / Mach-Zehnder Wigner Modes")
    before = window.current_mzi_result.port_probabilities.copy()

    window.start_simulation()
    window.mzi_arm_phase_spin.setValue(1.1)

    assert not window.simulation_running
    assert window.current_mzi_result.params.arm_phase == pytest.approx(1.1)
    assert not np.allclose(before, window.current_mzi_result.port_probabilities)

    window.mzi_num_sources_spin.setValue(7)
    assert window.mzi_source_mode_spin.maximum() == 7
    assert window.mzi_mesh_layers_spin.value() == 7
    assert window.current_mzi_result.params.num_sources == 7
    assert window.current_mzi_result.params.mesh_coupler_layers == 7
    assert "21 MZI cells" in window.mzi_mesh_layers_spin.toolTip()

    window.mzi_num_sources_spin.setValue(1)
    assert window.mzi_mesh_layers_spin.value() == 0
    assert window.current_mzi_result.params.mesh_coupler_layers == 0
    window.close()


def test_strict_ideal_comparison_preset_removes_nonunit_efficiencies_and_loss():
    window = MainWindow()
    window.mzi_collection_spin.setValue(0.73)
    window.mzi_detector_efficiency_spin.setValue(0.64)
    window.mzi_loss_spin.setValue(0.41)
    window.mzi_indistinguishability_spin.setValue(0.52)

    window.set_balanced_mzi()

    result = window.current_mzi_result
    assert result.params.collection_efficiency == pytest.approx(1.0)
    assert result.params.detector_efficiency == pytest.approx(1.0)
    assert result.params.propagation_loss == pytest.approx(0.0)
    assert result.params.photon_indistinguishability == pytest.approx(1.0)
    window.close()


def test_gui_exposes_simultaneous_modes_for_every_source_state():
    app = _APP
    window = MainWindow()
    window.mzi_sampling_shots_spin.setValue(32)
    window.mzi_source_sampling_combo.setCurrentText("Multimode")
    window.mzi_source_modes_edit.setText("1,3")

    for source_label in window.mzi_adapter.source_state_labels():
        window.mzi_source_state_combo.setCurrentText(source_label)
        window.refresh_mzi_pipeline()
        result = window.current_mzi_result
        assert result.params.source_sampling_mode == "simultaneous_modes"
        assert result.params.source_mode_indices == (0, 2)
        assert result.output_sampling_report["active_source_mode_indices"] == (0, 2)

    assert window.mzi_source_modes_edit.isEnabled()
    assert not window.mzi_source_mode_spin.isEnabled()
    window.close()


def test_integrated_directional_couplers_expose_one_port_per_qd_rail():
    app = _APP
    window = MainWindow()
    window.mzi_sampling_shots_spin.setValue(32)
    window.mzi_circuit_combo.setCurrentText("Integrated directional couplers")

    result = window.current_mzi_result
    rail_count = window.mzi_num_sources_spin.value()
    assert rail_count > 2
    assert window.mzi_output_port_combo.count() == rail_count
    assert result.collection_matrix.shape == (rail_count, rail_count)
    assert result.transfer_matrix.shape == (rail_count, rail_count)
    assert result.circuit_field.metadata["channel_paths"].shape[0] == rail_count
    assert result.integrated_directional_mesh_report["genuine_n_rail"] is True
    window.close()


def test_parameter_study_evaluates_cartesian_grid_without_changing_live_result():
    app = _APP
    window = MainWindow()
    window.mzi_sampling_shots_spin.setValue(32)
    window.mzi_convergence_cutoff_spin.setValue(1)
    window.mzi_poly_order_max_spin.setValue(1)
    live_result = window.current_mzi_result
    live_phase = live_result.params.arm_phase
    configuration = {
        "x_key": "arm_phase",
        "x_label": "Arm phase",
        "x_values": (0.0, 0.4),
        "y_key": "source_coupling",
        "y_label": "Source coupling J",
        "y_values": (0.12, 0.24),
        "objective_key": "selected_port_probability",
        "objective_label": "Selected-port probability",
        "direction": "maximize",
    }

    window.start_mzi_parameter_study(configuration)
    deadline = time.monotonic() + 30.0
    while window._mzi_parameter_study_running and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)

    panel = window.mach_zehnder_qd.parameter_study
    assert not window._mzi_parameter_study_running
    assert len(panel.records) == 4
    assert panel.progress.value() == 4
    assert panel.ranking_table.rowCount() == 4
    assert panel.x_steps.maximum() == 25
    assert all(np.isfinite(record["metrics"]["pareto_rank"]) for record in panel.records)
    assert all(record["status"] == "ok" for record in panel.records)
    assert all(
        np.isfinite(record["metrics"]["selected_port_probability"])
        for record in panel.records
    )
    assert window.current_mzi_result is live_result
    assert window.current_mzi_result.params.arm_phase == pytest.approx(live_phase)
    window.close()


def test_mzi_squeezed_source_and_coupler_controls_update_detector_state():
    app = _APP
    window = MainWindow()
    window.mode_combo.setCurrentText("QD Array / Mach-Zehnder Wigner Modes")

    window.mzi_source_state_combo.setCurrentText("Squeezed Gaussian array")
    window.mzi_squeeze_spin.setValue(1.05)
    window.mzi_kappa_1_spin.setValue(0.52)

    result = window.current_mzi_result
    assert result.params.source_state == "squeezed_gaussian"
    assert result.params.coupler_1_coupling == pytest.approx(0.52)
    assert result.detector_covariance.shape == (2, 2)
    assert result.wigner_min >= 0.0
    assert window.mach_zehnder_qd.detector_waveform.waveform_data.shape[-1] == 4
    window.close()


def test_gbs_program_applies_compiled_phases_to_live_addressable_mesh():
    app = _APP
    window = MainWindow()
    window.mode_combo.setCurrentText("QD Array / Mach-Zehnder Wigner Modes")
    panel = window.mach_zehnder_qd.gbs_program
    panel.preset_combo.setCurrentText("Fourier")
    panel.method_combo.setCurrentText("Reck")
    panel.build_program()
    edited_theta = panel.decomposition.mixing_angles[0] + 0.04
    panel.settings_table.cellWidget(0, 3).setValue(edited_theta)
    panel.measured_scattering_check.setChecked(True)
    panel.apply_program()

    result = window.current_mzi_result
    assert result.params.circuit_kind == "addressable_mesh"
    assert result.params.mesh_layout_kind == "reck"
    assert result.params.mesh_coupler_layers == 10
    assert len(result.params.mesh_mixing_angles) == 10
    assert len(result.params.mesh_cell_phases) == 10
    assert len(result.params.mesh_output_phases) == 5
    assert result.params.mesh_mixing_angles[0] == pytest.approx(edited_theta)
    assert np.asarray(result.params.calibration_measured_scattering_matrix).shape == (5, 5)
    assert result.addressable_mesh_report["layout_kind"] == "reck"
    assert result.residual_convergence_study.target_unitary.shape == (5, 5)
    assert panel.adjacency_table.rowCount() == 5
    assert panel.probability_table.rowCount() == 5
    window.close()


def test_gbs_panel_loads_validates_and_saves_unitary_pool(tmp_path):
    app = _APP
    window = MainWindow()
    window.mode_combo.setCurrentText("QD Array / Mach-Zehnder Wigner Modes")
    panel = window.mach_zehnder_qd.gbs_program
    pool_path = tmp_path / "three_mode_pool.npy"
    matrix = np.fft.fft(np.eye(3)) / np.sqrt(3.0)
    np.save(pool_path, matrix[np.newaxis, ...])

    panel.load_validation_pool(str(pool_path))
    assert panel.validate_pool_button.isEnabled()
    panel.validate_selected_pool()

    assert panel.audit_report.success
    assert panel.audit_progress.value() == 2
    assert panel.audit_table.rowCount() == 2
    audit_path = tmp_path / "panel_audit.json"
    panel.save_audit_report(str(audit_path))
    assert audit_path.exists()
    assert "saved" in panel.status_label.text().lower()
    window.close()

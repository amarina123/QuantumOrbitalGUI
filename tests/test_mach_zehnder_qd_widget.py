import os
import sys

import pytest
import numpy as np

pytest.importorskip("PyQt6")
pytest.importorskip("pyqtgraph")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication

from cavity_pr_opt.benchmarks import (
    MachZehnderQDParams,
    PHASE_SHIFTERS_PER_MZI,
    solve_mach_zehnder_qd,
    source_state_values,
)
from visualization.mach_zehnder_qd_widget import (
    MachZehnderQDWidget,
    _InterferometerDiagram,
)

_APP = QApplication.instance() or QApplication(sys.argv)


def test_mzi_widget_populates_network_detector_fringe_and_source_modes():
    app = _APP
    result = solve_mach_zehnder_qd(MachZehnderQDParams())
    widget = MachZehnderQDWidget()

    widget.set_result(result, phase_offset=0.4)

    assert widget.result is result
    assert widget.diagram.result is result
    assert widget.field_image.image.shape == (120, 360, 4)
    assert widget.detector_waveform.waveform_data.shape[0] == 181
    assert widget.detector_waveform.waveform_data.shape[1] > 181
    assert widget.detector_waveform.waveform_data.shape[2] == 4
    tab_names = [widget.tabs.tabText(index) for index in range(widget.tabs.count())]
    assert "Output Wigner" not in tab_names
    assert "GBS Program" in tab_names
    assert "Parameter Study" in tab_names
    assert tab_names.count("Waveform detector") == 1
    assert "negative volume=" in widget.detector_label.text()
    assert len(widget.fringe_plot.listDataItems()) == result.output_amplitudes.size
    assert len(widget.source_spectrum_plot.listDataItems()) == 2
    assert widget.metrics_table.rowCount() == 3
    assert widget.metrics_table.columnCount() == 4
    assert [
        widget.metrics_table.horizontalHeaderItem(column).text()
        for column in range(widget.metrics_table.columnCount())
    ] == [
        "Source",
        "Power",
        "Quantum",
        "Calibration",
    ]
    metric_summary = "\n".join(
        widget.metrics_table.cellWidget(row, column).toolTip()
        for row in range(widget.metrics_table.rowCount())
        for column in range(widget.metrics_table.columnCount())
    )
    assert "Source / collected" in metric_summary
    assert "Mode / couplers" in metric_summary
    assert "Wmin=" in metric_summary
    assert "Total / Fock / tail" in metric_summary
    assert "Rtot=" in metric_summary
    assert widget.convergence_table.rowCount() > 4
    assert "next=" in widget.convergence_label.text()
    assert widget.network_sampling_histogram.result is result
    assert widget.field_sampling_histogram.result is result
    assert widget.surface_sampling_histogram.result is result
    widget.close()


def test_gbs_program_tab_builds_reck_settings_a_matrix_and_probability_rows():
    app = _APP
    result = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            circuit_kind="multimode_identity",
            num_sources=4,
            source_state="amplitude_squeezed_array",
            sampling_shots=32,
            residual_convergence_enabled=False,
            field_nx=80,
            field_ny=50,
            wigner_n=41,
        )
    )
    widget = MachZehnderQDWidget()
    widget.set_result(result)
    panel = widget.gbs_program
    panel.preset_combo.setCurrentText("Fourier")
    panel.method_combo.setCurrentText("Reck")
    panel.build_program()

    assert panel.decomposition.success
    assert panel.decomposition.projection_residual < 1e-12
    assert panel.decomposition.decomposition_residual < 1e-10
    assert panel.target_table.rowCount() == 4
    assert panel.adjacency_table.rowCount() == 4
    matrix_text = panel.adjacency_table.item(0, 0).text()
    assert "..." not in matrix_text
    assert matrix_text.endswith("i")
    assert panel.adjacency_table.columnWidth(0) >= 88
    assert panel.settings_table.rowCount() == 10
    assert panel.probability_table.rowCount() > 4
    assert "hafnian PNR" in panel.probability_label.text()
    assert panel.apply_button.isEnabled()
    pnr_rows = widget.network_sampling_histogram._pnr_channel_rows(
        result.output_sampling_report
    )
    assert len(pnr_rows) == result.params.num_sources
    assert [row["port"] for row in pnr_rows] == [1, 2, 3, 4]
    assert all(np.isfinite(row["exact_mean"]) for row in pnr_rows)
    captured = float(result.output_sampling_report["pnr_captured_probability"])
    assert all(
        0.0 <= row["nonvacuum_probability"] <= captured + 1e-12
        for row in pnr_rows
    )
    assert all(row["probability_is_absolute_hafnian"] for row in pnr_rows)

    emitted = []
    widget.programRequested.connect(emitted.append)
    compiled_theta = panel.decomposition.mixing_angles[0]
    theta_control = panel.settings_table.cellWidget(0, 3)
    theta_control.setValue(compiled_theta + 0.08)
    panel.measured_scattering_check.setChecked(True)
    panel.apply_program()
    assert emitted[0]["method"] == "reck"
    assert len(emitted[0]["mixing_angles"]) == 6
    assert emitted[0]["mixing_angles"][0] == pytest.approx(compiled_theta + 0.08)
    assert np.asarray(emitted[0]["measured_scattering_matrix"]).shape == (4, 4)
    panel.reset_cell_controls()
    assert theta_control.value() == pytest.approx(compiled_theta)
    widget.close()


def test_quantum_view_changes_field_and_surface_semantics():
    app = _APP
    result = solve_mach_zehnder_qd(MachZehnderQDParams())
    widget = MachZehnderQDWidget()

    widget.set_quantum_display_mode("Probability amplitude")
    widget.set_result(result, phase_offset=0.4)
    amplitude_rgba = np.asarray(widget.field_image.image).copy()

    widget.set_quantum_display_mode("Photon number / HOM")
    widget.set_result(result, phase_offset=0.4)
    hom_rgba = np.asarray(widget.field_image.image).copy()
    assert not np.array_equal(amplitude_rgba, hom_rgba)
    assert "Fock occupation density" in widget.surface_label.text()
    assert widget.diagram.display_mode == "Photon number / HOM"
    assert all(label.isVisible() for label in widget.hom_field_labels)

    widget.set_quantum_display_mode("Photon number / collapse")
    widget.set_result(result, phase_offset=0.4)
    collapsed_rgba = np.asarray(widget.field_image.image).copy()
    assert not np.array_equal(hom_rgba, collapsed_rgba)
    assert "collapse" in widget.field_plot.getPlotItem().titleLabel.text.lower()
    widget.close()


def test_addressable_mesh_uses_existing_phase_field_and_mesh_histogram():
    app = _APP
    result = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            circuit_kind="addressable_mesh",
            arm_phase=0.52,
            sampling_shots=64,
        )
    )
    widget = MachZehnderQDWidget()
    widget.set_quantum_display_mode("Probability amplitude")
    widget.set_result(result, phase_offset=1.4)

    assert result.addressable_mesh_report is not None
    assert widget.field_image.image.shape == (120, 360, 4)
    assert result.circuit_field.metadata["field_kind"] == (
        "addressable_mesh_n_rail_scalar_envelope"
    )
    assert result.circuit_field.metadata["channel_paths"].shape == (
        result.params.num_sources,
        result.circuit_field.grid.x.size,
    )
    displayed = widget._multimode_field(1.4)
    assert displayed["psi"].shape == result.circuit_field.psi.shape
    assert displayed["paths"].shape[0] == result.params.num_sources
    assert displayed["worst_cell_maxwell"] > 0.0
    assert widget.network_sampling_histogram.result is result
    widget.network_sampling_histogram.histogram_mode = "mesh"
    widget.network_sampling_histogram.update()
    assert widget.network_sampling_histogram.histogram_mode == "mesh"
    widget.close()


def test_integrated_field_draws_rail_local_phase_blocks_without_vertical_overlay():
    app = _APP
    result = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            num_sources=4,
            circuit_kind="integrated_directional_coupler",
            source_state="squeezed_gaussian",
            sampling_shots=32,
            gaussian_sampling_cutoff=2,
            residual_convergence_enabled=False,
            field_nx=100,
            field_ny=50,
            wigner_n=41,
        )
    )
    widget = MachZehnderQDWidget()
    widget.set_result(result, phase_offset=0.4)

    displayed = widget._multimode_field(0.4)
    phase_mask = displayed["phase_shifter_mask"]
    assert phase_mask.shape == result.circuit_field.psi.shape
    assert np.any(phase_mask)
    assert np.ptp(displayed["phase_shifter_centers"]) > 0.2
    assert not widget.phase_region.isVisible()
    widget.close()


@pytest.mark.parametrize(
    "circuit_kind",
    (
        "multimode_identity",
        "addressable_mesh",
        "integrated_directional_coupler",
        "ideal_matrix",
    ),
)
@pytest.mark.parametrize("source_state", source_state_values())
def test_phase_shifter_layout_is_consistent_for_every_source_and_circuit(
    source_state,
    circuit_kind,
):
    app = _APP
    result = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            num_sources=3,
            source_state=source_state,
            circuit_kind=circuit_kind,
            sampling_shots=32,
            gaussian_sampling_cutoff=2,
            residual_convergence_enabled=False,
            field_nx=80,
            field_ny=50,
            wigner_n=41,
        )
    )
    widget = MachZehnderQDWidget()
    widget.set_result(result, phase_offset=0.2)

    if circuit_kind == "ideal_matrix":
        assert widget.phase_region.isVisible()
        assert tuple(result.circuit_field.metadata["phase_region"])
        widget.close()
        return

    displayed = widget._multimode_field(0.2)

    channel_count = result.output_amplitudes.size
    layer_count = _InterferometerDiagram._mesh_layer_count(result)
    expected = PHASE_SHIFTERS_PER_MZI * _InterferometerDiagram._mesh_mzi_count(
        channel_count,
        layer_count,
    )
    elements = displayed["phase_shifter_elements"]
    assert len(elements) == expected
    assert {element["side"] for element in elements} == {"input", "output"}
    assert {element["arm"] for element in elements} == {"upper", "lower"}
    assert np.any(displayed["phase_shifter_mask"])
    assert not widget.phase_region.isVisible()
    widget.close()

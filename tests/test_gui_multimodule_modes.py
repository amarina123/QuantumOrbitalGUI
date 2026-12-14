from __future__ import annotations

import sys

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication

from gui.main_window import MainWindow
from simulation_modes import (
    ANALYTIC_ORBITAL_MODE,
    COUPLED_CAVITY_3D_MODE,
    MZI_MODE,
    SIMULATION_MODES,
)

_APP = QApplication.instance() or QApplication(sys.argv)


def test_multimodule_selector_is_visible_and_preserves_mzi_default():
    app = _APP
    window = MainWindow()

    assert window.mode_combo.isVisibleTo(window)
    assert window.mode_label.isVisibleTo(window)
    assert tuple(
        window.mode_combo.itemText(index)
        for index in range(window.mode_combo.count())
    ) == SIMULATION_MODES
    assert window.mode_combo.currentText() == MZI_MODE
    assert window.current_mzi_result is not None
    window.close()
    assert app is not None


def test_switching_to_3d_qd_module_populates_selection_and_quality_views():
    app = _APP
    window = MainWindow()
    window.coupled_3d_num_modes_spin.setValue(2)
    window.mode_combo.setCurrentText(COUPLED_CAVITY_3D_MODE)

    assert window.current_coupled_3d_field is not None
    assert len(window.coupled_3d_modes) == 2
    assert not window.coupled_cavity_3d.isHidden()
    assert window.mach_zehnder_qd.isHidden()
    assert window.coupled_cavity_3d.selection_table.rowCount() == 5
    assert (
        window.coupled_cavity_3d.selection_table.horizontalHeaderItem(2).text()
        == "screening sel."
    )
    assert window.coupled_cavity_3d.tabs.tabText(3) == "Q calibration"
    assert window.current_coupled_3d_field.metadata["quality_factors"]["q_loaded"] > 0.0
    assert (
        window.current_coupled_3d_field.metadata["selection_report"]["model_level"]
        == "calibrated_reduced_order_qd_cavity_cmt"
    )

    window.mode_combo.setCurrentText(ANALYTIC_ORBITAL_MODE)
    assert not window.visualizer.view.isHidden()
    assert window.coupled_cavity_3d.isHidden()
    window.close()
    assert app is not None

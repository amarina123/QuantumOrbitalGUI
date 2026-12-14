"""Main PyQt window for state, projection, and rendering controls."""

from __future__ import annotations

from dataclasses import asdict
import sys

import numpy as np
from PyQt6.QtCore import QObject, QRunnable, QThreadPool, QTimer, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QPainter
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QScrollBar,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStyle,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from adapters.cavity_pr_adapter import CavityPRAdapter
from adapters.coupled_cavity_3d_adapter import CoupledCavity3DAdapter
from adapters.em_barrier_adapter import EMBarrierAdapter
from adapters.em_slab_3d_adapter import EMSlab3DAdapter
from adapters.guided_volume_adapter import GuidedVolumeAdapter
from adapters.mach_zehnder_qd_adapter import MachZehnderQDAdapter
from adapters.potential_barrier_adapter import PotentialBarrierAdapter
from adapters.van_der_pauw_adapter import VanDerPauwAdapter
from gui.math_render import build_panel_html, rendering_available
from math_explanations import formula_blocks, formula_for
from projection.projection_kernels import FFTProjection, kernel_for_name, observable_component
from simulation.orbital_basis import OrbitalIndex, circular_state, hydrogenic_orbital, normalize_wavefunction
from simulation.quantum_system_advanced import QuantumSystemAdvanced
from simulation_modes import (
    ANALYTIC_ORBITAL_MODE,
    COUPLED_CAVITY_3D_MODE,
    EM_BARRIER_MODE,
    EM_SLAB_3D_MODE,
    GUIDED_VOLUME_3D_MODE,
    MZI_MODE,
    NUMERICAL_EVOLUTION_MODE,
    PHOTONIC_RESPONSE_MODE,
    PHOTONIC_SURFACE_MODES,
    POLY_ROBIN_MODE,
    POTENTIAL_BARRIER_MODE,
    SIMULATION_MODES,
    VAN_DER_PAUW_MODE,
)
from visualization.em_barrier_analysis_widget import EMBarrierAnalysisWidget
from visualization.coupled_cavity_3d_widget import CoupledCavity3DWidget
from visualization.em_field_3d_widget import EMField3DWidget
from visualization.guided_mode_3d_widget import GuidedMode3DWidget
from visualization.mach_zehnder_qd_widget import MachZehnderQDWidget
from visualization.visualizer import Visualizer
from visualization.waveform_widget import WaveformWidget


class _Coupled3DSolveSignals(QObject):
    finished = pyqtSignal(int, object)
    failed = pyqtSignal(int, str)


class _Coupled3DSolveWorker(QRunnable):
    def __init__(
        self,
        request_token: int,
        adapter,
        params: dict,
        num_modes: int,
        solver_config,
    ) -> None:
        super().__init__()
        self.request_token = int(request_token)
        self.adapter = adapter
        self.params = dict(params)
        self.num_modes = int(num_modes)
        self.solver_config = solver_config
        self.signals = _Coupled3DSolveSignals()

    def run(self) -> None:
        try:
            result = self.adapter.solve(
                self.params,
                num_modes=self.num_modes,
                solver_config=self.solver_config,
            )
        except Exception as exc:
            self.signals.failed.emit(self.request_token, str(exc))
            return
        self.signals.finished.emit(self.request_token, result)


class _MZIParameterStudySignals(QObject):
    finished = pyqtSignal(int, int, object)
    failed = pyqtSignal(int, int, str)


class _MZIParameterStudyWorker(QRunnable):
    """Evaluate one study point without blocking the Qt event loop."""

    def __init__(self, request_token: int, job_index: int, params: dict) -> None:
        super().__init__()
        self.request_token = int(request_token)
        self.job_index = int(job_index)
        self.params = dict(params)
        self.signals = _MZIParameterStudySignals()

    def run(self) -> None:
        try:
            # Use a private adapter so concurrent study points share no mutable
            # adapter state. The benchmark itself is a pure parameter-to-result solve.
            result = MachZehnderQDAdapter().simulate(self.params)
        except Exception as exc:
            self.signals.failed.emit(self.request_token, self.job_index, str(exc))
            return
        self.signals.finished.emit(self.request_token, self.job_index, result)


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Quantum Photonics Multi-Module Workbench")

        self.simulation = QuantumSystemAdvanced(grid_size=50, dt=1e-3)
        self.grid_size = self.simulation.grid_size
        self.numerical_grid_size = self.simulation.grid_size
        self.x = self.simulation.x
        self.y = self.simulation.y
        self.z = self.simulation.z
        self.orbital_a0 = 0.35
        self.current_orbital_a0 = self.orbital_a0
        self.orbital_grid_size = 72
        self.orbital_extent_limit = 3.4
        self.domain_extent = 1.0

        self.current_index = OrbitalIndex(n=3, l=2, m=1)
        self.current_state_3d: np.ndarray | None = None
        self.current_observable_2d: np.ndarray | None = None
        self.current_observable_3d: np.ndarray | None = None
        self.current_cavity_field = None
        self.current_cavity_metrics: dict = {}
        self.photonic_modes: list = []
        self.photonic_mode_index = 0
        self.photonic_mode_params: dict | None = None
        self.last_photonic_response_view = "HSV Phase/Intensity"
        self.photonic_playback_kind: str | None = None
        self.photonic_animation_phase = 0.0
        self.current_em_barrier_field = None
        self.current_em_barrier_metrics: dict = {}
        self.em_barrier_animation_phase = 0.0
        self.current_potential_barrier_field = None
        self.current_potential_barrier_metrics: dict = {}
        self.potential_barrier_animation_phase = 0.0
        self.current_vdp_field = None
        self.current_vdp_metrics: dict = {}
        self.current_em_3d_field = None
        self.current_em_3d_metrics: dict = {}
        self.em_3d_animation_phase = 0.0
        self.guided_mode_result = None
        self.guided_modes: list = []
        self.guided_mode_index = 0
        self.current_guided_field = None
        self.guided_animation_phase = 0.0
        self.guided_params_dirty = True
        self.coupled_3d_result = None
        self.coupled_3d_modes: list = []
        self.coupled_3d_mode_index = 0
        self.current_coupled_3d_field = None
        self.coupled_3d_animation_phase = 0.0
        self.coupled_3d_params_dirty = True
        self._coupled_3d_solve_token = 0
        self._coupled_3d_vector_solve_running = False
        self._coupled_3d_workers: dict[int, _Coupled3DSolveWorker] = {}
        self.current_mzi_result = None
        self.mzi_animation_phase = 0.0
        self.mzi_sampling_seed = 17
        self._mzi_parameter_study_running = False
        self._mzi_parameter_study_token = 0
        self._mzi_parameter_study_context: dict[str, object] | None = None
        self._mzi_parameter_study_workers: dict[
            tuple[int, int], _MZIParameterStudyWorker
        ] = {}
        self._last_math_panel_text = ""
        self._last_math_panel_key = None
        self._math_render_enabled = rendering_available()

        self.visualizer = Visualizer()
        self.waveform_scope = WaveformWidget()
        self.em_barrier_analysis = EMBarrierAnalysisWidget()
        self.em_field_3d = EMField3DWidget()
        self.guided_mode_3d = GuidedMode3DWidget()
        self.coupled_cavity_3d = CoupledCavity3DWidget()
        self.mach_zehnder_qd = MachZehnderQDWidget()
        self.mach_zehnder_qd.programRequested.connect(self.apply_mzi_gbs_program)
        self.mach_zehnder_qd.parameterStudyRequested.connect(
            self.start_mzi_parameter_study
        )
        self.mach_zehnder_qd.parameterStudyCancelRequested.connect(
            self.cancel_mzi_parameter_study
        )
        self.cavity_adapter = CavityPRAdapter()
        self.em_barrier_adapter = EMBarrierAdapter()
        self.potential_barrier_adapter = PotentialBarrierAdapter()
        self.vdp_adapter = VanDerPauwAdapter()
        self.em_3d_adapter = EMSlab3DAdapter()
        self.guided_adapter = GuidedVolumeAdapter()
        self.coupled_3d_adapter = CoupledCavity3DAdapter()
        self.mzi_adapter = MachZehnderQDAdapter()

        self.timer = QTimer()
        self.timer.timeout.connect(self.update_simulation)
        self.simulation_running = False
        self.steps_completed = 0

        self._build_layout()
        self._polish_standalone_shell()
        self._fit_layout_to_screen()
        self._set_photonic_controls_visible(False)
        self._set_em_barrier_controls_visible(False)
        self._set_potential_barrier_controls_visible(False)
        self._set_vdp_controls_visible(False)
        self._set_em_3d_controls_visible(False)
        self._set_guided_controls_visible(False)
        self._set_coupled_3d_controls_visible(False)
        self._set_mzi_controls_visible(True)
        self.on_mode_changed(MZI_MODE)
        QTimer.singleShot(0, self._resize_controls_for_visible_content)

    def _build_layout(self) -> None:
        main_layout = QVBoxLayout(self)
        self.main_layout = main_layout
        main_layout.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)

        header = QFrame()
        header.setObjectName("appHeader")
        self.header_layout = QHBoxLayout(header)
        self.header_layout.setContentsMargins(10, 5, 8, 5)
        self.header_layout.setSpacing(7)
        brand = QWidget()
        brand_layout = QVBoxLayout(brand)
        brand_layout.setContentsMargins(0, 0, 0, 0)
        brand_layout.setSpacing(0)
        title = QLabel("QUANTUM PHOTONICS WORKBENCH")
        title.setObjectName("appTitle")
        subtitle = QLabel("3D quantum dot • cavity • waveguide • interferometer")
        subtitle.setObjectName("appSubtitle")
        brand_layout.addWidget(title)
        brand_layout.addWidget(subtitle)
        self.header_layout.addWidget(brand, stretch=1)
        main_layout.addWidget(header)

        display_row = QHBoxLayout()
        display_row.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        display_layout = QVBoxLayout()
        display_layout.addWidget(self.visualizer.view, stretch=4)
        display_layout.addWidget(self.waveform_scope, stretch=1)
        display_layout.addWidget(self.em_barrier_analysis)
        self.em_barrier_analysis.setVisible(False)
        display_layout.addWidget(self.em_field_3d, stretch=4)
        self.em_field_3d.setVisible(False)
        display_layout.addWidget(self.guided_mode_3d, stretch=4)
        self.guided_mode_3d.setVisible(False)
        display_layout.addWidget(self.coupled_cavity_3d, stretch=4)
        self.coupled_cavity_3d.setVisible(False)
        display_layout.addWidget(self.mach_zehnder_qd, stretch=4)
        self.mach_zehnder_qd.setVisible(False)
        display_row.addLayout(display_layout, stretch=5)

        self.math_panel = QTextEdit()
        self.math_panel.setReadOnly(True)
        self.math_panel.setMinimumWidth(220)
        self.math_panel.setMaximumWidth(440)
        self.math_panel.setPlainText("Math panel ready")
        display_row.addWidget(self.math_panel, stretch=2)
        main_layout.addLayout(display_row, stretch=1)

        controls_container = QWidget()
        controls_container.setMinimumWidth(1040)
        controls = QGridLayout(controls_container)
        self.controls_container = controls_container
        self.controls_layout = controls

        self.controls_top_scrollbar = QScrollBar(Qt.Orientation.Horizontal)
        self.controls_top_scrollbar.setToolTip("Scroll the control panel left or right")
        controls_heading = QHBoxLayout()
        controls_heading.setContentsMargins(2, 0, 2, 0)
        controls_title = QLabel("EXPERIMENT PARAMETERS")
        controls_title.setObjectName("sectionTitle")
        controls_heading.addWidget(controls_title)
        controls_heading.addStretch(1)
        self.model_badge = QLabel("REDUCED CALIBRATED MODEL")
        self.model_badge.setObjectName("modelBadge")
        controls_heading.addWidget(self.model_badge)
        main_layout.addLayout(controls_heading)
        main_layout.addWidget(self.controls_top_scrollbar)

        self.controls_scroll_area = QScrollArea()
        self.controls_scroll_area.setWidgetResizable(True)
        self.controls_scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOn
        )
        self.controls_scroll_area.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOn
        )
        self.controls_scroll_area.setMinimumHeight(130)
        self.controls_scroll_area.setMaximumHeight(245)
        self.controls_scroll_area.setWidget(controls_container)
        main_layout.addWidget(self.controls_scroll_area)

        bottom_scrollbar = self.controls_scroll_area.horizontalScrollBar()
        bottom_scrollbar.rangeChanged.connect(self.controls_top_scrollbar.setRange)
        bottom_scrollbar.valueChanged.connect(self.controls_top_scrollbar.setValue)
        self.controls_top_scrollbar.valueChanged.connect(bottom_scrollbar.setValue)
        bottom_scrollbar.rangeChanged.connect(
            lambda _minimum, _maximum: self.controls_top_scrollbar.setPageStep(
                bottom_scrollbar.pageStep()
            )
        )
        self.controls_top_scrollbar.setRange(
            bottom_scrollbar.minimum(), bottom_scrollbar.maximum()
        )
        self.controls_top_scrollbar.setPageStep(bottom_scrollbar.pageStep())
        self.state_controls = []

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(SIMULATION_MODES)
        self.mode_combo.currentTextChanged.connect(self.on_mode_changed)
        self.mode_label = QLabel("Module")
        self.header_layout.addWidget(self.mode_label)
        self.header_layout.addWidget(self.mode_combo)
        self.mode_combo.setMinimumWidth(300)
        self.mode_combo.setMaximumWidth(390)

        self.math_panel_button = QPushButton("Hide Math")
        self.math_panel_button.clicked.connect(self.toggle_math_panel)
        self.header_layout.addWidget(self.math_panel_button)

        self.math_render_button = QPushButton("Math: Rendered")
        self.math_render_button.setToolTip(
            "Toggle between typeset equations and copyable plaintext source."
        )
        self.math_render_button.setEnabled(rendering_available())
        if not rendering_available():
            self.math_render_button.setText("Math: Source")
        self.math_render_button.clicked.connect(self.toggle_math_render_mode)
        self.header_layout.addWidget(self.math_render_button)

        self.n_spin = QSpinBox()
        self.n_spin.setRange(1, 12)
        self.n_spin.valueChanged.connect(self.on_orbital_controls_changed)
        self.n_label = QLabel("n")
        controls.addWidget(self.n_label, 0, 2)
        controls.addWidget(self.n_spin, 0, 3)
        self.state_controls.extend([self.n_label, self.n_spin])

        self.l_spin = QSpinBox()
        self.l_spin.setRange(0, 11)
        self.l_spin.valueChanged.connect(self.on_orbital_controls_changed)
        self.l_label = QLabel("l")
        controls.addWidget(self.l_label, 0, 4)
        controls.addWidget(self.l_spin, 0, 5)
        self.state_controls.extend([self.l_label, self.l_spin])

        self.m_spin = QSpinBox()
        self.m_spin.setRange(-11, 11)
        self.m_spin.valueChanged.connect(self.on_orbital_controls_changed)
        self.m_label = QLabel("m")
        controls.addWidget(self.m_label, 0, 6)
        controls.addWidget(self.m_spin, 0, 7)
        self.state_controls.extend([self.m_label, self.m_spin])

        self.circular_button = QPushButton("Next circular state")
        self.circular_button.clicked.connect(self.next_circular_state)
        controls.addWidget(self.circular_button, 0, 8)
        self.state_controls.append(self.circular_button)

        self.display_combo = QComboBox()
        self.display_combo.addItems(["Magnitude", "Phase", "Real Part", "Imaginary Part"])
        self.display_combo.currentTextChanged.connect(self.refresh_pipeline)
        self.display_label = QLabel("Display")
        controls.addWidget(self.display_label, 1, 0)
        controls.addWidget(self.display_combo, 1, 1)
        self.state_controls.extend([self.display_label, self.display_combo])

        self.projection_combo = QComboBox()
        self.projection_combo.addItems(["Central Slice", "Ray Projection", "FFT", "Equirectangular", "Fisheye"])
        self.projection_combo.currentTextChanged.connect(self.refresh_pipeline)
        self.projection_label = QLabel("Projection")
        controls.addWidget(self.projection_label, 1, 2)
        controls.addWidget(self.projection_combo, 1, 3)
        self.state_controls.extend([self.projection_label, self.projection_combo])

        self.vis_mode_combo = QComboBox()
        self.vis_mode_combo.addItems(["Isosurface", "Point Cloud"])
        self.vis_mode_combo.currentTextChanged.connect(self.change_visualization_mode)
        self.visualization_label = QLabel("Visualization")
        controls.addWidget(self.visualization_label, 1, 4)
        controls.addWidget(self.vis_mode_combo, 1, 5)
        self.state_controls.extend([self.visualization_label, self.vis_mode_combo])

        self.volume_source_combo = QComboBox()
        self.volume_source_combo.addItems(["State Volume", "FFT Observable"])
        self.volume_source_combo.currentTextChanged.connect(self.refresh_pipeline)
        self.volume_source_label = QLabel("3D Source")
        controls.addWidget(self.volume_source_label, 1, 6)
        controls.addWidget(self.volume_source_combo, 1, 7)
        self.state_controls.extend([self.volume_source_label, self.volume_source_combo])

        self.iso_slider = QSlider(Qt.Orientation.Horizontal)
        self.iso_slider.setRange(1, 95)
        self.iso_slider.setValue(20)
        self.iso_slider.valueChanged.connect(lambda value: self.update_iso_factor(value / 100.0))
        self.iso_label = QLabel("ISO")
        controls.addWidget(self.iso_label, 2, 0)
        controls.addWidget(self.iso_slider, 2, 1, 1, 2)
        self.state_controls.extend([self.iso_label, self.iso_slider])

        self.start_button = QPushButton("Start")
        self.start_button.clicked.connect(self.start_simulation)
        controls.addWidget(self.start_button, 2, 3)

        self.pause_button = QPushButton("Pause")
        self.pause_button.clicked.connect(self.pause_simulation)
        controls.addWidget(self.pause_button, 2, 4)

        zoom_layout = QHBoxLayout()
        self.zoom_in_button = QPushButton("Zoom In")
        self.zoom_in_button.clicked.connect(self.zoom_in)
        self.zoom_out_button = QPushButton("Zoom Out")
        self.zoom_out_button.clicked.connect(self.zoom_out)
        self.pan_button = QPushButton("Pan")
        self.pan_button.clicked.connect(self.pan_view)
        zoom_layout.addWidget(self.zoom_in_button)
        zoom_layout.addWidget(self.zoom_out_button)
        zoom_layout.addWidget(self.pan_button)
        controls.addLayout(zoom_layout, 2, 5, 1, 4)
        self.state_controls.extend([self.zoom_in_button, self.zoom_out_button, self.pan_button])

        self._build_photonic_controls(controls, start_row=3)
        self._build_em_barrier_controls(controls, start_row=7)
        self._build_potential_barrier_controls(controls, start_row=7)
        self._build_vdp_controls(controls, start_row=10)
        self._build_em_3d_controls(controls, start_row=10)
        self._build_guided_controls(controls, start_row=14)
        self._build_coupled_3d_controls(controls, start_row=19)
        self._build_mzi_controls(controls, start_row=30)

        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setRange(0, 100)
        main_layout.addWidget(self.progress_bar)

        self.info_label = QLabel("Ready")
        self.info_label.setObjectName("statusLabel")
        self.info_label.setWordWrap(True)
        self.info_label.setMaximumHeight(34)
        self.info_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        main_layout.addWidget(self.info_label)

    def _polish_standalone_shell(self) -> None:
        """Add semantic styling and familiar controls without changing behavior."""

        def icon(kind: QStyle.StandardPixmap, color: str = "#e7f2f4") -> QIcon:
            pixmap = self.style().standardIcon(kind).pixmap(16, 16)
            painter = QPainter(pixmap)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
            painter.fillRect(pixmap.rect(), QColor(color))
            painter.end()
            return QIcon(pixmap)

        self.start_button.setIcon(icon(QStyle.StandardPixmap.SP_MediaPlay))
        self.start_button.setToolTip("Animate the optical wave packet")
        self.pause_button.setIcon(icon(QStyle.StandardPixmap.SP_MediaPause))
        self.pause_button.setToolTip("Pause wave-packet animation")
        self.controls_layout.removeWidget(self.start_button)
        self.controls_layout.removeWidget(self.pause_button)
        action_index = max(0, self.header_layout.count() - 2)
        self.header_layout.insertWidget(action_index, self.start_button)
        self.header_layout.insertWidget(action_index + 1, self.pause_button)
        self.start_button.setMaximumWidth(168)
        self.pause_button.setMaximumWidth(112)
        self.mzi_refresh_button.setObjectName("primaryButton")
        self.mzi_refresh_button.setIcon(
            icon(QStyle.StandardPixmap.SP_BrowserReload, "#ffffff")
        )
        self.mzi_next_mode_button.setIcon(
            icon(QStyle.StandardPixmap.SP_MediaSkipForward)
        )
        self.mzi_balanced_button.setObjectName("presetButton")
        self.mzi_balanced_button.setIcon(
            icon(QStyle.StandardPixmap.SP_DialogApplyButton, "#ffe6a5")
        )
        self.math_panel.setObjectName("mathPanel")
        self.math_panel.setToolTip("Source-specific equations and live numerical analysis")
        for label in self.controls_container.findChildren(QLabel):
            if not label.objectName():
                label.setProperty("role", "fieldLabel")

    def _fit_layout_to_screen(self) -> None:
        """Apply a compact profile when the usable display is laptop-sized."""

        screen = self.screen() or QApplication.primaryScreen()
        available = screen.availableGeometry() if screen is not None else None
        compact = bool(
            sys.platform == "darwin"
            or (
                available is not None
                and (available.height() < 850 or available.width() < 1350)
            )
        )
        self.compact_display_mode = compact
        if not compact:
            return

        self.main_layout.setContentsMargins(4, 4, 4, 4)
        self.main_layout.setSpacing(3)
        self.controls_layout.setContentsMargins(3, 2, 3, 2)
        self.controls_layout.setHorizontalSpacing(5)
        self.controls_layout.setVerticalSpacing(1)
        self.controls_scroll_area.setMinimumHeight(120)
        self.controls_scroll_area.setMaximumHeight(340)
        self.controls_scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.controls_scroll_area.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        self.controls_container.setMinimumWidth(0)
        self.controls_container.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Preferred,
        )
        self.controls_container.setStyleSheet("font-size: 10px;")
        self.math_panel.setMinimumWidth(180)
        self.math_panel.setMaximumWidth(260)
        self.math_panel.setSizePolicy(
            QSizePolicy.Policy.Preferred,
            QSizePolicy.Policy.Ignored,
        )
        self.mach_zehnder_qd.set_compact_mode(True)

        bottom_scrollbar = self.controls_scroll_area.horizontalScrollBar()
        self.controls_top_scrollbar.setVisible(
            bottom_scrollbar.maximum() > bottom_scrollbar.minimum()
        )
        bottom_scrollbar.rangeChanged.connect(
            lambda minimum, maximum: self.controls_top_scrollbar.setVisible(
                maximum > minimum
            )
        )

        compact_control_types = (
            QComboBox,
            QDoubleSpinBox,
            QLineEdit,
            QPushButton,
            QSpinBox,
        )
        for widget_type in compact_control_types:
            for widget in self.controls_container.findChildren(widget_type):
                widget.setMinimumWidth(0)
                widget.setMaximumHeight(20)

    def _resize_controls_for_visible_content(self) -> None:
        """Show all visible control rows when they fit on the current screen."""

        if not getattr(self, "compact_display_mode", False):
            return
        self.controls_layout.invalidate()
        self.controls_layout.activate()
        content_height = self.controls_layout.sizeHint().height() + 12
        screen = self.screen() or QApplication.primaryScreen()
        available_height = (
            screen.availableGeometry().height() if screen is not None else self.height()
        )
        height_limit = max(220, min(360, int(available_height * 0.44)))
        panel_height = max(120, min(content_height, height_limit))
        self.controls_scroll_area.setMinimumHeight(panel_height)
        self.controls_scroll_area.setMaximumHeight(panel_height)
        self.controls_scroll_area.verticalScrollBar().setValue(0)
        self.controls_scroll_area.horizontalScrollBar().setValue(0)

    def _build_photonic_controls(self, controls: QGridLayout, start_row: int) -> None:
        self.photonic_controls = []

        def add_control(label: str, widget, row: int, col: int):
            label_widget = QLabel(label)
            controls.addWidget(label_widget, row, col)
            controls.addWidget(widget, row, col + 1)
            self.photonic_controls.extend([label_widget, widget])

        self.photonic_interface_combo = QComboBox()
        self.photonic_interface_combo.addItems([
            "sidecoupled_unidirectional",
            "through_cavity",
            "tapered_collector",
            "arc_coupler",
            "evanescent_notch",
        ])
        self.photonic_interface_combo.currentTextChanged.connect(self.on_photonic_params_changed)
        add_control("Interface", self.photonic_interface_combo, start_row, 0)

        self.photonic_kernel_combo = QComboBox()
        self.photonic_kernel_combo.addItems([
            "guided_emission",
            "poly_robin",
            "parqueting",
            "heuristic",
            "helmholtz_2d",
            "coupled_mode",
        ])
        self.photonic_kernel_combo.currentTextChanged.connect(self.on_photonic_params_changed)
        add_control("Kernel", self.photonic_kernel_combo, start_row, 2)

        self.photonic_projection_combo = QComboBox()
        self.photonic_projection_combo.addItems(["stereographic", "inverse_stereographic_pullback"])
        self.photonic_projection_combo.currentTextChanged.connect(self.on_photonic_params_changed)
        add_control("Projection", self.photonic_projection_combo, start_row, 4)

        self.photonic_view_combo = QComboBox()
        self.photonic_view_combo.addItems([
            "HSV Phase/Intensity",
            "Intensity",
            "Phase",
            "Guided Emission",
            "Directionality",
            "Interface Overlap",
            "Incident Mode",
            "Transmitted Mode",
            "Reflected Mode",
            "Directional Channel Power",
            "Poly Robin Potential",
            "Robin Boundary Residual",
            "Solvability Density",
            "Source Density",
            "Domain Mask",
            "Allowed Mode",
        ])
        self.photonic_view_combo.currentTextChanged.connect(self.on_photonic_view_changed)
        add_control("Field View", self.photonic_view_combo, start_row, 6)

        self.cavity_radius_spin = self._photonic_spin(0.1, 10.0, 1.1, 0.05)
        add_control("R", self.cavity_radius_spin, start_row + 1, 0)
        self.guide_y_spin = self._photonic_spin(-5.0, 5.0, -1.28, 0.05)
        add_control("Guide y", self.guide_y_spin, start_row + 1, 2)
        self.guide_width_spin = self._photonic_spin(0.01, 2.0, 0.20, 0.01)
        add_control("Guide width", self.guide_width_spin, start_row + 1, 4)
        self.k_spin = self._photonic_spin(0.01, 50.0, 5.0, 0.1)
        add_control("k", self.k_spin, start_row + 1, 6)

        self.robin_lambda_spin = self._photonic_spin(0.0, 2.0, 0.25, 0.05)
        add_control("Robin", self.robin_lambda_spin, start_row + 2, 0)
        self.eta_img_spin = self._photonic_spin(0.0, 2.0, 0.55, 0.05)
        add_control("eta img", self.eta_img_spin, start_row + 2, 2)
        self.eta_guide_spin = self._photonic_spin(0.0, 2.0, 0.35, 0.05)
        add_control("eta guide", self.eta_guide_spin, start_row + 2, 4)

        self.poly_order_spin = QSpinBox()
        self.poly_order_spin.setRange(1, 5)
        self.poly_order_spin.setValue(3)
        self.poly_order_spin.valueChanged.connect(self.on_photonic_params_changed)
        add_control("Poly order", self.poly_order_spin, start_row + 2, 6)

        self.robin_alpha_spin = self._photonic_spin(0.0, 10.0, 1.0, 0.05)
        add_control("Robin alpha", self.robin_alpha_spin, start_row + 3, 0)
        self.robin_beta_spin = self._photonic_spin(0.0, 10.0, 0.25, 0.05)
        add_control("Robin beta", self.robin_beta_spin, start_row + 3, 2)
        self.poly_solver_combo = QComboBox()
        self.poly_solver_combo.addItems(["analytic_arc", "finite_volume"])
        self.poly_solver_combo.currentTextChanged.connect(self.on_photonic_params_changed)
        add_control("Poly solver", self.poly_solver_combo, start_row + 3, 4)

        self.photonic_num_modes_spin = QSpinBox()
        self.photonic_num_modes_spin.setRange(1, 16)
        self.photonic_num_modes_spin.setValue(5)
        self.photonic_num_modes_spin.setToolTip("Number of cavity/waveguide modes to solve and cycle.")
        self.photonic_num_modes_spin.valueChanged.connect(self.on_photonic_mode_count_changed)
        add_control("Modes", self.photonic_num_modes_spin, start_row + 3, 6)

        self.qd_x_spin = self._photonic_spin(-5.0, 5.0, 0.18, 0.02)
        add_control("QD x", self.qd_x_spin, start_row + 4, 0)
        self.qd_y_spin = self._photonic_spin(-5.0, 5.0, 0.0, 0.02)
        add_control("QD y", self.qd_y_spin, start_row + 4, 2)

        self.photonic_refresh_button = QPushButton("Refresh Photonics")
        self.photonic_refresh_button.clicked.connect(self.on_photonic_params_changed)
        controls.addWidget(self.photonic_refresh_button, start_row + 4, 4, 1, 2)
        self.photonic_controls.append(self.photonic_refresh_button)

        self.photonic_modes_button = QPushButton("Solve Modes")
        self.photonic_modes_button.clicked.connect(self.start_photonic_mode_explorer)
        controls.addWidget(self.photonic_modes_button, start_row + 4, 6, 1, 2)
        self.photonic_controls.append(self.photonic_modes_button)

    def _photonic_spin(self, minimum: float, maximum: float, value: float, step: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(4)
        spin.setSingleStep(step)
        spin.setValue(value)
        spin.valueChanged.connect(self.on_photonic_params_changed)
        return spin

    def _set_photonic_controls_visible(self, visible: bool) -> None:
        for widget in getattr(self, "photonic_controls", []):
            widget.setVisible(visible)

    def _build_em_barrier_controls(self, controls: QGridLayout, start_row: int) -> None:
        self.em_barrier_controls = []

        def add_control(label: str, widget, row: int, col: int) -> None:
            label_widget = QLabel(label)
            controls.addWidget(label_widget, row, col)
            controls.addWidget(widget, row, col + 1)
            self.em_barrier_controls.extend([label_widget, widget])

        self.em_n_left_spin = self._em_barrier_spin(0.1, 8.0, 1.0, 0.05)
        add_control("n left", self.em_n_left_spin, start_row, 0)
        self.em_n_barrier_spin = self._em_barrier_spin(0.1, 8.0, 2.0, 0.05)
        add_control("n slab", self.em_n_barrier_spin, start_row, 2)
        self.em_n_right_spin = self._em_barrier_spin(0.1, 8.0, 1.0, 0.05)
        add_control("n right", self.em_n_right_spin, start_row, 4)

        self.em_barrier_view_combo = QComboBox()
        self.em_barrier_view_combo.addItems([
            "Instantaneous E Field",
            "Instantaneous H Field",
            "HSV Phase/Intensity",
            "Intensity",
            "Phase",
            "Incident Component",
            "Reflected Component",
            "Transmitted Component",
            "Directional Power Components",
            "Net Power Flux (Conserved)",
        ])
        self.em_barrier_view_combo.currentTextChanged.connect(self.on_em_barrier_view_changed)
        add_control("Field View", self.em_barrier_view_combo, start_row, 6)

        self.em_wavelength_spin = self._em_barrier_spin(0.1, 10.0, 1.0, 0.05)
        add_control("Wavelength", self.em_wavelength_spin, start_row + 1, 0)
        self.em_barrier_width_spin = self._em_barrier_spin(0.05, 5.0, 0.8, 0.05)
        add_control("Slab width", self.em_barrier_width_spin, start_row + 1, 2)
        self.em_barrier_center_spin = self._em_barrier_spin(-2.5, 2.5, 0.0, 0.05)
        add_control("Slab center", self.em_barrier_center_spin, start_row + 1, 4)

        self.em_barrier_refresh_button = QPushButton("Refresh Barrier")
        self.em_barrier_refresh_button.clicked.connect(self.on_em_barrier_params_changed)
        controls.addWidget(self.em_barrier_refresh_button, start_row + 1, 6, 1, 2)
        self.em_barrier_controls.append(self.em_barrier_refresh_button)

    def _em_barrier_spin(self, minimum: float, maximum: float, value: float, step: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(4)
        spin.setSingleStep(step)
        spin.setValue(value)
        spin.valueChanged.connect(self.on_em_barrier_params_changed)
        return spin

    def _set_em_barrier_controls_visible(self, visible: bool) -> None:
        for widget in getattr(self, "em_barrier_controls", []):
            widget.setVisible(visible)

    def _build_potential_barrier_controls(self, controls: QGridLayout, start_row: int) -> None:
        self.potential_barrier_controls = []

        def add_control(label: str, widget, row: int, col: int) -> None:
            label_widget = QLabel(label)
            controls.addWidget(label_widget, row, col)
            controls.addWidget(widget, row, col + 1)
            self.potential_barrier_controls.extend([label_widget, widget])

        self.potential_energy_spin = self._potential_barrier_spin(0.05, 50.0, 6.0, 0.1)
        add_control("Energy", self.potential_energy_spin, start_row, 0)
        self.potential_left_spin = self._potential_barrier_spin(-20.0, 50.0, 0.0, 0.1)
        add_control("V left", self.potential_left_spin, start_row, 2)
        self.potential_barrier_spin = self._potential_barrier_spin(-20.0, 50.0, 4.0, 0.1)
        add_control("V barrier", self.potential_barrier_spin, start_row, 4)
        self.potential_right_spin = self._potential_barrier_spin(-20.0, 50.0, 0.0, 0.1)
        add_control("V right", self.potential_right_spin, start_row, 6)

        self.potential_barrier_view_combo = QComboBox()
        self.potential_barrier_view_combo.addItems([
            "Instantaneous Wavefunction",
            "Instantaneous Derivative",
            "HSV Phase/Intensity",
            "Probability Density",
            "Phase",
            "Potential",
            "Incident Component",
            "Reflected Component",
            "Transmitted Component",
            "Directional Current Components",
            "Probability Current (Conserved)",
        ])
        self.potential_barrier_view_combo.currentTextChanged.connect(self.on_potential_barrier_view_changed)
        add_control("Field View", self.potential_barrier_view_combo, start_row + 1, 0)

        self.potential_barrier_width_spin = self._potential_barrier_spin(0.05, 5.0, 0.8, 0.05)
        add_control("Barrier width", self.potential_barrier_width_spin, start_row + 1, 2)
        self.potential_barrier_center_spin = self._potential_barrier_spin(-2.5, 2.5, 0.0, 0.05)
        add_control("Barrier center", self.potential_barrier_center_spin, start_row + 1, 4)

        self.potential_backend_combo = QComboBox()
        self.potential_backend_combo.addItems(["numpy", "auto", "cupy"])
        self.potential_backend_combo.currentTextChanged.connect(self.on_potential_barrier_params_changed)
        add_control("Backend", self.potential_backend_combo, start_row + 2, 0)

        self.potential_barrier_refresh_button = QPushButton("Refresh Potential")
        self.potential_barrier_refresh_button.clicked.connect(self.on_potential_barrier_params_changed)
        controls.addWidget(self.potential_barrier_refresh_button, start_row + 2, 2, 1, 2)
        self.potential_barrier_controls.append(self.potential_barrier_refresh_button)

    def _potential_barrier_spin(self, minimum: float, maximum: float, value: float, step: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(4)
        spin.setSingleStep(step)
        spin.setValue(value)
        spin.valueChanged.connect(self.on_potential_barrier_params_changed)
        return spin

    def _set_potential_barrier_controls_visible(self, visible: bool) -> None:
        for widget in getattr(self, "potential_barrier_controls", []):
            widget.setVisible(visible)

    def _build_vdp_controls(self, controls: QGridLayout, start_row: int) -> None:
        self.vdp_controls = []

        def add_control(label: str, widget, row: int, col: int) -> None:
            label_widget = QLabel(label)
            controls.addWidget(label_widget, row, col)
            controls.addWidget(widget, row, col + 1)
            self.vdp_controls.extend([label_widget, widget])

        self.vdp_view_combo = QComboBox()
        self.vdp_view_combo.addItems([
            "Electric Potential",
            "Current Vector RGB",
            "Sheet Current Density",
            "Electric Field Magnitude",
            "Joule Heating",
            "Source / Sink Contacts",
            "Contact Weights",
            "Hall Transverse Current",
            "GL Order |psi|",
            "GL Phase",
            "GL Phase Unwrapped",
            "GL Phase Jump",
            "GL Vorticity",
            "GL Alpha / Disorder",
            "GL Weak Links",
            "GL Effective Conductance",
            "GL Free Energy",
            "GL Vector Potential RGB",
            "GL Magnetic Bz",
            "GL Gauge Phase Gradient",
            "GL Supercurrent RGB",
            "Josephson Link Current",
            "GL London Residual",
        ])
        self.vdp_view_combo.currentTextChanged.connect(self.on_vdp_view_changed)
        add_control("Field View", self.vdp_view_combo, start_row, 0)

        self.vdp_backend_combo = QComboBox()
        self.vdp_backend_combo.addItems([
            "Ohmic Sheet",
            "TDGL Relaxation + Josephson",
        ])
        self.vdp_backend_combo.currentTextChanged.connect(self.on_vdp_params_changed)
        add_control("Backend", self.vdp_backend_combo, start_row, 2)

        self.vdp_temperature_spin = self._vdp_spin(1.0, 400.0, 300.0, 1.0, decimals=3)
        add_control("T K", self.vdp_temperature_spin, start_row, 4)
        self.vdp_thickness_nm_spin = self._vdp_spin(1.0, 1000.0, 100.0, 1.0, decimals=3)
        add_control("t nm", self.vdp_thickness_nm_spin, start_row, 6)
        self.vdp_rho_uohm_cm_spin = self._vdp_spin(1.0, 1000.0, 200.0, 1.0, decimals=3)
        add_control("rho uOhm cm", self.vdp_rho_uohm_cm_spin, start_row + 1, 0)

        self.vdp_current_ua_spin = self._vdp_spin(0.001, 10000.0, 10.0, 0.5, decimals=4)
        add_control("I uA", self.vdp_current_ua_spin, start_row + 1, 2)
        self.vdp_b_field_spin = self._vdp_spin(-20.0, 20.0, 1.0, 0.1, decimals=4)
        add_control("B T", self.vdp_b_field_spin, start_row + 1, 4)
        self.vdp_hall_e10_spin = self._vdp_spin(-100.0, 100.0, -6.0, 0.25, decimals=4)
        add_control("Rh e-10", self.vdp_hall_e10_spin, start_row + 1, 6)
        self.vdp_contact_percent_spin = self._vdp_spin(0.5, 20.0, 4.5, 0.25, decimals=3)
        add_control("Contact %", self.vdp_contact_percent_spin, start_row + 2, 0)

        self.vdp_lead_case_spin = QSpinBox()
        self.vdp_lead_case_spin.setRange(1, 8)
        self.vdp_lead_case_spin.setValue(1)
        self.vdp_lead_case_spin.valueChanged.connect(self.on_vdp_params_changed)
        add_control("Lead case", self.vdp_lead_case_spin, start_row + 2, 2)

        self.vdp_gl_iterations_spin = QSpinBox()
        self.vdp_gl_iterations_spin.setRange(10, 600)
        self.vdp_gl_iterations_spin.setValue(160)
        self.vdp_gl_iterations_spin.valueChanged.connect(self.on_vdp_params_changed)
        add_control("GL steps", self.vdp_gl_iterations_spin, start_row + 2, 4)

        self.vdp_gl_vortices_spin = QSpinBox()
        self.vdp_gl_vortices_spin.setRange(0, 12)
        self.vdp_gl_vortices_spin.setValue(1)
        self.vdp_gl_vortices_spin.valueChanged.connect(self.on_vdp_params_changed)
        add_control("Vortices", self.vdp_gl_vortices_spin, start_row + 2, 6)

        self.vdp_gl_disorder_spin = self._vdp_spin(0.0, 2.0, 0.30, 0.05, decimals=4)
        add_control("GL disorder", self.vdp_gl_disorder_spin, start_row + 3, 0)
        self.vdp_gl_weak_link_spin = self._vdp_spin(0.0, 2.0, 0.45, 0.05, decimals=4)
        add_control("Weak links", self.vdp_gl_weak_link_spin, start_row + 3, 2)
        self.vdp_gl_josephson_spin = self._vdp_spin(0.0, 3.0, 0.35, 0.05, decimals=4)
        add_control("Josephson", self.vdp_gl_josephson_spin, start_row + 3, 4)
        self.vdp_gl_superfluid_spin = self._vdp_spin(0.0, 2000.0, 250.0, 25.0, decimals=3)
        add_control("Superfluid G", self.vdp_gl_superfluid_spin, start_row + 3, 6)

        self.vdp_gl_grains_spin = QSpinBox()
        self.vdp_gl_grains_spin.setRange(3, 96)
        self.vdp_gl_grains_spin.setValue(18)
        self.vdp_gl_grains_spin.valueChanged.connect(self.on_vdp_params_changed)
        add_control("GL grains", self.vdp_gl_grains_spin, start_row + 4, 0)
        self.vdp_gl_boundary_width_spin = self._vdp_spin(0.5, 12.0, 3.5, 0.25, decimals=3)
        add_control("GB width %", self.vdp_gl_boundary_width_spin, start_row + 4, 2)
        self.vdp_gl_seed_spin = QSpinBox()
        self.vdp_gl_seed_spin.setRange(0, 9999)
        self.vdp_gl_seed_spin.setValue(7)
        self.vdp_gl_seed_spin.valueChanged.connect(self.on_vdp_params_changed)
        add_control("GL seed", self.vdp_gl_seed_spin, start_row + 4, 4)
        self.vdp_gl_noise_spin = self._vdp_spin(0.0, 0.20, 0.035, 0.005, decimals=4)
        add_control("GL noise", self.vdp_gl_noise_spin, start_row + 4, 6)

        self.vdp_refresh_button = QPushButton("Refresh VdP")
        self.vdp_refresh_button.clicked.connect(self.on_vdp_params_changed)
        controls.addWidget(self.vdp_refresh_button, start_row + 5, 0, 1, 2)
        self.vdp_controls.append(self.vdp_refresh_button)

    def _vdp_spin(
        self,
        minimum: float,
        maximum: float,
        value: float,
        step: float,
        decimals: int = 4,
    ) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(decimals)
        spin.setSingleStep(step)
        spin.setValue(value)
        spin.valueChanged.connect(self.on_vdp_params_changed)
        return spin

    def _set_vdp_controls_visible(self, visible: bool) -> None:
        for widget in getattr(self, "vdp_controls", []):
            widget.setVisible(visible)

    def _build_em_3d_controls(self, controls: QGridLayout, start_row: int) -> None:
        self.em_3d_controls = []

        def add_control(label: str, widget, row: int, col: int) -> None:
            label_widget = QLabel(label)
            controls.addWidget(label_widget, row, col)
            controls.addWidget(widget, row, col + 1)
            self.em_3d_controls.extend([label_widget, widget])

        self.em_3d_n_left_spin = self._em_3d_spin(0.1, 8.0, 1.0, 0.05)
        add_control("n left", self.em_3d_n_left_spin, start_row, 0)
        self.em_3d_n_barrier_spin = self._em_3d_spin(0.1, 8.0, 2.0, 0.05)
        add_control("n slab", self.em_3d_n_barrier_spin, start_row, 2)
        self.em_3d_n_right_spin = self._em_3d_spin(0.1, 8.0, 1.0, 0.05)
        add_control("n right", self.em_3d_n_right_spin, start_row, 4)

        self.em_3d_display_combo = QComboBox()
        self.em_3d_display_combo.addItems(["E + B", "E only", "H only", "B only", "E/H/B + S"])
        self.em_3d_display_combo.currentTextChanged.connect(self.on_em_3d_display_changed)
        add_control("3D fields", self.em_3d_display_combo, start_row, 6)

        self.em_3d_wavelength_spin = self._em_3d_spin(0.1, 10.0, 1.0, 0.05)
        add_control("Wavelength", self.em_3d_wavelength_spin, start_row + 1, 0)
        self.em_3d_barrier_width_spin = self._em_3d_spin(0.05, 5.0, 0.8, 0.05)
        add_control("Slab width", self.em_3d_barrier_width_spin, start_row + 1, 2)
        self.em_3d_barrier_center_spin = self._em_3d_spin(-2.5, 2.5, 0.0, 0.05)
        add_control("Slab center", self.em_3d_barrier_center_spin, start_row + 1, 4)
        self.em_3d_polarization_spin = self._em_3d_spin(-180.0, 180.0, 0.0, 5.0)
        add_control("E pol. angle", self.em_3d_polarization_spin, start_row + 1, 6)

        self.em_3d_density_spin = QSpinBox()
        self.em_3d_density_spin.setRange(5, 61)
        self.em_3d_density_spin.setValue(25)
        self.em_3d_density_spin.valueChanged.connect(self.on_em_3d_display_changed)
        add_control("Vector density", self.em_3d_density_spin, start_row + 2, 0)
        self.em_3d_scale_spin = self._em_3d_spin(0.05, 1.5, 0.42, 0.05, display_only=True)
        add_control("Vector scale", self.em_3d_scale_spin, start_row + 2, 2)

        self.em_3d_refresh_button = QPushButton("Refresh 3D Maxwell Field")
        self.em_3d_refresh_button.clicked.connect(self.on_em_3d_params_changed)
        controls.addWidget(self.em_3d_refresh_button, start_row + 2, 4, 1, 2)
        self.em_3d_controls.append(self.em_3d_refresh_button)
        self.em_3d_reset_camera_button = QPushButton("Reset Camera")
        self.em_3d_reset_camera_button.clicked.connect(self.em_field_3d.reset_camera)
        controls.addWidget(self.em_3d_reset_camera_button, start_row + 2, 6, 1, 2)
        self.em_3d_controls.append(self.em_3d_reset_camera_button)

    def _em_3d_spin(
        self,
        minimum: float,
        maximum: float,
        value: float,
        step: float,
        display_only: bool = False,
    ) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(4)
        spin.setSingleStep(step)
        spin.setValue(value)
        if display_only:
            spin.valueChanged.connect(self.on_em_3d_display_changed)
        else:
            spin.valueChanged.connect(self.on_em_3d_params_changed)
        return spin

    def _set_em_3d_controls_visible(self, visible: bool) -> None:
        for widget in getattr(self, "em_3d_controls", []):
            widget.setVisible(visible)

    def _build_guided_controls(self, controls: QGridLayout, start_row: int) -> None:
        self.guided_controls = []

        def add_control(label: str, widget, row: int, col: int) -> None:
            label_widget = QLabel(label)
            controls.addWidget(label_widget, row, col)
            controls.addWidget(widget, row, col + 1)
            self.guided_controls.extend([label_widget, widget])

        self.guided_n_core_spin = self._guided_spin(1.01, 4.0, 1.50, 0.01)
        add_control("n core", self.guided_n_core_spin, start_row, 0)
        self.guided_n_cladding_spin = self._guided_spin(1.0, 3.9, 1.44, 0.01)
        add_control("n cladding", self.guided_n_cladding_spin, start_row, 2)
        self.guided_core_radius_spin = self._guided_spin(0.2, 3.0, 1.40, 0.05)
        add_control("Core radius", self.guided_core_radius_spin, start_row, 4)
        self.guided_wavelength_spin = self._guided_spin(0.2, 5.0, 1.0, 0.05)
        add_control("Wavelength", self.guided_wavelength_spin, start_row, 6)

        self.guided_extent_spin = self._guided_spin(1.0, 6.0, 3.0, 0.1)
        add_control("Domain radius", self.guided_extent_spin, start_row + 1, 0)
        self.guided_length_spin = self._guided_spin(1.0, 12.0, 6.0, 0.25)
        add_control("Propagation length", self.guided_length_spin, start_row + 1, 2)
        self.guided_qd_y_spin = self._guided_spin(-5.0, 5.0, 0.0, 0.05)
        add_control("QD y", self.guided_qd_y_spin, start_row + 1, 4)
        self.guided_qd_z_spin = self._guided_spin(-5.0, 5.0, 0.0, 0.05)
        add_control("QD z", self.guided_qd_z_spin, start_row + 1, 6)

        self.guided_polarization_spin = self._guided_spin(-180.0, 180.0, 0.0, 5.0)
        add_control("E pol. angle", self.guided_polarization_spin, start_row + 2, 0)
        self.guided_num_modes_spin = QSpinBox()
        self.guided_num_modes_spin.setRange(1, 12)
        self.guided_num_modes_spin.setValue(6)
        self.guided_num_modes_spin.valueChanged.connect(self.on_guided_params_changed)
        add_control("Requested modes", self.guided_num_modes_spin, start_row + 2, 2)
        self.guided_mode_spin = QSpinBox()
        self.guided_mode_spin.setRange(1, 1)
        self.guided_mode_spin.valueChanged.connect(self.on_guided_mode_selected)
        add_control("Mode", self.guided_mode_spin, start_row + 2, 4)
        self.guided_display_combo = QComboBox()
        self.guided_display_combo.addItems(list(GuidedMode3DWidget.DISPLAY_MODES))
        self.guided_display_combo.currentTextChanged.connect(self.refresh_guided_render)
        add_control("Display", self.guided_display_combo, start_row + 2, 6)

        self.guided_density_spin = QSpinBox()
        self.guided_density_spin.setRange(5, 41)
        self.guided_density_spin.setValue(17)
        self.guided_density_spin.valueChanged.connect(self.refresh_guided_render)
        add_control("Vector density", self.guided_density_spin, start_row + 3, 0)
        self.guided_scale_spin = self._guided_spin(0.05, 1.5, 0.45, 0.05, display_only=True)
        add_control("Vector scale", self.guided_scale_spin, start_row + 3, 2)

        self.guided_solve_button = QPushButton("Solve Allowed Modes")
        self.guided_solve_button.clicked.connect(self.solve_guided_modes)
        controls.addWidget(self.guided_solve_button, start_row + 3, 4)
        self.guided_controls.append(self.guided_solve_button)
        self.guided_next_button = QPushButton("Next Mode")
        self.guided_next_button.clicked.connect(self.next_guided_mode)
        controls.addWidget(self.guided_next_button, start_row + 3, 5)
        self.guided_controls.append(self.guided_next_button)
        self.guided_reset_camera_button = QPushButton("Reset Camera")
        self.guided_reset_camera_button.clicked.connect(self.guided_mode_3d.reset_camera)
        controls.addWidget(self.guided_reset_camera_button, start_row + 3, 6, 1, 2)
        self.guided_controls.append(self.guided_reset_camera_button)

    def _guided_spin(
        self,
        minimum: float,
        maximum: float,
        value: float,
        step: float,
        display_only: bool = False,
    ) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(4)
        spin.setSingleStep(step)
        spin.setValue(value)
        if display_only:
            spin.valueChanged.connect(self.refresh_guided_render)
        else:
            spin.valueChanged.connect(self.on_guided_params_changed)
        return spin

    def _set_guided_controls_visible(self, visible: bool) -> None:
        for widget in getattr(self, "guided_controls", []):
            widget.setVisible(visible)

    def _build_coupled_3d_controls(self, controls: QGridLayout, start_row: int) -> None:
        self.coupled_3d_controls = []

        def add_control(label: str, widget, row: int, col: int) -> None:
            label_widget = QLabel(label)
            controls.addWidget(label_widget, row, col)
            controls.addWidget(widget, row, col + 1)
            self.coupled_3d_controls.extend([label_widget, widget])

        self.coupled_3d_interface_combo = QComboBox()
        self.coupled_3d_interface_combo.addItems([
            "sidecoupled_unidirectional",
            "through_cavity",
            "tapered_collector",
            "arc_coupler",
            "evanescent_notch",
        ])
        self.coupled_3d_interface_combo.currentTextChanged.connect(self.on_coupled_3d_params_changed)
        add_control("Interface", self.coupled_3d_interface_combo, start_row, 0)
        self.coupled_3d_radius_spin = self._coupled_3d_spin(0.2, 2.5, 1.1, 0.05)
        add_control("Cavity R", self.coupled_3d_radius_spin, start_row, 2)
        self.coupled_3d_guide_y_spin = self._coupled_3d_spin(-3.0, 3.0, -1.28, 0.05)
        add_control("Guide y", self.coupled_3d_guide_y_spin, start_row, 4)
        self.coupled_3d_guide_width_spin = self._coupled_3d_spin(0.05, 1.0, 0.20, 0.02)
        add_control("Guide width", self.coupled_3d_guide_width_spin, start_row, 6)

        self.coupled_3d_k_spin = self._coupled_3d_spin(0.5, 15.0, 5.0, 0.1)
        add_control("Target k", self.coupled_3d_k_spin, start_row + 1, 0)
        self.coupled_3d_n_device_spin = self._coupled_3d_spin(1.05, 4.0, 2.1, 0.05)
        add_control("n device", self.coupled_3d_n_device_spin, start_row + 1, 2)
        self.coupled_3d_thickness_spin = self._coupled_3d_spin(0.1, 2.0, 0.55, 0.05)
        add_control("Thickness", self.coupled_3d_thickness_spin, start_row + 1, 4)
        self.coupled_3d_vertical_extent_spin = self._coupled_3d_spin(0.2, 3.0, 1.0, 0.1)
        add_control("Vertical extent", self.coupled_3d_vertical_extent_spin, start_row + 1, 6)

        self.coupled_3d_qd_x_spin = self._coupled_3d_spin(-3.0, 3.0, 0.18, 0.05)
        add_control("QD x", self.coupled_3d_qd_x_spin, start_row + 2, 0)
        self.coupled_3d_qd_y_spin = self._coupled_3d_spin(-3.0, 3.0, 0.0, 0.05)
        add_control("QD y", self.coupled_3d_qd_y_spin, start_row + 2, 2)
        self.coupled_3d_qd_z_spin = self._coupled_3d_spin(-2.0, 2.0, 0.0, 0.05)
        add_control("QD z", self.coupled_3d_qd_z_spin, start_row + 2, 4)
        self.coupled_3d_num_modes_spin = QSpinBox()
        self.coupled_3d_num_modes_spin.setRange(1, 10)
        self.coupled_3d_num_modes_spin.setValue(6)
        self.coupled_3d_num_modes_spin.valueChanged.connect(self.on_coupled_3d_params_changed)
        add_control("Requested modes", self.coupled_3d_num_modes_spin, start_row + 2, 6)

        self.coupled_3d_transition_combo = QComboBox()
        for label, key in (
            ("X-like envelope surrogate", "bright_x"),
            ("Y-like envelope surrogate", "bright_y"),
            ("Circular + envelope surrogate", "sigma_plus"),
            ("Circular - envelope surrogate", "sigma_minus"),
            ("Z-mixed envelope surrogate", "z_mixed"),
        ):
            self.coupled_3d_transition_combo.addItem(label, key)
        self.coupled_3d_transition_combo.currentIndexChanged.connect(
            self.on_coupled_3d_params_changed
        )
        add_control("QD transition", self.coupled_3d_transition_combo, start_row + 3, 0)
        self.coupled_3d_qd_azimuth_spin = self._coupled_3d_spin(
            -180.0, 180.0, 0.0, 2.0, decimals=1
        )
        add_control("QD axis azimuth (deg)", self.coupled_3d_qd_azimuth_spin, start_row + 3, 2)
        self.coupled_3d_qd_tilt_spin = self._coupled_3d_spin(
            -89.0, 89.0, 0.0, 1.0, decimals=1
        )
        add_control("QD growth tilt (deg)", self.coupled_3d_qd_tilt_spin, start_row + 3, 4)
        self.coupled_3d_qd_irregularity_spin = self._coupled_3d_spin(
            0.0, 1.0, 0.08, 0.01, decimals=3
        )
        self.coupled_3d_qd_irregularity_spin.setToolTip(
            "Hermitian confinement-mixing amplitude; 0 restores separable 3D selection rules"
        )
        add_control("QD irregularity", self.coupled_3d_qd_irregularity_spin, start_row + 3, 6)

        self.coupled_3d_qd_lx_spin = self._coupled_3d_spin(
            1.0, 80.0, 18.0, 0.5, decimals=1
        )
        add_control("QD Lx (nm)", self.coupled_3d_qd_lx_spin, start_row + 4, 0)
        self.coupled_3d_qd_ly_spin = self._coupled_3d_spin(
            1.0, 80.0, 15.0, 0.5, decimals=1
        )
        add_control("QD Ly (nm)", self.coupled_3d_qd_ly_spin, start_row + 4, 2)
        self.coupled_3d_qd_lz_spin = self._coupled_3d_spin(
            1.0, 40.0, 4.0, 0.25, decimals=2
        )
        add_control("QD Lz (nm)", self.coupled_3d_qd_lz_spin, start_row + 4, 4)
        self.coupled_3d_qd_dipole_spin = self._coupled_3d_spin(
            0.0, 100.0, 25.0, 1.0, decimals=1
        )
        add_control("Dipole (D)", self.coupled_3d_qd_dipole_spin, start_row + 4, 6)

        self.coupled_3d_roughness_spin = self._coupled_3d_spin(
            0.0, 20.0, 1.5, 0.1, decimals=2
        )
        add_control("Roughness RMS (nm)", self.coupled_3d_roughness_spin, start_row + 5, 0)
        self.coupled_3d_correlation_spin = self._coupled_3d_spin(
            1.0, 500.0, 40.0, 2.0, decimals=1
        )
        add_control("Correlation (nm)", self.coupled_3d_correlation_spin, start_row + 5, 2)
        self.coupled_3d_loss_tangent_spin = self._coupled_3d_spin(
            0.0, 0.01, 2e-6, 1e-6, decimals=7
        )
        add_control("Material loss tan", self.coupled_3d_loss_tangent_spin, start_row + 5, 4)
        self.coupled_3d_detuning_spin = self._coupled_3d_spin(
            -500.0, 500.0, 0.0, 1.0, decimals=2
        )
        add_control("QD detuning (GHz)", self.coupled_3d_detuning_spin, start_row + 5, 6)

        self.coupled_3d_linewidth_spin = self._coupled_3d_spin(
            0.001, 100.0, 1.0, 0.1, decimals=3
        )
        add_control("QD linewidth (GHz)", self.coupled_3d_linewidth_spin, start_row + 6, 0)
        self.coupled_3d_q_rad_spin = self._coupled_3d_spin(
            100.0, 10_000_000.0, 250_000.0, 10_000.0, decimals=0
        )
        add_control("Radiation Q ref", self.coupled_3d_q_rad_spin, start_row + 6, 2)
        self.coupled_3d_q_ext_spin = self._coupled_3d_spin(
            100.0, 10_000_000.0, 45_000.0, 5_000.0, decimals=0
        )
        add_control("Zero-gap external Q", self.coupled_3d_q_ext_spin, start_row + 6, 4)
        self.coupled_3d_q_scat_spin = self._coupled_3d_spin(
            100.0, 20_000_000.0, 1_000_000.0, 25_000.0, decimals=0
        )
        add_control("1 nm scattering Q", self.coupled_3d_q_scat_spin, start_row + 6, 6)

        self.coupled_3d_mode_spin = QSpinBox()
        self.coupled_3d_mode_spin.setRange(1, 1)
        self.coupled_3d_mode_spin.valueChanged.connect(self.on_coupled_3d_mode_selected)
        add_control("Mode", self.coupled_3d_mode_spin, start_row + 7, 0)
        self.coupled_3d_display_combo = QComboBox()
        self.coupled_3d_display_combo.addItems(list(CoupledCavity3DWidget.DISPLAY_MODES))
        self.coupled_3d_display_combo.currentTextChanged.connect(self.refresh_coupled_3d_render)
        add_control("Display", self.coupled_3d_display_combo, start_row + 7, 2)
        self.coupled_3d_density_spin = QSpinBox()
        self.coupled_3d_density_spin.setRange(5, 45)
        self.coupled_3d_density_spin.setValue(19)
        self.coupled_3d_density_spin.valueChanged.connect(self.refresh_coupled_3d_render)
        add_control("Vector density", self.coupled_3d_density_spin, start_row + 7, 4)
        self.coupled_3d_scale_spin = self._coupled_3d_spin(0.05, 1.5, 0.42, 0.05, display_only=True)
        add_control("Vector scale", self.coupled_3d_scale_spin, start_row + 7, 6)

        self.coupled_3d_grid_n_spin = QSpinBox()
        self.coupled_3d_grid_n_spin.setRange(25, 161)
        self.coupled_3d_grid_n_spin.setSingleStep(4)
        self.coupled_3d_grid_n_spin.setValue(121)
        self.coupled_3d_grid_n_spin.valueChanged.connect(
            self.on_coupled_3d_params_changed
        )
        self.coupled_3d_grid_n_spin.setToolTip(
            "Transverse scalar-preview resolution; use refinement studies for quantitative comparisons"
        )
        add_control("Transverse grid N", self.coupled_3d_grid_n_spin, start_row + 8, 0)
        self.coupled_3d_grid_nz_spin = QSpinBox()
        self.coupled_3d_grid_nz_spin.setRange(7, 41)
        self.coupled_3d_grid_nz_spin.setSingleStep(2)
        self.coupled_3d_grid_nz_spin.setValue(17)
        self.coupled_3d_grid_nz_spin.valueChanged.connect(
            self.on_coupled_3d_params_changed
        )
        add_control("Vertical display N", self.coupled_3d_grid_nz_spin, start_row + 8, 2)

        self.coupled_3d_backend_combo = QComboBox()
        for descriptor in self.coupled_3d_adapter.available_backends():
            self.coupled_3d_backend_combo.addItem(
                descriptor.label,
                descriptor.backend_id,
            )
        self.coupled_3d_backend_combo.currentIndexChanged.connect(
            self._sync_coupled_backend_controls
        )
        add_control("Solver backend", self.coupled_3d_backend_combo, start_row + 8, 4)
        self.coupled_3d_vector_grid_spin = QSpinBox()
        self.coupled_3d_vector_grid_spin.setRange(41, 201)
        self.coupled_3d_vector_grid_spin.setSingleStep(10)
        self.coupled_3d_vector_grid_spin.setValue(81)
        self.coupled_3d_vector_grid_spin.valueChanged.connect(
            self.on_coupled_3d_params_changed
        )
        add_control("Vector grid N", self.coupled_3d_vector_grid_spin, start_row + 8, 6)

        self.coupled_3d_pml_thickness_spin = self._coupled_3d_spin(
            0.15, 1.5, 0.65, 0.05, decimals=2
        )
        add_control("PML thickness (um)", self.coupled_3d_pml_thickness_spin, start_row + 9, 0)
        self.coupled_3d_pml_order_spin = QSpinBox()
        self.coupled_3d_pml_order_spin.setRange(2, 6)
        self.coupled_3d_pml_order_spin.setValue(3)
        self.coupled_3d_pml_order_spin.valueChanged.connect(
            self.on_coupled_3d_params_changed
        )
        add_control("PML order", self.coupled_3d_pml_order_spin, start_row + 9, 2)
        self.coupled_3d_convergence_combo = QComboBox()
        self.coupled_3d_convergence_combo.addItem("Single solve", 1)
        self.coupled_3d_convergence_combo.addItem("2-level audit", 2)
        self.coupled_3d_convergence_combo.addItem("3-level audit", 3)
        self.coupled_3d_convergence_combo.currentIndexChanged.connect(
            self.on_coupled_3d_params_changed
        )
        add_control("Convergence", self.coupled_3d_convergence_combo, start_row + 9, 4)
        self.coupled_3d_convergence_tolerance_spin = self._coupled_3d_spin(
            0.005, 0.5, 0.08, 0.005, decimals=3
        )
        add_control("Relative tolerance", self.coupled_3d_convergence_tolerance_spin, start_row + 9, 6)

        self.coupled_3d_pml_strength_spin = self._coupled_3d_spin(
            0.5, 8.0, 3.0, 0.25, decimals=2
        )
        add_control("PML strength", self.coupled_3d_pml_strength_spin, start_row + 10, 0)
        self.coupled_3d_convergence_step_spin = QSpinBox()
        self.coupled_3d_convergence_step_spin.setRange(4, 40)
        self.coupled_3d_convergence_step_spin.setSingleStep(2)
        self.coupled_3d_convergence_step_spin.setValue(20)
        self.coupled_3d_convergence_step_spin.valueChanged.connect(
            self.on_coupled_3d_params_changed
        )
        add_control("Audit grid step", self.coupled_3d_convergence_step_spin, start_row + 10, 2)

        self.coupled_3d_solve_button = QPushButton("Solve QD / Cavity Modes")
        self.coupled_3d_solve_button.clicked.connect(self.solve_coupled_3d_modes)
        controls.addWidget(self.coupled_3d_solve_button, start_row + 11, 0, 1, 3)
        self.coupled_3d_controls.append(self.coupled_3d_solve_button)
        self.coupled_3d_next_button = QPushButton("Next Mode")
        self.coupled_3d_next_button.clicked.connect(self.next_coupled_3d_mode)
        controls.addWidget(self.coupled_3d_next_button, start_row + 11, 3, 1, 2)
        self.coupled_3d_controls.append(self.coupled_3d_next_button)
        self.coupled_3d_reset_camera_button = QPushButton("Reset Camera")
        self.coupled_3d_reset_camera_button.clicked.connect(self.coupled_cavity_3d.reset_camera)
        controls.addWidget(self.coupled_3d_reset_camera_button, start_row + 11, 5, 1, 3)
        self.coupled_3d_controls.append(self.coupled_3d_reset_camera_button)
        self._sync_coupled_backend_controls(mark_dirty=False)

    def _coupled_3d_spin(
        self,
        minimum: float,
        maximum: float,
        value: float,
        step: float,
        display_only: bool = False,
        decimals: int = 4,
    ) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(decimals)
        spin.setSingleStep(step)
        spin.setValue(value)
        if display_only:
            spin.valueChanged.connect(self.refresh_coupled_3d_render)
        else:
            spin.valueChanged.connect(self.on_coupled_3d_params_changed)
        return spin

    def _set_coupled_3d_controls_visible(self, visible: bool) -> None:
        for widget in getattr(self, "coupled_3d_controls", []):
            widget.setVisible(visible)

    def _sync_coupled_backend_controls(
        self,
        *_,
        mark_dirty: bool = True,
    ) -> None:
        vector_enabled = (
            self.coupled_3d_backend_combo.currentData()
            == "vector_pml_2p5d"
        )
        self.coupled_3d_grid_n_spin.setEnabled(not vector_enabled)
        for widget in (
            self.coupled_3d_vector_grid_spin,
            self.coupled_3d_pml_thickness_spin,
            self.coupled_3d_pml_order_spin,
            self.coupled_3d_convergence_combo,
            self.coupled_3d_convergence_tolerance_spin,
            self.coupled_3d_pml_strength_spin,
            self.coupled_3d_convergence_step_spin,
        ):
            widget.setEnabled(vector_enabled)
        self.coupled_3d_solve_button.setText(
            "Solve Vector-PML QNMs"
            if vector_enabled
            else "Solve QD / Cavity Modes"
        )
        if (
            hasattr(self, "mode_combo")
            and self.mode_combo.currentText() == COUPLED_CAVITY_3D_MODE
        ):
            self.model_badge.setText(
                "VECTOR QNM + PML"
                if vector_enabled
                else "REDUCED CALIBRATED MODEL"
            )
        if mark_dirty:
            if (
                hasattr(self, "mode_combo")
                and self.mode_combo.currentText() == COUPLED_CAVITY_3D_MODE
            ):
                self.on_coupled_3d_params_changed()
            else:
                self.coupled_3d_params_dirty = True
                self.coupled_3d_modes = []
                self.coupled_3d_result = None
                self.current_coupled_3d_field = None

    def _build_mzi_controls(self, controls: QGridLayout, start_row: int) -> None:
        self.mzi_controls = []
        self.mzi_mesh_layout_kind = "clements"
        self.mzi_program_mixing_angles: tuple[float, ...] = ()
        self.mzi_program_cell_phases: tuple[float, ...] = ()
        self.mzi_program_output_phases: tuple[float, ...] = ()
        self.mzi_program_target_unitary: tuple[tuple[complex, ...], ...] = ()
        self.mzi_program_target_probabilities: tuple[float, ...] = ()
        self.mzi_program_measured_scattering: tuple[tuple[complex, ...], ...] = ()

        def add_control(label: str, widget, row: int, col: int) -> None:
            label_widget = QLabel(label)
            controls.addWidget(label_widget, row, col)
            controls.addWidget(widget, row, col + 1)
            self.mzi_controls.extend([label_widget, widget])

        self.mzi_source_state_combo = QComboBox()
        self.mzi_source_state_combo.addItems(self.mzi_adapter.source_state_labels())
        self.mzi_source_state_combo.currentTextChanged.connect(self.on_mzi_params_changed)
        add_control("Source state", self.mzi_source_state_combo, start_row, 0)

        self.mzi_num_sources_spin = QSpinBox()
        self.mzi_num_sources_spin.setRange(1, 16)
        self.mzi_num_sources_spin.setValue(5)
        self.mzi_num_sources_spin.valueChanged.connect(self.on_mzi_source_count_changed)
        add_control("QD cavities", self.mzi_num_sources_spin, start_row, 2)

        sampling_widget = QWidget()
        sampling_layout = QHBoxLayout(sampling_widget)
        sampling_layout.setContentsMargins(0, 0, 0, 0)
        sampling_layout.setSpacing(3)
        self.mzi_source_sampling_combo = QComboBox()
        self.mzi_source_sampling_combo.addItems(
            ["Fixed", "Multimode", "Modes", "Phase"]
        )
        self.mzi_source_sampling_combo.setToolTip(
            "Choose one fixed mode, simultaneous modes, a random mode per shot, "
            "or a fixed mode with randomized cavity-relative phases."
        )
        self.mzi_source_sampling_combo.currentTextChanged.connect(
            self.on_mzi_source_sampling_changed
        )
        sampling_layout.addWidget(self.mzi_source_sampling_combo, stretch=3)
        self.mzi_source_mode_spin = QSpinBox()
        self.mzi_source_mode_spin.setRange(1, 5)
        self.mzi_source_mode_spin.setValue(1)
        self.mzi_source_mode_spin.setPrefix("m")
        self.mzi_source_mode_spin.setToolTip("Fixed array eigenmode")
        self.mzi_source_mode_spin.valueChanged.connect(self.on_mzi_params_changed)
        sampling_layout.addWidget(self.mzi_source_mode_spin, stretch=1)
        self.mzi_source_modes_edit = QLineEdit("1,2")
        self.mzi_source_modes_edit.setMaximumWidth(72)
        self.mzi_source_modes_edit.setPlaceholderText("1,2")
        self.mzi_source_modes_edit.setToolTip(
            "Comma-separated QD supermodes occupied simultaneously"
        )
        self.mzi_source_modes_edit.editingFinished.connect(self.on_mzi_params_changed)
        self.mzi_source_modes_edit.setEnabled(False)
        sampling_layout.addWidget(self.mzi_source_modes_edit, stretch=1)
        self.mzi_sampling_shots_spin = QSpinBox()
        self.mzi_sampling_shots_spin.setRange(32, 100000)
        self.mzi_sampling_shots_spin.setSingleStep(128)
        self.mzi_sampling_shots_spin.setValue(512)
        self.mzi_sampling_shots_spin.setPrefix("N")
        self.mzi_sampling_shots_spin.setToolTip("PNR shots accumulated in the RHS histogram")
        self.mzi_sampling_shots_spin.valueChanged.connect(self.on_mzi_params_changed)
        sampling_layout.addWidget(self.mzi_sampling_shots_spin, stretch=1)
        add_control("Source sampling", sampling_widget, start_row, 4)

        self.mzi_coupling_spin = self._mzi_spin(0.0, 2.0, 0.22, 0.02)
        add_control("Nearest-neighbor J", self.mzi_coupling_spin, start_row, 6)

        self.mzi_detuning_spin = self._mzi_spin(-1.0, 1.0, 0.03, 0.01)
        add_control("Detuning gradient", self.mzi_detuning_spin, start_row + 1, 0)
        self.mzi_source_phase_spin = self._mzi_spin(-np.pi, np.pi, 0.0, 0.05)
        add_control("Source phase step", self.mzi_source_phase_spin, start_row + 1, 2)
        self.mzi_brightness_spin = self._mzi_spin(0.0, 10.0, 1.0, 0.1)
        add_control("Mean photons", self.mzi_brightness_spin, start_row + 1, 4)
        self.mzi_collection_spin = self._mzi_spin(0.0, 1.0, 0.90, 0.02)
        add_control("Collection eta", self.mzi_collection_spin, start_row + 1, 6)

        self.mzi_bs1_spin = self._mzi_spin(0.0, 1.0, 0.50, 0.02)
        add_control("BS1 reflectivity", self.mzi_bs1_spin, start_row + 2, 0)
        self.mzi_arm_phase_spin = self._mzi_spin(-np.pi, np.pi, 0.0, 0.05)
        add_control("Arm phase", self.mzi_arm_phase_spin, start_row + 2, 2)
        self.mzi_bs2_spin = self._mzi_spin(0.0, 1.0, 0.50, 0.02)
        add_control("BS2 reflectivity", self.mzi_bs2_spin, start_row + 2, 4)
        self.mzi_output_port_combo = QComboBox()
        self.mzi_output_port_combo.addItems(
            [f"Port {index + 1}" for index in range(self.mzi_num_sources_spin.value())]
        )
        self.mzi_output_port_combo.setCurrentIndex(1)
        self.mzi_output_port_combo.currentTextChanged.connect(self.on_mzi_params_changed)
        add_control("Detector port", self.mzi_output_port_combo, start_row + 2, 6)

        self.mzi_circuit_combo = QComboBox()
        self.mzi_circuit_combo.addItems(
            [
                "Multimode mesh",
                "Addressable mesh",
                "Integrated directional couplers",
                "Ideal matrix",
            ]
        )
        self.mzi_circuit_combo.currentTextChanged.connect(self.on_mzi_params_changed)
        add_control("Circuit", self.mzi_circuit_combo, start_row + 3, 0)
        self.mzi_kappa_1_spin = self._mzi_spin(0.0, 4.0, np.pi / 4.0, 0.02)
        add_control("DC1 kappa", self.mzi_kappa_1_spin, start_row + 3, 2)
        self.mzi_length_1_spin = self._mzi_spin(0.0, 4.0, 1.0, 0.05)
        add_control("DC1 length", self.mzi_length_1_spin, start_row + 3, 4)
        self.mzi_kappa_2_spin = self._mzi_spin(0.0, 4.0, np.pi / 4.0, 0.02)
        add_control("DC2 kappa", self.mzi_kappa_2_spin, start_row + 3, 6)

        self.mzi_length_2_spin = self._mzi_spin(0.0, 4.0, 1.0, 0.05)
        add_control("DC2 length", self.mzi_length_2_spin, start_row + 4, 0)
        self.mzi_beta_spin = self._mzi_spin(0.2, 20.0, 6.0, 0.1)
        add_control("Propagation beta", self.mzi_beta_spin, start_row + 4, 2)
        self.mzi_delta_length_spin = self._mzi_spin(-6.0, 6.0, 0.0, 0.05)
        add_control("Arm delta L", self.mzi_delta_length_spin, start_row + 4, 4)
        self.mzi_loss_spin = self._mzi_spin(0.0, 1.5, 0.0, 0.01)
        add_control("Propagation loss", self.mzi_loss_spin, start_row + 4, 6)

        self.mzi_squeeze_spin = self._mzi_spin(0.0, 2.5, 0.80, 0.05)
        add_control("Squeeze r", self.mzi_squeeze_spin, start_row + 5, 0)
        self.mzi_detector_efficiency_spin = self._mzi_spin(0.0, 1.0, 0.90, 0.02)
        add_control("Detector eta", self.mzi_detector_efficiency_spin, start_row + 5, 2)
        self.mzi_guide_separation_spin = self._mzi_spin(0.45, 2.5, 1.20, 0.05)
        add_control("Guide separation", self.mzi_guide_separation_spin, start_row + 5, 4)
        self.mzi_guide_width_spin = self._mzi_spin(0.05, 0.40, 0.13, 0.01)
        add_control("Guide width", self.mzi_guide_width_spin, start_row + 5, 6)

        self.mzi_coupling_gap_spin = self._mzi_spin(0.08, 0.42, 0.28, 0.01)
        add_control("Coupling gap", self.mzi_coupling_gap_spin, start_row + 6, 0)

        self.mzi_mesh_phase_combo = QComboBox()
        self.mzi_mesh_phase_combo.addItems(
            [
                "Linear ramp",
                "Alternating",
                "Quadratic",
                "Common",
                "Addressed independent",
                "Layer multiplexed",
                "Global multiplexed",
            ]
        )
        self.mzi_mesh_phase_combo.currentTextChanged.connect(self.on_mzi_params_changed)
        add_control("Mesh phase", self.mzi_mesh_phase_combo, start_row + 6, 2)

        self.mzi_mesh_layers_spin = QSpinBox()
        self.mzi_mesh_layers_spin.setRange(0, 120)
        self.mzi_mesh_layers_spin.setValue(
            self._automatic_mzi_mesh_layers(self.mzi_num_sources_spin.value())
        )
        self.mzi_mesh_layers_spin.setReadOnly(True)
        self.mzi_mesh_layers_spin.setButtonSymbols(
            QSpinBox.ButtonSymbols.NoButtons
        )
        self.mzi_mesh_layers_spin.setToolTip(
            "Automatically follows the QD cavity count so the alternating mesh "
            "contains N(N-1)/2 addressable MZI cells"
        )
        add_control("Mesh layers", self.mzi_mesh_layers_spin, start_row + 6, 4)

        self.mzi_squeeze_db_spin = self._mzi_spin(0.0, 15.0, 10.0, 0.25)
        add_control("Squeeze dB", self.mzi_squeeze_db_spin, start_row + 6, 6)

        self.mzi_gkp_feedforward_check = QCheckBox()
        self.mzi_gkp_feedforward_check.stateChanged.connect(self.on_mzi_params_changed)
        add_control("Feedforward", self.mzi_gkp_feedforward_check, start_row + 7, 0)

        self.mzi_phase_multiplier_spin = self._mzi_spin(-4.0, 4.0, 1.0, 0.05)
        add_control("Phase multiplier", self.mzi_phase_multiplier_spin, start_row + 7, 2)

        self.mzi_pnr_pattern_edit = QLineEdit("3,3,3")
        self.mzi_pnr_pattern_edit.editingFinished.connect(self.on_mzi_params_changed)
        add_control("PNR pattern", self.mzi_pnr_pattern_edit, start_row + 7, 4)

        self.mzi_fock_cutoff_spin = QSpinBox()
        self.mzi_fock_cutoff_spin.setRange(1, 6)
        self.mzi_fock_cutoff_spin.setValue(2)
        self.mzi_fock_cutoff_spin.valueChanged.connect(self.on_mzi_params_changed)
        add_control("Fock cutoff", self.mzi_fock_cutoff_spin, start_row + 7, 6)

        self.mzi_core_index_spin = self._mzi_spin(1.45, 4.0, 2.10, 0.01)
        add_control("Core index", self.mzi_core_index_spin, start_row + 8, 0)
        self.mzi_cladding_index_spin = self._mzi_spin(1.0, 3.9, 1.44, 0.01)
        add_control("Clad index", self.mzi_cladding_index_spin, start_row + 8, 2)
        self.mzi_wavelength_spin = self._mzi_spin(0.4, 3.0, 1.55, 0.01)
        add_control("Wavelength", self.mzi_wavelength_spin, start_row + 8, 4)
        self.mzi_heater_delta_spin = self._mzi_spin(-80.0, 120.0, 0.0, 1.0)
        add_control("Heater dT", self.mzi_heater_delta_spin, start_row + 8, 6)

        self.mzi_material_loss_spin = self._mzi_spin(0.0, 5.0, 0.0, 0.02)
        add_control("Material loss", self.mzi_material_loss_spin, start_row + 9, 0)
        self.mzi_coupler_loss_spin = self._mzi_spin(0.0, 2.0, 0.0, 0.01)
        add_control("Coupler loss", self.mzi_coupler_loss_spin, start_row + 9, 2)

        self.mzi_convergence_cutoff_spin = QSpinBox()
        self.mzi_convergence_cutoff_spin.setRange(1, 96)
        self.mzi_convergence_cutoff_spin.setValue(8)
        self.mzi_convergence_cutoff_spin.valueChanged.connect(self.on_mzi_params_changed)
        add_control("Convergence cutoff", self.mzi_convergence_cutoff_spin, start_row + 9, 4)

        self.mzi_poly_order_max_spin = QSpinBox()
        self.mzi_poly_order_max_spin.setRange(1, 12)
        self.mzi_poly_order_max_spin.setValue(5)
        self.mzi_poly_order_max_spin.valueChanged.connect(self.on_mzi_params_changed)
        add_control("Polyrobin max", self.mzi_poly_order_max_spin, start_row + 9, 6)

        self.mzi_emission_probability_spin = self._mzi_spin(0.0, 1.0, 1.0, 0.01)
        add_control("Emission probability", self.mzi_emission_probability_spin, start_row + 10, 0)

        self.mzi_multiphoton_fraction_spin = self._mzi_spin(0.0, 1.0, 0.0, 0.01)
        add_control("Two-photon fraction", self.mzi_multiphoton_fraction_spin, start_row + 10, 2)

        self.mzi_quantum_view_combo = QComboBox()
        self.mzi_quantum_view_combo.addItems(
            [
                "Probability amplitude",
                "Photon number / HOM",
                "Photon number / collapse",
                "Photon intensity",
            ]
        )
        self.mzi_quantum_view_combo.currentTextChanged.connect(self.refresh_mzi_render)
        add_control("Quantum view", self.mzi_quantum_view_combo, start_row + 10, 4)

        self.mzi_indistinguishability_spin = self._mzi_spin(0.0, 1.0, 1.0, 0.02)
        self.mzi_indistinguishability_spin.setToolTip(
            "Photon wave-packet overlap: 1 retains all Gaussian inter-mode correlations; "
            "0 retains only the one-mode marginals"
        )
        add_control("Photon overlap", self.mzi_indistinguishability_spin, start_row + 10, 6)

        self.mzi_hybrid_loading_spin = self._mzi_spin(0.0, 1.0, 0.5, 0.02)
        self.mzi_hybrid_loading_spin.setToolTip("Mean cap-2 Poisson excitation loading per pulse")
        add_control("QD mean loading", self.mzi_hybrid_loading_spin, start_row + 11, 0)

        self.mzi_hybrid_linewidth_spin = self._mzi_spin(0.0001, 20.0, 0.2, 0.01)
        self.mzi_hybrid_linewidth_spin.setToolTip("Exciton Lorentzian FWHM in meV")
        add_control("QD linewidth (meV)", self.mzi_hybrid_linewidth_spin, start_row + 11, 2)

        self.mzi_hybrid_lifetime_spin = self._mzi_spin(0.01, 100.0, 1.0, 0.05)
        self.mzi_hybrid_lifetime_spin.setToolTip("Radiative lifetime used for the temporal photon mode")
        add_control("QD lifetime (ns)", self.mzi_hybrid_lifetime_spin, start_row + 11, 4)

        self.mzi_hybrid_background_spin = self._mzi_spin(0.0, 0.25, 0.02, 0.005)
        self.mzi_hybrid_background_spin.setToolTip("Independent Poisson background mean per pulse")
        add_control("QD background", self.mzi_hybrid_background_spin, start_row + 11, 6)

        self.mzi_refresh_button = QPushButton("Recompute Interferometer")
        self.mzi_refresh_button.clicked.connect(self.refresh_mzi_pipeline)
        controls.addWidget(self.mzi_refresh_button, start_row + 12, 0, 1, 2)
        self.mzi_controls.append(self.mzi_refresh_button)

        self.mzi_next_mode_button = QPushButton("New Sample")
        self.mzi_next_mode_button.setToolTip(
            "Advance the random seed while keeping the physical MZI configuration fixed"
        )
        self.mzi_next_mode_button.clicked.connect(self.resample_mzi_outputs)
        controls.addWidget(self.mzi_next_mode_button, start_row + 12, 2, 1, 2)
        self.mzi_controls.append(self.mzi_next_mode_button)

        self.mzi_balanced_button = QPushButton("Strict Ideal Comparison")
        self.mzi_balanced_button.setToolTip(
            "Set balanced couplers, zero modeled loss, unit collection/detection, and "
            "unit photon overlap for direct comparison with an ideal unitary notebook"
        )
        self.mzi_balanced_button.clicked.connect(self.set_balanced_mzi)
        controls.addWidget(self.mzi_balanced_button, start_row + 12, 4, 1, 2)
        self.mzi_controls.append(self.mzi_balanced_button)

    def _mzi_spin(
        self,
        minimum: float,
        maximum: float,
        value: float,
        step: float,
    ) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(4)
        spin.setSingleStep(step)
        spin.setValue(value)
        spin.valueChanged.connect(self.on_mzi_params_changed)
        return spin

    def _set_mzi_controls_visible(self, visible: bool) -> None:
        for widget in getattr(self, "mzi_controls", []):
            widget.setVisible(visible)

    def _set_state_controls_visible(self, visible: bool) -> None:
        for widget in getattr(self, "state_controls", []):
            widget.setVisible(visible)

    def _is_photonic_surface_mode(self) -> bool:
        return self.mode_combo.currentText() in PHOTONIC_SURFACE_MODES

    def _configure_photonic_controls_for_mode(self, poly_robin: bool, entering: bool = False) -> None:
        if poly_robin:
            self.photonic_kernel_combo.blockSignals(True)
            self.photonic_kernel_combo.setCurrentText("poly_robin")
            self.photonic_kernel_combo.blockSignals(False)
            if entering or self.photonic_view_combo.currentText() == "Allowed Mode":
                self.photonic_view_combo.blockSignals(True)
                self.photonic_view_combo.setCurrentText("Poly Robin Potential")
                self.photonic_view_combo.blockSignals(False)
            self.last_photonic_response_view = self.photonic_view_combo.currentText()
        self.photonic_kernel_combo.setEnabled(not poly_robin)
        self.poly_solver_combo.setEnabled(poly_robin)
        self.photonic_modes_button.setEnabled(True)
        self.photonic_modes_button.setText("Solve Robin Modes" if poly_robin else "Solve Modes")

    def on_mode_changed(self, mode: str) -> None:
        photonic = mode in PHOTONIC_SURFACE_MODES
        poly_robin = mode == POLY_ROBIN_MODE
        em_barrier = mode == EM_BARRIER_MODE
        potential_barrier = mode == POTENTIAL_BARRIER_MODE
        vdp = mode == VAN_DER_PAUW_MODE
        em_3d = mode == EM_SLAB_3D_MODE
        guided = mode == GUIDED_VOLUME_3D_MODE
        coupled_3d = mode == COUPLED_CAVITY_3D_MODE
        mzi = mode == MZI_MODE
        if not coupled_3d and self._coupled_3d_vector_solve_running:
            self._coupled_3d_solve_token += 1
        if coupled_3d:
            self._sync_coupled_backend_controls(mark_dirty=False)
        else:
            self.model_badge.setText("REDUCED CALIBRATED MODEL")
        self.start_button.setText("Animate wave packet" if mzi else "Start")
        self.pause_button.setText("Pause packet" if mzi else "Pause")
        self._set_photonic_controls_visible(photonic)
        self._set_em_barrier_controls_visible(em_barrier)
        self._set_potential_barrier_controls_visible(potential_barrier)
        self._set_vdp_controls_visible(vdp)
        self._set_em_3d_controls_visible(em_3d)
        self._set_guided_controls_visible(guided)
        self._set_coupled_3d_controls_visible(coupled_3d)
        self._set_mzi_controls_visible(mzi)
        if photonic:
            self._configure_photonic_controls_for_mode(poly_robin, entering=True)
        self._set_state_controls_visible(
            not (photonic or em_barrier or potential_barrier or vdp or em_3d or guided or coupled_3d or mzi)
        )
        self.visualizer.view.setVisible(
            not (photonic or em_barrier or potential_barrier or vdp or em_3d or guided or coupled_3d or mzi)
        )
        self.waveform_scope.setVisible(not (em_3d or guided or coupled_3d or mzi))
        self.em_barrier_analysis.setVisible(em_barrier or potential_barrier)
        self.em_field_3d.setVisible(em_3d)
        self.guided_mode_3d.setVisible(guided)
        self.coupled_cavity_3d.setVisible(coupled_3d)
        self.mach_zehnder_qd.setVisible(mzi)
        QTimer.singleShot(0, self._resize_controls_for_visible_content)
        if photonic:
            self.pause_simulation()
            self.refresh_photonic_pipeline()
            return
        if em_barrier:
            self.pause_simulation()
            self.refresh_em_barrier_pipeline()
            return
        if potential_barrier:
            self.pause_simulation()
            self.refresh_potential_barrier_pipeline()
            return
        if vdp:
            self.pause_simulation()
            self.refresh_vdp_pipeline()
            return
        if em_3d:
            self.pause_simulation()
            self.refresh_em_3d_pipeline()
            return
        if guided:
            self.pause_simulation()
            if self.guided_params_dirty or not self.guided_modes:
                self.solve_guided_modes()
            else:
                self.show_guided_mode(self.guided_mode_index)
            return
        if coupled_3d:
            self.pause_simulation()
            if self.coupled_3d_params_dirty or not self.coupled_3d_modes:
                self.solve_coupled_3d_modes()
            else:
                self.show_coupled_3d_mode(self.coupled_3d_mode_index)
            return
        if mzi:
            self.pause_simulation()
            self.on_mzi_params_changed()
            return
        if mode == ANALYTIC_ORBITAL_MODE:
            self.pause_simulation()
            self.regenerate_analytic_state()
        else:
            self.grid_size = self.numerical_grid_size
            self.x = self.simulation.x
            self.y = self.simulation.y
            self.z = self.simulation.z
            self.domain_extent = 1.0
            self.current_state_3d = self.simulation.psi.copy()
            self.visualizer.fit_to_volume(self.x, self.y, self.z)
            self.refresh_pipeline()

    def on_orbital_controls_changed(self) -> None:
        self._update_quantum_ranges()
        if self.mode_combo.currentText() == "Analytic Orbital":
            self.regenerate_analytic_state()

    def _update_quantum_ranges(self) -> None:
        n = self.n_spin.value()
        self.l_spin.blockSignals(True)
        self.l_spin.setRange(0, n - 1)
        if self.l_spin.value() > n - 1:
            self.l_spin.setValue(n - 1)
        self.l_spin.blockSignals(False)

        l = self.l_spin.value()
        self.m_spin.blockSignals(True)
        self.m_spin.setRange(-l, l)
        if self.m_spin.value() < -l or self.m_spin.value() > l:
            self.m_spin.setValue(l)
        self.m_spin.blockSignals(False)

    def _set_orbital_controls(self, index: OrbitalIndex) -> None:
        self.n_spin.blockSignals(True)
        self.l_spin.blockSignals(True)
        self.m_spin.blockSignals(True)
        self.n_spin.setValue(index.n)
        self.l_spin.setRange(0, index.n - 1)
        self.l_spin.setValue(index.l)
        self.m_spin.setRange(-index.l, index.l)
        self.m_spin.setValue(index.m)
        self.n_spin.blockSignals(False)
        self.l_spin.blockSignals(False)
        self.m_spin.blockSignals(False)

    def regenerate_analytic_state(self) -> None:
        try:
            self.current_index = OrbitalIndex(
                n=self.n_spin.value(),
                l=self.l_spin.value(),
                m=self.m_spin.value(),
            )
            psi = self._generate_analytic_state(self.current_index)
            self.current_state_3d = normalize_wavefunction(psi, self.x, self.y, self.z)
        except ValueError as exc:
            self.info_label.setText(str(exc))
            return
        self.visualizer.fit_to_volume(self.x, self.y, self.z)
        self.refresh_pipeline()

    def _generate_analytic_state(self, index: OrbitalIndex) -> np.ndarray:
        extent = self._orbital_display_extent(index)
        self.current_orbital_a0 = self._orbital_display_a0(index, extent)
        self._set_coordinate_domain(extent, grid_size=self.orbital_grid_size)
        return hydrogenic_orbital(
            index.n,
            index.l,
            index.m,
            self.x,
            self.y,
            self.z,
            a0=self.current_orbital_a0,
        )

    def _initial_orbital_extent(self, index: OrbitalIndex) -> float:
        radial_scale = self.orbital_a0 * index.n**2
        node_scale = self.orbital_a0 * max(1, index.k + 1) * index.n
        return max(2.0, 1.35 * radial_scale, 1.8 * node_scale)

    def _orbital_display_extent(self, index: OrbitalIndex) -> float:
        radial_factor = self._orbital_radial_display_factor(index)
        unclipped = 1.18 * self.orbital_a0 * radial_factor
        return float(np.clip(unclipped, 1.45, self.orbital_extent_limit))

    def _orbital_display_a0(self, index: OrbitalIndex, extent: float) -> float:
        radial_factor = self._orbital_radial_display_factor(index)
        target_peak = 0.60 * extent
        return float(min(self.orbital_a0, target_peak / max(radial_factor, 1e-9)))

    @staticmethod
    def _orbital_radial_display_factor(index: OrbitalIndex) -> float:
        if index.l == 0:
            return float(index.n * max(index.k + 1, 1))
        return float(index.n * max(index.l, 1))

    def _set_coordinate_domain(self, extent: float, grid_size: int | None = None) -> None:
        self.domain_extent = float(extent)
        if grid_size is not None:
            self.grid_size = int(grid_size)
        axis = np.linspace(-self.domain_extent, self.domain_extent, self.grid_size)
        self.x, self.y, self.z = np.meshgrid(axis, axis, axis, indexing="ij")

    def _current_grid_spacing(self) -> float:
        if self.x.shape[0] < 2:
            return 0.0
        return abs(float(self.x[1, 0, 0] - self.x[0, 0, 0]))

    @staticmethod
    def _boundary_activity_ratio(psi: np.ndarray, shell: int = 2) -> float:
        magnitude = np.abs(psi)
        if magnitude.size == 0:
            return 0.0
        shell = max(1, min(shell, min(magnitude.shape) // 4))
        boundary = np.zeros(magnitude.shape, dtype=bool)
        boundary[:shell, :, :] = True
        boundary[-shell:, :, :] = True
        boundary[:, :shell, :] = True
        boundary[:, -shell:, :] = True
        boundary[:, :, :shell] = True
        boundary[:, :, -shell:] = True
        interior_max = float(magnitude[~boundary].max()) if np.any(~boundary) else float(magnitude.max())
        boundary_max = float(magnitude[boundary].max()) if np.any(boundary) else 0.0
        return boundary_max / (interior_max + 1e-12)

    def next_circular_state(self) -> None:
        next_n = min(self.n_spin.maximum(), self.n_spin.value() + 1)
        self.mode_combo.setCurrentText("Analytic Orbital")
        self._set_orbital_controls(circular_state(next_n))
        self.regenerate_analytic_state()

    def refresh_pipeline(self) -> None:
        if self._is_photonic_surface_mode():
            self.refresh_photonic_pipeline()
            return
        if self.mode_combo.currentText() == "Plane Wave / Dielectric Barrier Test":
            self.refresh_em_barrier_pipeline()
            return
        if self.mode_combo.currentText() == POTENTIAL_BARRIER_MODE:
            self.refresh_potential_barrier_pipeline()
            return
        if self.mode_combo.currentText() == VAN_DER_PAUW_MODE:
            self.refresh_vdp_pipeline()
            return
        if self.mode_combo.currentText() == "3D Maxwell E/H/B Dielectric Slab":
            self.refresh_em_3d_pipeline()
            return
        if self.mode_combo.currentText() == "3D Guided Volume Modes / Fiber":
            if self.guided_params_dirty or not self.guided_modes:
                self.solve_guided_modes()
            else:
                self.refresh_guided_render()
            return
        if self.mode_combo.currentText() == "3D Coupled Cavity / Waveguide Modes":
            if self.coupled_3d_params_dirty or not self.coupled_3d_modes:
                self.solve_coupled_3d_modes()
            else:
                self.refresh_coupled_3d_render()
            return
        if self.mode_combo.currentText() == "QD Array / Mach-Zehnder Wigner Modes":
            self.refresh_mzi_pipeline()
            return
        if self.current_state_3d is None:
            self.current_state_3d = self.simulation.psi.copy()

        component = self._component_key()
        projection_name = self.projection_combo.currentText()
        kernel = kernel_for_name(projection_name, component=component)
        self.current_observable_2d = kernel.project(self.current_state_3d)
        self.waveform_scope.setData(self.current_observable_2d)
        self.waveform_scope.setOverlay(None)

        if self.volume_source_combo.currentText() == "FFT Observable":
            self.current_observable_3d = FFTProjection(output_dimension=3).project(self.current_state_3d)
        else:
            self.current_observable_3d = None

        self.refresh_3d_view()
        self.waveform_scope.update()
        self._update_status()

    def refresh_3d_view(self) -> None:
        if self.current_state_3d is None:
            return
        if self.current_observable_3d is not None:
            volume = self.current_observable_3d
        else:
            volume = self._state_volume_for_display()
        self.visualizer.update(volume, self.x, self.y, self.z)
        self.visualizer.view.update()

    def on_em_barrier_view_changed(self, _view_name: str) -> None:
        if self.mode_combo.currentText() != "Plane Wave / Dielectric Barrier Test":
            return
        self.refresh_em_barrier_observable()

    def on_em_barrier_params_changed(self, *_) -> None:
        if not hasattr(self, "mode_combo") or self.mode_combo.currentText() != "Plane Wave / Dielectric Barrier Test":
            return
        if self.simulation_running:
            self.timer.stop()
            self.simulation_running = False
        self.refresh_em_barrier_pipeline()

    def refresh_em_barrier_pipeline(self) -> None:
        if not hasattr(self, "mode_combo") or self.mode_combo.currentText() != "Plane Wave / Dielectric Barrier Test":
            return
        try:
            self.current_em_barrier_field = self.em_barrier_adapter.generate_field(self._em_barrier_params())
            self.current_em_barrier_metrics = self.em_barrier_adapter.metrics(self.current_em_barrier_field)
            self.refresh_em_barrier_observable()
        except Exception as exc:
            self.info_label.setText(f"EM barrier error: {exc}")

    def refresh_em_barrier_observable(self) -> None:
        if self.current_em_barrier_field is None:
            return
        observable = self.em_barrier_adapter.observable(
            self.current_em_barrier_field,
            self.em_barrier_view_combo.currentText(),
            phase_offset=self.em_barrier_animation_phase,
        )
        self.current_observable_2d = observable
        self.current_observable_3d = None
        self.waveform_scope.setData(observable)
        overlay = self.em_barrier_adapter.overlay_spec(self.current_em_barrier_field)
        overlay["title"] = f"Plane wave / dielectric slab - {self.em_barrier_view_combo.currentText()}"
        self.waveform_scope.setOverlay(overlay)
        self.em_barrier_analysis.set_field(
            self.current_em_barrier_field,
            phase_offset=self.em_barrier_animation_phase,
        )
        self.progress_bar.setValue(int(100.0 * self.em_barrier_animation_phase / (2.0 * np.pi)))
        self._update_status()

    def _em_barrier_params(self) -> dict:
        return {
            "n_left": self.em_n_left_spin.value(),
            "n_barrier": self.em_n_barrier_spin.value(),
            "n_right": self.em_n_right_spin.value(),
            "wavelength": self.em_wavelength_spin.value(),
            "barrier_width": self.em_barrier_width_spin.value(),
            "barrier_center": self.em_barrier_center_spin.value(),
            "x_extent": 4.0,
            "y_extent": 2.0,
            "grid_nx": 320,
            "grid_ny": 160,
        }

    def on_potential_barrier_view_changed(self, _view_name: str) -> None:
        if self.mode_combo.currentText() != POTENTIAL_BARRIER_MODE:
            return
        self.refresh_potential_barrier_observable()

    def on_potential_barrier_params_changed(self, *_) -> None:
        if not hasattr(self, "mode_combo") or self.mode_combo.currentText() != POTENTIAL_BARRIER_MODE:
            return
        if self.simulation_running:
            self.timer.stop()
            self.simulation_running = False
        self.refresh_potential_barrier_pipeline()

    def refresh_potential_barrier_pipeline(self) -> None:
        if not hasattr(self, "mode_combo") or self.mode_combo.currentText() != POTENTIAL_BARRIER_MODE:
            return
        try:
            self.current_potential_barrier_field = self.potential_barrier_adapter.generate_field(
                self._potential_barrier_params()
            )
            self.current_potential_barrier_metrics = self.potential_barrier_adapter.metrics(
                self.current_potential_barrier_field
            )
            self.refresh_potential_barrier_observable()
        except Exception as exc:
            self.info_label.setText(f"Potential barrier error: {exc}")

    def refresh_potential_barrier_observable(self) -> None:
        if self.current_potential_barrier_field is None:
            return
        observable = self.potential_barrier_adapter.observable(
            self.current_potential_barrier_field,
            self.potential_barrier_view_combo.currentText(),
            phase_offset=self.potential_barrier_animation_phase,
        )
        self.current_observable_2d = observable
        self.current_observable_3d = None
        self.waveform_scope.setData(observable)
        overlay = self.potential_barrier_adapter.overlay_spec(self.current_potential_barrier_field)
        overlay["title"] = f"Plane wave / potential barrier - {self.potential_barrier_view_combo.currentText()}"
        self.waveform_scope.setOverlay(overlay)
        self.em_barrier_analysis.set_field(
            self.current_potential_barrier_field,
            phase_offset=self.potential_barrier_animation_phase,
        )
        self.progress_bar.setValue(int(100.0 * self.potential_barrier_animation_phase / (2.0 * np.pi)))
        self._update_status()

    def _potential_barrier_params(self) -> dict:
        return {
            "energy": self.potential_energy_spin.value(),
            "potential_left": self.potential_left_spin.value(),
            "potential_barrier": self.potential_barrier_spin.value(),
            "potential_right": self.potential_right_spin.value(),
            "barrier_width": self.potential_barrier_width_spin.value(),
            "barrier_center": self.potential_barrier_center_spin.value(),
            "array_backend": self.potential_backend_combo.currentText(),
            "x_extent": 4.0,
            "y_extent": 2.0,
            "grid_nx": 320,
            "grid_ny": 160,
        }

    def on_vdp_view_changed(self, _view_name: str) -> None:
        if self.mode_combo.currentText() != VAN_DER_PAUW_MODE:
            return
        self.refresh_vdp_observable()

    def on_vdp_params_changed(self, *_) -> None:
        if not hasattr(self, "mode_combo") or self.mode_combo.currentText() != VAN_DER_PAUW_MODE:
            return
        if self.simulation_running:
            self.timer.stop()
            self.simulation_running = False
        self.refresh_vdp_pipeline()

    def refresh_vdp_pipeline(self) -> None:
        if not hasattr(self, "mode_combo") or self.mode_combo.currentText() != VAN_DER_PAUW_MODE:
            return
        try:
            self.current_vdp_field = self.vdp_adapter.generate_field(self._vdp_params())
            self.current_vdp_metrics = self.vdp_adapter.metrics(self.current_vdp_field)
            self.refresh_vdp_observable()
        except Exception as exc:
            self.info_label.setText(f"Van der Pauw error: {exc}")

    def refresh_vdp_observable(self) -> None:
        if self.current_vdp_field is None:
            return
        observable = self.vdp_adapter.observable(
            self.current_vdp_field,
            self.vdp_view_combo.currentText(),
        )
        self.current_observable_2d = observable
        self.current_observable_3d = None
        self.waveform_scope.setData(observable)
        overlay = self.vdp_adapter.overlay_spec(self.current_vdp_field)
        overlay["title"] = f"Van der Pauw / Hall sheet - {self.vdp_view_combo.currentText()}"
        self.waveform_scope.setOverlay(overlay)
        self.progress_bar.setValue(int(100.0 * self.vdp_lead_case_spin.value() / 8.0))
        self._update_status()

    def _vdp_params(self) -> dict:
        backend = "tdgl_relaxation" if self.vdp_backend_combo.currentText().startswith("TDGL") else "sheet"
        return {
            "film_width": 1.0,
            "film_height": 1.0,
            "film_thickness": self.vdp_thickness_nm_spin.value() * 1e-9,
            "rho_normal": self.vdp_rho_uohm_cm_spin.value() * 1e-8,
            "rho_floor": 1e-14,
            "temperature": self.vdp_temperature_spin.value(),
            "critical_temperature": 15.0,
            "transition_width": 0.3,
            "hall_coefficient": self.vdp_hall_e10_spin.value() * 1e-10,
            "magnetic_field": self.vdp_b_field_spin.value(),
            "excitation_current": self.vdp_current_ua_spin.value() * 1e-6,
            "contact_radius_fraction": self.vdp_contact_percent_spin.value() / 100.0,
            "lead_case": self.vdp_lead_case_spin.value(),
            "solver_backend": backend,
            "gl_iterations": self.vdp_gl_iterations_spin.value(),
            "gl_disorder_strength": self.vdp_gl_disorder_spin.value(),
            "gl_weak_link_strength": self.vdp_gl_weak_link_spin.value(),
            "gl_josephson_coupling": self.vdp_gl_josephson_spin.value(),
            "gl_superfluid_weight": self.vdp_gl_superfluid_spin.value(),
            "gl_vortex_count": self.vdp_gl_vortices_spin.value(),
            "gl_grain_count": self.vdp_gl_grains_spin.value(),
            "gl_grain_boundary_width": self.vdp_gl_boundary_width_spin.value() / 100.0,
            "gl_initial_noise": self.vdp_gl_noise_spin.value(),
            "gl_seed": self.vdp_gl_seed_spin.value(),
            "grid_nx": 81,
            "grid_ny": 81,
        }

    def on_em_3d_display_changed(self, *_) -> None:
        if not hasattr(self, "mode_combo") or self.mode_combo.currentText() != "3D Maxwell E/H/B Dielectric Slab":
            return
        self.refresh_em_3d_render()

    def on_em_3d_params_changed(self, *_) -> None:
        if not hasattr(self, "mode_combo") or self.mode_combo.currentText() != "3D Maxwell E/H/B Dielectric Slab":
            return
        if self.simulation_running:
            self.timer.stop()
            self.simulation_running = False
        self.refresh_em_3d_pipeline()

    def refresh_em_3d_pipeline(self) -> None:
        if not hasattr(self, "mode_combo") or self.mode_combo.currentText() != "3D Maxwell E/H/B Dielectric Slab":
            return
        try:
            self.current_em_3d_field = self.em_3d_adapter.generate_field(self._em_3d_params())
            self.current_em_3d_metrics = self.em_3d_adapter.metrics(self.current_em_3d_field)
            self.refresh_em_3d_render()
        except Exception as exc:
            self.info_label.setText(f"3D Maxwell slab error: {exc}")

    def refresh_em_3d_render(self) -> None:
        if self.current_em_3d_field is None:
            return
        self.em_field_3d.set_field(
            self.current_em_3d_field,
            phase_offset=self.em_3d_animation_phase,
            display_mode=self.em_3d_display_combo.currentText(),
            vector_density=self.em_3d_density_spin.value(),
            vector_scale=self.em_3d_scale_spin.value(),
        )
        self.progress_bar.setValue(int(100.0 * self.em_3d_animation_phase / (2.0 * np.pi)))
        self._update_status()

    def _em_3d_params(self) -> dict:
        return {
            "n_left": self.em_3d_n_left_spin.value(),
            "n_barrier": self.em_3d_n_barrier_spin.value(),
            "n_right": self.em_3d_n_right_spin.value(),
            "wavelength": self.em_3d_wavelength_spin.value(),
            "barrier_width": self.em_3d_barrier_width_spin.value(),
            "barrier_center": self.em_3d_barrier_center_spin.value(),
            "polarization_angle_deg": self.em_3d_polarization_spin.value(),
            "x_extent": 4.0,
            "transverse_extent": 1.25,
            "grid_nx": 241,
            "grid_ny": 5,
            "grid_nz": 5,
        }

    def on_guided_params_changed(self, *_) -> None:
        if not hasattr(self, "mode_combo") or self.mode_combo.currentText() != "3D Guided Volume Modes / Fiber":
            return
        if self.simulation_running:
            self.timer.stop()
            self.simulation_running = False
        self.guided_params_dirty = True
        self.guided_modes = []
        self.guided_mode_result = None
        self.current_guided_field = None
        self.info_label.setText("Guided-volume parameters changed. Select Solve Allowed Modes.")

    def solve_guided_modes(self, *_) -> None:
        if not hasattr(self, "mode_combo") or self.mode_combo.currentText() != "3D Guided Volume Modes / Fiber":
            return
        try:
            self.info_label.setText("Solving transverse guided modes between the cladding and core light lines...")
            result = self.guided_adapter.solve(
                self._guided_params(),
                num_modes=self.guided_num_modes_spin.value(),
            )
            self.guided_mode_result = result
            self.guided_modes = result.modes
            self.guided_params_dirty = False
            if not self.guided_modes:
                self.current_guided_field = None
                self.info_label.setText(
                    f"No guided modes found for V={result.params.v_number:.3f}. "
                    "Increase core radius/index contrast or reduce wavelength."
                )
                return
            self.guided_mode_index = 0
            self.guided_mode_spin.blockSignals(True)
            self.guided_mode_spin.setRange(1, len(self.guided_modes))
            self.guided_mode_spin.setValue(1)
            self.guided_mode_spin.blockSignals(False)
            self.show_guided_mode(0)
        except Exception as exc:
            self.guided_params_dirty = True
            self.info_label.setText(f"Guided-volume mode error: {exc}")

    def on_guided_mode_selected(self, value: int) -> None:
        if not hasattr(self, "mode_combo") or self.mode_combo.currentText() != "3D Guided Volume Modes / Fiber":
            return
        if self.guided_modes:
            self.show_guided_mode(int(value) - 1)

    def next_guided_mode(self) -> None:
        if not self.guided_modes:
            self.solve_guided_modes()
            return
        next_index = (self.guided_mode_index + 1) % len(self.guided_modes)
        self.guided_mode_spin.setValue(next_index + 1)

    def show_guided_mode(self, index: int) -> None:
        if not self.guided_modes:
            return
        self.guided_mode_index = int(np.clip(index, 0, len(self.guided_modes) - 1))
        mode = self.guided_modes[self.guided_mode_index]
        self.current_guided_field = self.guided_adapter.reconstruct(self._guided_params(), mode)
        self.guided_mode_spin.blockSignals(True)
        self.guided_mode_spin.setValue(self.guided_mode_index + 1)
        self.guided_mode_spin.blockSignals(False)
        self.refresh_guided_render()

    def refresh_guided_render(self, *_) -> None:
        if self.current_guided_field is None or not self.guided_modes:
            return
        self.guided_mode_3d.set_mode(
            self.current_guided_field,
            self.guided_modes,
            self.guided_mode_index,
            phase_offset=self.guided_animation_phase,
            display_mode=self.guided_display_combo.currentText(),
            vector_density=self.guided_density_spin.value(),
            vector_scale=self.guided_scale_spin.value(),
        )
        self.progress_bar.setValue(int(100.0 * self.guided_animation_phase / (2.0 * np.pi)))
        self._update_status()

    def _guided_params(self) -> dict:
        return {
            "n_core": self.guided_n_core_spin.value(),
            "n_cladding": self.guided_n_cladding_spin.value(),
            "wavelength": self.guided_wavelength_spin.value(),
            "core_radius": self.guided_core_radius_spin.value(),
            "transverse_extent": self.guided_extent_spin.value(),
            "propagation_length": self.guided_length_spin.value(),
            "polarization_angle_deg": self.guided_polarization_spin.value(),
            "qd_y": self.guided_qd_y_spin.value(),
            "qd_z": self.guided_qd_z_spin.value(),
            "grid_n": 51,
            "grid_nx": 101,
        }

    def on_coupled_3d_params_changed(self, *_) -> None:
        if (
            not hasattr(self, "mode_combo")
            or self.mode_combo.currentText() != COUPLED_CAVITY_3D_MODE
        ):
            return
        if self.simulation_running:
            self.timer.stop()
            self.simulation_running = False
        if self._coupled_3d_vector_solve_running:
            self._coupled_3d_solve_token += 1
        self.coupled_3d_params_dirty = True
        self.coupled_3d_modes = []
        self.coupled_3d_result = None
        self.current_coupled_3d_field = None
        self.model_badge.setText(
            "VECTOR QNM + PML — SOLVE REQUIRED"
            if self.coupled_3d_backend_combo.currentData() == "vector_pml_2p5d"
            else "REDUCED CALIBRATED MODEL"
        )
        self.info_label.setText(
            "3D geometry or QD selection changed. Select Solve QD / Cavity Modes."
        )

    def solve_coupled_3d_modes(self, *_) -> None:
        if (
            not hasattr(self, "mode_combo")
            or self.mode_combo.currentText() != COUPLED_CAVITY_3D_MODE
        ):
            return
        if self._coupled_3d_vector_solve_running:
            self.info_label.setText(
                "A vector-PML solve is still finishing. Parameter changes have "
                "invalidated its result; start the next solve when this run exits."
            )
            return
        try:
            solver_config = self._coupled_3d_solver_config()
            vector_backend = solver_config.backend_id == "vector_pml_2p5d"
            self.info_label.setText(
                (
                    "Solving open-boundary vector effective-index QNMs with PML "
                    "and 3D QD selection rules..."
                    if vector_backend
                    else "Solving scalar cavity modes and 3D QD selection rules "
                    "near target k..."
                )
            )
            params = self._coupled_3d_params()
            num_modes = self.coupled_3d_num_modes_spin.value()
            if vector_backend:
                self._start_coupled_3d_vector_solve(
                    params,
                    num_modes,
                    solver_config,
                )
                return
            result = self.coupled_3d_adapter.solve(
                params,
                num_modes=num_modes,
                solver_config=solver_config,
            )
            self._accept_coupled_3d_result(result)
        except Exception as exc:
            self.coupled_3d_params_dirty = True
            if self.coupled_3d_backend_combo.currentData() == "vector_pml_2p5d":
                self.model_badge.setText("VECTOR QNM + PML — ERROR")
            self.info_label.setText(f"Coupled 3D mode error: {exc}")

    def _start_coupled_3d_vector_solve(
        self,
        params: dict,
        num_modes: int,
        solver_config,
    ) -> None:
        self._coupled_3d_solve_token += 1
        request_token = self._coupled_3d_solve_token
        worker = _Coupled3DSolveWorker(
            request_token,
            self.coupled_3d_adapter,
            params,
            num_modes,
            solver_config,
        )
        worker.signals.finished.connect(
            self._on_coupled_3d_vector_solved
        )
        worker.signals.failed.connect(
            self._on_coupled_3d_vector_failed
        )
        self._coupled_3d_workers[request_token] = worker
        self._coupled_3d_vector_solve_running = True
        self.coupled_3d_solve_button.setEnabled(False)
        self.coupled_3d_solve_button.setText("Solving Vector-PML...")
        self.coupled_3d_next_button.setEnabled(False)
        self.model_badge.setText("VECTOR QNM + PML — SOLVING")
        QThreadPool.globalInstance().start(worker)

    def _finish_coupled_3d_vector_worker(self, request_token: int) -> None:
        self._coupled_3d_workers.pop(int(request_token), None)
        self._coupled_3d_vector_solve_running = False
        self.coupled_3d_solve_button.setEnabled(True)
        self.coupled_3d_next_button.setEnabled(True)
        self.coupled_3d_solve_button.setText(
            "Solve Vector-PML QNMs"
            if self.coupled_3d_backend_combo.currentData() == "vector_pml_2p5d"
            else "Solve QD / Cavity Modes"
        )

    def _on_coupled_3d_vector_solved(
        self,
        request_token: int,
        result,
    ) -> None:
        stale = (
            int(request_token) != self._coupled_3d_solve_token
            or self.mode_combo.currentText() != COUPLED_CAVITY_3D_MODE
        )
        self._finish_coupled_3d_vector_worker(request_token)
        if stale:
            return
        self._accept_coupled_3d_result(result)

    def _on_coupled_3d_vector_failed(
        self,
        request_token: int,
        message: str,
    ) -> None:
        stale = (
            int(request_token) != self._coupled_3d_solve_token
            or self.mode_combo.currentText() != COUPLED_CAVITY_3D_MODE
        )
        self._finish_coupled_3d_vector_worker(request_token)
        if stale:
            return
        self.coupled_3d_params_dirty = True
        self.model_badge.setText("VECTOR QNM + PML — ERROR")
        self.info_label.setText(f"Coupled 3D mode error: {message}")

    def _accept_coupled_3d_result(self, result) -> None:
        self.coupled_3d_result = result
        self.coupled_3d_modes = result.modes
        self.coupled_3d_params_dirty = False
        report = getattr(result, "solver_report", None)
        if report is not None and report.backend_id == "vector_pml_2p5d":
            levels = int(
                getattr(result.solver_config, "convergence_levels", 1)
            )
            if levels <= 1:
                self.model_badge.setText("VECTOR QNM + PML — SINGLE SOLVE")
            elif report.converged is True:
                self.model_badge.setText(
                    "VECTOR QNM + PML — GRID AUDIT PASSED"
                )
            else:
                self.model_badge.setText(
                    "VECTOR QNM + PML — REFINEMENT FAILED"
                )
        else:
            self.model_badge.setText("REDUCED CALIBRATED MODEL")
        if not self.coupled_3d_modes:
            self.current_coupled_3d_field = None
            self.info_label.setText(
                "No device-confined coupled modes found near target k. "
                "Change target k, geometry, or index contrast."
            )
            return
        self.coupled_3d_mode_index = 0
        self.coupled_3d_mode_spin.blockSignals(True)
        self.coupled_3d_mode_spin.setRange(1, len(self.coupled_3d_modes))
        self.coupled_3d_mode_spin.setValue(1)
        self.coupled_3d_mode_spin.blockSignals(False)
        self.show_coupled_3d_mode(0)

    def on_coupled_3d_mode_selected(self, value: int) -> None:
        if (
            not hasattr(self, "mode_combo")
            or self.mode_combo.currentText() != COUPLED_CAVITY_3D_MODE
        ):
            return
        if self.coupled_3d_modes:
            self.show_coupled_3d_mode(int(value) - 1)

    def next_coupled_3d_mode(self) -> None:
        if not self.coupled_3d_modes:
            self.solve_coupled_3d_modes()
            return
        next_index = (self.coupled_3d_mode_index + 1) % len(self.coupled_3d_modes)
        self.coupled_3d_mode_spin.setValue(next_index + 1)

    def show_coupled_3d_mode(self, index: int) -> None:
        if not self.coupled_3d_modes:
            return
        self.coupled_3d_mode_index = int(np.clip(index, 0, len(self.coupled_3d_modes) - 1))
        mode = self.coupled_3d_modes[self.coupled_3d_mode_index]
        self.current_coupled_3d_field = self.coupled_3d_adapter.reconstruct(
            self._coupled_3d_params(),
            mode,
        )
        self.coupled_3d_mode_spin.blockSignals(True)
        self.coupled_3d_mode_spin.setValue(self.coupled_3d_mode_index + 1)
        self.coupled_3d_mode_spin.blockSignals(False)
        self.refresh_coupled_3d_render()

    def refresh_coupled_3d_render(self, *_) -> None:
        if self.current_coupled_3d_field is None or not self.coupled_3d_modes:
            return
        self.coupled_cavity_3d.set_mode(
            self.current_coupled_3d_field,
            self.coupled_3d_modes,
            self.coupled_3d_mode_index,
            solve_result=self.coupled_3d_result,
            phase_offset=self.coupled_3d_animation_phase,
            display_mode=self.coupled_3d_display_combo.currentText(),
            vector_density=self.coupled_3d_density_spin.value(),
            vector_scale=self.coupled_3d_scale_spin.value(),
        )
        self.progress_bar.setValue(int(100.0 * self.coupled_3d_animation_phase / (2.0 * np.pi)))
        self._update_status()

    def _coupled_3d_params(self) -> dict:
        return {
            "interface_kind": self.coupled_3d_interface_combo.currentText(),
            "cavity_radius": self.coupled_3d_radius_spin.value(),
            "guide_y": self.coupled_3d_guide_y_spin.value(),
            "guide_width": self.coupled_3d_guide_width_spin.value(),
            "k_target": self.coupled_3d_k_spin.value(),
            "n_background": 1.0,
            "n_device": self.coupled_3d_n_device_spin.value(),
            "radius_clip": 3.0,
            "slab_thickness": self.coupled_3d_thickness_spin.value(),
            "vertical_extent": self.coupled_3d_vertical_extent_spin.value(),
            "grid_n": self.coupled_3d_grid_n_spin.value(),
            "grid_nz": self.coupled_3d_grid_nz_spin.value(),
            "qd_x": self.coupled_3d_qd_x_spin.value(),
            "qd_y": self.coupled_3d_qd_y_spin.value(),
            "qd_z": self.coupled_3d_qd_z_spin.value(),
            "qd_transition": self.coupled_3d_transition_combo.currentData(),
            "qd_confinement_x_nm": self.coupled_3d_qd_lx_spin.value(),
            "qd_confinement_y_nm": self.coupled_3d_qd_ly_spin.value(),
            "qd_confinement_z_nm": self.coupled_3d_qd_lz_spin.value(),
            "qd_axis_azimuth_deg": self.coupled_3d_qd_azimuth_spin.value(),
            "qd_tilt_deg": self.coupled_3d_qd_tilt_spin.value(),
            "qd_irregularity": self.coupled_3d_qd_irregularity_spin.value(),
            "qd_dipole_debye": self.coupled_3d_qd_dipole_spin.value(),
            "qd_detuning_ghz": self.coupled_3d_detuning_spin.value(),
            "qd_linewidth_ghz": self.coupled_3d_linewidth_spin.value(),
            "roughness_rms_nm": self.coupled_3d_roughness_spin.value(),
            "roughness_correlation_nm": self.coupled_3d_correlation_spin.value(),
            "material_loss_tangent": self.coupled_3d_loss_tangent_spin.value(),
            "q_radiation_reference": self.coupled_3d_q_rad_spin.value(),
            "q_scattering_reference": self.coupled_3d_q_scat_spin.value(),
            "q_external_reference": self.coupled_3d_q_ext_spin.value(),
        }

    def _coupled_3d_solver_config(self):
        return self.coupled_3d_adapter.build_solver_config(
            {
                "backend_id": self.coupled_3d_backend_combo.currentData(),
                "vector_grid_n": self.coupled_3d_vector_grid_spin.value(),
                "pml_thickness_um": self.coupled_3d_pml_thickness_spin.value(),
                "pml_strength": self.coupled_3d_pml_strength_spin.value(),
                "pml_order": self.coupled_3d_pml_order_spin.value(),
                "convergence_levels": self.coupled_3d_convergence_combo.currentData(),
                "convergence_grid_step": self.coupled_3d_convergence_step_spin.value(),
                "convergence_tolerance": (
                    self.coupled_3d_convergence_tolerance_spin.value()
                ),
            }
        )

    def on_mzi_source_count_changed(self, value: int) -> None:
        self.mzi_source_mode_spin.blockSignals(True)
        self.mzi_source_mode_spin.setRange(1, int(value))
        self.mzi_source_mode_spin.setValue(min(self.mzi_source_mode_spin.value(), int(value)))
        self.mzi_source_mode_spin.blockSignals(False)
        target = np.asarray(self.mzi_program_target_unitary, dtype=np.complex128)
        if target.shape != (int(value), int(value)):
            self.mzi_program_mixing_angles = ()
            self.mzi_program_cell_phases = ()
            self.mzi_program_output_phases = ()
            self.mzi_program_target_unitary = ()
            self.mzi_program_target_probabilities = ()
            self.mzi_program_measured_scattering = ()
            self.mzi_mesh_layout_kind = "clements"
        self._sync_mzi_mesh_layers(int(value))
        self._sync_mzi_output_ports()
        self.on_mzi_params_changed()

    def _automatic_mzi_mesh_layers(self, source_count: int) -> int:
        source_count = max(1, int(source_count))
        if (
            hasattr(self, "mzi_circuit_combo")
            and self.mzi_circuit_combo.currentText()
            == "Integrated directional couplers"
        ):
            return max(2, source_count)
        if source_count <= 1:
            return 0
        if getattr(self, "mzi_mesh_layout_kind", "clements") == "reck":
            return source_count * (source_count - 1) // 2
        return source_count

    def _sync_mzi_mesh_layers(self, source_count: int | None = None) -> None:
        if not hasattr(self, "mzi_mesh_layers_spin"):
            return
        count = (
            self.mzi_num_sources_spin.value()
            if source_count is None
            else int(source_count)
        )
        layers = self._automatic_mzi_mesh_layers(count)
        self.mzi_mesh_layers_spin.blockSignals(True)
        self.mzi_mesh_layers_spin.setValue(layers)
        self.mzi_mesh_layers_spin.blockSignals(False)
        integrated = (
            hasattr(self, "mzi_circuit_combo")
            and self.mzi_circuit_combo.currentText()
            == "Integrated directional couplers"
        )
        cell_count = (
            2
            if integrated and count == 1
            else 2
            if integrated and count == 2
            else count * (count - 1) // 2
        )
        layout = getattr(self, "mzi_mesh_layout_kind", "clements").title()
        self.mzi_mesh_layers_spin.setToolTip(
            (
                f"Automatic integrated depth for {count} QD cavities: {layers} layers "
                f"and {cell_count} directional couplers"
                if integrated
                else f"Automatic {layout} depth for {count} QD cavities: {layers} layers "
                f"and {cell_count} MZI cells"
            )
        )

    def on_mzi_params_changed(self, *_) -> None:
        if (
            not hasattr(self, "mode_combo")
            or self.mode_combo.currentText() != "QD Array / Mach-Zehnder Wigner Modes"
        ):
            return
        if self.simulation_running:
            self.timer.stop()
            self.simulation_running = False
        if self._mzi_parameter_study_running:
            self.cancel_mzi_parameter_study()
        source_spec = self.mzi_adapter.source_state_spec(
            self.mzi_source_state_combo.currentText()
        )
        self.mzi_brightness_spin.setEnabled(source_spec.uses_mean_photons)
        self.mzi_squeeze_spin.setEnabled(source_spec.uses_squeeze_r)
        self.mzi_squeeze_db_spin.setEnabled(source_spec.uses_squeeze_db)
        self.mzi_gkp_feedforward_check.setEnabled(source_spec.gkp)
        self.mzi_phase_multiplier_spin.setEnabled(
            source_spec.gkp and self.mzi_gkp_feedforward_check.isChecked()
        )
        self.mzi_pnr_pattern_edit.setEnabled(source_spec.gkp)
        manual_single_photon = source_spec.single_excitation and not source_spec.hybrid_qd
        self.mzi_emission_probability_spin.setEnabled(manual_single_photon)
        self.mzi_multiphoton_fraction_spin.setEnabled(manual_single_photon)
        for hybrid_control in (
            self.mzi_hybrid_loading_spin,
            self.mzi_hybrid_linewidth_spin,
            self.mzi_hybrid_lifetime_spin,
            self.mzi_hybrid_background_spin,
        ):
            hybrid_control.setEnabled(source_spec.hybrid_qd)
        circuit_text = self.mzi_circuit_combo.currentText()
        integrated = circuit_text == "Integrated directional couplers"
        multimode = circuit_text == "Multimode mesh"
        addressable = circuit_text == "Addressable mesh"
        mesh_like = multimode or addressable
        self._sync_mzi_mesh_layers()
        self.mzi_mesh_phase_combo.setEnabled(mesh_like or integrated)
        self.mzi_mesh_layers_spin.setEnabled(mesh_like)
        self.mzi_gkp_feedforward_check.setEnabled(source_spec.gkp or addressable)
        self.mzi_phase_multiplier_spin.setEnabled(
            (source_spec.gkp or addressable)
            and self.mzi_gkp_feedforward_check.isChecked()
        )
        self._sync_mzi_output_ports()
        self.mzi_bs1_spin.setEnabled(not integrated and not mesh_like)
        self.mzi_bs2_spin.setEnabled(not integrated and not mesh_like)
        for widget in (
            self.mzi_kappa_1_spin,
            self.mzi_length_1_spin,
            self.mzi_kappa_2_spin,
            self.mzi_length_2_spin,
            self.mzi_beta_spin,
            self.mzi_delta_length_spin,
            self.mzi_loss_spin,
            self.mzi_guide_separation_spin,
            self.mzi_guide_width_spin,
            self.mzi_coupling_gap_spin,
            self.mzi_core_index_spin,
            self.mzi_cladding_index_spin,
            self.mzi_wavelength_spin,
            self.mzi_heater_delta_spin,
            self.mzi_material_loss_spin,
            self.mzi_coupler_loss_spin,
        ):
            widget.setEnabled(integrated)
        self.refresh_mzi_pipeline()

    def apply_mzi_gbs_program(self, program: dict[str, object]) -> None:
        """Load a compiled Reck/Clements program into the live addressable mesh."""

        mode_count = int(program["mode_count"])
        method = str(program["method"]).lower()
        if method not in {"clements", "reck"}:
            raise ValueError("compiled mesh method must be Clements or Reck")
        self.mzi_mesh_layout_kind = method
        self.mzi_program_mixing_angles = tuple(
            float(value) for value in program["mixing_angles"]
        )
        self.mzi_program_cell_phases = tuple(
            float(value) for value in program["cell_phases"]
        )
        self.mzi_program_output_phases = tuple(
            float(value) for value in program["output_phases"]
        )
        self.mzi_program_target_unitary = tuple(program["target_unitary"])
        self.mzi_program_target_probabilities = tuple(
            float(value) for value in program["target_probabilities"]
        )
        self.mzi_program_measured_scattering = tuple(
            tuple(complex(value) for value in row)
            for row in program.get("measured_scattering_matrix", ())
        )

        self.mzi_num_sources_spin.blockSignals(True)
        self.mzi_num_sources_spin.setValue(mode_count)
        self.mzi_num_sources_spin.blockSignals(False)
        self.mzi_source_mode_spin.blockSignals(True)
        self.mzi_source_mode_spin.setRange(1, mode_count)
        self.mzi_source_mode_spin.setValue(min(self.mzi_source_mode_spin.value(), mode_count))
        self.mzi_source_mode_spin.blockSignals(False)
        for combo, text_value in (
            (self.mzi_circuit_combo, "Addressable mesh"),
            (self.mzi_mesh_phase_combo, "Addressed independent"),
        ):
            combo.blockSignals(True)
            combo.setCurrentText(text_value)
            combo.blockSignals(False)
        self._sync_mzi_mesh_layers(mode_count)
        self._sync_mzi_output_ports()
        self.on_mzi_params_changed()

    def start_mzi_parameter_study(self, configuration: dict[str, object]) -> None:
        """Evaluate a bounded Cartesian parameter grid without changing live controls."""

        if self._mzi_parameter_study_running:
            self.cancel_mzi_parameter_study()
        if self.simulation_running:
            self.timer.stop()
            self.simulation_running = False
        x_values = tuple(configuration.get("x_values", ()))
        y_values = tuple(configuration.get("y_values", ()))
        if not x_values or not y_values:
            self.mach_zehnder_qd.parameter_study.status_label.setText(
                "Both parameter axes require at least two values."
            )
            return
        jobs = [(x_value, y_value) for y_value in y_values for x_value in x_values]
        self._mzi_parameter_study_token += 1
        token = self._mzi_parameter_study_token
        self._mzi_parameter_study_running = True
        self._mzi_parameter_study_context = {
            "configuration": dict(configuration),
            "base_params": self._mzi_params(),
            "jobs": jobs,
            "next_index": 0,
            "completed": 0,
            "max_parallel": min(4, max(1, QThreadPool.globalInstance().maxThreadCount())),
            "token": token,
        }
        self.mach_zehnder_qd.parameter_study.begin(configuration, len(jobs))
        self.info_label.setText(
            f"Parameter study started: {len(jobs)} systematic combinations."
        )
        QTimer.singleShot(0, lambda: self._fill_mzi_parameter_worker_queue(token))

    def cancel_mzi_parameter_study(self) -> None:
        if not self._mzi_parameter_study_running:
            return
        self._mzi_parameter_study_token += 1
        self._mzi_parameter_study_running = False
        self._mzi_parameter_study_context = None
        self._mzi_parameter_study_workers.clear()
        self.mach_zehnder_qd.parameter_study.finish(cancelled=True)
        self.info_label.setText("Parameter study cancelled; live configuration unchanged.")

    def _fill_mzi_parameter_worker_queue(self, token: int) -> None:
        if token != self._mzi_parameter_study_token or not self._mzi_parameter_study_running:
            return
        context = self._mzi_parameter_study_context
        if context is None:
            return
        jobs = context["jobs"]
        maximum = int(context["max_parallel"])
        while len(self._mzi_parameter_study_workers) < maximum:
            index = int(context["next_index"])
            if index >= len(jobs):
                break
            x_value, y_value = jobs[index]
            configuration = context["configuration"]
            values = dict(context["base_params"])
            values[str(configuration["x_key"])] = x_value
            values[str(configuration["y_key"])] = y_value
            worker = _MZIParameterStudyWorker(token, index, values)
            worker.signals.finished.connect(self._on_mzi_parameter_point_finished)
            worker.signals.failed.connect(self._on_mzi_parameter_point_failed)
            self._mzi_parameter_study_workers[(token, index)] = worker
            context["next_index"] = index + 1
            QThreadPool.globalInstance().start(worker)

        if (
            int(context["completed"]) >= len(jobs)
            and not self._mzi_parameter_study_workers
        ):
            self._finish_mzi_parameter_study(len(jobs))

    def _on_mzi_parameter_point_finished(self, token: int, index: int, result) -> None:
        self._record_mzi_parameter_point(token, index, result=result)

    def _on_mzi_parameter_point_failed(self, token: int, index: int, message: str) -> None:
        self._record_mzi_parameter_point(token, index, error=message)

    def _record_mzi_parameter_point(
        self,
        token: int,
        index: int,
        *,
        result=None,
        error: str | None = None,
    ) -> None:
        self._mzi_parameter_study_workers.pop((int(token), int(index)), None)
        if token != self._mzi_parameter_study_token or not self._mzi_parameter_study_running:
            return
        context = self._mzi_parameter_study_context
        if context is None:
            return
        jobs = context["jobs"]
        x_value, y_value = jobs[int(index)]
        record: dict[str, object] = {
            "x": x_value,
            "y": y_value,
            "status": "ok" if error is None else str(error),
            "metrics": (
                self._mzi_parameter_metrics(result)
                if error is None
                else self._empty_mzi_parameter_metrics()
            ),
        }
        completed = int(context["completed"]) + 1
        context["completed"] = completed
        self.mach_zehnder_qd.parameter_study.add_record(record, completed, len(jobs))
        self.progress_bar.setValue(int(round(100.0 * completed / len(jobs))))
        self._fill_mzi_parameter_worker_queue(token)

    def _finish_mzi_parameter_study(self, total: int) -> None:
        self._mzi_parameter_study_running = False
        self._mzi_parameter_study_context = None
        self._mzi_parameter_study_workers.clear()
        self.mach_zehnder_qd.parameter_study.finish()
        self.progress_bar.setValue(100)
        self.info_label.setText(
            f"Parameter study complete: {total} combinations evaluated in background; "
            "live configuration unchanged."
        )

    @staticmethod
    def _empty_mzi_parameter_metrics() -> dict[str, float]:
        keys = (
            "selected_port_probability",
            "visibility",
            "pnr_herald_probability",
            "output_power",
            "loaded_q",
            "total_residual",
            "unitary_residual",
            "fock_residual",
            "maxwell_residual",
            "boundary_residual",
            "q_residual",
            "conservation_error",
        )
        return {key: float("nan") for key in keys}

    @classmethod
    def _mzi_parameter_metrics(cls, result) -> dict[str, float]:
        metrics = cls._empty_mzi_parameter_metrics()
        selected = min(result.params.selected_output_port, result.port_probabilities.size - 1)
        metrics.update(
            {
                "selected_port_probability": float(result.port_probabilities[selected]),
                "visibility": float(result.selected_port_visibility),
                "pnr_herald_probability": float(result.pnr_herald_probability),
                "output_power": float(result.output_power),
                "conservation_error": float(result.network_conservation_error),
            }
        )
        q_report = result.circuit_field.metadata.get("begehr_robin_q_report", {})
        metrics["loaded_q"] = float(q_report.get("q_loaded", np.nan))
        convergence = result.residual_convergence_study
        if convergence is not None:
            metrics.update(
                {
                    "total_residual": float(convergence.total_residual),
                    "unitary_residual": float(convergence.unitary_residual),
                    "fock_residual": float(convergence.fock_residual),
                    "maxwell_residual": float(convergence.maxwell_residual),
                    "boundary_residual": float(convergence.boundary_residual),
                    "q_residual": float(convergence.q_residual),
                }
            )
        return metrics

    def refresh_mzi_pipeline(self, *_) -> None:
        if (
            not hasattr(self, "mode_combo")
            or self.mode_combo.currentText() != "QD Array / Mach-Zehnder Wigner Modes"
        ):
            return
        try:
            self.current_mzi_result = self.mzi_adapter.simulate(self._mzi_params())
            self.refresh_mzi_render()
        except Exception as exc:
            self.info_label.setText(f"Mach-Zehnder/QD array error: {exc}")

    def refresh_mzi_render(self) -> None:
        if self.current_mzi_result is None:
            return
        self.mach_zehnder_qd.set_quantum_display_mode(
            self.mzi_quantum_view_combo.currentText()
        )
        self.mach_zehnder_qd.set_result(
            self.current_mzi_result,
            phase_offset=self.mzi_animation_phase,
        )
        self.progress_bar.setValue(int(100.0 * self.mzi_animation_phase / (2.0 * np.pi)))
        self._update_status()

    def next_mzi_source_mode(self) -> None:
        maximum = self.mzi_source_mode_spin.maximum()
        next_mode = self.mzi_source_mode_spin.value() % maximum + 1
        self.mzi_source_mode_spin.setValue(next_mode)

    def on_mzi_source_sampling_changed(self, *_args) -> None:
        mode = self.mzi_source_sampling_combo.currentText()
        self.mzi_source_mode_spin.setEnabled(mode in {"Fixed", "Phase"})
        self.mzi_source_modes_edit.setEnabled(mode == "Multimode")
        self.on_mzi_params_changed()

    def resample_mzi_outputs(self) -> None:
        self.mzi_sampling_seed += 1
        self.on_mzi_params_changed()

    def set_balanced_mzi(self) -> None:
        for spin, value in (
            (self.mzi_bs1_spin, 0.5),
            (self.mzi_bs2_spin, 0.5),
            (self.mzi_kappa_1_spin, np.pi / 4.0),
            (self.mzi_length_1_spin, 1.0),
            (self.mzi_kappa_2_spin, np.pi / 4.0),
            (self.mzi_length_2_spin, 1.0),
            (self.mzi_arm_phase_spin, 0.0),
            (self.mzi_delta_length_spin, 0.0),
            (self.mzi_loss_spin, 0.0),
            (self.mzi_heater_delta_spin, 0.0),
            (self.mzi_material_loss_spin, 0.0),
            (self.mzi_coupler_loss_spin, 0.0),
            (self.mzi_collection_spin, 1.0),
            (self.mzi_detector_efficiency_spin, 1.0),
            (self.mzi_indistinguishability_spin, 1.0),
        ):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
        self.on_mzi_params_changed()

    def _mzi_params(self) -> dict:
        cladding_index = self.mzi_cladding_index_spin.value()
        core_index = max(self.mzi_core_index_spin.value(), cladding_index + 0.001)
        output_count = self._mzi_output_port_count()
        target_unitary = np.asarray(self.mzi_program_target_unitary, dtype=np.complex128)
        target_probabilities = np.asarray(
            self.mzi_program_target_probabilities,
            dtype=float,
        )
        measured_scattering = np.asarray(
            self.mzi_program_measured_scattering,
            dtype=np.complex128,
        )
        return {
            "num_sources": self.mzi_num_sources_spin.value(),
            "source_coupling": self.mzi_coupling_spin.value(),
            "detuning_gradient": self.mzi_detuning_spin.value(),
            "source_mode_index": self.mzi_source_mode_spin.value() - 1,
            "source_mode_indices": self._mzi_source_mode_indices(),
            "source_phase_step": self.mzi_source_phase_spin.value(),
            "source_sampling_mode": {
                "Fixed": "fixed_mode",
                "Multimode": "simultaneous_modes",
                "Modes": "random_eigenmode",
                "Phase": "random_relative_phase",
            }[self.mzi_source_sampling_combo.currentText()],
            "sampling_shots": self.mzi_sampling_shots_spin.value(),
            "sampling_seed": self.mzi_sampling_seed,
            "gaussian_sampling_cutoff": min(
                self.mzi_convergence_cutoff_spin.value(),
                16,
            ),
            "photon_indistinguishability": self.mzi_indistinguishability_spin.value(),
            "source_state": self._mzi_source_state(),
            "mean_photon_number": self.mzi_brightness_spin.value(),
            "source_emission_probability": self.mzi_emission_probability_spin.value(),
            "source_multiphoton_fraction": self.mzi_multiphoton_fraction_spin.value(),
            "hybrid_qd_mean_loading": self.mzi_hybrid_loading_spin.value(),
            "hybrid_qd_linewidth_mev": self.mzi_hybrid_linewidth_spin.value(),
            "hybrid_qd_lifetime_ns": self.mzi_hybrid_lifetime_spin.value(),
            "hybrid_qd_background_mean": self.mzi_hybrid_background_spin.value(),
            "squeeze_parameter": self.mzi_squeeze_spin.value(),
            "amplitude_squeeze_db": self.mzi_squeeze_db_spin.value(),
            "secondary_squeeze_db": max(0.0, self.mzi_squeeze_db_spin.value() - 2.0),
            "collection_efficiency": self.mzi_collection_spin.value(),
            "detector_efficiency": self.mzi_detector_efficiency_spin.value(),
            "circuit_kind": self._mzi_circuit_kind(),
            "bs1_reflectivity": self.mzi_bs1_spin.value(),
            "bs2_reflectivity": self.mzi_bs2_spin.value(),
            "coupler_1_coupling": self.mzi_kappa_1_spin.value(),
            "coupler_1_length": self.mzi_length_1_spin.value(),
            "coupler_2_coupling": self.mzi_kappa_2_spin.value(),
            "coupler_2_length": self.mzi_length_2_spin.value(),
            "propagation_beta": self.mzi_beta_spin.value(),
            "arm_length_difference": self.mzi_delta_length_spin.value(),
            "propagation_loss": self.mzi_loss_spin.value(),
            "arm_phase": self.mzi_arm_phase_spin.value(),
            "mesh_phase_profile": self._mzi_mesh_phase_profile(),
            "mesh_coupler_layers": self._automatic_mzi_mesh_layers(
                self.mzi_num_sources_spin.value()
            ),
            "mesh_layout_kind": self.mzi_mesh_layout_kind,
            "mesh_addressing": self._mzi_mesh_addressing(),
            "mesh_mixing_angles": self.mzi_program_mixing_angles,
            "mesh_cell_phases": self.mzi_program_cell_phases,
            "mesh_output_phases": self.mzi_program_output_phases,
            "mesh_feedforward_enabled": (
                self._mzi_circuit_kind() == "addressable_mesh"
                and self.mzi_gkp_feedforward_check.isChecked()
            ),
            "mesh_feedforward_gain": 0.18 * self.mzi_phase_multiplier_spin.value(),
            "gkp_ideal_comb_enabled": True,
            "gkp_feedforward_enabled": self.mzi_gkp_feedforward_check.isChecked(),
            "gkp_phase_multiplier": self.mzi_phase_multiplier_spin.value(),
            "gkp_pnr_enabled": self.mzi_adapter.source_state_spec(self._mzi_source_state()).gkp,
            "pnr_herald_pattern": self._mzi_pnr_pattern(),
            "anti_classical_max_photons": self.mzi_fock_cutoff_spin.value(),
            "residual_convergence_enabled": True,
            "convergence_fock_cutoff_max": self.mzi_convergence_cutoff_spin.value(),
            "convergence_poly_order_max": self.mzi_poly_order_max_spin.value(),
            "convergence_target_unitary": (
                self.mzi_program_target_unitary
                if target_unitary.shape == (output_count, output_count)
                else ()
            ),
            "convergence_target_probabilities": (
                self.mzi_program_target_probabilities
                if target_probabilities.shape == (output_count,)
                else ()
            ),
            "calibration_measured_scattering_matrix": (
                self.mzi_program_measured_scattering
                if measured_scattering.shape == (output_count, output_count)
                else ()
            ),
            "guide_separation": self.mzi_guide_separation_spin.value(),
            "coupling_gap": self.mzi_coupling_gap_spin.value(),
            "guide_width": self.mzi_guide_width_spin.value(),
            "waveguide_core_index": core_index,
            "waveguide_cladding_index": cladding_index,
            "waveguide_wavelength": self.mzi_wavelength_spin.value(),
            "thermo_optic_coeff": 1.8e-4,
            "phase_shifter_temperature_delta": self.mzi_heater_delta_spin.value(),
            "phase_shifter_length": max(0.01, self.mzi_length_1_spin.value()),
            "material_loss_db_per_length": self.mzi_material_loss_spin.value(),
            "coupler_insertion_loss_db": self.mzi_coupler_loss_spin.value(),
            "selected_output_port": min(
                self.mzi_output_port_combo.currentIndex(),
                self._mzi_output_port_count() - 1,
            ),
            "wigner_extent": 2.5,
            "wigner_n": 181,
        }

    def _mzi_source_state(self) -> str:
        return self.mzi_adapter.source_state_value(self.mzi_source_state_combo.currentText())

    def _mzi_source_mode_indices(self) -> tuple[int, ...]:
        if self.mzi_source_sampling_combo.currentText() != "Multimode":
            return ()
        maximum = self.mzi_num_sources_spin.value()
        selected: list[int] = []
        for piece in self.mzi_source_modes_edit.text().replace(";", ",").split(","):
            try:
                index = int(piece.strip()) - 1
            except ValueError:
                continue
            if 0 <= index < maximum and index not in selected:
                selected.append(index)
        if not selected:
            selected = list(range(min(2, maximum)))
        normalized = ",".join(str(index + 1) for index in selected)
        if normalized != self.mzi_source_modes_edit.text():
            self.mzi_source_modes_edit.setText(normalized)
        return tuple(selected)

    def _mzi_pnr_pattern(self) -> tuple[int, ...]:
        pieces = [
            piece.strip()
            for piece in self.mzi_pnr_pattern_edit.text().replace(";", ",").split(",")
            if piece.strip()
        ]
        pattern = []
        for piece in pieces:
            try:
                pattern.append(max(0, int(piece)))
            except ValueError:
                continue
        return tuple(pattern or [3, 3, 3])

    def _mzi_circuit_kind(self) -> str:
        circuit_text = self.mzi_circuit_combo.currentText()
        if circuit_text in {"Multimode identity", "Multimode mesh"}:
            return "multimode_identity"
        if circuit_text == "Integrated directional couplers":
            return "integrated_directional_coupler"
        if circuit_text == "Addressable mesh":
            return "addressable_mesh"
        return "ideal_matrix"

    def _mzi_mesh_phase_profile(self) -> str:
        text = self.mzi_mesh_phase_combo.currentText()
        return {
            "Alternating": "alternating",
            "Quadratic": "quadratic",
            "Common": "common",
        }.get(text, "linear")

    def _mzi_mesh_addressing(self) -> str:
        return {
            "Layer multiplexed": "layer_shared",
            "Global multiplexed": "global_shared",
        }.get(self.mzi_mesh_phase_combo.currentText(), "independent")

    def _mzi_output_port_count(self) -> int:
        if self._mzi_circuit_kind() == "integrated_directional_coupler":
            return max(2, self.mzi_num_sources_spin.value())
        if self._mzi_circuit_kind() in {"multimode_identity", "addressable_mesh"}:
            return self.mzi_num_sources_spin.value()
        return 2

    def _sync_mzi_output_ports(self) -> None:
        if not hasattr(self, "mzi_output_port_combo") or not hasattr(self, "mzi_circuit_combo"):
            return
        count = self._mzi_output_port_count()
        current_port = min(max(self.mzi_output_port_combo.currentIndex(), 0), count - 1)
        if self.mzi_output_port_combo.count() == count:
            if self.mzi_output_port_combo.currentIndex() != current_port:
                self.mzi_output_port_combo.blockSignals(True)
                self.mzi_output_port_combo.setCurrentIndex(current_port)
                self.mzi_output_port_combo.blockSignals(False)
            return
        self.mzi_output_port_combo.blockSignals(True)
        self.mzi_output_port_combo.clear()
        self.mzi_output_port_combo.addItems([f"Port {index + 1}" for index in range(count)])
        self.mzi_output_port_combo.setCurrentIndex(current_port)
        self.mzi_output_port_combo.blockSignals(False)

    def on_photonic_view_changed(self, view_name: str) -> None:
        if view_name != "Allowed Mode":
            self.last_photonic_response_view = view_name
            self._stop_photonic_playback()
        else:
            self._stop_photonic_playback()
        self.refresh_photonic_pipeline()

    def on_photonic_params_changed(self, *_) -> None:
        if not hasattr(self, "mode_combo") or not self._is_photonic_surface_mode():
            return
        self._stop_photonic_playback()
        if self.mode_combo.currentText() == POLY_ROBIN_MODE:
            self._configure_photonic_controls_for_mode(poly_robin=True)
        if self.photonic_view_combo.currentText() == "Allowed Mode":
            self.photonic_view_combo.blockSignals(True)
            self.photonic_view_combo.setCurrentText(self.last_photonic_response_view)
            self.photonic_view_combo.blockSignals(False)
        self.refresh_photonic_pipeline()

    def _stop_photonic_playback(self) -> None:
        if (
            hasattr(self, "mode_combo")
            and self._is_photonic_surface_mode()
            and self.simulation_running
        ):
            self.timer.stop()
            self.simulation_running = False
        self.photonic_playback_kind = None

    def refresh_photonic_pipeline(self) -> None:
        if not hasattr(self, "mode_combo") or not self._is_photonic_surface_mode():
            return
        try:
            params = self._photonic_params()
            if params != self.photonic_mode_params:
                self.photonic_modes = []
                self.photonic_mode_index = 0
                self.photonic_mode_params = None
            if self.photonic_view_combo.currentText() == "Allowed Mode":
                self.show_photonic_mode_frame(advance=False)
                return
            self.current_cavity_field = self.cavity_adapter.generate_field(params)
            self.current_cavity_metrics = self.cavity_adapter.compute_metrics(self.current_cavity_field)
            observable = self.cavity_adapter.observable(self.current_cavity_field, self.photonic_view_combo.currentText())
            self.current_observable_2d = observable
            self.current_observable_3d = None
            self.waveform_scope.setData(observable)
            self.waveform_scope.setOverlay(self.cavity_adapter.overlay_spec(self.current_cavity_field))
            self._update_status()
        except Exception as exc:
            self.info_label.setText(f"Photonic response error: {exc}")

    def _photonic_params(self) -> dict:
        poly_robin = self.mode_combo.currentText() == POLY_ROBIN_MODE
        kernel_kind = "poly_robin" if poly_robin else self.photonic_kernel_combo.currentText()
        return {
            "interface_kind": self.photonic_interface_combo.currentText(),
            "projection": self.photonic_projection_combo.currentText(),
            "kernel_kind": kernel_kind,
            "model_level": self._photonic_model_level(),
            "cavity_radius": self.cavity_radius_spin.value(),
            "guide_y": self.guide_y_spin.value(),
            "guide_width": self.guide_width_spin.value(),
            "robin_lambda": self.robin_lambda_spin.value(),
            "robin_alpha": self.robin_alpha_spin.value(),
            "robin_beta": self.robin_beta_spin.value(),
            "poly_order": self.poly_order_spin.value(),
            "poly_solver_kind": self.poly_solver_combo.currentText(),
            "eta_img": self.eta_img_spin.value(),
            "eta_guide": self.eta_guide_spin.value(),
            "k": self.k_spin.value(),
            "qd_x": self.qd_x_spin.value(),
            "qd_y": self.qd_y_spin.value(),
            "grid_n": 72 if poly_robin else 160,
            "radius_clip": 3.0,
            "use_projection_jacobian": self.photonic_projection_combo.currentText() == "inverse_stereographic_pullback",
            "phase_offset": self.photonic_animation_phase,
            "boundary_condition_kind": "polyharmonic_robin" if poly_robin else "robin_placeholder",
        }

    def _photonic_model_level(self) -> str:
        kernel = "poly_robin" if self.mode_combo.currentText() == POLY_ROBIN_MODE else self.photonic_kernel_combo.currentText()
        if kernel == "heuristic":
            return "visualization_heuristic"
        if kernel == "poly_robin":
            return "polyharmonic_robin_convolution"
        if kernel in {"helmholtz_2d", "coupled_mode", "guided_emission"}:
            return "reduced_photonic_reference"
        return "kernel_inspired"

    def _state_volume_for_display(self) -> np.ndarray:
        if self.display_combo.currentText() == "Magnitude":
            return self.current_state_3d
        return observable_component(self.current_state_3d, self._component_key())

    def _component_key(self) -> str:
        return {
            "Magnitude": "magnitude",
            "Phase": "phase",
            "Real Part": "real",
            "Imaginary Part": "imaginary",
        }[self.display_combo.currentText()]

    def change_visualization_mode(self, mode: str) -> None:
        self.visualizer.set_visualization_mode("isosurface" if mode == "Isosurface" else "point_cloud")
        self.refresh_3d_view()

    def update_iso_factor(self, factor: float) -> None:
        self.visualizer.iso_factor = factor
        self.refresh_3d_view()

    def start_simulation(self) -> None:
        if self._is_photonic_surface_mode():
            if self.photonic_view_combo.currentText() == "Allowed Mode":
                self.start_photonic_mode_explorer()
            else:
                self.start_photonic_response_playback()
            return
        if self.mode_combo.currentText() == "Plane Wave / Dielectric Barrier Test":
            if self.current_em_barrier_field is None:
                self.refresh_em_barrier_pipeline()
            self.simulation_running = True
            self.timer.start(70)
            self.update_em_barrier_frame()
            return
        if self.mode_combo.currentText() == POTENTIAL_BARRIER_MODE:
            if self.current_potential_barrier_field is None:
                self.refresh_potential_barrier_pipeline()
            self.simulation_running = True
            self.timer.start(70)
            self.update_potential_barrier_frame()
            return
        if self.mode_combo.currentText() == VAN_DER_PAUW_MODE:
            self.refresh_vdp_pipeline()
            return
        if self.mode_combo.currentText() == "3D Maxwell E/H/B Dielectric Slab":
            if self.current_em_3d_field is None:
                self.refresh_em_3d_pipeline()
            self.simulation_running = True
            self.timer.start(70)
            self.update_em_3d_frame()
            return
        if self.mode_combo.currentText() == "3D Guided Volume Modes / Fiber":
            if self.guided_params_dirty or not self.guided_modes:
                self.solve_guided_modes()
            if self.current_guided_field is not None:
                self.simulation_running = True
                self.timer.start(70)
                self.update_guided_frame()
            return
        if self.mode_combo.currentText() == "3D Coupled Cavity / Waveguide Modes":
            if self.coupled_3d_params_dirty or not self.coupled_3d_modes:
                self.solve_coupled_3d_modes()
            if self.current_coupled_3d_field is not None:
                self.simulation_running = True
                self.timer.start(80)
                self.update_coupled_3d_frame()
            return
        if self.mode_combo.currentText() == "QD Array / Mach-Zehnder Wigner Modes":
            if self.current_mzi_result is None:
                self.refresh_mzi_pipeline()
            if self.current_mzi_result is not None:
                self.simulation_running = True
                self.timer.start(80)
                self.update_mzi_frame()
            return
        if self.mode_combo.currentText() != "Numerical Evolution":
            self.mode_combo.setCurrentText("Numerical Evolution")
        if not self.simulation_running:
            self.simulation_running = True
            self.timer.start(40)
            self.info_label.setText("Numerical evolution running")

    def pause_simulation(self) -> None:
        if self.simulation_running:
            self.timer.stop()
            self.simulation_running = False
            if self._is_photonic_surface_mode():
                self.info_label.setText("Photonic playback paused")
                self.photonic_playback_kind = None
            elif self.mode_combo.currentText() == "Plane Wave / Dielectric Barrier Test":
                self.info_label.setText("Time-harmonic barrier phase playback paused")
            elif self.mode_combo.currentText() == POTENTIAL_BARRIER_MODE:
                self.info_label.setText("Potential-barrier phase playback paused")
            elif self.mode_combo.currentText() == VAN_DER_PAUW_MODE:
                self.info_label.setText("Van der Pauw sheet solve paused")
            elif self.mode_combo.currentText() == "3D Maxwell E/H/B Dielectric Slab":
                self.info_label.setText("3D Maxwell time-harmonic phase playback paused")
            elif self.mode_combo.currentText() == "3D Guided Volume Modes / Fiber":
                self.info_label.setText("Guided-volume mode phase playback paused")
            elif self.mode_combo.currentText() == "3D Coupled Cavity / Waveguide Modes":
                self.info_label.setText("Coupled cavity/waveguide supermode playback paused")
            elif self.mode_combo.currentText() == "QD Array / Mach-Zehnder Wigner Modes":
                self.info_label.setText("Mach-Zehnder harmonic phase playback paused")
            else:
                self.info_label.setText("Numerical evolution paused")

    def update_simulation(self) -> None:
        if self._is_photonic_surface_mode():
            if self.photonic_playback_kind == "modes":
                self.update_photonic_mode_frame()
            elif self.photonic_playback_kind == "response":
                self.update_photonic_response_frame()
            return
        if self.mode_combo.currentText() == "Plane Wave / Dielectric Barrier Test":
            self.update_em_barrier_frame()
            return
        if self.mode_combo.currentText() == POTENTIAL_BARRIER_MODE:
            self.update_potential_barrier_frame()
            return
        if self.mode_combo.currentText() == "3D Maxwell E/H/B Dielectric Slab":
            self.update_em_3d_frame()
            return
        if self.mode_combo.currentText() == "3D Guided Volume Modes / Fiber":
            self.update_guided_frame()
            return
        if self.mode_combo.currentText() == "3D Coupled Cavity / Waveguide Modes":
            self.update_coupled_3d_frame()
            return
        if self.mode_combo.currentText() == "QD Array / Mach-Zehnder Wigner Modes":
            self.update_mzi_frame()
            return
        if self.mode_combo.currentText() != "Numerical Evolution":
            self.pause_simulation()
            return
        self.current_state_3d = self.simulation.step(record=False).copy()
        self.steps_completed += 1
        self.progress_bar.setValue(self.steps_completed % 101)
        self.refresh_pipeline()

    def start_photonic_mode_explorer(self) -> None:
        if not self._is_photonic_surface_mode():
            return
        self.photonic_playback_kind = "modes"
        self._ensure_photonic_modes()
        self.photonic_view_combo.blockSignals(True)
        self.photonic_view_combo.setCurrentText("Allowed Mode")
        self.photonic_view_combo.blockSignals(False)
        self.simulation_running = True
        self.timer.start(650)
        self.update_photonic_mode_frame()

    def start_photonic_response_playback(self) -> None:
        if not self._is_photonic_surface_mode():
            return
        if self.photonic_view_combo.currentText() == "Allowed Mode":
            self.photonic_view_combo.blockSignals(True)
            self.photonic_view_combo.setCurrentText(self.last_photonic_response_view)
            self.photonic_view_combo.blockSignals(False)
        self.photonic_playback_kind = "response"
        self.simulation_running = True
        self.timer.start(120)
        self.update_photonic_response_frame()

    def update_photonic_response_frame(self) -> None:
        self.photonic_animation_phase = float((self.photonic_animation_phase + 0.18) % (2.0 * np.pi))
        self.refresh_photonic_pipeline()

    def update_em_barrier_frame(self) -> None:
        self.em_barrier_animation_phase = float((self.em_barrier_animation_phase + 0.20) % (2.0 * np.pi))
        self.refresh_em_barrier_observable()

    def update_potential_barrier_frame(self) -> None:
        self.potential_barrier_animation_phase = float(
            (self.potential_barrier_animation_phase + 0.20) % (2.0 * np.pi)
        )
        self.refresh_potential_barrier_observable()

    def update_em_3d_frame(self) -> None:
        self.em_3d_animation_phase = float((self.em_3d_animation_phase + 0.20) % (2.0 * np.pi))
        self.refresh_em_3d_render()

    def update_guided_frame(self) -> None:
        self.guided_animation_phase = float((self.guided_animation_phase + 0.16) % (2.0 * np.pi))
        self.refresh_guided_render()

    def update_coupled_3d_frame(self) -> None:
        self.coupled_3d_animation_phase = float(
            (self.coupled_3d_animation_phase + 0.16) % (2.0 * np.pi)
        )
        self.refresh_coupled_3d_render()

    def update_mzi_frame(self) -> None:
        self.mzi_animation_phase = float(
            (self.mzi_animation_phase + 0.16) % (2.0 * np.pi)
        )
        self.refresh_mzi_render()

    def _ensure_photonic_modes(self) -> bool:
        params = self._photonic_params()
        if self.photonic_modes and params == self.photonic_mode_params:
            return True
        if params.get("kernel_kind") == "poly_robin":
            self.info_label.setText(
                f"Solving Poly Robin cavity/waveguide modes with {params.get('poly_solver_kind', 'analytic_arc')}..."
            )
        else:
            self.info_label.setText("Solving reduced scalar modes for current photonic geometry...")
        self.photonic_modes = self.cavity_adapter.solve_modes(
            params, num_modes=self.photonic_num_modes_spin.value()
        )
        self.photonic_mode_params = params
        self.photonic_mode_index = 0
        return bool(self.photonic_modes)

    def on_photonic_mode_count_changed(self) -> None:
        # Force a re-solve at the new mode count; if the explorer is running it
        # will pick up the new modes on the next frame.
        self.photonic_modes = []
        self.photonic_mode_params = None
        if self.photonic_playback_kind == "modes":
            self._ensure_photonic_modes()
            self.show_photonic_mode_frame(advance=False)
        elif self.photonic_view_combo.currentText() == "Allowed Mode":
            self.refresh_photonic_pipeline()

    def update_photonic_mode_frame(self) -> None:
        self.show_photonic_mode_frame(advance=True)

    def show_photonic_mode_frame(self, advance: bool) -> None:
        if not self.photonic_modes:
            if not self._ensure_photonic_modes():
                return
        mode = self.photonic_modes[self.photonic_mode_index % len(self.photonic_modes)]
        self.current_cavity_field = mode
        self.current_cavity_metrics = {}
        observable = self.cavity_adapter.observable(mode, "Allowed Mode")
        self.current_observable_2d = observable
        self.waveform_scope.setData(observable)
        self.waveform_scope.setOverlay(self.cavity_adapter.overlay_spec(mode))
        self.progress_bar.setValue(int(100 * (self.photonic_mode_index + 1) / max(len(self.photonic_modes), 1)))
        beta = mode.metadata.get("beta_eff", 0.0)
        if mode.metadata.get("kernel_kind") == "poly_robin_mode_solver":
            self.info_label.setText(
                f"Poly Robin mode {mode.metadata.get('mode_index', 0) + 1}/"
                f"{len(self.photonic_modes)}: beta={beta:.4g}, "
                f"cavity={mode.metadata.get('cavity_participation', 0.0):.3f}, "
                f"guide={mode.metadata.get('guide_participation', 0.0):.3f}, "
                f"T={mode.metadata.get('transmission', 0.0):.3f}, "
                f"R={mode.metadata.get('reflection', 0.0):.3f}. "
                "Reduced masked Robin eigenmode, not full-vector Maxwell."
            )
        else:
            self.info_label.setText(
                f"Photonic reduced scalar mode {mode.metadata.get('mode_index', 0) + 1}/"
                f"{len(self.photonic_modes)}: beta={beta:.4g}. "
                "This is a reduced eigenmode model, not full-vector Maxwell."
            )
        if advance:
            self.photonic_mode_index = (self.photonic_mode_index + 1) % len(self.photonic_modes)

    def apply_transformations(self) -> None:
        """Backward-compatible name for old signal connections."""
        self.refresh_pipeline()

    def zoom_in(self) -> None:
        current_distance = self.visualizer.view.opts["distance"]
        self.visualizer.view.setCameraPosition(distance=current_distance * 0.8)

    def zoom_out(self) -> None:
        current_distance = self.visualizer.view.opts["distance"]
        self.visualizer.view.setCameraPosition(distance=current_distance * 1.2)

    def pan_view(self) -> None:
        self.visualizer.view.orbit(15, 0)

    def toggle_math_panel(self) -> None:
        show_panel = self.math_panel.isHidden()
        self.math_panel.setHidden(not show_panel)
        self.math_panel_button.setText("Hide Math" if show_panel else "Show Math")
        if show_panel:
            self.refresh_math_panel()

    def toggle_math_render_mode(self) -> None:
        if not rendering_available():
            return
        self._math_render_enabled = not self._math_render_enabled
        self.math_render_button.setText(
            "Math: Rendered" if self._math_render_enabled else "Math: Source"
        )
        # Force a rebuild even if the underlying formula text is unchanged.
        self._last_math_panel_key = None
        self.refresh_math_panel()

    def refresh_math_panel(self) -> None:
        if not hasattr(self, "math_panel") or self.math_panel.isHidden():
            return
        try:
            blocks = formula_blocks(
                self.mode_combo.currentText(),
                variant=self._math_variant(),
                params=self._math_params(),
                metrics=self._math_metrics(),
                metadata=self._math_metadata(),
            )
            text = formula_for(
                self.mode_combo.currentText(),
                variant=self._math_variant(),
                params=self._math_params(),
                metrics=self._math_metrics(),
                metadata=self._math_metadata(),
            )
        except Exception as exc:
            blocks = None
            text = f"Math panel error: {exc}"

        render = self._math_render_enabled and rendering_available() and blocks is not None
        key = (text, render)
        if key == self._last_math_panel_key:
            return
        self._last_math_panel_key = key
        self._last_math_panel_text = text

        if render:
            try:
                color = self.math_panel.palette().text().color()
                # Leave room for the panel's frame margins and a vertical scrollbar.
                max_width = max(120, self.math_panel.viewport().width() - 28)
                html = build_panel_html(
                    blocks, self.math_panel.document(), color, max_width=max_width
                )
                self.math_panel.setHtml(html)
                return
            except Exception:
                # Fall through to plaintext if anything in the render path fails.
                pass
        self.math_panel.setPlainText(text)

    def _math_variant(self) -> str:
        mode = self.mode_combo.currentText()
        if mode == VAN_DER_PAUW_MODE:
            return f"{self.vdp_backend_combo.currentText()} | {self.vdp_view_combo.currentText()}"
        if mode == "Plane Wave / Dielectric Barrier Test":
            return self.em_barrier_view_combo.currentText()
        if mode == POTENTIAL_BARRIER_MODE:
            return self.potential_barrier_view_combo.currentText()
        if mode in PHOTONIC_SURFACE_MODES:
            return f"{self.photonic_kernel_combo.currentText()} | {self.photonic_view_combo.currentText()}"
        if mode == "3D Maxwell E/H/B Dielectric Slab":
            return self.em_3d_display_combo.currentText()
        if mode == "3D Guided Volume Modes / Fiber":
            return self.guided_display_combo.currentText()
        if mode == COUPLED_CAVITY_3D_MODE:
            return (
                f"{self.coupled_3d_backend_combo.currentText()} | "
                f"{self.coupled_3d_transition_combo.currentText()} | "
                f"{self.coupled_3d_interface_combo.currentText()} | "
                f"{self.coupled_3d_display_combo.currentText()}"
            )
        if mode == "QD Array / Mach-Zehnder Wigner Modes":
            return f"{self.mzi_source_state_combo.currentText()} | {self.mzi_circuit_combo.currentText()}"
        if mode == "Analytic Orbital":
            return f"{self.display_combo.currentText()} | {self.projection_combo.currentText()}"
        return self.projection_combo.currentText()

    def _math_params(self) -> dict:
        mode = self.mode_combo.currentText()
        if mode == VAN_DER_PAUW_MODE:
            return self._vdp_params()
        if mode == "Plane Wave / Dielectric Barrier Test":
            return self._em_barrier_params()
        if mode == POTENTIAL_BARRIER_MODE:
            return self._potential_barrier_params()
        if mode in PHOTONIC_SURFACE_MODES:
            return self._photonic_params()
        if mode == "3D Maxwell E/H/B Dielectric Slab":
            return self._em_3d_params()
        if mode == "3D Guided Volume Modes / Fiber":
            return self._guided_params()
        if mode == "3D Coupled Cavity / Waveguide Modes":
            params = self._coupled_3d_params()
            solver_config = asdict(self._coupled_3d_solver_config())
            return {
                **params,
                **solver_config,
                "solver_backend": solver_config["backend_id"],
            }
        if mode == "QD Array / Mach-Zehnder Wigner Modes":
            return self._mzi_params()
        if mode == "Analytic Orbital":
            return {"n": self.current_index.n, "l": self.current_index.l, "m": self.current_index.m}
        return {"norm": self.simulation.norm(), "step": self.simulation.t_step}

    def _math_metrics(self) -> dict:
        mode = self.mode_combo.currentText()
        if mode == VAN_DER_PAUW_MODE:
            return self.current_vdp_metrics
        if mode == "Plane Wave / Dielectric Barrier Test":
            return self.current_em_barrier_metrics
        if mode == POTENTIAL_BARRIER_MODE:
            return self.current_potential_barrier_metrics
        if mode in PHOTONIC_SURFACE_MODES:
            return self.current_cavity_metrics
        if mode == "3D Maxwell E/H/B Dielectric Slab":
            return self.current_em_3d_metrics
        if mode == "3D Guided Volume Modes / Fiber" and self.current_guided_field is not None:
            meta = self.current_guided_field.metadata
            return {
                "n_eff": meta.get("n_eff"),
                "mode_count": len(self.guided_modes),
                "eigen_residual": meta.get("eigen_residual"),
            }
        if mode == COUPLED_CAVITY_3D_MODE and self.current_coupled_3d_field is not None:
            meta = self.current_coupled_3d_field.metadata
            quality = meta.get("quality_factors", {})
            selection_report = meta.get("selection_report", {})
            selected = meta.get("selected_transition", {})
            solver_report = getattr(
                self.coupled_3d_result,
                "solver_report",
                None,
            )
            solver_config = getattr(
                self.coupled_3d_result,
                "solver_config",
                None,
            )
            solver_converged = (
                None
                if int(getattr(solver_config, "convergence_levels", 1)) <= 1
                else solver_report.converged
                if solver_report is not None
                else None
            )
            field_coupling = bool(
                selection_report.get("field_coupling_available", False)
            )
            g_value = (
                selected.get("g_field_ghz")
                if field_coupling
                else selected.get("g_estimate_ghz")
            )
            purcell_value = (
                selected.get("purcell_field_estimate")
                if field_coupling
                else selected.get("purcell_estimate")
            )
            cooperativity_value = (
                selected.get("cooperativity_field_estimate")
                if field_coupling
                else selected.get("cooperativity_estimate")
            )
            beta_plus = (
                selected.get("beta_plus_field_estimate")
                if field_coupling
                else selected.get("beta_plus_estimate")
            )
            beta_minus = (
                selected.get("beta_minus_field_estimate")
                if field_coupling
                else selected.get("beta_minus_estimate")
            )
            beta_waveguide = (
                selected.get("beta_waveguide_field_estimate")
                if field_coupling
                else selected.get("beta_waveguide_estimate")
            )
            beta_fundamental_waveguide = (
                selected.get(
                    "beta_fundamental_waveguide_field_estimate"
                )
                if field_coupling
                else beta_waveguide
            )
            directionality = (
                selected.get("directionality_field_estimate")
                if field_coupling
                else selected.get("directionality_prior")
            )
            selection_strength = (
                selected.get("selection_field_strength")
                if field_coupling
                else selected.get("selection_screening_strength")
            )
            return {
                "k": meta.get("k_mode"),
                "complex_k": meta.get("complex_k"),
                "mode_count": len(self.coupled_3d_modes),
                "eigen_residual": meta.get("eigen_residual"),
                "q_radiation": quality.get("q_radiation"),
                "q_absorption": quality.get("q_absorption"),
                "q_scattering": quality.get("q_scattering"),
                "q_intrinsic": quality.get("q_intrinsic"),
                "q_external": quality.get("q_external"),
                "q_external_fundamental": quality.get(
                    "q_external_fundamental"
                ),
                "q_loaded": quality.get("q_loaded"),
                "q_loaded_flux_raw": quality.get("q_loaded_flux_raw"),
                "q_flux_disagreement": quality.get(
                    "raw_flux_q_disagreement_fraction"
                ),
                "inverse_q_closure_error": quality.get(
                    "inverse_q_closure_error"
                ),
                "port_plus_loss_fraction": quality.get(
                    "port_plus_loss_fraction"
                ),
                "port_minus_loss_fraction": quality.get(
                    "port_minus_loss_fraction"
                ),
                "radiation_loss_fraction": quality.get(
                    "radiation_loss_fraction"
                ),
                "absorption_loss_fraction": quality.get(
                    "absorption_loss_fraction"
                ),
                "field_coupling_available": field_coupling,
                "g_ghz": g_value,
                "purcell": purcell_value,
                "cooperativity": cooperativity_value,
                "beta_plus": beta_plus,
                "beta_minus": beta_minus,
                "beta_waveguide": beta_waveguide,
                "beta_fundamental_waveguide": (
                    beta_fundamental_waveguide
                ),
                "directionality": directionality,
                "selection_strength": selection_strength,
                "g_estimate_ghz": g_value,
                "purcell_estimate": purcell_value,
                "cooperativity_estimate": cooperativity_value,
                "beta_plus_estimate": beta_plus,
                "beta_minus_estimate": beta_minus,
                "directionality_prior": directionality,
                "selection_screening_strength": selection_strength,
                "tracking_overlap": meta.get("tracking_overlap"),
                "guide_points_across_width": meta.get("guide_points_across_width"),
                "backend_id": (
                    solver_report.backend_id
                    if solver_report is not None
                    else meta.get("solver_backend", "reduced_preview")
                ),
                "backend_label": (
                    solver_report.backend_label
                    if solver_report is not None
                    else "Reduced calibrated preview"
                ),
                "q_source": (
                    solver_report.q_source
                    if solver_report is not None
                    else "calibrated_cmt"
                ),
                "coupling_source": (
                    solver_report.coupling_source
                    if solver_report is not None
                    else "scalar_overlap_and_polarization_prior"
                ),
                "directionality_source": (
                    solver_report.directionality_source
                    if solver_report is not None
                    else "reciprocal_polarization_prior"
                ),
                "solver_converged": (
                    solver_converged
                ),
                "solver_convergence": (
                    solver_report.convergence
                    if solver_report is not None
                    else {}
                ),
                "solver_warnings": (
                    tuple(solver_report.warnings)
                    if solver_report is not None
                    else ()
                ),
                "convergence_report": meta.get("convergence_report", {}),
                "solver_config": (
                    asdict(solver_config)
                    if solver_config is not None
                    else {}
                ),
            }
        if mode == "QD Array / Mach-Zehnder Wigner Modes" and self.current_mzi_result is not None:
            result = self.current_mzi_result
            port = result.params.selected_output_port
            anti = result.anti_classical_diagnostics or {}
            anti_residuals = anti.get("classical_residuals", {}) if isinstance(anti, dict) else {}
            anti_two = anti.get("two_photon", {}) if isinstance(anti, dict) else {}
            convergence = result.residual_convergence_study
            convergence_families = convergence.residual_families if convergence else {}
            convergence_physical = (
                convergence_families.get("physical", {})
                if isinstance(convergence_families, dict)
                else {}
            )
            convergence_statistical = (
                convergence_families.get("statistical", {})
                if isinstance(convergence_families, dict)
                else {}
            )
            return {
                "selected_port": port + 1,
                "selected_port_probability": result.port_probabilities[port],
                "visibility": result.selected_port_visibility,
                "output_power": result.output_power,
                "collected_power": result.collected_power,
                "gkp_feedforward_phase": result.gkp_feedforward_phase,
                "pnr_herald_probability": result.pnr_herald_probability,
                "pnr_herald_weight": result.pnr_herald_weight,
                "pnr_herald_modes": result.pnr_herald_modes,
                "anti_classical": anti,
                "output_sampling": result.output_sampling_report,
                "addressable_mesh": result.addressable_mesh_report or {},
                "integrated_directional_mesh": (
                    result.integrated_directional_mesh_report or {}
                ),
                "anti_classical_convention": anti.get("convention") if isinstance(anti, dict) else None,
                "anti_classical_max_residual": anti_residuals.get(
                    "max_abs_probability_residual"
                ),
                "anti_classical_l2_residual": anti_residuals.get("l2_probability_residual"),
                "anti_classical_hom_visibility": anti_two.get("hom_visibility"),
                "anti_classical_score": anti_two.get("anti_classicality_score"),
                "residual_convergence": convergence.as_dict() if convergence else {},
                "convergence_total_residual": (
                    convergence.total_residual if convergence else None
                ),
                "convergence_unitary_residual": (
                    convergence.unitary_residual if convergence else None
                ),
                "convergence_maxwell_residual": (
                    convergence.maxwell_residual if convergence else None
                ),
                "convergence_boundary_residual": (
                    convergence.boundary_residual if convergence else None
                ),
                "convergence_q_residual": convergence.q_residual if convergence else None,
                "convergence_fock_residual": (
                    convergence.fock_residual if convergence else None
                ),
                "convergence_fock_tail": convergence_statistical.get(
                    "fock_truncation_tail"
                ),
                "convergence_gaussian_residual": convergence_statistical.get(
                    "gaussian_probability_residual"
                ),
                "convergence_gbs_residual": convergence_statistical.get(
                    "gbs_adjacency_residual"
                ),
                "convergence_physical_converged": convergence_physical.get("converged"),
                "convergence_statistical_converged": convergence_statistical.get(
                    "converged"
                ),
                "convergence_next_parameter": (
                    convergence.recommended_next_parameter if convergence else None
                ),
                "gbs_tractability": result.gbs_tractability,
                "gbs_tractability_class": (result.gbs_tractability or {}).get("class"),
                "gbs_log10_exact_dim": (result.gbs_tractability or {}).get(
                    "log10_exact_subspace_dimension"
                ),
                "gbs_photon_cutoff": (result.gbs_tractability or {}).get("photon_cutoff"),
                "gbs_collision_risk": (result.gbs_tractability or {}).get("collision_risk"),
                "density_representation": (result.density_matrix_formalism or {}).get(
                    "representation"
                ),
                "density_trace": (result.density_matrix_formalism or {}).get("trace"),
                "density_purity": (result.density_matrix_formalism or {}).get("purity"),
                "density_entropy": (result.density_matrix_formalism or {}).get(
                    "von_neumann_entropy"
                ),
                "fock_basis_kind": (
                    (result.density_matrix_formalism or {}).get("fock_basis_expansion")
                    or {}
                ).get("kind"),
                "fock_cutoff": (
                    (result.density_matrix_formalism or {}).get("fock_basis_expansion")
                    or {}
                ).get("cutoff"),
                "covariance_derivation_kind": (
                    result.gaussian_covariance_derivation or {}
                ).get("kind"),
                "covariance_input_shape": (
                    result.gaussian_covariance_derivation or {}
                ).get("input_covariance_shape"),
                "covariance_output_shape": (
                    result.gaussian_covariance_derivation or {}
                ).get("output_covariance_shape"),
                "gkp_codeword_bit": (
                    result.gkp_codeword_herald_relation or {}
                ).get("codeword_bit"),
                "gkp_herald_total_count": (
                    result.gkp_codeword_herald_relation or {}
                ).get("total_herald_count"),
                "gkp_codeword_formula": (
                    result.gkp_codeword_herald_relation or {}
                ).get("formula"),
                "field_vector_kind": result.circuit_field.metadata.get("vector_field_kind"),
                "field_mode_solver": (
                    result.circuit_field.metadata.get("waveguide_mode_report") or {}
                ).get("solver"),
                "field_n_eff": (
                    result.circuit_field.metadata.get("loss_dispersion_report") or {}
                ).get("n_eff"),
                "field_group_index": (
                    result.circuit_field.metadata.get("loss_dispersion_report") or {}
                ).get("group_index"),
                "field_loss_db_per_length": (
                    result.circuit_field.metadata.get("loss_dispersion_report") or {}
                ).get("loss_db_per_length"),
                "field_dispersion_beta2": (
                    result.circuit_field.metadata.get("loss_dispersion_report") or {}
                ).get("dispersion_beta2"),
                "field_phase_shifter_phase": (
                    result.circuit_field.metadata.get("phase_shifter_response") or {}
                ).get("phase_shift"),
                "field_maxwell_residual": (
                    result.circuit_field.metadata.get("vector_maxwell_report") or {}
                ).get("maxwell_residual_proxy"),
                "field_faraday_residual": (
                    result.circuit_field.metadata.get("vector_maxwell_report") or {}
                ).get("faraday_curl_residual"),
                "field_ampere_residual": (
                    result.circuit_field.metadata.get("vector_maxwell_report") or {}
                ).get("ampere_helmholtz_residual"),
                "field_interface_continuity_residual": (
                    result.circuit_field.metadata.get("vector_maxwell_report") or {}
                ).get("interface_continuity_residual"),
                "begehr_q_loaded": (
                    result.circuit_field.metadata.get("begehr_robin_q_report") or {}
                ).get("q_loaded"),
                "begehr_q_intrinsic": (
                    result.circuit_field.metadata.get("begehr_robin_q_report") or {}
                ).get("q_intrinsic"),
                "begehr_q_external": (
                    result.circuit_field.metadata.get("begehr_robin_q_report") or {}
                ).get("q_external"),
                "begehr_q_finesse": (
                    result.circuit_field.metadata.get("begehr_robin_q_report") or {}
                ).get("finesse_proxy"),
                "begehr_robin_arc_defect": (
                    result.circuit_field.metadata.get("begehr_robin_q_report") or {}
                ).get("max_arc_defect"),
                "begehr_robin_interface_defect": (
                    result.circuit_field.metadata.get("begehr_robin_q_report") or {}
                ).get("interface_continuity_defect"),
                "polyrobin_segment_count": (
                    (
                        result.circuit_field.metadata.get("begehr_robin_q_report")
                        or {}
                    ).get("piecewise_polyrobin_report")
                    or {}
                ).get("segment_count"),
                "polyrobin_boundary_condition_residual": (
                    (
                        result.circuit_field.metadata.get("begehr_robin_q_report")
                        or {}
                    ).get("piecewise_polyrobin_report")
                    or {}
                ).get("boundary_condition_residual"),
                "polyrobin_convolution_residual": (
                    (
                        result.circuit_field.metadata.get("begehr_robin_q_report")
                        or {}
                    ).get("piecewise_polyrobin_report")
                    or {}
                ).get("convolution_residual"),
                "wigner_min": result.wigner_min,
                "wigner_negativity": result.wigner_negativity,
                "network_error": result.network_conservation_error,
                "detector_mean_photons": result.detector_mean_photons,
            }
        return {"norm": self.simulation.norm()}

    def _math_metadata(self) -> dict:
        mode = self.mode_combo.currentText()
        if mode == VAN_DER_PAUW_MODE and self.current_vdp_field is not None:
            return self.current_vdp_field.metadata
        if mode in PHOTONIC_SURFACE_MODES and self.current_cavity_field is not None:
            return self.current_cavity_field.metadata
        if mode == "Plane Wave / Dielectric Barrier Test" and self.current_em_barrier_field is not None:
            return self.current_em_barrier_field.metadata
        if mode == POTENTIAL_BARRIER_MODE and self.current_potential_barrier_field is not None:
            return self.current_potential_barrier_field.metadata
        if mode == "3D Maxwell E/H/B Dielectric Slab" and self.current_em_3d_field is not None:
            return self.current_em_3d_field.metadata
        if (
            mode == COUPLED_CAVITY_3D_MODE
            and self.current_coupled_3d_field is not None
        ):
            return self.current_coupled_3d_field.metadata
        return {}

    def _update_status(self) -> None:
        if self._is_photonic_surface_mode():
            if self.current_cavity_field is not None and self.current_cavity_field.metadata.get("kernel_kind") == "scalar_mode_solver":
                beta = self.current_cavity_field.metadata.get("beta_eff", 0.0)
                self.info_label.setText(
                    f"Photonic reduced scalar mode {self.current_cavity_field.metadata.get('mode_index', 0) + 1}: "
                    f"beta={beta:.4g}. Not full-vector Maxwell."
                )
                self.refresh_math_panel()
                return
            if (
                self.current_cavity_field is not None
                and self.current_cavity_field.metadata.get("kernel_kind") == "poly_robin_mode_solver"
            ):
                meta = self.current_cavity_field.metadata
                self.info_label.setText(
                    f"Poly Robin mode {meta.get('mode_index', 0) + 1}: "
                    f"beta={meta.get('beta_eff', 0.0):.4g}, "
                    f"cavity={meta.get('cavity_participation', 0.0):.3f}, "
                    f"guide={meta.get('guide_participation', 0.0):.3f}, "
                    f"T={meta.get('transmission', 0.0):.3f}, "
                    f"R={meta.get('reflection', 0.0):.3f}. "
                    "Reduced masked Robin eigenmode."
                )
                self.refresh_math_panel()
                return
            metrics = self.current_cavity_metrics
            model_level = "unknown"
            if self.current_cavity_field is not None:
                model_level = self.current_cavity_field.metadata.get("model_level", model_level)
                if self.current_cavity_field.metadata.get("kernel_kind") == "poly_robin":
                    self.info_label.setText(
                        "Polyharmonic Robin boundary design: "
                        f"order={self.current_cavity_field.metadata.get('poly_order', self.poly_order_spin.value())}, "
                        f"alpha={self.current_cavity_field.metadata.get('robin_alpha', self.robin_alpha_spin.value()):.3g}, "
                        f"beta={self.current_cavity_field.metadata.get('robin_beta', self.robin_beta_spin.value()):.3g}, "
                        f"solver={self.current_cavity_field.metadata.get('maps', {}).get('poly_solver_kind', self.poly_solver_combo.currentText())}, "
                        f"T={metrics.get('poly_channel_transmission', 0.0):.3f}, "
                        f"R={metrics.get('poly_channel_reflection', 0.0):.3f}, "
                        f"laplace residual={metrics.get('poly_laplacian_residual_norm', 0.0):.2e}, "
                        f"Robin residual={metrics.get('poly_robin_boundary_residual_norm', 0.0):.2e}. "
                        "Iterated Robin Green convolution; reduced scalar design engine."
                    )
                    self.refresh_math_panel()
                    return
            self.info_label.setText(
                f"Photonic response ({model_level}): "
                f"R_extract={metrics.get('R_extract', 0.0):.4g}, "
                f"eta_dir={metrics.get('eta_dir', 0.0):.4g}, "
                f"O_gamma={metrics.get('O_gamma', 0.0):.4g}, "
                f"boundary={metrics.get('boundary_residual_robin', 0.0):.4g}"
            )
        elif self.mode_combo.currentText() == "Plane Wave / Dielectric Barrier Test":
            metrics = self.current_em_barrier_metrics
            max_interface_residual = max(
                metrics.get("left_E_residual", 0.0),
                metrics.get("left_H_residual", 0.0),
                metrics.get("right_E_residual", 0.0),
                metrics.get("right_H_residual", 0.0),
            )
            self.info_label.setText(
                "Scalar EM dielectric slab: "
                f"R={metrics.get('R', 0.0):.5f}, "
                f"T={metrics.get('T', 0.0):.5f}, "
                f"Pslab(net)={metrics.get('P_slab_net', 0.0):.5f}, "
                f"|1-R-T|={metrics.get('energy_balance_error', 0.0):.2e}, "
                f"max interface residual={max_interface_residual:.2e}. "
                "Normal-incidence time-harmonic steady state, normalized units."
            )
        elif self.mode_combo.currentText() == POTENTIAL_BARRIER_MODE:
            metrics = self.current_potential_barrier_metrics
            max_interface_residual = max(
                metrics.get("left_E_residual", 0.0),
                metrics.get("left_H_residual", 0.0),
                metrics.get("right_E_residual", 0.0),
                metrics.get("right_H_residual", 0.0),
            )
            self.info_label.setText(
                "Analytic scalar potential barrier: "
                f"R={metrics.get('R', 0.0):.5f}, "
                f"T={metrics.get('T', 0.0):.5f}, "
                f"Jbarrier(net)={metrics.get('P_slab_net', 0.0):.5f}, "
                f"|1-R-T|={metrics.get('energy_balance_error', 0.0):.2e}, "
                f"max interface residual={max_interface_residual:.2e}, "
                f"backend={metrics.get('array_backend_used', 'numpy')}. "
                "Piecewise-continuous stationary solve, normalized units."
            )
        elif self.mode_combo.currentText() == VAN_DER_PAUW_MODE:
            metrics = self.current_vdp_metrics
            if metrics.get("solver_backend") == "tdgl_relaxation":
                self.info_label.setText(
                    "TDGL/Josephson VdP solve: "
                    f"Rs={metrics.get('sheet_resistance_extracted', 0.0):.6g} ohm/sq, "
                    f"RA={metrics.get('resistance_a', 0.0):.6g}, "
                    f"RB={metrics.get('resistance_b', 0.0):.6g}, "
                    f"GL |psi|mean={metrics.get('gl_mean_order', 0.0):.3f}, "
                    f"SC frac={metrics.get('gl_superconducting_fraction', 0.0):.3f}, "
                    f"percolates LR/TB=({int(metrics.get('gl_percolates_lr', 0.0))},"
                    f"{int(metrics.get('gl_percolates_tb', 0.0))}), "
                    f"phase jump={100.0 * metrics.get('gl_phase_jump_fraction', 0.0):.2f}%, "
                    f"|vort|={metrics.get('gl_vorticity_abs_sum', 0.0):.2f}, "
                    f"Jj,rms={metrics.get('gl_josephson_current_rms', 0.0):.3e}, "
                    f"London rms={metrics.get('gl_london_residual_rms', 0.0):.2e}, "
                    f"axis-bias={metrics.get('gl_weak_link_axis_bias', 0.0):.2f}, "
                    f"relax={metrics.get('gl_relaxation_residual', 0.0):.2e}. "
                    "Reduced dimensionless TDGL weak-link backend."
                )
            else:
                validation = "OK" if metrics.get("vdp_validation_pass", False) else "WARN"
                self.info_label.setText(
                    "Van der Pauw/Hall sheet solve: "
                    f"Rs={metrics.get('sheet_resistance_extracted', 0.0):.6g} ohm/sq, "
                    f"rho={metrics.get('resistivity_extracted', 0.0):.3e} ohm m, "
                    f"RA={metrics.get('resistance_a', 0.0):.6g}, "
                    f"RB={metrics.get('resistance_b', 0.0):.6g}, "
                    f"residual={metrics.get('vdp_residual', 0.0):.2e}, "
                    f"recover={100.0 * metrics.get('resistivity_recovery_error', 0.0):.3g}%, "
                    f"sym={100.0 * metrics.get('resistance_symmetry_error', 0.0):.3g}%, "
                    f"check={validation}, "
                    f"fcorr={metrics.get('finite_contact_correction_factor', 1.0):.3g}, "
                    f"Rh={metrics.get('hall_coefficient_extracted', 0.0):.3e} m^3/C, "
                    f"n={metrics.get('carrier_density', 0.0):.3e} m^-3, "
                    f"finite-contact error={100.0 * metrics.get('finite_contact_error', 0.0):.3g}%. "
                    "Reduced finite-contact sheet-current model."
                )
        elif self.mode_combo.currentText() == "3D Maxwell E/H/B Dielectric Slab":
            metrics = self.current_em_3d_metrics
            self.info_label.setText(
                "Analytic 3D Maxwell dielectric slab: "
                f"R={metrics.get('R', 0.0):.5f}, "
                f"T={metrics.get('T', 0.0):.5f}, "
                f"|1-R-T|={metrics.get('energy_balance_error', 0.0):.2e}, "
                f"max interface residual={metrics.get('max_interface_residual', 0.0):.2e}. "
                "Lossless isotropic nonmagnetic media, normal incidence, incident-normalized fields."
            )
        elif self.mode_combo.currentText() == "3D Guided Volume Modes / Fiber":
            if self.current_guided_field is None:
                self.info_label.setText("No guided-volume mode is currently selected.")
                self.refresh_math_panel()
                return
            meta = self.current_guided_field.metadata
            self.info_label.setText(
                f"{meta['mode_label']}: n_eff={meta['n_eff']:.6f}, "
                f"beta={meta['beta']:.6f}, confinement={meta['confinement']:.4f}, "
                f"QD overlap={meta['qd_overlap']:.4f}, residual={meta['eigen_residual']:.2e}. "
                "Weak-guidance reduced model; not a full-vector fiber eigenmode solve."
            )
        elif self.mode_combo.currentText() == COUPLED_CAVITY_3D_MODE:
            if self.current_coupled_3d_field is None:
                self.info_label.setText("No coupled cavity/waveguide supermode is currently selected.")
                self.refresh_math_panel()
                return
            meta = self.current_coupled_3d_field.metadata
            quality = meta["quality_factors"]
            selected = meta["selected_transition"]
            selection_report = meta.get("selection_report", {})
            field_coupling = bool(
                selection_report.get("field_coupling_available", False)
            )
            solver_report = getattr(
                self.coupled_3d_result,
                "solver_report",
                None,
            )
            if field_coupling:
                directionality = float(
                    selected.get("directionality_field_estimate", np.nan)
                )
                directionality_text = (
                    f"{directionality:+.3f}"
                    if np.isfinite(directionality)
                    else "n/a"
                )
                convergence = (
                    None
                    if int(
                        getattr(
                            getattr(
                                self.coupled_3d_result,
                                "solver_config",
                                None,
                            ),
                            "convergence_levels",
                            1,
                        )
                    )
                    <= 1
                    else solver_report.converged
                    if solver_report is not None
                    else None
                )
                convergence_text = (
                    "passed"
                    if convergence is True
                    else "failed"
                    if convergence is False
                    else "not audited"
                )
                self.model_badge.setText(
                    "VECTOR QNM + PML — GRID AUDIT PASSED"
                    if convergence is True
                    else "VECTOR QNM + PML — REFINEMENT FAILED"
                    if convergence is False
                    else "VECTOR QNM + PML — SINGLE SOLVE"
                )
                self.info_label.setText(
                    f"{meta['mode_label']}: Re(k)={meta['k_mode']:.5f}, "
                    f"Q_L,2.5D,QNM={quality['q_loaded']:.3g}, "
                    f"g_local,est/2pi={selected.get('g_field_ghz', 0.0):.3g} GHz, "
                    f"C_local,est={selected.get('cooperativity_field_estimate', 0.0):.3g}, "
                    f"beta_wg,est={selected.get('beta_waveguide_field_estimate', 0.0):.3f}, "
                    f"beta_fund,est={selected.get('beta_fundamental_waveguide_field_estimate', 0.0):.3f}, "
                    f"D_fund,recip={directionality_text}, "
                    f"guide cells={meta['guide_points_across_width']:.2f}, "
                    f"residual={meta['eigen_residual']:.2e}, "
                    f"refinement={convergence_text}. "
                    "Solved 2.5D TE effective-index QNM/PML reference with "
                    "provisional local-field normalization; "
                    "full-3D vector or measured validation is still required."
                )
            else:
                self.model_badge.setText("REDUCED CALIBRATED MODEL")
                self.info_label.setText(
                    f"{meta['mode_label']}: k={meta['k_mode']:.5f}, "
                    f"Q_L est={quality['q_loaded']:.3g}, "
                    f"g_est/2pi={selected['g_estimate_ghz']:.3g} GHz, "
                    f"C_est={selected['cooperativity_estimate']:.3g}, "
                    f"beta_wg_est={selected['beta_waveguide_estimate']:.3f}, "
                    f"D_prior={selected['directionality_prior']:+.3f}, "
                    f"guide cells={meta['guide_points_across_width']:.2f}, "
                    f"residual={meta['eigen_residual']:.2e}. "
                    "Envelope dipoles are calculated; Q is calibrated and vector "
                    "coupling/directionality are screening priors."
                )
        elif self.mode_combo.currentText() == "QD Array / Mach-Zehnder Wigner Modes":
            if self.current_mzi_result is None:
                self.info_label.setText("No Mach-Zehnder/QD-array result is available.")
                self.refresh_math_panel()
                return
            result = self.current_mzi_result
            port = result.params.selected_output_port
            reflectivities = result.circuit_field.metadata["effective_reflectivities"]
            port_summary = ", ".join(
                f"{value:.4f}"
                for value in result.port_probabilities[: min(6, result.port_probabilities.size)]
            )
            if result.port_probabilities.size > 6:
                port_summary += ", ..."
            convergence = result.residual_convergence_study
            convergence_summary = (
                f"RFock={convergence.fock_residual:.2e}, "
                f"Rphysical={max(convergence.maxwell_residual, convergence.boundary_residual, convergence.q_residual):.2e}, "
                f"next={convergence.recommended_next_parameter}, "
                if convergence is not None
                else ""
            )
            self.info_label.setText(
                f"Integrated QD-array MZI ({result.params.source_state}): "
                f"mode={result.params.source_mode_index + 1}/{result.params.num_sources}, "
                f"Pcollected={result.collected_power:.4f}, "
                f"Pout=({port_summary}), "
                f"Rdc=({reflectivities[0]:.3f}, {reflectivities[1]:.3f}), "
                f"selected port={port + 1}, visibility={result.selected_port_visibility:.4f}, "
                f"detector <n>={result.detector_mean_photons:.4f}, "
                f"Wmin={result.wigner_min:.4f}, negativity={result.wigner_negativity:.4f}, "
                f"{convergence_summary}"
                f"network error={result.network_conservation_error:.2e}. "
                "Reduced integrated coupled-mode/Gaussian-state reference."
            )
        elif self.mode_combo.currentText() == "Analytic Orbital":
            idx = self.current_index
            self.info_label.setText(
                f"Analytic orbital: (n={idx.n}, l={idx.l}, m={idx.m}, k={idx.k}); "
                f"extent={self.domain_extent:.2f}, dx={self._current_grid_spacing():.3f}, "
                f"a0_display={self.current_orbital_a0:.3g}; projection={self.projection_combo.currentText()}"
            )
        else:
            self.info_label.setText(
                f"Numerical evolution: step={self.simulation.t_step}, "
                f"norm={self.simulation.norm():.6f}; projection={self.projection_combo.currentText()}"
            )
        self.refresh_math_panel()

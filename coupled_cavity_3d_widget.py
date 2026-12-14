"""3D visualization for reduced and vector-PML cavity/waveguide modes."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from matplotlib.colors import hsv_to_rgb
from PyQt6.QtCore import QRectF
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from pyqtgraph.opengl import GLLinePlotItem, GLMeshItem, GLScatterPlotItem


class CoupledCavity3DWidget(QWidget):
    DISPLAY_MODES = ("Combined", "Mode Volume", "E/B Vectors", "Geometry Only")

    def __init__(self):
        super().__init__()
        self.field = None
        self.solve_result = None
        self.modes = []
        self.current_mode_index = 0
        self.phase_offset = 0.0
        self.display_mode = "Combined"
        self.vector_density = 19
        self.vector_scale = 0.42

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(3)

        self.title_label = QLabel(
            "3D-envelope QD / 2.5D TE cavity-waveguide selection model"
        )
        self.title_label.setWordWrap(True)
        root.addWidget(self.title_label)
        self.solver_status_label = QLabel(
            "Reduced calibrated preview | convergence not assessed"
        )
        self.solver_status_label.setWordWrap(True)
        root.addWidget(self.solver_status_label)

        body = QHBoxLayout()
        root.addLayout(body, stretch=1)

        self.view = gl.GLViewWidget()
        self.reset_camera()
        body.addWidget(self.view, stretch=3)

        self.tabs = QTabWidget()
        self.tabs.setMinimumWidth(350)
        body.addWidget(self.tabs, stretch=1)

        self.mode_plot = pg.PlotWidget()
        self.mode_plot.setBackground("#080a0d")
        self.mode_plot.setAspectLocked(True)
        self.mode_plot.setLabel("bottom", "x")
        self.mode_plot.setLabel("left", "y")
        self.mode_image = pg.ImageItem()
        self.mode_plot.addItem(self.mode_image)
        self.cavity_curve = self.mode_plot.plot(pen=pg.mkPen("#ffffff", width=2.0))
        self.guide_contour = pg.IsocurveItem(level=0.5, pen=pg.mkPen("#00e5ff", width=2.0))
        self.interface_contour = pg.IsocurveItem(level=0.15, pen=pg.mkPen("#ffe14a", width=2.0))
        self.mode_plot.addItem(self.guide_contour)
        self.mode_plot.addItem(self.interface_contour)
        self.qd_point = self.mode_plot.plot(
            pen=None,
            symbol="o",
            symbolSize=10,
            symbolPen=pg.mkPen("#ff4050", width=2.0),
            symbolBrush=pg.mkBrush(0, 0, 0, 0),
        )
        self.tabs.addTab(self.mode_plot, "Mode / geometry")

        self.coupling_plot = pg.PlotWidget()
        self.coupling_plot.setBackground("#080a0d")
        self.coupling_plot.showGrid(x=True, y=True, alpha=0.2)
        self.coupling_plot.setLabel("bottom", "mode index")
        self.coupling_plot.setLabel("left", "fraction / score")
        self.coupling_plot.addLegend(offset=(8, 8))
        self.cavity_points = self.coupling_plot.plot(
            pen=pg.mkPen("#ffffff", width=1.5),
            symbol="o",
            name="cavity fraction",
        )
        self.guide_points = self.coupling_plot.plot(
            pen=pg.mkPen("#00e5ff", width=1.5),
            symbol="o",
            name="guide fraction",
        )
        self.hybrid_points = self.coupling_plot.plot(
            pen=pg.mkPen("#ffe14a", width=1.5),
            symbol="o",
            name="hybridization",
        )
        self.qd_points = self.coupling_plot.plot(
            pen=pg.mkPen("#ff4050", width=1.5),
            symbol="o",
            name="QD overlap",
        )
        self.directionality_points = self.coupling_plot.plot(
            pen=pg.mkPen("#a78bfa", width=1.5),
            symbol="o",
            name="selected D (prior / reciprocal)",
        )
        self.current_metric_point = self.coupling_plot.plot(
            pen=None,
            symbol="o",
            symbolSize=15,
            symbolPen=pg.mkPen("#ffffff", width=2.0),
            symbolBrush=pg.mkBrush("#ff4d91"),
        )
        self.tabs.addTab(self.coupling_plot, "Screening metrics")

        self.spectrum_plot = pg.PlotWidget()
        self.spectrum_plot.setBackground("#080a0d")
        self.spectrum_plot.showGrid(x=True, y=True, alpha=0.2)
        self.spectrum_plot.setLabel("bottom", "mode index")
        self.spectrum_plot.setLabel("left", "modal k")
        self.spectrum_points = self.spectrum_plot.plot(
            pen=pg.mkPen("#76dcff", width=1.5),
            symbol="o",
        )
        self.current_spectrum_point = self.spectrum_plot.plot(
            pen=None,
            symbol="o",
            symbolSize=15,
            symbolPen=pg.mkPen("#ffffff", width=2.0),
            symbolBrush=pg.mkBrush("#ff4d91"),
        )
        self.target_line = pg.InfiniteLine(angle=0, pen=pg.mkPen("#ffe14a", width=1.5))
        self.spectrum_plot.addItem(self.target_line)
        self.tabs.addTab(self.spectrum_plot, "Resonance spectrum")

        self.quality_plot = pg.PlotWidget()
        self.quality_plot.setBackground("#080a0d")
        self.quality_plot.showGrid(x=True, y=True, alpha=0.2)
        self.quality_plot.setLabel("bottom", "mode index")
        self.quality_plot.setLabel("left", "quality factor")
        self.quality_plot.setLogMode(y=True)
        self.quality_legend = self.quality_plot.addLegend(offset=(8, 8))
        self.q_loaded_points = self.quality_plot.plot(
            pen=pg.mkPen("#ffffff", width=1.8),
            symbol="o",
        )
        self.q_intrinsic_points = self.quality_plot.plot(
            pen=pg.mkPen("#ffcc66", width=1.5),
            symbol="o",
        )
        self.q_external_points = self.quality_plot.plot(
            pen=pg.mkPen("#00e5ff", width=1.5),
            symbol="o",
        )
        self._set_quality_legend(vector_backend=False)
        self.tabs.addTab(self.quality_plot, "Q calibration")

        self.selection_table = QTableWidget(0, 8)
        self.selection_table.setHorizontalHeaderLabels(
            [
                "Transition",
                "f rel.",
                "screening sel.",
                "g est./2π GHz",
                "Purcell est.",
                "β+ est.",
                "β− est.",
                "D prior",
            ]
        )
        self.selection_table.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )
        self.selection_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.selection_table.verticalHeader().setVisible(False)
        self.selection_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.selection_table.horizontalHeader().setStretchLastSection(True)
        self.tabs.addTab(self.selection_table, "Selection rules")

        validation_panel = QWidget()
        validation_layout = QVBoxLayout(validation_panel)
        validation_layout.setContentsMargins(0, 0, 0, 0)
        validation_layout.setSpacing(3)
        self.validation_label = QLabel(
            "Reduced preview: no solved PML convergence or normalized port-flux audit."
        )
        self.validation_label.setWordWrap(True)
        validation_layout.addWidget(self.validation_label)

        self.convergence_plot = pg.PlotWidget()
        self.convergence_plot.setBackground("#080a0d")
        self.convergence_plot.showGrid(x=True, y=True, alpha=0.2)
        self.convergence_plot.setLabel("bottom", "vector grid N")
        self.convergence_plot.setLabel("left", "relative change")
        self.convergence_plot.setLogMode(y=True)
        self.convergence_plot.addLegend(offset=(8, 8))
        self.convergence_curves = {
            "k_mode": self.convergence_plot.plot(
                pen=pg.mkPen("#ffffff", width=1.5),
                symbol="o",
                name="Δ Re(k)",
            ),
            "q_loaded": self.convergence_plot.plot(
                pen=pg.mkPen("#ffcc66", width=1.5),
                symbol="o",
                name="Δ Q loaded",
            ),
            "g": self.convergence_plot.plot(
                pen=pg.mkPen("#00e5ff", width=1.5),
                symbol="o",
                name="Δ g",
            ),
            "directionality": self.convergence_plot.plot(
                pen=pg.mkPen("#a78bfa", width=1.5),
                symbol="o",
                name="Δ directionality",
            ),
        }
        validation_layout.addWidget(self.convergence_plot, stretch=1)

        self.flux_plot = pg.PlotWidget()
        self.flux_plot.setBackground("#080a0d")
        self.flux_plot.showGrid(x=False, y=True, alpha=0.2)
        self.flux_plot.setLabel("left", "normalized loss fraction")
        self.flux_plot.getAxis("bottom").setTicks(
            [
                [
                    (0, "port +"),
                    (1, "port −"),
                    (2, "radiation"),
                    (3, "absorption"),
                ]
            ]
        )
        self.flux_bars = pg.BarGraphItem(
            x=np.arange(4),
            height=np.zeros(4),
            width=0.68,
            brushes=[
                pg.mkBrush("#00e5ff"),
                pg.mkBrush("#a78bfa"),
                pg.mkBrush("#ffcc66"),
                pg.mkBrush("#ff4050"),
            ],
        )
        self.flux_plot.addItem(self.flux_bars)
        self.flux_plot.setXRange(-0.6, 3.6, padding=0.0)
        self.flux_plot.setYRange(0.0, 1.05, padding=0.0)
        validation_layout.addWidget(self.flux_plot, stretch=1)
        self.tabs.addTab(validation_panel, "Solver validation")

        self.detail_label = QLabel()
        self.detail_label.setWordWrap(True)
        root.addWidget(self.detail_label)

        self.grid = gl.GLGridItem()
        self.grid.setSize(x=6.0, y=6.0, z=1.0)
        self.grid.setDepthValue(30)
        self.view.addItem(self.grid)

        self.cavity_mesh = GLMeshItem(
            vertexes=np.zeros((0, 3)),
            faces=np.zeros((0, 3), dtype=np.uint32),
            color=(1.0, 1.0, 1.0, 0.09),
            smooth=False,
            drawEdges=False,
        )
        self.cavity_mesh.setGLOptions("translucent")
        self.view.addItem(self.cavity_mesh)

        self.cavity_edges = GLLinePlotItem(
            pos=np.zeros((0, 3)),
            color=(1.0, 1.0, 1.0, 0.9),
            width=1.8,
            mode="lines",
            antialias=True,
        )
        self.view.addItem(self.cavity_edges)

        self.guide_geometry = GLScatterPlotItem(
            pos=np.zeros((0, 3)),
            color=(0.0, 0.90, 1.0, 0.32),
            size=4.0,
            pxMode=True,
        )
        self.view.addItem(self.guide_geometry)

        self.interface_geometry = GLScatterPlotItem(
            pos=np.zeros((0, 3)),
            color=(1.0, 0.88, 0.12, 0.62),
            size=4.5,
            pxMode=True,
        )
        self.view.addItem(self.interface_geometry)

        self.mode_volume = GLScatterPlotItem(
            pos=np.zeros((0, 3)),
            color=np.zeros((0, 4)),
            size=3.2,
            pxMode=True,
        )
        self.mode_volume.setGLOptions("translucent")
        self.view.addItem(self.mode_volume)

        self.qd_marker = GLScatterPlotItem(
            pos=np.zeros((0, 3)),
            color=(1.0, 0.10, 0.18, 1.0),
            size=13.0,
            pxMode=True,
        )
        self.view.addItem(self.qd_marker)

        self.qd_dipole_real = GLLinePlotItem(
            pos=np.zeros((0, 3)),
            color=(1.0, 0.20, 0.20, 1.0),
            width=3.0,
            mode="lines",
            antialias=True,
        )
        self.view.addItem(self.qd_dipole_real)
        self.qd_dipole_imag = GLLinePlotItem(
            pos=np.zeros((0, 3)),
            color=(1.0, 0.68, 0.15, 0.95),
            width=2.3,
            mode="lines",
            antialias=True,
        )
        self.view.addItem(self.qd_dipole_imag)

        self.vector_items = {}
        for name, color in {
            "electric": (0.05, 0.90, 1.0, 0.95),
            "magnetic_b": (1.0, 0.18, 0.75, 0.92),
        }.items():
            item = GLLinePlotItem(
                pos=np.zeros((0, 3)),
                color=color,
                width=1.8,
                mode="lines",
                antialias=True,
            )
            self.vector_items[name] = item
            self.view.addItem(item)

    def set_mode(
        self,
        field,
        modes: list,
        current_mode_index: int,
        phase_offset: float = 0.0,
        display_mode: str = "Combined",
        vector_density: int = 19,
        vector_scale: float = 0.42,
        solve_result=None,
    ) -> None:
        geometry_changed = field is not self.field
        result_changed = solve_result is not self.solve_result
        self.field = field
        self.solve_result = solve_result
        self.modes = list(modes)
        self.current_mode_index = int(current_mode_index)
        self.phase_offset = float(phase_offset)
        if display_mode not in self.DISPLAY_MODES:
            raise ValueError(f"Unsupported coupled-system display: {display_mode}")
        self.display_mode = display_mode
        self.vector_density = max(5, int(vector_density))
        self.vector_scale = max(0.05, float(vector_scale))

        if geometry_changed:
            self._update_geometry()
            self._update_mode_plot()
            self._update_metric_plots()
            self._update_selection_table()
            self._update_backend_labels()
        if geometry_changed or result_changed:
            self._update_solver_validation()
        self._update_mode_volume()
        self._update_vectors()
        self._update_labels()
        self.view.update()

    def reset_camera(self) -> None:
        self.view.setCameraPosition(distance=10.8, elevation=32, azimuth=-58)

    def _update_geometry(self) -> None:
        params = self.field.metadata["params"]
        radius = float(params["cavity_radius"])
        half_thickness = 0.5 * float(params["slab_thickness"])
        vertices, faces, edges = self._z_cylinder_geometry(radius, -half_thickness, half_thickness)
        self.cavity_mesh.setMeshData(
            vertexes=vertices,
            faces=faces,
            color=(1.0, 1.0, 1.0, 0.09),
            smooth=False,
            drawEdges=False,
        )
        self.cavity_edges.setData(pos=edges)
        self.guide_geometry.setData(
            pos=self._mask_surface_points(self.field.metadata["guide_mask"], half_thickness)
        )
        interface_mask = self.field.metadata["interface_weight"] > 0.12
        self.interface_geometry.setData(
            pos=self._mask_surface_points(interface_mask, half_thickness, max_points=500)
        )
        qd_position = np.array(
            [float(params["qd_x"]), float(params["qd_y"]), float(params["qd_z"])],
            dtype=float,
        )
        self.qd_marker.setData(pos=qd_position[None, :])
        selected = self.field.metadata.get("selected_transition", {})
        dipole = np.asarray(
            selected.get("dipole_unit", (1.0, 0.0, 0.0)),
            dtype=np.complex128,
        )
        dipole_scale = 0.42 * radius
        self.qd_dipole_real.setData(
            pos=self._centered_vector_segment(
                qd_position,
                np.real(dipole),
                dipole_scale,
            )
        )
        self.qd_dipole_imag.setData(
            pos=self._centered_vector_segment(
                qd_position,
                np.imag(dipole),
                dipole_scale,
            )
        )
        extent = float(params["radius_clip"])
        self.grid.setSize(x=2.0 * extent, y=2.0 * extent, z=1.0)

    @staticmethod
    def _centered_vector_segment(
        center: np.ndarray,
        direction: np.ndarray,
        scale: float,
    ) -> np.ndarray:
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-12:
            return np.zeros((0, 3), dtype=float)
        vector = scale * np.asarray(direction, dtype=float) / norm
        return np.vstack((center - 0.5 * vector, center + 0.5 * vector))

    def _mask_surface_points(
        self,
        mask: np.ndarray,
        half_thickness: float,
        max_points: int = 1200,
    ) -> np.ndarray:
        indices = np.argwhere(mask)
        if len(indices) > max_points:
            stride = int(np.ceil(len(indices) / max_points))
            indices = indices[::stride]
        positions = []
        for ix, iy in indices:
            positions.append([self.field.x[ix], self.field.y[iy], -half_thickness])
            positions.append([self.field.x[ix], self.field.y[iy], half_thickness])
        return np.asarray(positions, dtype=float)

    def _update_mode_volume(self) -> None:
        visible = self.display_mode in {"Combined", "Mode Volume"}
        self.mode_volume.setVisible(visible)
        if not visible:
            return
        electric = np.asarray(self.field.electric, dtype=np.complex128)
        intensity = np.sum(np.abs(electric) ** 2, axis=-1)
        normalized = intensity / (float(intensity.max()) + 1e-15)
        indices = np.argwhere(normalized > 0.08)
        if indices.size == 0:
            self.mode_volume.setData(
                pos=np.zeros((0, 3)),
                color=np.zeros((0, 4)),
                size=3.2,
                pxMode=True,
            )
            return
        if len(indices) > 6000:
            stride = int(np.ceil(len(indices) / 6000))
            indices = indices[::stride]
        positions = np.column_stack(
            (
                self.field.x[indices[:, 0]],
                self.field.y[indices[:, 1]],
                self.field.z[indices[:, 2]],
            )
        )
        component_energy = np.sum(
            np.abs(electric) ** 2,
            axis=(0, 1, 2),
        )
        phase_component = int(np.argmax(component_energy))
        scalar = electric[..., phase_component]
        complex_values = scalar[indices[:, 0], indices[:, 1], indices[:, 2]]
        phase = np.angle(complex_values * np.exp(-1j * self.phase_offset))
        hue = (phase + np.pi) / (2.0 * np.pi)
        weight = normalized[indices[:, 0], indices[:, 1], indices[:, 2]]
        rgb = hsv_to_rgb(np.column_stack((hue, np.full_like(hue, 0.88), 0.35 + 0.65 * weight)))
        colors = np.column_stack((rgb, 0.12 + 0.72 * weight))
        self.mode_volume.setData(pos=positions, color=colors, size=3.2, pxMode=True)

    def _update_vectors(self) -> None:
        visible = self.display_mode in {"Combined", "E/B Vectors"}
        phase = np.exp(-1j * self.phase_offset)
        for name in ("electric", "magnetic_b"):
            self.vector_items[name].setVisible(visible)
            if not visible:
                continue
            values = np.real(getattr(self.field, name) * phase)
            self.vector_items[name].setData(pos=self._sample_vectors(values))

    def _sample_vectors(self, values: np.ndarray) -> np.ndarray:
        intensity = np.sum(np.abs(self.field.electric) ** 2, axis=-1)
        flat_order = np.argsort(intensity.ravel())[::-1]
        points = []
        used = set()
        target = min(self.vector_density * 4, len(flat_order))
        for flat_index in flat_order:
            ix, iy, iz = np.unravel_index(int(flat_index), intensity.shape)
            key = (ix // 3, iy // 3, iz)
            if key in used:
                continue
            used.add(key)
            points.append((ix, iy, iz))
            if len(points) >= target:
                break
        segments = []
        for ix, iy, iz in points:
            base = np.array([self.field.x[ix], self.field.y[iy], self.field.z[iz]])
            vector = np.asarray(values[ix, iy, iz], dtype=float)
            segments.extend((base, base + self.vector_scale * vector))
        return np.asarray(segments, dtype=float)

    def _update_mode_plot(self) -> None:
        midplane = int(np.argmin(np.abs(np.asarray(self.field.z, dtype=float))))
        intensity = np.sum(
            np.abs(self.field.electric[:, :, midplane, :]) ** 2,
            axis=-1,
        )
        if float(np.max(intensity)) <= 1e-15:
            intensity = np.abs(self.field.metadata["plane_mode"]) ** 2
        intensity /= float(intensity.max()) + 1e-15
        self.mode_image.setImage(intensity.T, autoLevels=False, levels=(0.0, 1.0))
        self.mode_image.setRect(
            QRectF(
                float(self.field.x.min()),
                float(self.field.y.min()),
                float(np.ptp(self.field.x)),
                float(np.ptp(self.field.y)),
            )
        )
        params = self.field.metadata["params"]
        theta = np.linspace(0.0, 2.0 * np.pi, 240)
        radius = float(params["cavity_radius"])
        self.cavity_curve.setData(radius * np.cos(theta), radius * np.sin(theta))
        self.guide_contour.setData(self.field.metadata["guide_mask"].T.astype(float))
        self.guide_contour.resetTransform()
        self.guide_contour.setPos(float(self.field.x.min()), float(self.field.y.min()))
        self.guide_contour.setScale(
            float(np.ptp(self.field.x)) / max(len(self.field.x) - 1, 1)
        )
        self.interface_contour.setData(self.field.metadata["interface_weight"].T)
        self.interface_contour.resetTransform()
        self.interface_contour.setPos(float(self.field.x.min()), float(self.field.y.min()))
        self.interface_contour.setScale(
            float(np.ptp(self.field.x)) / max(len(self.field.x) - 1, 1)
        )
        self.qd_point.setData([float(params["qd_x"])], [float(params["qd_y"])])
        extent = float(params["radius_clip"])
        self.mode_plot.setRange(xRange=(-extent, extent), yRange=(-extent, extent), padding=0.02)

    def _update_metric_plots(self) -> None:
        if not self.modes:
            return
        indices = np.arange(1, len(self.modes) + 1)
        cavity = np.array([mode.cavity_fraction for mode in self.modes])
        guide = np.array([mode.guide_fraction for mode in self.modes])
        hybrid = np.array([mode.hybridization for mode in self.modes])
        qd = np.array([mode.qd_overlap for mode in self.modes])
        directionality = np.array(
            [mode.directionality_prior for mode in self.modes]
        )
        self.cavity_points.setData(indices, cavity)
        self.guide_points.setData(indices, guide)
        self.hybrid_points.setData(indices, hybrid)
        self.qd_points.setData(indices, qd)
        self.directionality_points.setData(indices, directionality)
        current = self.modes[self.current_mode_index]
        self.current_metric_point.setData(
            [self.current_mode_index + 1],
            [current.hybridization],
        )
        self.coupling_plot.setXRange(0.5, len(self.modes) + 0.5, padding=0.0)
        self.coupling_plot.setYRange(-1.05, 1.05, padding=0.0)

        k_values = np.array([mode.k_mode for mode in self.modes])
        self.spectrum_points.setData(indices, k_values)
        self.current_spectrum_point.setData(
            [self.current_mode_index + 1],
            [current.k_mode],
        )
        target = float(self.field.metadata["params"]["k_target"])
        self.target_line.setValue(target)
        span = max(float(np.ptp(k_values)), 0.08)
        self.spectrum_plot.setXRange(0.5, len(self.modes) + 0.5, padding=0.0)
        self.spectrum_plot.setYRange(
            min(float(k_values.min()), target) - 0.35 * span,
            max(float(k_values.max()), target) + 0.35 * span,
            padding=0.0,
        )

        q_loaded = np.array(
            [mode.quality_factors["q_loaded"] for mode in self.modes],
            dtype=float,
        )
        q_intrinsic = np.array(
            [mode.quality_factors["q_intrinsic"] for mode in self.modes],
            dtype=float,
        )
        q_external = np.array(
            [mode.quality_factors["q_external"] for mode in self.modes],
            dtype=float,
        )
        q_loaded = np.where(
            np.isfinite(q_loaded) & (q_loaded > 0.0),
            q_loaded,
            np.nan,
        )
        q_intrinsic = np.where(
            np.isfinite(q_intrinsic) & (q_intrinsic > 0.0),
            q_intrinsic,
            np.nan,
        )
        q_external = np.where(
            np.isfinite(q_external) & (q_external > 0.0),
            q_external,
            np.nan,
        )
        self.q_loaded_points.setData(indices, q_loaded)
        self.q_intrinsic_points.setData(indices, q_intrinsic)
        self.q_external_points.setData(indices, q_external)
        self.quality_plot.setXRange(0.5, len(self.modes) + 0.5, padding=0.0)

    def _field_coupling_available(self) -> bool:
        if self.field is None:
            return False
        report = self.field.metadata.get("selection_report", {})
        return bool(report.get("field_coupling_available", False))

    def _set_quality_legend(self, *, vector_backend: bool) -> None:
        self.quality_legend.clear()
        loaded_suffix = " (QNM)" if vector_backend else " (cal.)"
        partial_suffix = " (partition)" if vector_backend else " (cal.)"
        self.quality_legend.addItem(
            self.q_loaded_points,
            f"Q loaded{loaded_suffix}",
        )
        self.quality_legend.addItem(
            self.q_intrinsic_points,
            (
                "Q residual+abs (partition)"
                if vector_backend
                else f"Q intrinsic{partial_suffix}"
            ),
        )
        self.quality_legend.addItem(
            self.q_external_points,
            (
                "Q all-guided (partition)"
                if vector_backend
                else f"Q external{partial_suffix}"
            ),
        )

    def _update_backend_labels(self) -> None:
        vector_backend = self._field_coupling_available()
        self.tabs.setTabText(
            1,
            "TE-QNM field estimates" if vector_backend else "Screening metrics",
        )
        self.tabs.setTabText(
            3,
            "Q (QNM / PML)" if vector_backend else "Q calibration",
        )
        self.selection_table.setHorizontalHeaderLabels(
            (
                [
                    "Transition",
                    "f rel.",
                    "field sel.",
                    "g local est./2π GHz",
                    "Purcell est.",
                    "β+ fund. recip.",
                    "β− fund. recip.",
                    "D fund. recip.",
                ]
                if vector_backend
                else [
                    "Transition",
                    "f rel.",
                    "screening sel.",
                    "g est./2π GHz",
                    "Purcell est.",
                    "β+ est.",
                    "β− est.",
                    "D prior",
                ]
            )
        )
        self._set_quality_legend(vector_backend=vector_backend)

    def _update_selection_table(self) -> None:
        report = self.field.metadata.get("selection_report", {})
        transitions = list(report.get("transitions", []))
        selected_key = report.get("selected_transition_key")
        vector_backend = bool(report.get("field_coupling_available", False))
        self.selection_table.setRowCount(len(transitions))
        for row, transition in enumerate(transitions):
            selection_strength = transition.get(
                "selection_field_strength"
                if vector_backend
                else "selection_screening_strength",
                0.0,
            )
            g_value = transition.get(
                "g_field_ghz" if vector_backend else "g_estimate_ghz",
                0.0,
            )
            purcell_value = transition.get(
                "purcell_field_estimate"
                if vector_backend
                else "purcell_estimate",
                0.0,
            )
            beta_plus = transition.get(
                "beta_plus_field_estimate"
                if vector_backend
                else "beta_plus_estimate",
                0.0,
            )
            beta_minus = transition.get(
                "beta_minus_field_estimate"
                if vector_backend
                else "beta_minus_estimate",
                0.0,
            )
            directionality = transition.get(
                "directionality_field_estimate"
                if vector_backend
                else "directionality_prior",
                np.nan if vector_backend else 0.0,
            )
            values = (
                transition.get("label", transition.get("key", "")),
                f"{float(transition.get('relative_oscillator_strength', 0.0)):.4f}",
                f"{float(selection_strength):.4f}",
                f"{float(g_value):.4g}",
                f"{float(purcell_value):.4g}",
                (
                    f"{float(beta_plus):.4f}"
                    if np.isfinite(float(beta_plus))
                    else "n/a"
                ),
                (
                    f"{float(beta_minus):.4f}"
                    if np.isfinite(float(beta_minus))
                    else "n/a"
                ),
                (
                    f"{float(directionality):+.4f}"
                    if np.isfinite(float(directionality))
                    else "n/a"
                ),
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if transition.get("key") == selected_key:
                    item.setBackground(pg.mkBrush("#243b45"))
                self.selection_table.setItem(row, column, item)
        self.selection_table.resizeRowsToContents()

    def _update_solver_validation(self) -> None:
        for curve in self.convergence_curves.values():
            curve.setData([], [])

        vector_backend = self._field_coupling_available()
        report = getattr(self.solve_result, "solver_report", None)
        config = getattr(self.solve_result, "solver_config", None)
        if not vector_backend:
            backend_label = (
                report.backend_label
                if report is not None
                else "Reduced calibrated preview"
            )
            self.solver_status_label.setText(
                f"{backend_label} | Q: calibrated CMT | coupling and "
                "directionality: screening priors"
            )
            self.validation_label.setText(
                "Reduced preview: no solved PML convergence or normalized "
                "port-flux audit. Use the vector backend for field-derived "
                "Q, coupling, and directionality."
            )
            self.flux_bars.setOpts(height=np.zeros(4))
            return

        levels = int(getattr(config, "convergence_levels", 1))
        converged = (
            None
            if levels <= 1
            else bool(getattr(report, "converged", False))
        )
        convergence_text = (
            "converged"
            if converged is True
            else "audit failed"
            if converged is False
            else "single solve; convergence not assessed"
        )
        backend_label = (
            report.backend_label
            if report is not None
            else "Vector effective-index QNM + PML"
        )
        self.solver_status_label.setText(
            f"{backend_label} | {convergence_text} | "
            "loaded Q from complex k; partial Q from provisional flux partition"
        )

        convergence_report = self.field.metadata.get(
            "convergence_report",
            {},
        )
        history = list(convergence_report.get("history", ()))
        metric_names = tuple(self.convergence_curves)
        if len(history) > 1:
            x_values = np.asarray(
                [
                    float(row.get("grid_n", index + 1))
                    for index, row in enumerate(history[1:])
                ],
                dtype=float,
            )
            for metric in metric_names:
                changes = []
                for previous, current in zip(
                    history[:-1],
                    history[1:],
                    strict=True,
                ):
                    previous_value = float(previous.get(metric, np.nan))
                    current_value = float(current.get(metric, np.nan))
                    denominator = max(
                        abs(previous_value),
                        abs(current_value),
                        1e-15,
                    )
                    change = abs(current_value - previous_value) / denominator
                    changes.append(
                        max(change, 1e-16)
                        if np.isfinite(change)
                        else np.nan
                    )
                self.convergence_curves[metric].setData(
                    x_values,
                    np.asarray(changes, dtype=float),
                )

        quality = self.field.metadata.get("quality_factors", {})
        flux_fractions = np.asarray(
            [
                quality.get("port_plus_loss_fraction", 0.0),
                quality.get("port_minus_loss_fraction", 0.0),
                quality.get("radiation_loss_fraction", 0.0),
                quality.get("absorption_loss_fraction", 0.0),
            ],
            dtype=float,
        )
        flux_fractions = np.where(
            np.isfinite(flux_fractions),
            np.clip(flux_fractions, 0.0, 1.0),
            0.0,
        )
        self.flux_bars.setOpts(height=flux_fractions)

        warnings = tuple(getattr(report, "warnings", ())) if report else ()
        warning_text = f" Warning: {'; '.join(warnings)}" if warnings else ""
        pml_text = (
            f"PML={float(config.pml_thickness_um):.3g} um, "
            f"order={int(config.pml_order)}, strength={float(config.pml_strength):.3g}"
            if config is not None
            else "PML configuration unavailable"
        )
        flux_disagreement = float(
            quality.get("raw_flux_q_disagreement_fraction", np.nan)
        )
        closure = float(quality.get("inverse_q_closure_error", np.nan))
        disagreement_text = (
            f"{flux_disagreement:.3g}"
            if np.isfinite(flux_disagreement)
            else "n/a"
        )
        closure_text = f"{closure:.3g}" if np.isfinite(closure) else "n/a"
        self.validation_label.setText(
            f"{levels}-level refinement | {pml_text} | "
            f"flux/Q disagreement={disagreement_text} | "
            f"partition closure (identity)={closure_text}.{warning_text}"
        )

    def _update_labels(self) -> None:
        meta = self.field.metadata
        params = meta["params"]
        quality = meta["quality_factors"]
        selected = meta["selected_transition"]
        tracking = meta.get("tracking_overlap")
        tracking_text = (
            f"   tracked overlap={float(tracking):.4f}"
            if tracking is not None
            else ""
        )
        if self._field_coupling_available():
            directionality = float(
                selected.get("directionality_field_estimate", np.nan)
            )
            directionality_text = (
                f"{directionality:+.4f}"
                if np.isfinite(directionality)
                else "n/a"
            )
            convergence = meta.get("convergence_report", {})
            convergence_text = (
                "passed"
                if convergence.get("passed") is True
                else "failed"
                if convergence.get("history")
                and len(convergence.get("history", ())) > 1
                else "not assessed"
            )
            self.title_label.setText(
                f"{meta['mode_label']} | {params['interface_kind']} | "
                f"Re(k)={meta['k_mode']:.6f} | "
                f"QL_2.5D,QNM={quality['q_loaded']:.4g} | {selected['label']}"
            )
            self.detail_label.setText(
                f"Qrad/unproj_part={quality['q_radiation']:.3g}   "
                f"Qabs_part={quality['q_absorption']:.3g}   "
                f"Qext_part={quality['q_external']:.3g}   "
                f"kappa_ext/2pi={quality['kappa_external_ghz']:.3g} GHz   "
                f"g_local,est/2pi={selected.get('g_field_ghz', 0.0):.3g} GHz   "
                f"Fp_local,est={selected.get('purcell_field_estimate', 0.0):.3g}   "
                f"C_local,est={selected.get('cooperativity_field_estimate', 0.0):.3g}   "
                f"beta_wg,est={selected.get('beta_waveguide_field_estimate', 0.0):.4f}   "
                f"beta_fund,est={selected.get('beta_fundamental_waveguide_field_estimate', 0.0):.4f}   "
                f"D_fund,recip={directionality_text}   "
                f"Veff={meta['effective_volume']:.4g} um^3   "
                f"guide cells={meta['guide_points_across_width']:.2f} "
                f"({meta['mesh_status']})   residual={meta['eigen_residual']:.2e}"
                f"{tracking_text}   refinement={convergence_text}. "
                "QD dipoles are projected onto the solved local complex TE field "
                "with a provisional physical-region energy normalization; "
                "directionality uses reciprocal pre-PML port fields. "
                "This remains a 2.5D effective-index reference pending full-3D validation."
            )
        else:
            self.title_label.setText(
                f"{meta['mode_label']} | {params['interface_kind']} | "
                f"k={meta['k_mode']:.6f} | QL_cal={quality['q_loaded']:.4g} | "
                f"{selected['label']}"
            )
            self.detail_label.setText(
                f"Qrad_cal={quality['q_radiation']:.3g}   Qabs_cal={quality['q_absorption']:.3g}   "
                f"Qscat_cal={quality['q_scattering']:.3g}   Qext_cal={quality['q_external']:.3g}   "
                f"kappa_ext,cal/2pi={quality['kappa_external_ghz']:.3g} GHz   "
                f"g_est/2pi={selected['g_estimate_ghz']:.3g} GHz   "
                f"Fp_est={selected['purcell_estimate']:.3g}   "
                f"C_est={selected['cooperativity_estimate']:.3g}   "
                f"beta_wg_est={selected['beta_waveguide_estimate']:.4f}   "
                f"D_prior={selected['directionality_prior']:+.4f}   "
                f"Veff={meta['effective_volume']:.4g} um^3   "
                f"guide cells={meta['guide_points_across_width']:.2f} ({meta['mesh_status']})   "
                f"residual={meta['eigen_residual']:.2e}{tracking_text}. "
                "QD envelope dipoles: reduced 3D basis. Coupling/directionality: "
                "screening priors pending solved vector fields and port flux."
            )

    @staticmethod
    def _z_cylinder_geometry(
        radius: float,
        z0: float,
        z1: float,
        segments: int = 64,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        theta = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
        ring0 = np.column_stack((radius * np.cos(theta), radius * np.sin(theta), np.full(segments, z0)))
        ring1 = np.column_stack((radius * np.cos(theta), radius * np.sin(theta), np.full(segments, z1)))
        vertices = np.vstack((ring0, ring1, [[0.0, 0.0, z0], [0.0, 0.0, z1]]))
        center0 = 2 * segments
        center1 = center0 + 1
        faces = []
        edges = []
        for index in range(segments):
            nxt = (index + 1) % segments
            faces.extend(
                (
                    [index, nxt, segments + nxt],
                    [index, segments + nxt, segments + index],
                    [center0, nxt, index],
                    [center1, segments + index, segments + nxt],
                )
            )
            edges.extend((ring0[index], ring0[nxt], ring1[index], ring1[nxt]))
            if index % 8 == 0:
                edges.extend((ring0[index], ring1[index]))
        return (
            np.asarray(vertices, dtype=float),
            np.asarray(faces, dtype=np.uint32),
            np.asarray(edges, dtype=float),
        )

"""3D guided-mode volume, transverse section, and spectrum visualization."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from matplotlib.colors import hsv_to_rgb
from PyQt6.QtCore import QRectF
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QTabWidget, QVBoxLayout, QWidget
from pyqtgraph.opengl import GLLinePlotItem, GLMeshItem, GLScatterPlotItem


class GuidedMode3DWidget(QWidget):
    DISPLAY_MODES = ("Combined", "Mode Volume", "E/B Vectors", "Poynting")

    def __init__(self):
        super().__init__()
        self.field = None
        self.modes = []
        self.current_mode_index = 0
        self.phase_offset = 0.0
        self.display_mode = "Combined"
        self.vector_density = 17
        self.vector_scale = 0.45

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(3)

        self.title_label = QLabel("3D guided-volume mode explorer")
        self.title_label.setWordWrap(True)
        root.addWidget(self.title_label)

        body = QHBoxLayout()
        root.addLayout(body, stretch=1)

        self.view = gl.GLViewWidget()
        self.reset_camera()
        body.addWidget(self.view, stretch=3)

        self.tabs = QTabWidget()
        self.tabs.setMinimumWidth(330)
        body.addWidget(self.tabs, stretch=1)

        self.cross_section_plot = pg.PlotWidget()
        self.cross_section_plot.setBackground("#080a0d")
        self.cross_section_plot.setAspectLocked(True)
        self.cross_section_plot.setLabel("bottom", "y")
        self.cross_section_plot.setLabel("left", "z")
        self.cross_section_image = pg.ImageItem()
        self.cross_section_plot.addItem(self.cross_section_image)
        self.core_curve = self.cross_section_plot.plot(pen=pg.mkPen("#ffd447", width=2.0))
        self.qd_point = self.cross_section_plot.plot(
            pen=None,
            symbol="o",
            symbolSize=10,
            symbolPen=pg.mkPen("#ff4d5a", width=2.0),
            symbolBrush=pg.mkBrush(0, 0, 0, 0),
        )
        self.tabs.addTab(self.cross_section_plot, "Transverse mode")

        self.spectrum_plot = pg.PlotWidget()
        self.spectrum_plot.setBackground("#080a0d")
        self.spectrum_plot.showGrid(x=True, y=True, alpha=0.2)
        self.spectrum_plot.setLabel("bottom", "mode index")
        self.spectrum_plot.setLabel("left", "effective index")
        self.spectrum_points = self.spectrum_plot.plot(
            pen=None,
            symbol="o",
            symbolSize=9,
            symbolBrush=pg.mkBrush("#62d8ff"),
        )
        self.current_spectrum_point = self.spectrum_plot.plot(
            pen=None,
            symbol="o",
            symbolSize=15,
            symbolPen=pg.mkPen("#ffffff", width=2.0),
            symbolBrush=pg.mkBrush("#ff4d91"),
        )
        self.core_line = pg.InfiniteLine(angle=0, pen=pg.mkPen("#ffd447", width=1.5))
        self.cladding_line = pg.InfiniteLine(angle=0, pen=pg.mkPen("#8bc9ff", width=1.5))
        self.spectrum_plot.addItem(self.core_line)
        self.spectrum_plot.addItem(self.cladding_line)
        self.tabs.addTab(self.spectrum_plot, "Allowed spectrum")

        self.detail_label = QLabel()
        self.detail_label.setWordWrap(True)
        root.addWidget(self.detail_label)

        self.grid = gl.GLGridItem()
        self.grid.setSize(x=6.0, y=6.0, z=1.0)
        self.grid.setDepthValue(30)
        self.view.addItem(self.grid)

        self.core_mesh = GLMeshItem(
            vertexes=np.zeros((0, 3)),
            faces=np.zeros((0, 3), dtype=np.uint32),
            color=(1.0, 0.72, 0.12, 0.10),
            smooth=False,
            drawEdges=False,
        )
        self.core_mesh.setGLOptions("translucent")
        self.view.addItem(self.core_mesh)

        self.core_edges = GLLinePlotItem(
            pos=np.zeros((0, 3)),
            color=(1.0, 0.78, 0.18, 0.82),
            width=1.6,
            mode="lines",
            antialias=True,
        )
        self.view.addItem(self.core_edges)

        self.mode_volume = GLScatterPlotItem(
            pos=np.zeros((0, 3)),
            color=np.zeros((0, 4)),
            size=3.0,
            pxMode=True,
        )
        self.mode_volume.setGLOptions("translucent")
        self.view.addItem(self.mode_volume)

        self.qd_marker = GLScatterPlotItem(
            pos=np.zeros((0, 3)),
            color=(1.0, 0.12, 0.20, 1.0),
            size=12.0,
            pxMode=True,
        )
        self.view.addItem(self.qd_marker)

        self.vector_items = {}
        self.trace_items = {}
        for name, color in {
            "electric": (0.05, 0.90, 1.0, 0.92),
            "magnetic_b": (1.0, 0.18, 0.75, 0.88),
            "poynting": (0.28, 1.0, 0.36, 0.90),
        }.items():
            vectors = GLLinePlotItem(
                pos=np.zeros((0, 3)),
                color=color,
                width=1.7,
                mode="lines",
                antialias=True,
            )
            trace = GLLinePlotItem(
                pos=np.zeros((0, 3)),
                color=color,
                width=2.5,
                mode="line_strip",
                antialias=True,
            )
            self.vector_items[name] = vectors
            self.trace_items[name] = trace
            self.view.addItem(vectors)
            self.view.addItem(trace)

    def set_mode(
        self,
        field,
        modes: list,
        current_mode_index: int,
        phase_offset: float = 0.0,
        display_mode: str = "Combined",
        vector_density: int = 17,
        vector_scale: float = 0.45,
    ) -> None:
        geometry_changed = field is not self.field
        self.field = field
        self.modes = list(modes)
        self.current_mode_index = int(current_mode_index)
        self.phase_offset = float(phase_offset)
        if display_mode not in self.DISPLAY_MODES:
            raise ValueError(f"Unsupported guided-mode display: {display_mode}")
        self.display_mode = display_mode
        self.vector_density = max(5, int(vector_density))
        self.vector_scale = max(0.05, float(vector_scale))

        if geometry_changed:
            self._update_geometry()
            self._update_cross_section()
            self._update_spectrum()
        self._update_volume()
        self._update_vectors()
        self._update_labels()
        self.view.update()

    def reset_camera(self) -> None:
        self.view.setCameraPosition(distance=11.5, elevation=20, azimuth=-55)

    def _update_geometry(self) -> None:
        params = self.field.metadata["params"]
        radius = float(params["core_radius"])
        half_length = 0.5 * float(params["propagation_length"])
        vertices, faces, edges = self._cylinder_geometry(-half_length, half_length, radius)
        self.core_mesh.setMeshData(
            vertexes=vertices,
            faces=faces,
            color=(1.0, 0.72, 0.12, 0.10),
            smooth=False,
            drawEdges=False,
        )
        self.core_edges.setData(pos=edges)
        self.qd_marker.setData(
            pos=np.array([[0.0, float(params["qd_y"]), float(params["qd_z"])]])
        )
        extent = float(params["transverse_extent"])
        self.grid.setSize(x=float(params["propagation_length"]), y=2.0 * extent, z=1.0)

    def _update_volume(self) -> None:
        visible = self.display_mode in {"Combined", "Mode Volume"}
        self.mode_volume.setVisible(visible)
        if not visible:
            return

        electric_direction = np.asarray(self.field.metadata["electric_direction"], dtype=float)
        scalar = np.tensordot(self.field.electric, electric_direction, axes=([-1], [0]))
        intensity = np.sum(np.abs(self.field.electric) ** 2, axis=-1)
        transverse_intensity = intensity[intensity.shape[0] // 2]
        normalized_transverse = transverse_intensity / (float(transverse_intensity.max()) + 1e-15)
        transverse_indices = np.argwhere(normalized_transverse > 0.08)
        if len(transverse_indices) > 170:
            stride = int(np.ceil(len(transverse_indices) / 170))
            transverse_indices = transverse_indices[::stride]
        x_indices = np.unique(np.linspace(0, len(self.field.x) - 1, 28).astype(int))

        positions = []
        colors = []
        for ix in x_indices:
            for iy, iz in transverse_indices:
                weight = float(normalized_transverse[iy, iz])
                positions.append([self.field.x[ix], self.field.y[iy], self.field.z[iz]])
                phase = float(np.angle(scalar[ix, iy, iz] * np.exp(-1j * self.phase_offset)))
                hue = (phase + np.pi) / (2.0 * np.pi)
                rgb = hsv_to_rgb([hue, 0.88, 0.35 + 0.65 * weight])
                colors.append([rgb[0], rgb[1], rgb[2], 0.12 + 0.72 * weight])
        self.mode_volume.setData(
            pos=np.asarray(positions, dtype=float),
            color=np.asarray(colors, dtype=float),
            size=3.2,
            pxMode=True,
        )

    def _update_vectors(self) -> None:
        show_vectors = self.display_mode in {"Combined", "E/B Vectors"}
        show_poynting = self.display_mode in {"Combined", "Poynting"}
        phase = np.exp(-1j * self.phase_offset)

        for name in ("electric", "magnetic_b", "poynting"):
            visible = show_poynting if name == "poynting" else show_vectors
            self.vector_items[name].setVisible(visible)
            self.trace_items[name].setVisible(visible)
            if not visible:
                continue
            values = getattr(self.field, name)
            if np.iscomplexobj(values):
                values = np.real(values * phase)
            else:
                values = np.asarray(values, dtype=float)
            segments = self._sample_vectors(values, poynting=name == "poynting")
            self.vector_items[name].setData(pos=segments)
            self.trace_items[name].setData(pos=self._center_trace(values, name))

    def _sample_vectors(self, values: np.ndarray, poynting: bool) -> np.ndarray:
        x_indices = np.unique(
            np.linspace(0, len(self.field.x) - 1, min(self.vector_density, len(self.field.x))).astype(int)
        )
        transverse_intensity = np.sum(
            np.abs(self.field.electric[self.field.shape[0] // 2]) ** 2,
            axis=-1,
        )
        flat_order = np.argsort(transverse_intensity.ravel())[::-1]
        sample_count = 1 if poynting else 7
        transverse_points = [
            np.unravel_index(int(index), transverse_intensity.shape)
            for index in flat_order[:sample_count]
        ]

        segments = []
        for ix in x_indices:
            for iy, iz in transverse_points:
                base = np.array([self.field.x[ix], self.field.y[iy], self.field.z[iz]])
                vector = np.asarray(values[ix, iy, iz], dtype=float)
                segments.extend((base, base + self.vector_scale * vector))
        return np.asarray(segments, dtype=float)

    def _center_trace(self, values: np.ndarray, name: str) -> np.ndarray:
        mode = self.field.metadata["transverse_mode"]
        iy, iz = np.unravel_index(int(np.argmax(np.abs(mode))), mode.shape)
        base = np.column_stack(
            (
                self.field.x,
                np.full(len(self.field.x), self.field.y[iy]),
                np.full(len(self.field.x), self.field.z[iz]),
            )
        )
        scale = 0.32 * self.vector_scale if name == "poynting" else self.vector_scale
        return base + scale * np.asarray(values[:, iy, iz], dtype=float)

    def _update_cross_section(self) -> None:
        mode = self.field.metadata["transverse_mode"]
        intensity = np.abs(mode) ** 2
        intensity = intensity / (float(intensity.max()) + 1e-15)
        self.cross_section_image.setImage(intensity.T, autoLevels=False, levels=(0.0, 1.0))
        self.cross_section_image.setRect(
            QRectF(
                float(self.field.y.min()),
                float(self.field.z.min()),
                float(np.ptp(self.field.y)),
                float(np.ptp(self.field.z)),
            )
        )
        params = self.field.metadata["params"]
        theta = np.linspace(0.0, 2.0 * np.pi, 240)
        radius = float(params["core_radius"])
        self.core_curve.setData(radius * np.cos(theta), radius * np.sin(theta))
        self.qd_point.setData([float(params["qd_y"])], [float(params["qd_z"])])
        extent = float(params["transverse_extent"])
        self.cross_section_plot.setRange(
            xRange=(-extent, extent),
            yRange=(-extent, extent),
            padding=0.02,
        )

    def _update_spectrum(self) -> None:
        if not self.modes:
            return
        indices = np.arange(1, len(self.modes) + 1)
        effective_indices = np.array([mode.n_eff for mode in self.modes])
        self.spectrum_points.setData(indices, effective_indices)
        current = self.modes[self.current_mode_index]
        self.current_spectrum_point.setData([self.current_mode_index + 1], [current.n_eff])
        params = self.field.metadata["params"]
        self.core_line.setValue(float(params["n_core"]))
        self.cladding_line.setValue(float(params["n_cladding"]))
        self.spectrum_plot.setXRange(0.5, len(self.modes) + 0.5, padding=0.0)
        self.spectrum_plot.setYRange(
            float(params["n_cladding"]) - 0.02,
            float(params["n_core"]) + 0.02,
            padding=0.0,
        )

    def _update_labels(self) -> None:
        meta = self.field.metadata
        params = meta["params"]
        self.title_label.setText(
            f"{meta['mode_label']} | beta={meta['beta']:.6f} | n_eff={meta['n_eff']:.6f} | "
            f"V={2.0 * np.pi / params['wavelength'] * params['core_radius'] * np.sqrt(params['n_core']**2 - params['n_cladding']**2):.3f}"
        )
        self.detail_label.setText(
            f"Core confinement={meta['confinement']:.4f}   "
            f"effective area={meta['effective_area']:.4f}   "
            f"QD local overlap={meta['qd_overlap']:.4f}   "
            f"eigen residual={meta['eigen_residual']:.2e}. "
            "Weak-guidance LP-like mode; B is reconstructed from Faraday's law, not a full-vector eigenmode."
        )

    @staticmethod
    def _cylinder_geometry(
        x0: float,
        x1: float,
        radius: float,
        segments: int = 64,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        theta = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
        ring0 = np.column_stack((np.full(segments, x0), radius * np.cos(theta), radius * np.sin(theta)))
        ring1 = np.column_stack((np.full(segments, x1), radius * np.cos(theta), radius * np.sin(theta)))
        vertices = np.vstack((ring0, ring1, [[x0, 0.0, 0.0], [x1, 0.0, 0.0]]))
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

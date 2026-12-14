"""Dedicated OpenGL renderer for analytic 3D electromagnetic vector fields."""

from __future__ import annotations

import numpy as np
import pyqtgraph.opengl as gl
from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget
from pyqtgraph.opengl import GLLinePlotItem, GLMeshItem, GLScatterPlotItem


class EMField3DWidget(QWidget):
    FIELD_COLORS = {
        "electric": (0.05, 0.90, 1.00, 0.95),
        "magnetic_h": (1.00, 0.82, 0.18, 0.92),
        "magnetic_b": (1.00, 0.20, 0.78, 0.88),
        "poynting": (0.30, 1.00, 0.38, 0.90),
    }

    DISPLAY_FIELDS = {
        "E + B": ("electric", "magnetic_b"),
        "E only": ("electric",),
        "H only": ("magnetic_h",),
        "B only": ("magnetic_b",),
        "E/H/B + S": ("electric", "magnetic_h", "magnetic_b", "poynting"),
    }

    def __init__(self):
        super().__init__()
        self.field = None
        self.phase_offset = 0.0
        self.display_mode = "E + B"
        self.vector_density = 25
        self.vector_scale = 0.42

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        self.title_label = QLabel(
            "3D Maxwell slab: E cyan, H yellow, B magenta, time-averaged S green"
        )
        self.title_label.setWordWrap(True)
        layout.addWidget(self.title_label)

        self.view = gl.GLViewWidget()
        self.reset_camera()
        layout.addWidget(self.view, stretch=1)

        self.detail_label = QLabel()
        self.detail_label.setWordWrap(True)
        layout.addWidget(self.detail_label)

        self.grid = gl.GLGridItem()
        self.grid.setSize(x=8.0, y=3.0, z=1.0)
        self.grid.setDepthValue(20)
        self.view.addItem(self.grid)

        self.axis_item = GLLinePlotItem(
            pos=np.array(
                [
                    [-4.2, 0.0, 0.0],
                    [4.2, 0.0, 0.0],
                    [0.0, -1.6, 0.0],
                    [0.0, 1.6, 0.0],
                    [0.0, 0.0, -1.6],
                    [0.0, 0.0, 1.6],
                ],
                dtype=float,
            ),
            color=np.array(
                [
                    [1.0, 0.3, 0.3, 0.8],
                    [1.0, 0.3, 0.3, 0.8],
                    [0.3, 1.0, 0.3, 0.8],
                    [0.3, 1.0, 0.3, 0.8],
                    [0.3, 0.5, 1.0, 0.8],
                    [0.3, 0.5, 1.0, 0.8],
                ]
            ),
            width=1.5,
            mode="lines",
            antialias=True,
        )
        self.view.addItem(self.axis_item)

        self.slab_item = GLMeshItem(
            vertexes=np.zeros((0, 3), dtype=float),
            faces=np.zeros((0, 3), dtype=np.uint32),
            color=(1.0, 0.65, 0.08, 0.14),
            smooth=False,
            drawEdges=False,
        )
        self.slab_item.setGLOptions("translucent")
        self.view.addItem(self.slab_item)

        self.slab_edges = GLLinePlotItem(
            pos=np.zeros((0, 3), dtype=float),
            color=(1.0, 0.72, 0.15, 0.9),
            width=2.0,
            mode="lines",
            antialias=True,
        )
        self.view.addItem(self.slab_edges)

        self.vector_items = {}
        self.tip_items = {}
        self.trace_items = {}
        for field_name, color in self.FIELD_COLORS.items():
            line = GLLinePlotItem(
                pos=np.zeros((0, 3), dtype=float),
                color=color,
                width=1.5 if field_name != "poynting" else 2.0,
                mode="lines",
                antialias=True,
            )
            tips = GLScatterPlotItem(
                pos=np.zeros((0, 3), dtype=float),
                color=color,
                size=4.0,
                pxMode=True,
            )
            trace = GLLinePlotItem(
                pos=np.zeros((0, 3), dtype=float),
                color=color,
                width=2.4,
                mode="line_strip",
                antialias=True,
            )
            self.vector_items[field_name] = line
            self.tip_items[field_name] = tips
            self.trace_items[field_name] = trace
            self.view.addItem(line)
            self.view.addItem(tips)
            self.view.addItem(trace)

    def reset_camera(self) -> None:
        self.view.setCameraPosition(distance=10.5, elevation=22, azimuth=-58)

    def set_field(
        self,
        field,
        phase_offset: float = 0.0,
        display_mode: str | None = None,
        vector_density: int | None = None,
        vector_scale: float | None = None,
    ) -> None:
        geometry_changed = field is not self.field
        self.field = field
        self.phase_offset = float(phase_offset)
        if display_mode is not None:
            if display_mode not in self.DISPLAY_FIELDS:
                raise ValueError(f"Unsupported 3D EM display mode: {display_mode}")
            self.display_mode = display_mode
        if vector_density is not None:
            self.vector_density = max(5, int(vector_density))
        if vector_scale is not None:
            self.vector_scale = max(0.01, float(vector_scale))

        if geometry_changed:
            self._update_geometry()
        self._update_fields()
        self._update_labels()
        self.view.update()

    def _update_geometry(self) -> None:
        if self.field is None:
            return
        params = self.field.metadata["params"]
        left = float(params["barrier_center"]) - 0.5 * float(params["barrier_width"])
        right = float(params["barrier_center"]) + 0.5 * float(params["barrier_width"])
        extent = float(params["transverse_extent"])
        vertices, faces, edges = self._box_geometry(left, right, -extent, extent, -extent, extent)
        self.slab_item.setMeshData(
            vertexes=vertices,
            faces=faces,
            color=(1.0, 0.65, 0.08, 0.14),
            smooth=False,
            drawEdges=False,
        )
        self.slab_edges.setData(pos=edges)

        x_extent = float(params["x_extent"])
        self.grid.setSize(x=2.0 * x_extent, y=2.0 * extent, z=1.0)
        self.axis_item.setData(
            pos=np.array(
                [
                    [-x_extent, 0.0, 0.0],
                    [x_extent, 0.0, 0.0],
                    [0.0, -extent, 0.0],
                    [0.0, extent, 0.0],
                    [0.0, 0.0, -extent],
                    [0.0, 0.0, extent],
                ],
                dtype=float,
            ),
            color=np.array(
                [
                    [1.0, 0.3, 0.3, 0.8],
                    [1.0, 0.3, 0.3, 0.8],
                    [0.3, 1.0, 0.3, 0.8],
                    [0.3, 1.0, 0.3, 0.8],
                    [0.3, 0.5, 1.0, 0.8],
                    [0.3, 0.5, 1.0, 0.8],
                ]
            ),
        )
        self.view.setCameraPosition(distance=max(8.0, 1.6 * (2.0 * x_extent)))

    def _update_fields(self) -> None:
        if self.field is None:
            return
        visible_fields = set(self.DISPLAY_FIELDS[self.display_mode])

        for field_name in self.FIELD_COLORS:
            visible = field_name in visible_fields
            self.vector_items[field_name].setVisible(visible)
            self.tip_items[field_name].setVisible(visible)
            self.trace_items[field_name].setVisible(visible)
            if not visible:
                continue

            values = self._instantaneous_values(field_name)
            offset = self._display_offset(field_name, visible_fields)
            segments, tips = self._vector_geometry(values, offset, field_name)
            trace = self._trace_geometry(values, offset)
            self.vector_items[field_name].setData(pos=segments)
            self.tip_items[field_name].setData(pos=tips)
            self.trace_items[field_name].setData(pos=trace)

    def _instantaneous_values(self, field_name: str) -> np.ndarray:
        if field_name == "poynting":
            return np.asarray(self.field.poynting, dtype=float)
        return self.field.instantaneous(field_name, self.phase_offset)

    def _display_offset(self, field_name: str, visible_fields: set[str]) -> np.ndarray:
        electric_direction = np.asarray(self.field.metadata["electric_direction"], dtype=float)
        if {"magnetic_h", "magnetic_b"}.issubset(visible_fields):
            if field_name == "magnetic_h":
                return -0.12 * electric_direction
            if field_name == "magnetic_b":
                return 0.12 * electric_direction
        if field_name == "poynting":
            return np.array([0.0, -0.75, -0.75])
        return np.zeros(3)

    def _vector_geometry(
        self,
        values: np.ndarray,
        offset: np.ndarray,
        field_name: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        nx, ny, nz = self.field.shape
        x_indices = np.unique(np.linspace(0, nx - 1, min(self.vector_density, nx)).astype(int))
        if field_name == "poynting":
            y_indices = np.array([ny // 2])
            z_indices = np.array([nz // 2])
        else:
            y_indices = np.unique(np.linspace(0, ny - 1, min(3, ny)).astype(int))
            z_indices = np.unique(np.linspace(0, nz - 1, min(3, nz)).astype(int))

        segments = []
        tips = []
        for ix in x_indices:
            for iy in y_indices:
                for iz in z_indices:
                    base = np.array(
                        [self.field.x[ix], self.field.y[iy], self.field.z[iz]],
                        dtype=float,
                    ) + offset
                    vector = np.asarray(values[ix, iy, iz], dtype=float)
                    tip = base + self.vector_scale * vector
                    segments.extend((base, tip))
                    tips.append(tip)
        return np.asarray(segments, dtype=float), np.asarray(tips, dtype=float)

    def _trace_geometry(self, values: np.ndarray, offset: np.ndarray) -> np.ndarray:
        iy = self.field.shape[1] // 2
        iz = self.field.shape[2] // 2
        base = np.column_stack(
            (
                self.field.x,
                np.full(len(self.field.x), self.field.y[iy]),
                np.full(len(self.field.x), self.field.z[iz]),
            )
        )
        return base + offset + self.vector_scale * np.asarray(values[:, iy, iz], dtype=float)

    def _update_labels(self) -> None:
        coefficients = self.field.metadata["coefficients"]
        params = self.field.metadata["params"]
        polarization = float(params["polarization_angle_deg"])
        self.title_label.setText(
            f"3D Maxwell dielectric slab | display={self.display_mode} | "
            f"E polarization={polarization:.1f} deg in yz plane | propagation=+x"
        )
        self.detail_label.setText(
            f"R={coefficients['R']:.6f}   T={coefficients['T']:.6f}   "
            f"|1-R-T|={coefficients['energy_balance_error']:.2e}. "
            "E and H/B are orthogonal; H and B are collinear and incident-normalized "
            "for nonmagnetic media. H/B receive a small visual offset only when both are shown."
        )

    @staticmethod
    def _box_geometry(
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        z0: float,
        z1: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        vertices = np.array(
            [
                [x0, y0, z0],
                [x1, y0, z0],
                [x1, y1, z0],
                [x0, y1, z0],
                [x0, y0, z1],
                [x1, y0, z1],
                [x1, y1, z1],
                [x0, y1, z1],
            ],
            dtype=float,
        )
        faces = np.array(
            [
                [0, 1, 2],
                [0, 2, 3],
                [4, 6, 5],
                [4, 7, 6],
                [0, 4, 5],
                [0, 5, 1],
                [1, 5, 6],
                [1, 6, 2],
                [2, 6, 7],
                [2, 7, 3],
                [3, 7, 4],
                [3, 4, 0],
            ],
            dtype=np.uint32,
        )
        edge_indices = (
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 0),
            (4, 5),
            (5, 6),
            (6, 7),
            (7, 4),
            (0, 4),
            (1, 5),
            (2, 6),
            (3, 7),
        )
        edges = np.asarray([vertices[index] for pair in edge_indices for index in pair], dtype=float)
        return vertices, faces, edges

"""3D volumetric visualizer for wavefunction/state observables."""

from __future__ import annotations

import numpy as np
import pyqtgraph.opengl as gl
from matplotlib.colors import hsv_to_rgb
from pyqtgraph.opengl import GLMeshItem, GLScatterPlotItem, MeshData
from scipy.interpolate import RegularGridInterpolator
from skimage.measure import marching_cubes


class Visualizer:
    def __init__(self, point_threshold: float = 0.04, max_points: int = 100_000, boundary_margin: int = 3):
        self.view = gl.GLViewWidget()
        self.view.setWindowTitle("Quantum Orbital Visualization")
        self.view.setCameraPosition(distance=5)

        self.grid = gl.GLGridItem()
        self.grid.scale(2, 2, 2)
        self.view.addItem(self.grid)

        self.mesh_item = GLMeshItem()
        self.mesh_item.setGLOptions("additive")
        self.view.addItem(self.mesh_item)

        self.point_cloud_item = GLScatterPlotItem()
        self.point_cloud_item.setGLOptions("additive")
        self.view.addItem(self.point_cloud_item)

        self.visualization_mode = "isosurface"
        self.iso_factor = 0.2
        self.point_threshold = float(point_threshold)
        self.max_points = int(max_points)
        self.boundary_margin = int(boundary_margin)
        self.set_visualization_mode(self.visualization_mode)

    @staticmethod
    def validate_volume_contract(psi: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> None:
        arr = np.asarray(psi)
        if arr.ndim != 3:
            raise ValueError(
                f"Visualizer.update expects a 3D volume, got shape {arr.shape}. "
                "Route 2D projections to WaveformWidget."
            )
        if np.shape(x) != arr.shape or np.shape(y) != arr.shape or np.shape(z) != arr.shape:
            raise ValueError(
                "Visualizer.update requires psi, x, y, and z to have matching 3D shapes; "
                f"got psi={arr.shape}, x={np.shape(x)}, y={np.shape(y)}, z={np.shape(z)}."
            )

    def set_visualization_mode(self, mode: str) -> None:
        if mode not in {"isosurface", "point_cloud"}:
            raise ValueError("Visualization mode must be 'isosurface' or 'point_cloud'")
        self.visualization_mode = mode
        self.mesh_item.setVisible(mode == "isosurface")
        self.point_cloud_item.setVisible(mode == "point_cloud")

    def update(self, psi: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray, iso_factor: float | None = None) -> None:
        """Update the 3D renderer with a compatible volumetric state."""
        self.validate_volume_contract(psi, x, y, z)
        iso = self.iso_factor if iso_factor is None else iso_factor
        if self.visualization_mode == "isosurface":
            self._update_isosurface(np.asarray(psi), x, y, z, iso)
        else:
            self._update_point_cloud(np.asarray(psi), x, y, z)

    def fit_to_volume(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> None:
        """Set a camera distance large enough for the current sampled domain."""
        span = max(
            float(np.nanmax(x) - np.nanmin(x)),
            float(np.nanmax(y) - np.nanmin(y)),
            float(np.nanmax(z) - np.nanmin(z)),
        )
        self.view.setCameraPosition(distance=max(5.0, 1.8 * span))

    def _update_isosurface(self, psi: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray, iso_factor: float) -> None:
        if min(psi.shape) < 2:
            self._clear_mesh()
            return

        magnitude = self.apply_boundary_window(np.nan_to_num(np.abs(psi).astype(np.float64)), self.boundary_margin)
        max_val = float(magnitude.max())
        if max_val <= 1e-14:
            self._clear_mesh()
            return

        magnitude_normalized = magnitude / max_val
        data_min = float(magnitude_normalized.min())
        data_max = float(magnitude_normalized.max())
        iso_level = float(np.clip(iso_factor, 0.01, 0.95))
        if iso_level <= data_min or iso_level >= data_max:
            iso_level = 0.5 * (data_min + data_max)

        dx = abs(float(x[1, 0, 0] - x[0, 0, 0]))
        dy = abs(float(y[0, 1, 0] - y[0, 0, 0]))
        dz = abs(float(z[0, 0, 1] - z[0, 0, 0]))

        try:
            verts, faces, _, values = marching_cubes(
                volume=magnitude_normalized,
                level=iso_level,
                spacing=(dx, dy, dz),
                gradient_direction="descent",
            )
        except Exception as exc:
            print(f"Marching cubes error: {exc}")
            self._clear_mesh()
            return

        if verts.size == 0 or faces.size == 0:
            self._clear_mesh()
            return

        origin = np.array([x.min(), y.min(), z.min()], dtype=float)
        verts = np.asarray(verts, dtype=np.float32) + origin
        faces = np.asarray(faces, dtype=np.uint32)
        verts, faces, values = self._clean_mesh(verts, faces, values)
        if verts.size == 0 or faces.size == 0:
            self._clear_mesh()
            return

        try:
            phase = np.angle(psi)
            phase_interpolator = RegularGridInterpolator(
                (x[:, 0, 0], y[0, :, 0], z[0, 0, :]),
                phase,
                bounds_error=False,
                fill_value=0.0,
            )
            vertex_phases = phase_interpolator(verts)
        except Exception as exc:
            print(f"Phase interpolation error: {exc}")
            vertex_phases = np.zeros(len(verts))

        hue = (vertex_phases / (2.0 * np.pi)) % 1.0
        saturation = np.ones_like(hue)
        value = np.clip(values, 0.25, 1.0)
        rgb_colors = hsv_to_rgb(np.column_stack((hue, saturation, value)))
        rgba_colors = np.column_stack((rgb_colors, np.ones_like(hue)))

        mesh_data = MeshData(vertexes=verts, faces=faces)
        mesh_data.setVertexColors(rgba_colors)
        self.mesh_item.setMeshData(meshdata=mesh_data, smooth=False, drawFaces=True, drawEdges=False)

    def _update_point_cloud(self, psi: np.ndarray, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> None:
        magnitude = self.apply_boundary_window(np.nan_to_num(np.abs(psi).astype(float)), self.boundary_margin)
        max_magnitude = float(magnitude.max())
        if max_magnitude <= 1e-14:
            self._clear_points()
            return

        magnitude_normalized = magnitude / max_magnitude
        mask = magnitude_normalized > self.point_threshold
        indices = np.flatnonzero(mask.ravel())
        if indices.size == 0:
            indices = np.array([int(np.argmax(magnitude_normalized))])
        if indices.size > self.max_points:
            stride = int(np.ceil(indices.size / self.max_points))
            indices = indices[::stride][: self.max_points]

        x_flat = x.ravel()[indices]
        y_flat = y.ravel()[indices]
        z_flat = z.ravel()[indices]
        psi_flat = psi.ravel()[indices]
        magnitude_flat = magnitude_normalized.ravel()[indices]

        phase = np.angle(psi_flat)
        hue = (phase / (2.0 * np.pi)) % 1.0
        saturation = np.ones_like(hue)
        value = np.clip(magnitude_flat, 0.2, 1.0)
        rgb_colors = hsv_to_rgb(np.column_stack((hue, saturation, value)))
        rgba_colors = np.column_stack((rgb_colors, np.clip(value, 0.25, 1.0)))
        points = np.column_stack((x_flat, y_flat, z_flat)).astype(np.float32)

        self.point_cloud_item.setData(pos=points, color=rgba_colors, size=2.0, pxMode=True)

    @staticmethod
    def boundary_weight(shape: tuple[int, int, int], margin: int) -> np.ndarray:
        """Return a [0, 1] mask that fades the sampled box boundary to zero."""
        if len(shape) != 3:
            raise ValueError("Boundary weighting expects a 3D shape")
        if margin <= 0:
            return np.ones(shape, dtype=float)
        effective_margin = min(int(margin), max(1, min(shape) // 6))
        weights = []
        for size in shape:
            axis = np.arange(size)
            distance_to_edge = np.minimum(axis, size - 1 - axis).astype(float)
            weights.append(np.clip(distance_to_edge / effective_margin, 0.0, 1.0))
        weight = np.minimum(weights[0][:, None, None], weights[1][None, :, None])
        return np.minimum(weight, weights[2][None, None, :])

    @classmethod
    def apply_boundary_window(cls, magnitude: np.ndarray, margin: int) -> np.ndarray:
        arr = np.asarray(magnitude, dtype=float)
        if arr.ndim != 3:
            raise ValueError("Boundary window expects a 3D magnitude array")
        return arr * cls.boundary_weight(arr.shape, margin)

    @staticmethod
    def _clean_mesh(
        verts: np.ndarray,
        faces: np.ndarray,
        values: np.ndarray,
        area_epsilon: float = 1e-12,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if verts.size == 0 or faces.size == 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32), np.zeros(0)

        values = np.asarray(values)
        finite_vertices = np.isfinite(verts).all(axis=1) & np.isfinite(values)
        if not finite_vertices.all():
            remap = np.full(len(verts), -1, dtype=int)
            remap[finite_vertices] = np.arange(int(finite_vertices.sum()))
            valid_faces = finite_vertices[faces].all(axis=1)
            faces = remap[faces[valid_faces]]
            verts = verts[finite_vertices]
            values = values[finite_vertices]

        if faces.size == 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32), np.zeros(0)

        non_repeating = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
        faces = faces[non_repeating]
        if faces.size == 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32), np.zeros(0)

        tri = verts[faces]
        areas = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        faces = faces[areas > area_epsilon]
        if faces.size == 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32), np.zeros(0)

        used = np.unique(faces)
        remap = np.full(len(verts), -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        return verts[used], remap[faces].astype(np.uint32), values[used]

    def _clear_mesh(self) -> None:
        self.mesh_item.setMeshData(vertexes=np.zeros((0, 3)), faces=np.zeros((0, 3), dtype=np.uint32))

    def _clear_points(self) -> None:
        self.point_cloud_item.setData(pos=np.zeros((0, 3)), color=np.zeros((0, 4)), size=0)

    def show(self) -> None:
        self.view.show()

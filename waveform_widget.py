"""2D projected-observable widget."""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QPoint, QPointF, QRect, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QMenu, QWidget


class WaveformWidget(QWidget):
    def __init__(self, system=None):
        super().__init__()
        self.system = system
        self.waveform_data: np.ndarray | None = None
        self.scale_factor = 1.0
        self.offset = QPoint(0, 0)
        self.start_pan = QPoint(0, 0)
        self.annotations: list[QPoint] = []
        self.colormap = "grayscale"
        self.context_menu = QMenu(self)
        self.overlay_spec: dict | None = None
        self.setMinimumHeight(160)

    def setData(self, data: np.ndarray) -> None:
        arr = np.asarray(data)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        if arr.ndim == 3 and arr.shape[-1] in (3, 4):
            self.waveform_data = arr
            self.update()
            return
        if arr.ndim != 2:
            raise ValueError(f"WaveformWidget expects a 2D observable, got shape {arr.shape}")
        self.waveform_data = arr
        self.update()

    def setOverlay(self, overlay_spec: dict | None) -> None:
        self.overlay_spec = overlay_spec
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        if self.waveform_data is None:
            painter.fillRect(self.rect(), Qt.GlobalColor.black)
            painter.end()
            return

        qimg_array = self._to_rgba_image(self.waveform_data)
        height, width = qimg_array.shape[:2]
        image = QImage(qimg_array.data, width, height, 4 * width, QImage.Format.Format_RGBA8888)
        target = image.scaled(
            max(1, int(self.width() * self.scale_factor)),
            max(1, int(self.height() * self.scale_factor)),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

        image_rect = self._centered_target_rect(target)
        painter.drawImage(image_rect, target)
        self._draw_overlay(painter, QRectF(image_rect))
        painter.setPen(QColor(Qt.GlobalColor.red))
        for point in self.annotations:
            painter.drawEllipse(point, 5, 5)
        painter.end()

    def _centered_target_rect(self, image: QImage) -> QRect:
        x = self.offset.x() + max(0, (self.width() - image.width()) // 2)
        y = self.offset.y() + max(0, (self.height() - image.height()) // 2)
        return QRect(int(x), int(y), int(image.width()), int(image.height()))

    @staticmethod
    def _scaled_uint8(data: np.ndarray) -> np.ndarray:
        arr = np.asarray(data, dtype=float)
        arr = np.nan_to_num(arr)
        percentile_min, percentile_max = np.percentile(arr, [1, 99])
        if percentile_min >= 0.0:
            dmin = 0.0
            dmax = percentile_max
        else:
            dmin = percentile_min
            dmax = percentile_max
        if dmax - dmin <= 1e-12:
            if dmax > 0.0:
                return np.full(arr.shape, 255, dtype=np.uint8)
            if dmin < 0.0:
                return np.zeros(arr.shape, dtype=np.uint8)
            return np.zeros(arr.shape, dtype=np.uint8)
        scaled = np.clip((arr - dmin) / (dmax - dmin), 0.0, 1.0)
        return (255 * scaled).astype(np.uint8)

    def _rgba_image(self, scaled: np.ndarray) -> np.ndarray:
        image = np.zeros((*scaled.shape, 4), dtype=np.uint8)
        if self.colormap == "heatmap":
            image[..., 0] = scaled
            image[..., 1] = np.sqrt(scaled.astype(float) / 255.0) * 180
            image[..., 2] = 255 - scaled
        else:
            image[..., 0:3] = scaled[..., np.newaxis]
        image[..., 3] = 255
        return np.ascontiguousarray(image)

    def _to_rgba_image(self, data: np.ndarray) -> np.ndarray:
        arr = np.asarray(data)
        if arr.ndim == 3 and arr.shape[-1] in (3, 4):
            image = np.nan_to_num(arr.astype(float))
            if image.max() <= 1.0:
                image = 255.0 * image
            image = np.clip(image, 0, 255).astype(np.uint8)
            if image.shape[-1] == 3:
                alpha = np.full((*image.shape[:2], 1), 255, dtype=np.uint8)
                image = np.concatenate((image, alpha), axis=-1)
            return self._orient_for_qimage(image)
        return self._orient_for_qimage(self._rgba_image(self._scaled_uint8(arr)))

    @staticmethod
    def _orient_for_qimage(image: np.ndarray) -> np.ndarray:
        """Convert Cartesian data rows to Qt image rows.

        Simulation grids store row 0 at y_min, while QImage displays row 0 at
        the top. Flipping here keeps rendered fields aligned with overlays that
        map y_min to the bottom of the image rectangle.
        """
        return np.ascontiguousarray(np.flipud(image))

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        self.scale_factor = float(np.clip(self.scale_factor * (1 + delta / 1200), 0.2, 8.0))
        self.update()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.annotations.append(event.pos())
        elif event.button() == Qt.MouseButton.MiddleButton:
            self.start_pan = event.pos()
        self.update()

    def mouseMoveEvent(self, event) -> None:
        if event.buttons() == Qt.MouseButton.MiddleButton:
            delta = event.pos() - self.start_pan
            self.offset += delta
            self.start_pan = event.pos()
            self.update()

    def contextMenuEvent(self, event) -> None:
        self.context_menu.clear()
        self.context_menu.addAction("Grayscale", lambda: self.change_colormap("grayscale"))
        self.context_menu.addAction("Heatmap", lambda: self.change_colormap("heatmap"))
        self.context_menu.exec(event.globalPos())

    def change_colormap(self, colormap: str) -> None:
        self.colormap = colormap
        self.update()

    def _draw_overlay(self, painter: QPainter, rect: QRectF) -> None:
        spec = self.overlay_spec
        if not spec:
            return

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        title = spec.get("title")
        if title:
            painter.setFont(QFont("Arial", 10, QFont.Weight.Bold))
            painter.setPen(QColor(255, 255, 255))
            painter.fillRect(QRectF(rect.left() + 8, rect.top() + 8, min(rect.width() - 16, 430), 24), QColor(0, 0, 0, 155))
            painter.drawText(QPointF(rect.left() + 14, rect.top() + 25), title)

        x_min = float(spec.get("x_min", -1.0))
        x_max = float(spec.get("x_max", 1.0))
        y_min = float(spec.get("y_min", -1.0))
        y_max = float(spec.get("y_max", 1.0))

        def map_point(x: float, y: float) -> QPointF:
            px = rect.left() + (x - x_min) / (x_max - x_min + 1e-12) * rect.width()
            py = rect.bottom() - (y - y_min) / (y_max - y_min + 1e-12) * rect.height()
            return QPointF(px, py)

        def label(text: str, point: QPointF, color: QColor) -> None:
            painter.setFont(QFont("Arial", 9, QFont.Weight.Bold))
            painter.setPen(color)
            painter.fillRect(QRectF(point.x() + 5, point.y() - 17, 94, 18), QColor(0, 0, 0, 135))
            painter.drawText(QPointF(point.x() + 9, point.y() - 4), text)

        if spec.get("overlay_kind") == "phase_space_detector":
            painter.setPen(QPen(QColor(255, 255, 255, 105), 1.0, Qt.PenStyle.DashLine))
            painter.drawLine(map_point(x_min, 0.0), map_point(x_max, 0.0))
            painter.drawLine(map_point(0.0, y_min), map_point(0.0, y_max))
            painter.setFont(QFont("Arial", 8))
            painter.setPen(QColor(235, 242, 246))
            painter.drawText(
                QPointF(rect.right() - 62, map_point(0.0, 0.0).y() - 6),
                "Re(alpha)",
            )
            painter.drawText(
                QPointF(map_point(0.0, 0.0).x() + 7, rect.top() + 42),
                "Im(alpha)",
            )
            painter.restore()
            return

        if spec.get("overlay_kind") in {"dielectric_barrier", "potential_barrier"}:
            self._draw_dielectric_barrier_overlay(painter, rect, spec, map_point)
            painter.restore()
            return

        if spec.get("overlay_kind") == "van_der_pauw":
            self._draw_vdp_overlay(painter, rect, spec, map_point)
            painter.restore()
            return

        radius = float(spec.get("cavity_radius", 0.0))
        if radius > 0:
            center = map_point(0.0, 0.0)
            rx = radius / (x_max - x_min + 1e-12) * rect.width()
            ry = radius / (y_max - y_min + 1e-12) * rect.height()
            painter.setPen(QPen(QColor(255, 255, 255), 3.0))
            painter.setBrush(QColor(255, 255, 255, 22))
            painter.drawEllipse(QRectF(center.x() - rx, center.y() - ry, 2 * rx, 2 * ry))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            label("cavity", map_point(radius * 0.72, radius * 0.72), QColor(255, 255, 255))

        interface_kind = str(spec.get("interface_kind", "interface"))
        guide_y = float(spec.get("guide_y", 0.0))
        guide_width = float(spec.get("guide_width", 0.0))

        def draw_horizontal_guide(center_y: float, width: float, x0: float, x1: float) -> None:
            top = map_point(x0, center_y + width).y()
            bottom = map_point(x0, center_y - width).y()
            left = map_point(x0, center_y).x()
            right = map_point(x1, center_y).x()
            guide_rect = QRectF(left, min(top, bottom), right - left, abs(bottom - top))
            painter.setPen(QPen(QColor(0, 225, 255), 3.0, Qt.PenStyle.DashLine))
            painter.setBrush(QColor(0, 225, 255, 36))
            painter.drawRect(guide_rect)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(0, 225, 255), 1.5))
            painter.drawLine(map_point(x0, center_y), map_point(x1, center_y))
            for frac in (0.38, 0.62):
                x_arrow = x0 + frac * (x1 - x0)
                p0 = map_point(x_arrow - 0.09 * (x1 - x0), center_y)
                p1 = map_point(x_arrow + 0.09 * (x1 - x0), center_y)
                painter.drawLine(p0, p1)
                painter.drawLine(p1, QPointF(p1.x() - 9, p1.y() - 5))
                painter.drawLine(p1, QPointF(p1.x() - 9, p1.y() + 5))

        if guide_width > 0:
            if interface_kind == "through_cavity":
                draw_horizontal_guide(0.0, guide_width, x_min, x_max)
                label("waveguide", map_point(x_min + 0.08 * (x_max - x_min), guide_width), QColor(0, 225, 255))
            elif interface_kind == "sidecoupled_unidirectional":
                draw_horizontal_guide(guide_y, guide_width, x_min, x_max)
                label("waveguide", map_point(x_min + 0.08 * (x_max - x_min), guide_y + guide_width), QColor(0, 225, 255))
            elif interface_kind == "tapered_collector":
                samples = np.linspace(x_min, x_max, 90)
                centers = -0.82 + 0.10 * np.tanh(1.8 * (samples - 0.15))
                widths = guide_width * (0.7 + 0.65 * np.clip(samples + 0.4, 0.0, None))
                top_points = [map_point(float(x), float(c + w)) for x, c, w in zip(samples, centers, widths)]
                bottom_points = [map_point(float(x), float(c - w)) for x, c, w in zip(samples[::-1], centers[::-1], widths[::-1])]
                center_points = [map_point(float(x), float(c)) for x, c in zip(samples, centers)]
                painter.setPen(QPen(QColor(0, 225, 255), 2.5, Qt.PenStyle.DashLine))
                painter.setBrush(QColor(0, 225, 255, 36))
                painter.drawPolygon(QPolygonF(top_points + bottom_points))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(QColor(0, 225, 255), 1.5))
                painter.drawPolyline(QPolygonF(center_points))
                label("waveguide", map_point(x_min + 0.08 * (x_max - x_min), centers[8] + widths[8]), QColor(0, 225, 255))
            elif interface_kind == "arc_coupler":
                arc_radius = radius + 0.22
                for offset in (-0.12, 0.12):
                    rr = arc_radius + offset
                    arc_rect = QRectF(
                        map_point(-rr, rr).x(),
                        map_point(-rr, rr).y(),
                        2 * rr / (x_max - x_min + 1e-12) * rect.width(),
                        2 * rr / (y_max - y_min + 1e-12) * rect.height(),
                    )
                    painter.setPen(QPen(QColor(0, 225, 255), 2.3, Qt.PenStyle.DashLine))
                    painter.drawArc(arc_rect, int(195 * 16), int(95 * 16))
                label("waveguide", map_point(arc_radius * 0.60, -arc_radius * 0.68), QColor(0, 225, 255))
            elif interface_kind == "evanescent_notch":
                draw_horizontal_guide(-0.02, guide_width, 0.70, min(x_max, 2.40))
                notch = map_point(radius + 0.16, 0.0)
                painter.setPen(QPen(QColor(0, 225, 255), 2.4, Qt.PenStyle.DashLine))
                painter.drawEllipse(notch, 18, 18)
                label("waveguide", map_point(0.76, -0.02 + guide_width), QColor(0, 225, 255))
            else:
                draw_horizontal_guide(guide_y, guide_width, x_min, x_max)
                label("waveguide", map_point(x_min + 0.08 * (x_max - x_min), guide_y + guide_width), QColor(0, 225, 255))

        qd_x = float(spec.get("qd_x", 0.0))
        qd_y = float(spec.get("qd_y", 0.0))
        qd = map_point(qd_x, qd_y)
        painter.setPen(QPen(QColor(255, 80, 80), 2.5))
        painter.setBrush(QColor(255, 80, 80, 220))
        painter.drawEllipse(qd, 6, 6)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(qd, 11, 11)
        label("QD", qd, QColor(255, 105, 105))

        painter.setPen(QPen(QColor(255, 230, 0), 3.0))
        if interface_kind == "arc_coupler":
            arc_radius = radius + 0.22
            arc_rect = QRectF(
                map_point(-arc_radius, arc_radius).x(),
                map_point(-arc_radius, arc_radius).y(),
                2 * arc_radius / (x_max - x_min + 1e-12) * rect.width(),
                2 * arc_radius / (y_max - y_min + 1e-12) * rect.height(),
            )
            painter.drawArc(arc_rect, int(195 * 16), int(95 * 16))
            label("interface", map_point(arc_radius * 0.75, -arc_radius * 0.45), QColor(255, 230, 0))
        elif interface_kind == "through_cavity":
            painter.drawLine(map_point(-radius, 0.0), map_point(radius, 0.0))
            label("interface", map_point(0.38 * radius, 0.0), QColor(255, 230, 0))
        elif interface_kind == "tapered_collector":
            samples = np.linspace(-0.25, min(x_max, 1.75), 50)
            centers = -0.82 + 0.10 * np.tanh(1.8 * (samples - 0.15))
            painter.drawPolyline(QPolygonF([map_point(float(x), float(y)) for x, y in zip(samples, centers)]))
            label("interface", map_point(0.55, -0.80), QColor(255, 230, 0))
        elif interface_kind == "evanescent_notch":
            notch = map_point(radius + 0.16, 0.0)
            painter.drawEllipse(notch, 22, 22)
            painter.drawLine(map_point(radius + 0.16, 0.0), map_point(min(x_max, 2.15), -0.02))
            label("interface", map_point(radius + 0.18, 0.20), QColor(255, 230, 0))
        else:
            x0 = -0.75 * radius
            x1 = 0.95 * radius
            y0 = guide_y
            painter.drawLine(map_point(x0, y0), map_point(x1, y0))
            label("interface", map_point(0.45 * radius, y0), QColor(255, 230, 0))

        model_level = spec.get("model_level")
        if model_level:
            painter.setFont(QFont("Arial", 8))
            painter.setPen(QColor(220, 220, 220))
            painter.fillRect(QRectF(rect.right() - 210, rect.bottom() - 24, 202, 18), QColor(0, 0, 0, 140))
            painter.drawText(QPointF(rect.right() - 205, rect.bottom() - 10), f"model: {model_level}")

        painter.restore()

    @staticmethod
    def _draw_dielectric_barrier_overlay(painter: QPainter, rect: QRectF, spec: dict, map_point) -> None:
        left = float(spec["barrier_left"])
        right = float(spec["barrier_right"])
        x_min = float(spec["x_min"])
        x_max = float(spec["x_max"])
        y_min = float(spec["y_min"])
        y_max = float(spec["y_max"])
        y_span = y_max - y_min

        barrier_left = map_point(left, y_max).x()
        barrier_right = map_point(right, y_max).x()
        barrier_rect = QRectF(barrier_left, rect.top(), barrier_right - barrier_left, rect.height())
        painter.setPen(QPen(QColor(255, 210, 50), 2.5, Qt.PenStyle.DashLine))
        painter.setBrush(QColor(255, 190, 35, 42))
        painter.drawRect(barrier_rect)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        def draw_arrow(x0: float, x1: float, y: float, color: QColor) -> None:
            start = map_point(x0, y)
            end = map_point(x1, y)
            painter.setPen(QPen(color, 2.5))
            painter.drawLine(start, end)
            direction = 1.0 if end.x() >= start.x() else -1.0
            painter.drawLine(end, QPointF(end.x() - direction * 10, end.y() - 6))
            painter.drawLine(end, QPointF(end.x() - direction * 10, end.y() + 6))

        def text_box(text: str, x: float, y: float, color: QColor, width: float = 118.0) -> None:
            point = map_point(x, y)
            painter.setFont(QFont("Arial", 9, QFont.Weight.Bold))
            painter.setPen(color)
            painter.fillRect(QRectF(point.x(), point.y() - 18, width, 20), QColor(0, 0, 0, 155))
            painter.drawText(QPointF(point.x() + 5, point.y() - 4), text)

        left_span = max(left - x_min, 0.2)
        right_span = max(x_max - right, 0.2)
        incident_y = 0.23 * y_span
        reflected_y = -0.23 * y_span
        transmitted_y = 0.0
        draw_arrow(x_min + 0.10 * left_span, left - 0.12 * left_span, incident_y, QColor(0, 235, 255))
        draw_arrow(left - 0.12 * left_span, x_min + 0.10 * left_span, reflected_y, QColor(255, 95, 95))
        draw_arrow(right + 0.10 * right_span, x_max - 0.10 * right_span, transmitted_y, QColor(110, 255, 125))

        text_box("incident", x_min + 0.12 * left_span, incident_y + 0.08 * y_span, QColor(0, 235, 255))
        text_box("reflected", x_min + 0.12 * left_span, reflected_y - 0.06 * y_span, QColor(255, 95, 95))
        text_box("transmitted", right + 0.12 * right_span, transmitted_y + 0.08 * y_span, QColor(110, 255, 125))
        if spec.get("overlay_kind") == "potential_barrier":
            text_box(
                f"barrier  V={float(spec['potential_barrier']):.3g}",
                left + 0.08 * (right - left),
                0.38 * y_span,
                QColor(255, 220, 80),
                width=148.0,
            )
            text_box(
                f"V={float(spec['potential_left']):.3g}",
                x_min + 0.03 * (x_max - x_min),
                0.43 * y_span,
                QColor(220, 220, 220),
                width=78.0,
            )
            text_box(
                f"V={float(spec['potential_right']):.3g}",
                right + 0.03 * (x_max - right),
                0.43 * y_span,
                QColor(220, 220, 220),
                width=78.0,
            )
            text_box(
                f"E={float(spec['energy']):.3g}",
                left + 0.08 * (right - left),
                -0.42 * y_span,
                QColor(230, 245, 255),
                width=78.0,
            )
        else:
            text_box(
                f"slab  n={float(spec['n_barrier']):.3g}",
                left + 0.08 * (right - left),
                0.38 * y_span,
                QColor(255, 220, 80),
                width=132.0,
            )
            text_box(
                f"n={float(spec['n_left']):.3g}",
                x_min + 0.03 * (x_max - x_min),
                0.43 * y_span,
                QColor(220, 220, 220),
                width=70.0,
            )
            text_box(
                f"n={float(spec['n_right']):.3g}",
                right + 0.03 * (x_max - right),
                0.43 * y_span,
                QColor(220, 220, 220),
                width=70.0,
            )

        painter.setFont(QFont("Arial", 9, QFont.Weight.Bold))
        painter.setPen(QColor(255, 255, 255))
        metrics = (
            f"R={float(spec['R']):.4f}   T={float(spec['T']):.4f}   "
            f"|1-R-T|={float(spec['energy_balance_error']):.2e}"
        )
        painter.fillRect(QRectF(rect.left() + 10, rect.bottom() - 28, min(360.0, rect.width() - 20), 21), QColor(0, 0, 0, 165))
        painter.drawText(QPointF(rect.left() + 16, rect.bottom() - 13), metrics)

    @staticmethod
    def _draw_vdp_overlay(painter: QPainter, rect: QRectF, spec: dict, map_point) -> None:
        x_min = float(spec["x_min"])
        x_max = float(spec["x_max"])
        y_min = float(spec["y_min"])
        y_max = float(spec["y_max"])
        centers = spec["contact_centers"]
        radius = float(spec["contact_radius"])

        film = QRectF(
            map_point(x_min, y_max).x(),
            map_point(x_min, y_max).y(),
            rect.width(),
            rect.height(),
        )
        painter.setPen(QPen(QColor(235, 235, 235), 2.0))
        painter.setBrush(QColor(255, 255, 255, 12))
        painter.drawRect(film)
        painter.setBrush(Qt.BrushStyle.NoBrush)

        def center_point(name: str) -> QPointF:
            x, y = centers[name]
            return map_point(float(x), float(y))

        def text_box(text: str, point: QPointF, color: QColor, width: float = 94.0) -> None:
            painter.setFont(QFont("Arial", 9, QFont.Weight.Bold))
            painter.setPen(color)
            painter.fillRect(QRectF(point.x() + 6, point.y() - 18, width, 20), QColor(0, 0, 0, 155))
            painter.drawText(QPointF(point.x() + 11, point.y() - 4), text)

        def draw_arrow(start: QPointF, end: QPointF, color: QColor, dashed: bool = False) -> None:
            style = Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine
            painter.setPen(QPen(color, 2.5, style))
            painter.drawLine(start, end)
            dx = end.x() - start.x()
            dy = end.y() - start.y()
            length = max((dx * dx + dy * dy) ** 0.5, 1e-9)
            ux = dx / length
            uy = dy / length
            left = QPointF(end.x() - 10 * ux - 6 * uy, end.y() - 10 * uy + 6 * ux)
            right = QPointF(end.x() - 10 * ux + 6 * uy, end.y() - 10 * uy - 6 * ux)
            painter.drawLine(end, left)
            painter.drawLine(end, right)

        contact_radius_px = max(
            7.0,
            radius / (x_max - x_min + 1e-12) * rect.width(),
        )
        current_pos = str(spec["current_positive"])
        current_neg = str(spec["current_negative"])
        voltage_pos = str(spec["voltage_positive"])
        voltage_neg = str(spec["voltage_negative"])

        draw_arrow(center_point(current_pos), center_point(current_neg), QColor(0, 230, 255))
        draw_arrow(center_point(voltage_neg), center_point(voltage_pos), QColor(255, 220, 70), dashed=True)

        for name, color in (
            ("C1", QColor(255, 255, 255)),
            ("C2", QColor(255, 255, 255)),
            ("C3", QColor(255, 255, 255)),
            ("C4", QColor(255, 255, 255)),
        ):
            point = center_point(name)
            fill = QColor(255, 255, 255, 210)
            if name == current_pos:
                fill = QColor(0, 230, 255, 230)
            elif name == current_neg:
                fill = QColor(255, 90, 90, 230)
            elif name == voltage_pos:
                fill = QColor(255, 220, 70, 230)
            elif name == voltage_neg:
                fill = QColor(170, 125, 255, 230)
            painter.setPen(QPen(color, 2.0))
            painter.setBrush(fill)
            painter.drawEllipse(point, contact_radius_px, contact_radius_px)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            text_box(name, point, color, width=38.0)

        text_box(
            f"I: {current_pos}->{current_neg}",
            QPointF(rect.left() + 12, rect.top() + 52),
            QColor(0, 230, 255),
            width=112.0,
        )
        text_box(
            f"V+: {voltage_pos}  V-: {voltage_neg}",
            QPointF(rect.left() + 132, rect.top() + 52),
            QColor(255, 220, 70),
            width=132.0,
        )

        painter.setFont(QFont("Arial", 9, QFont.Weight.Bold))
        painter.setPen(QColor(255, 255, 255))
        metrics = (
            f"Rs={float(spec['sheet_resistance_extracted']):.5g} ohm/sq   "
            f"RA={float(spec['resistance_a']):.5g}   RB={float(spec['resistance_b']):.5g}   "
            f"rec={100.0 * float(spec.get('resistivity_recovery_error', spec['finite_contact_error'])):.3g}%   "
            f"sym={100.0 * float(spec.get('resistance_symmetry_error', 0.0)):.3g}%   "
            f"fc={float(spec.get('finite_contact_correction_factor', 1.0)):.3g}"
        )
        painter.fillRect(QRectF(rect.left() + 10, rect.bottom() - 52, min(520.0, rect.width() - 20), 21), QColor(0, 0, 0, 165))
        painter.drawText(QPointF(rect.left() + 16, rect.bottom() - 37), metrics)
        check = "OK" if bool(spec.get("vdp_validation_pass", False)) else "WARN"
        hall = (
            f"case {int(spec['lead_case'])}   "
            f"check={check}   "
            f"Rh={float(spec['hall_coefficient_extracted']):.3e} m^3/C   "
            f"B={float(spec['magnetic_field']):.3g} T   "
            f"resid={float(spec['vdp_residual']):.1e}"
        )
        painter.fillRect(QRectF(rect.left() + 10, rect.bottom() - 28, min(520.0, rect.width() - 20), 21), QColor(0, 0, 0, 165))
        painter.drawText(QPointF(rect.left() + 16, rect.bottom() - 13), hall)

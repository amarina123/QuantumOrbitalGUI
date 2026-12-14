"""Mach-Zehnder network and output phase-space diagnostics."""

from __future__ import annotations

from html import escape

import numpy as np
import pyqtgraph as pg
import pyqtgraph.opengl as gl
from matplotlib.colors import hsv_to_rgb
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QVector3D
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QProgressBar,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QSpinBox,
    QVBoxLayout,
    QSizePolicy,
    QWidget,
)

from cavity_pr_opt.benchmarks import (
    PHASE_SHIFTERS_PER_MZI,
    apply_passive_gaussian_transfer,
    create_addressable_mesh_program,
    decompose_unitary,
    finite_energy_gkp_wigner,
    fock_mixture_wigner,
    format_complex_matrix,
    gbs_adjacency_matrix,
    gaussian_detector_channel,
    gaussian_probability_report,
    gaussian_wigner,
    global_phase_aligned_unitary_residual,
    graph_preset,
    load_unitary_pool,
    output_wigner,
    parse_complex_matrix,
    run_unitary_mode_regression,
    save_unitary_audit_report,
    source_state_comparison_rows,
    source_state_spec,
    target_realized_probability_rows,
    validate_unitary_pool,
)
from visualization.waveform_widget import WaveformWidget


def _source_packet_label(source_state: str) -> str:
    return {
        "single_excitation": "single-photon probability packet",
        "hybrid_qd_reduced": "reduced hybrid-QD photon packet",
        "coherent": "coherent-state wave packet",
        "squeezed_gaussian": "squeezed-vacuum mode envelope",
        "amplitude_squeezed_array": "multimode squeezed wave packet",
        "heralded_gkp": "heralded GKP packet train",
    }.get(str(source_state), "quantum optical wave packet")


def _physical_mesh_report(result) -> dict[str, object]:
    if result is None:
        return {}
    return (
        result.addressable_mesh_report
        or result.integrated_directional_mesh_report
        or {}
    )


class _SamplingHistogram(QWidget):
    """Compact RHS summary of sampled PNR outcomes and CLT uncertainty."""

    def __init__(self):
        super().__init__()
        self.result = None
        self.histogram_mode = "pnr"
        self.setMinimumWidth(118)
        self.setMaximumWidth(190)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        self.setToolTip(
            "Photon-number-resolving output bins. Error estimates use the sample "
            "variance divided by the number of shots."
        )

    def mousePressEvent(self, event) -> None:
        if event.position().y() <= 22.0:
            tab_index = min(2, max(0, int(3.0 * event.position().x() / max(self.width(), 1))))
            requested_mode = ("pnr", "click", "mesh")[tab_index]
            has_mesh = bool(_physical_mesh_report(self.result))
            has_clicks = bool(
                self.result is not None
                and (self.result.output_sampling_report or {}).get("threshold_probabilities")
            )
            if requested_mode == "mesh" and not has_mesh:
                requested_mode = "pnr"
            if requested_mode == "click" and not has_clicks:
                requested_mode = "pnr"
            self.histogram_mode = requested_mode
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def set_result(self, result) -> None:
        self.result = result
        if self.histogram_mode == "mesh" and not _physical_mesh_report(result):
            self.histogram_mode = "pnr"
        report = result.output_sampling_report or {}
        if self.histogram_mode == "click" and not report.get("threshold_probabilities"):
            self.histogram_mode = "pnr"
        self.setToolTip(
            f"{report.get('photon_number_model', 'PNR output sampling')}\n"
            f"Threshold: {report.get('threshold_status', 'not available')}\n"
            f"{report.get('phase_treatment', '')}\n"
            f"{report.get('feedforward_ready_record', '')}\n"
            "PNR port bars are absolute P(n_j>0) from the retained hafnian mass; "
            "the omitted cutoff mass is not redistributed."
        )
        self.update()

    @staticmethod
    def _mode_label(mode: str) -> str:
        return {
            "fixed_mode": "fixed mode",
            "simultaneous_modes": "simultaneous modes",
            "random_eigenmode": "random eigenmode",
            "random_relative_phase": "random phases",
        }.get(mode, mode.replace("_", " "))

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#091116"))
        painter.setPen(QPen(QColor("#263942"), 1.0))
        painter.drawRect(self.rect().adjusted(0, 0, -1, -1))
        if self.result is None:
            painter.setPen(QColor("#9db3bf"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No samples")
            painter.end()
            return

        report = self.result.output_sampling_report or {}
        shots = int(report.get("shots", 0))
        addressable = _physical_mesh_report(self.result)
        tab_width = (self.width() - 8.0) / 3.0
        has_clicks = bool(report.get("threshold_probabilities"))
        for index, (mode, label) in enumerate(
            (("pnr", "PNR"), ("click", "Click"), ("mesh", "Mesh"))
        ):
            active = self.histogram_mode == mode
            painter.setPen(QPen(QColor("#4b6875"), 1.0))
            painter.setBrush(QColor("#1d3944" if active else "#101b20"))
            rect = QRectF(4.0 + index * tab_width, 3.0, tab_width, 18.0)
            painter.drawRect(rect)
            painter.setFont(QFont("Arial", 7, QFont.Weight.Bold))
            available = mode == "pnr" or (mode == "click" and has_clicks) or (
                mode == "mesh" and bool(addressable)
            )
            painter.setPen(QColor("#edf7fb" if active else "#8fa6b3" if available else "#43545c"))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)

        if self.histogram_mode == "mesh" and addressable:
            self._paint_mesh_values(painter, addressable)
            painter.end()
            return
        click_view = self.histogram_mode == "click" and has_clicks
        if not click_view:
            self._paint_pnr_channels(painter, report, shots)
            painter.end()
            return
        painter.setFont(QFont("Arial", 8, QFont.Weight.Bold))
        painter.setPen(QColor("#edf7fb"))
        painter.drawText(
            QPointF(8.0, 38.0),
            "TORONTONIAN CLICKS",
        )
        painter.setFont(QFont("Arial", 7))
        painter.setPen(QColor("#9db3bf"))
        painter.drawText(
            QRectF(8.0, 43.0, self.width() - 16.0, 30.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
            (
                (
                    f"exact torontonian distribution\nsum={report.get('threshold_probability_sum', 0.0):.6f}"
                    if report.get("threshold_exact", False)
                    else (
                        "captured-PNR click lower bound\n"
                        f"resolved={report.get('threshold_probability_sum', 0.0):.6f}"
                    )
                )
                if click_view
                else f"{self._mode_label(str(report.get('sampling_mode', '')))}\nN={shots}, seed={report.get('seed', 0)}"
            ),
        )

        probability_key = "threshold_probabilities"
        all_probabilities = list((report.get(probability_key) or {}).items())
        chart_top = 81.0
        footer_height = 50.0
        chart_height = max(24.0, self.height() - chart_top - footer_height)
        visible_rows = min(6, max(2, int(chart_height // 18.0)))
        probabilities = all_probabilities[:visible_rows]
        row_height = chart_height / max(len(probabilities), 1)
        bar_left = min(58.0, 0.42 * self.width())
        bar_width = max(20.0, self.width() - bar_left - 9.0)
        palette = ("#ffca64", "#70d6ff", "#ff7185", "#72e0a8", "#c9b8ff", "#d7e4ea")
        painter.setFont(QFont("Arial", 6 if self.height() < 210 else 7))
        for index, (occupation, probability) in enumerate(probabilities):
            y = chart_top + index * row_height
            label = "c[" + ",".join(
                str(value) for value in occupation
            ) + "]"
            painter.setPen(QColor("#dce8ef"))
            painter.drawText(
                QRectF(6.0, y, bar_left - 8.0, row_height),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                label,
            )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#15242b"))
            painter.drawRect(QRectF(bar_left, y + 0.18 * row_height, bar_width, 0.62 * row_height))
            painter.setBrush(QColor(palette[index % len(palette)]))
            painter.drawRect(
                QRectF(
                    bar_left,
                    y + 0.18 * row_height,
                    bar_width * float(np.clip(probability, 0.0, 1.0)),
                    0.62 * row_height,
                )
            )
            painter.setPen(QColor("#edf7fb"))
            painter.drawText(
                QRectF(bar_left + 2.0, y, bar_width - 3.0, row_height),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{probability:.3f}",
            )

        footer_y = self.height() - footer_height + 4.0
        painter.setPen(QPen(QColor("#31464f"), 1.0))
        painter.drawLine(QPointF(6.0, footer_y - 4.0), QPointF(self.width() - 6.0, footer_y - 4.0))
        painter.setFont(QFont("Arial", 6 if self.height() < 210 else 7, QFont.Weight.Bold))
        painter.setPen(QColor("#72e0a8"))
        painter.drawText(
            QPointF(7.0, footer_y + 8.0),
            "Detector channels",
        )
        painter.setFont(QFont("Arial", 6 if self.height() < 210 else 7))
        painter.setPen(QColor("#dce8ef"))
        channel = report.get("distinguishability_channel", {})
        loss = report.get("loss_channel", {})
        lines = [
            f"eta={float(loss.get('detector_efficiency', 1.0)):.3f}",
            f"overlap={float(channel.get('photon_indistinguishability', 1.0)):.3f}",
            (
                "all click patterns exact"
                if report.get("threshold_exact", False)
                else "lower bound; unresolved tail retained"
            ),
        ]
        painter.drawText(
            QRectF(7.0, footer_y + 12.0, self.width() - 13.0, footer_height - 14.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
            "\n".join(lines),
        )
        painter.end()

    def _pnr_channel_rows(self, report: dict[str, object]) -> tuple[dict[str, float | int], ...]:
        """Aggregate whole-pattern PNR probabilities into one row per output rail."""

        mode_count = int(self.result.transfer_matrix.shape[0]) if self.result is not None else 0
        sampled_means = np.asarray(report.get("port_mean_counts", ()), dtype=float)
        expected_means = np.asarray(report.get("expected_port_mean_counts", ()), dtype=float)
        errors = np.asarray(report.get("port_standard_errors", ()), dtype=float)
        exact_patterns = report.get("exact_pnr_probabilities", {}) or {}
        exact_total = float(sum(float(value) for value in exact_patterns.values()))
        exact_means = np.zeros(mode_count, dtype=float)
        nonvacuum = np.zeros(mode_count, dtype=float)
        if exact_total > 1e-15:
            for occupation, probability in exact_patterns.items():
                pattern = tuple(int(value) for value in occupation)
                weight = float(probability)
                for port in range(min(mode_count, len(pattern))):
                    exact_means[port] += pattern[port] * weight
                    if pattern[port] > 0:
                        nonvacuum[port] += weight
        else:
            sampled_patterns = report.get("occupation_probabilities", {}) or {}
            for occupation, probability in sampled_patterns.items():
                pattern = tuple(int(value) for value in occupation)
                weight = float(probability)
                for port in range(min(mode_count, len(pattern))):
                    if pattern[port] > 0:
                        nonvacuum[port] += weight

        def value_at(values: np.ndarray, port: int, fallback: float = 0.0) -> float:
            return float(values[port]) if port < values.size else float(fallback)

        rows = []
        for port in range(mode_count):
            expected = (
                float(exact_means[port])
                if exact_total > 1e-15
                else value_at(expected_means, port, value_at(sampled_means, port))
            )
            rows.append(
                {
                    "port": port + 1,
                    "exact_mean": expected,
                    "sampled_mean": value_at(sampled_means, port, expected),
                    "standard_error": value_at(errors, port),
                    "nonvacuum_probability": float(
                        np.clip(nonvacuum[port], 0.0, 1.0)
                    ),
                    "probability_is_absolute_hafnian": bool(exact_total > 1e-15),
                }
            )
        return tuple(rows)

    def _paint_pnr_channels(
        self,
        painter: QPainter,
        report: dict[str, object],
        shots: int,
    ) -> None:
        rows = self._pnr_channel_rows(report)
        model = str(report.get("photon_number_model", "")).lower()
        painter.setFont(QFont("Arial", 8, QFont.Weight.Bold))
        painter.setPen(QColor("#edf7fb"))
        painter.drawText(
            QPointF(8.0, 38.0),
            "HAFNIAN PNR / QD PORTS" if "hafnian" in model else "PNR / QD PORTS",
        )
        painter.setFont(QFont("Arial", 7))
        painter.setPen(QColor("#9db3bf"))
        painter.drawText(
            QRectF(8.0, 43.0, self.width() - 16.0, 30.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
            f"absolute P(n_j>0), fixed 0-1 scale\nN={shots}, ports={len(rows)}",
        )

        chart_top = 76.0
        footer_height = 58.0
        chart_height = max(28.0, self.height() - chart_top - footer_height)
        row_height = chart_height / max(len(rows), 1)
        label_width = min(42.0, 0.29 * self.width())
        bar_left = label_width + 6.0
        bar_width = max(22.0, self.width() - bar_left - 7.0)
        palette = ("#ffca64", "#70d6ff", "#ff7185", "#72e0a8", "#c9b8ff", "#d7e4ea")
        font_size = 5 if len(rows) > 12 else 6 if len(rows) > 8 else 7
        painter.setFont(QFont("Arial", font_size))
        for index, row in enumerate(rows):
            y = chart_top + index * row_height
            painter.setPen(QColor("#dce8ef"))
            painter.drawText(
                QRectF(4.0, y, label_width, row_height),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"QD{row['port']}/P{row['port']}",
            )
            bar_y = y + max(1.0, 0.19 * row_height)
            bar_height = max(2.0, 0.60 * row_height)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#15242b"))
            painter.drawRect(QRectF(bar_left, bar_y, bar_width, bar_height))
            painter.setBrush(QColor(palette[index % len(palette)]))
            painter.drawRect(
                QRectF(
                    bar_left,
                    bar_y,
                    bar_width * float(row["nonvacuum_probability"]),
                    bar_height,
                )
            )
            painter.setPen(QColor("#edf7fb"))
            painter.drawText(
                QRectF(bar_left + 2.0, y, bar_width - 3.0, row_height),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"p={float(row['nonvacuum_probability']):.3f}",
            )

        event_probabilities = report.get("exact_pnr_probabilities", {}) or {}
        event_kind = "absolute"
        if not event_probabilities:
            event_probabilities = report.get("occupation_probabilities", {}) or {}
            event_kind = "sampled"
        top_event = max(
            event_probabilities.items(),
            key=lambda item: float(item[1]),
            default=((), 0.0),
        )
        occupation, probability = top_event
        occupation_text = "|" + ",".join(str(value) for value in occupation) + ">"
        if len(occupation_text) > 24:
            occupation_text = occupation_text[:21] + "..."
        captured = float(report.get("pnr_captured_probability", 0.0))
        omitted = float(report.get("pnr_omitted_probability", 0.0))
        captured_shots = int(report.get("captured_shots", shots))
        omitted_shots = int(report.get("omitted_outcome_count", max(0, shots - captured_shots)))
        footer_y = self.height() - footer_height + 4.0
        painter.setPen(QPen(QColor("#31464f"), 1.0))
        painter.drawLine(QPointF(6.0, footer_y - 4.0), QPointF(self.width() - 6.0, footer_y - 4.0))
        painter.setFont(QFont("Arial", 6, QFont.Weight.Bold))
        painter.setPen(QColor("#72e0a8"))
        painter.drawText(QPointF(7.0, footer_y + 8.0), "Full PNR event record")
        painter.setFont(QFont("Arial", 6))
        painter.setPen(QColor("#dce8ef"))
        painter.drawText(
            QRectF(7.0, footer_y + 12.0, self.width() - 13.0, footer_height - 14.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
            f"top {occupation_text}  p={float(probability):.3f} ({event_kind})\n"
            f"mass captured={captured:.4f}, omitted={omitted:.4f}\n"
            f"shots captured={captured_shots}, omitted={omitted_shots}; bars absolute",
        )

    def _paint_mesh_values(self, painter: QPainter, report: dict[str, object]) -> None:
        integrated = bool(report.get("genuine_n_rail", False))
        painter.setFont(QFont("Arial", 8, QFont.Weight.Bold))
        painter.setPen(QColor("#edf7fb"))
        painter.drawText(
            QPointF(8.0, 38.0),
            "INTEGRATED DC MESH" if integrated else "ADDRESSED MESH",
        )
        painter.setFont(QFont("Arial", 7))
        painter.setPen(QColor("#9db3bf"))
        painter.drawText(
            QRectF(8.0, 43.0, self.width() - 16.0, 32.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
            (
                f"{report.get('num_modes', 0)} rails, {report.get('layer_count', 0)} layers\n"
                f"{report.get('directional_coupler_count', 0)} calibrated couplers"
                if integrated
                else f"{str(report.get('addressing', '')).replace('_', ' ')}\n"
                f"rank={report.get('reachable_rank', 0)}/{report.get('required_su_rank', 0)}"
            ),
        )
        all_rows = list(report.get("settings", ()))
        chart_top = 76.0
        footer_height = 62.0
        chart_height = max(24.0, self.height() - chart_top - footer_height)
        visible_rows = min(6, max(2, int(chart_height // 18.0)))
        rows = all_rows[:visible_rows]
        row_height = chart_height / max(len(rows), 1)
        limit = max(float(report.get("phase_limit", np.pi)), 1e-15)
        painter.setFont(QFont("Arial", 6))
        for index, row in enumerate(rows):
            y = chart_top + index * row_height
            theta = float(row["theta"])
            phase = float(row["phi"])
            painter.setPen(QColor("#dce8ef"))
            left = 5.0
            width = max(18.0, self.width() - 10.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#15242b"))
            painter.drawRect(QRectF(left, y + 0.55 * row_height, width, 0.15 * row_height))
            painter.drawRect(QRectF(left, y + 0.76 * row_height, width, 0.15 * row_height))
            painter.setBrush(QColor("#ffca64"))
            painter.drawRect(
                QRectF(left, y + 0.55 * row_height, width * np.clip(abs(theta) / np.pi, 0.0, 1.0), 0.15 * row_height)
            )
            painter.setBrush(QColor("#70d6ff"))
            painter.drawRect(
                QRectF(left, y + 0.76 * row_height, width * np.clip(abs(phase) / limit, 0.0, 1.0), 0.15 * row_height)
            )
            painter.setPen(QColor("#edf7fb"))
            painter.drawText(
                QRectF(left + 2.0, y, width - 3.0, 0.52 * row_height),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                f"C{row['cell']}  t={theta:.2f}  p={phase:+.2f}  "
                f"T={float(row.get('power_transmission', 1.0)):.2f}",
            )
        footer_y = self.height() - footer_height + 4.0
        painter.setPen(QPen(QColor("#31464f"), 1.0))
        painter.drawLine(QPointF(6.0, footer_y - 4.0), QPointF(self.width() - 6.0, footer_y - 4.0))
        painter.setFont(QFont("Arial", 6, QFont.Weight.Bold))
        painter.setPen(QColor("#72e0a8"))
        painter.drawText(QPointF(7.0, footer_y + 8.0), "Branch diagnostics")
        painter.setFont(QFont("Arial", 6))
        painter.setPen(QColor("#dce8ef"))
        worst_maxwell = max(
            (float(row.get("maxwell_residual", 0.0)) for row in all_rows),
            default=0.0,
        )
        worst_boundary = max(
            (float(row.get("boundary_residual", 0.0)) for row in all_rows),
            default=0.0,
        )
        minimum_transmission = min(
            (float(row.get("power_transmission", 1.0)) for row in all_rows),
            default=1.0,
        )
        mesh_footer = (
            f"unitarity={float(report.get('ideal_unitarity_residual', report.get('unitarity_residual', 0.0))):.1e}  "
            + (
                f"Qlim={float(report.get('limiting_cell_q', 0.0)):.2g}\n"
                if integrated
                else f"controls={report.get('independent_control_count', 0)}\n"
            )
            + f"max R_M={worst_maxwell:.2g}  R_B={worst_boundary:.2g}  Tmin={minimum_transmission:.3f}\n"
            + (
                "fixed physical lattice  "
                if integrated
                else f"FF mean={float(report.get('feedback_phase_mean', 0.0)):+.3f}  "
            )
            + f"shown={len(rows)}/{len(all_rows)}"
        )
        painter.drawText(
            QRectF(7.0, footer_y + 12.0, self.width() - 13.0, footer_height - 14.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop,
            mesh_footer,
        )


class _InterferometerDiagram(QWidget):
    def __init__(self):
        super().__init__()
        self.result = None
        self.quantum_display_mode = "Probability amplitude"
        self.phase_offset = 0.0
        self.display_mode = "Probability amplitude"
        self.setMinimumHeight(360)

    def set_display_mode(self, mode: str) -> None:
        self.display_mode = str(mode)
        self.update()

    def set_result(self, result, phase_offset: float) -> None:
        self.result = result
        self.phase_offset = float(phase_offset)
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#05080b"))
        if self.result is None:
            painter.setPen(QColor("#dce8ef"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "No interferometer result")
            painter.end()
            return

        result = self.result
        width = float(self.width())
        height = float(self.height())
        compact_diagram = height < 180.0

        def point(x: float, y: float) -> QPointF:
            return QPointF(x * width, y * height)

        painter.setFont(QFont("Arial", 8 if compact_diagram else 11, QFont.Weight.Bold))
        painter.setPen(QColor("#edf7fb"))
        packet_label = _source_packet_label(result.params.source_state)
        if result.params.circuit_kind == "addressable_mesh":
            heading = f"{packet_label} -> calibrated addressable mesh"
            subheading = (
                "Programmed cell matrices share one N-rail field with per-cell geometry, "
                "loss, Maxwell, boundary, and Q diagnostics"
            )
        elif result.params.circuit_kind == "multimode_identity":
            heading = f"{packet_label} -> multimode mesh interferometer"
            subheading = "Phase-coherent mode amplitudes mix through staggered 50/50 cells and phase shifters"
        elif result.params.circuit_kind == "integrated_directional_coupler":
            heading = (
                f"{packet_label} -> calibrated {result.output_amplitudes.size}-rail "
                "directional-coupler lattice"
            )
            subheading = (
                "Every QD rail remains in the same physical transfer; pairwise couplers "
                "carry geometry, loss, Maxwell, boundary, and Q calibration"
            )
        else:
            heading = f"{packet_label} -> two-input/two-output Mach-Zehnder"
            subheading = (
                "Top and bottom rails are transformed by U_eff "
                "(unitary for the lossless configuration)"
            )
        painter.drawText(
            point(0.025, 0.10 if compact_diagram else 0.055),
            heading,
        )
        if not compact_diagram:
            painter.setFont(QFont("Arial", 8))
            painter.setPen(QColor("#9db3bf"))
            painter.drawText(
                point(0.025, 0.085),
                f"{subheading} | view: {self.display_mode}",
            )
        number_statistics = result.input_photon_statistics or {}
        if number_statistics.get("applicable") and not compact_diagram:
            emitted = tuple(number_statistics.get("source_probabilities", ()))
            entering = tuple(number_statistics.get("mzi_input_probabilities", ()))
            painter.setFont(QFont("Arial", 7, QFont.Weight.Bold))
            painter.setPen(QColor("#72e0a8"))
            painter.drawText(
                point(0.025, 0.115),
                (
                    f"Psrc(0,1,2)=({emitted[0]:.3f}, {emitted[1]:.3f}, {emitted[2]:.3f})  ->  "
                    f"Pin=({entering[0]:.3f}, {entering[1]:.3f}, {entering[2]:.3f}), "
                    f"<n>in={float(number_statistics.get('mzi_input_mean_photons', 0.0)):.3f}, "
                    f"g2(0)={float(number_statistics.get('mzi_input_g2_zero', 0.0)):.3f}"
                ),
            )
            contract = getattr(result, "source_contract", None)
            if contract is not None:
                painter.setPen(QColor("#f4c86a"))
                painter.drawText(
                    point(0.025, 0.14),
                    (
                        f"MZI source contract ready | linewidth={contract.linewidth_mev:.4g} meV "
                        f"({contract.linewidth_ghz:.3g} GHz), lifetime={contract.lifetime_ns:.3g} ns, "
                        f"source g2(0)={contract.g2_zero:.3f}"
                    ),
                )

        source_x = 0.075
        source_y = np.linspace(0.22, 0.80, result.params.num_sources)
        source_peak = float(np.max(np.abs(result.source_amplitudes))) + 1e-15
        for index, y_value in enumerate(source_y):
            center = point(source_x, float(y_value))
            if index + 1 < len(source_y):
                next_center = point(source_x, float(source_y[index + 1]))
                painter.setPen(QPen(QColor("#7d5cff"), 2.0, Qt.PenStyle.DashLine))
                painter.drawLine(center, next_center)
            amplitude = complex(result.source_amplitudes[index])
            color = self._phase_color(amplitude, source_peak, self.phase_offset)
            painter.setPen(QPen(QColor("#dce8ef"), 1.8))
            painter.setBrush(QColor(24, 43, 56, 230))
            painter.drawEllipse(center, 15.0, 15.0)
            painter.setBrush(color)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawEllipse(center, 5.0, 5.0)
            painter.setBrush(Qt.BrushStyle.NoBrush)

        if not compact_diagram:
            painter.setFont(QFont("Arial", 8, QFont.Weight.Bold))
            painter.setPen(QColor("#c9b8ff"))
            painter.drawText(point(0.015, 0.16), f"QD cavities: N={result.params.num_sources}")
        painter.setFont(QFont("Arial", 7))
        painter.setPen(QColor("#9db3bf"))
        sampling_report = result.output_sampling_report or {}
        representative_mode = int(
            sampling_report.get("representative_mode_index", result.params.source_mode_index)
        )
        if not compact_diagram:
            painter.drawText(
                point(0.015, 0.86),
                f"displayed realization m={representative_mode + 1}; J={result.params.source_coupling:.3f}",
            )

        if result.params.circuit_kind in {"multimode_identity", "addressable_mesh"} or (
            result.params.circuit_kind == "integrated_directional_coupler"
            and result.output_amplitudes.size > 2
        ):
            self._draw_multimode_identity(painter, point, source_y)
            painter.end()
            return

        input_upper = point(0.285, 0.36)
        input_lower = point(0.285, 0.66)
        for index, y_value in enumerate(source_y):
            source = point(source_x + 0.02, float(y_value))
            target = input_upper if index % 2 == 0 else input_lower
            path = QPainterPath(source)
            path.cubicTo(
                point(0.15, float(y_value)),
                point(0.20, target.y() / height),
                target,
            )
            painter.setPen(QPen(QColor(57, 91, 108, 150), 1.3))
            painter.drawPath(path)

        bs1_x = 0.36
        bs2_x = 0.74
        upper_y = 0.36
        lower_y = 0.66
        self._draw_wave_line(
            painter,
            input_upper,
            point(bs1_x - 0.02, upper_y),
            result.input_amplitudes[0],
            result.input_amplitudes,
            packet_interval=(0.00, 0.18),
        )
        self._draw_wave_line(
            painter,
            input_lower,
            point(bs1_x - 0.02, lower_y),
            result.input_amplitudes[1],
            result.input_amplitudes,
            packet_interval=(0.00, 0.18),
        )
        input_weight = np.abs(result.input_amplitudes[:2]) ** 2
        input_total = float(np.sum(input_weight)) + 1e-15
        input_weight = input_weight / input_total
        painter.setFont(QFont("Arial", 7, QFont.Weight.Bold))
        painter.setPen(QColor("#72e0a8"))
        if self.display_mode in {"Photon number / HOM", "Photon number / collapse"}:
            painter.drawText(point(0.265, upper_y - 0.035), "top input n=1")
            painter.drawText(point(0.265, lower_y - 0.035), "bottom input n=1")
        else:
            painter.drawText(point(0.265, upper_y - 0.035), f"top Pin={input_weight[0]:.3f}")
            painter.drawText(point(0.265, lower_y - 0.035), f"bottom Pin={input_weight[1]:.3f}")

        effective_reflectivities = result.circuit_field.metadata["effective_reflectivities"]
        self._draw_directional_coupler(
            painter,
            point(bs1_x, 0.51),
            "DC1",
            effective_reflectivities[0],
        )
        self._draw_wave_line(
            painter,
            point(bs1_x + 0.02, upper_y),
            point(0.55, upper_y),
            result.after_bs1[0],
            result.after_bs1,
            packet_interval=(0.20, 0.55),
        )
        self._draw_wave_line(
            painter,
            point(bs1_x + 0.02, lower_y),
            point(bs2_x - 0.02, lower_y),
            result.after_bs1[1],
            result.after_bs1,
            packet_interval=(0.20, 0.70),
        )

        phase_rect = QRectF(point(0.55, upper_y - 0.045), point(0.65, upper_y + 0.045))
        painter.setPen(QPen(QColor("#ffd447"), 2.0))
        painter.setBrush(QColor(255, 212, 71, 40))
        painter.drawRect(phase_rect)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setFont(QFont("Arial", 8, QFont.Weight.Bold))
        painter.setPen(QColor("#ffe47c"))
        painter.drawText(phase_rect, Qt.AlignmentFlag.AlignCenter, f"phase  {result.params.arm_phase:.3f} rad")

        first_hom = (
            (result.anti_classical_diagnostics or {})
            .get("two_photon", {})
            .get("first_coupler_hom")
        )
        if self.display_mode in {"Photon number / HOM", "Photon number / collapse"} and first_hom:
            first_probabilities = first_hom["output_probabilities"]
            painter.setFont(QFont("Arial", 8, QFont.Weight.Bold))
            painter.setPen(QColor("#ffca64"))
            painter.drawText(
                point(0.40, upper_y - 0.055),
                f"|2,0>  P={float(first_probabilities.get((2, 0), 0.0)):.3f}",
            )
            painter.drawText(
                point(0.40, lower_y + 0.075),
                f"|0,2>  P={float(first_probabilities.get((0, 2), 0.0)):.3f}",
            )
            painter.setPen(QColor("#ff7f8f"))
            painter.drawText(
                point(0.48, 0.525),
                f"|1,1>  P={float(first_probabilities.get((1, 1), 0.0)):.3g}",
            )
            painter.setPen(QColor("#edf7fb"))
            painter.drawText(point(0.43, 0.285), "COHERENT FOCK SUPERPOSITION")
            self._draw_photon_pair(
                painter,
                point(0.49, upper_y),
                QColor("#ffca64"),
                float(first_probabilities.get((2, 0), 0.0)),
            )
            self._draw_photon_pair(
                painter,
                point(0.49, lower_y),
                QColor("#70d6ff"),
                float(first_probabilities.get((0, 2), 0.0)),
            )

        self._draw_wave_line(
            painter,
            point(0.65, upper_y),
            point(bs2_x - 0.02, upper_y),
            result.after_phase[0],
            result.after_phase,
            packet_interval=(0.55, 0.70),
        )
        self._draw_directional_coupler(
            painter,
            point(bs2_x, 0.51),
            "DC2",
            effective_reflectivities[1],
        )

        output_upper_start = point(bs2_x + 0.02, upper_y)
        output_lower_start = point(bs2_x + 0.02, lower_y)
        output_upper_end = point(0.94, upper_y)
        output_lower_end = point(0.94, lower_y)
        two_photon = (result.anti_classical_diagnostics or {}).get("two_photon", {})
        two_probabilities = two_photon.get("quantum_probabilities", {})
        self._draw_wave_line(
            painter,
            output_upper_start,
            output_upper_end,
            result.output_amplitudes[0],
            result.output_amplitudes,
            packet_interval=(0.73, 1.00),
        )
        self._draw_wave_line(
            painter,
            output_lower_start,
            output_lower_end,
            result.output_amplitudes[1],
            result.output_amplitudes,
            packet_interval=(0.73, 1.00),
        )

        for port, endpoint in enumerate((output_upper_end, output_lower_end)):
            selected = port == result.params.selected_output_port
            painter.setPen(QPen(QColor("#ffcf5a" if selected else "#79d6ff"), 2.2))
            painter.setBrush(QColor(255, 207, 90, 45) if selected else QColor(65, 151, 192, 35))
            painter.drawEllipse(endpoint, 12.0, 12.0)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setFont(QFont("Arial", 8, QFont.Weight.Bold))
            output_fraction = result.port_probabilities[port] / (
                float(np.sum(result.port_probabilities)) + 1e-15
            )
            if port == 0:
                two_photon_mean = (
                    2.0 * float(two_probabilities.get((2, 0), 0.0))
                    + float(two_probabilities.get((1, 1), 0.0))
                )
            else:
                two_photon_mean = (
                    2.0 * float(two_probabilities.get((0, 2), 0.0))
                    + float(two_probabilities.get((1, 1), 0.0))
                )
            output_text = (
                f"{'top' if port == 0 else 'bottom'}  <n>={two_photon_mean:.3f}"
                if self.display_mode == "Photon intensity"
                else f"{'top' if port == 0 else 'bottom'}  P={output_fraction:.3f}"
            )
            painter.drawText(
                QPointF(endpoint.x() - 46.0, endpoint.y() - 19.0),
                output_text,
            )

        two_amplitudes = two_photon.get("quantum_amplitudes", {})
        if two_probabilities and not compact_diagram:
            painter.setFont(QFont("Arial", 7, QFont.Weight.Bold))
            painter.setPen(QColor("#ffca64"))
            painter.drawText(
                point(0.30, 0.865),
                (
                    "Two-photon |1,1> -> U_MZI: "
                    f"P20={float(two_probabilities.get((2, 0), 0.0)):.3f}, "
                    f"P11={float(two_probabilities.get((1, 1), 0.0)):.3f}, "
                    f"P02={float(two_probabilities.get((0, 2), 0.0)):.3f}; "
                    f"V_HOM={float(two_photon.get('hom_visibility', 0.0)):.3f}"
                ),
            )
            if self.display_mode == "Photon number / collapse":
                candidates = ((2, 0), (1, 1), (0, 2))
                preferred = result.params.selected_output_port
                bias = (1e-12, 0.0, -1e-12) if preferred == 0 else (-1e-12, 0.0, 1e-12)
                outcome = max(
                    candidates,
                    key=lambda state: float(two_probabilities.get(state, 0.0))
                    + bias[candidates.index(state)],
                )
                painter.setFont(QFont("Arial", 8, QFont.Weight.Bold))
                painter.setPen(QColor("#72e0a8"))
                painter.drawText(
                    point(0.77, 0.285),
                    f"PNR MEASUREMENT -> |{outcome[0]},{outcome[1]}>",
                )
                if outcome[0]:
                    self._draw_photon_pair(
                        painter,
                        point(0.84, upper_y),
                        QColor("#ffca64"),
                        1.0,
                        count=outcome[0],
                    )
                if outcome[1]:
                    self._draw_photon_pair(
                        painter,
                        point(0.84, lower_y),
                        QColor("#70d6ff"),
                        1.0,
                        count=outcome[1],
                    )
            def amplitude_text(value: complex) -> str:
                value = complex(value)
                return f"({value.real:+.2f}{value.imag:+.2f}i)"

            painter.setPen(QColor("#c9b8ff"))
            painter.drawText(
                point(0.30, 0.895),
                (
                    f"state = {amplitude_text(two_amplitudes.get((2, 0), 0.0j))}|2,0> "
                    f"+ {amplitude_text(two_amplitudes.get((1, 1), 0.0j))}|1,1> "
                    f"+ {amplitude_text(two_amplitudes.get((0, 2), 0.0j))}|0,2>; "
                    "balanced-coupler HOM reference has P11=0"
                ),
            )

        if not compact_diagram:
            painter.setFont(QFont("Arial", 8))
            painter.setPen(QColor("#9db3bf"))
            painter.drawText(
                point(0.30, 0.93),
                "Field colors animate harmonic phase; the arm-phase control changes the transfer matrix.",
            )
        painter.end()

    @staticmethod
    def _draw_photon_pair(
        painter: QPainter,
        center: QPointF,
        color: QColor,
        probability: float,
        *,
        count: int = 2,
    ) -> None:
        """Draw discrete PNR markers whose opacity carries branch probability."""

        painter.save()
        alpha = int(65 + 190 * np.clip(probability, 0.0, 1.0))
        color.setAlpha(alpha)
        painter.setPen(QPen(color, 1.5))
        painter.setBrush(QColor(color.red(), color.green(), color.blue(), max(35, alpha // 2)))
        offsets = (0.0,) if count == 1 else (-7.0, 7.0)
        for offset in offsets[:count]:
            painter.drawEllipse(QPointF(center.x() + offset, center.y()), 5.0, 5.0)
        painter.restore()

    def _draw_multimode_identity(self, painter: QPainter, point, source_y: np.ndarray) -> None:
        result = self.result
        channel_count = result.output_amplitudes.size
        channel_y = np.linspace(0.20, 0.82, channel_count)
        mesh_left = 0.29
        mesh_right = 0.79
        layer_count = self._mesh_layer_count(result)
        coupler_columns = (
            np.linspace(0.36, 0.72, layer_count) if layer_count > 0 else np.array([])
        )
        mzi_count = self._mesh_mzi_count(channel_count, layer_count)
        phase_shifter_count = PHASE_SHIFTERS_PER_MZI * mzi_count
        addressable = _physical_mesh_report(result)
        integrated = bool(addressable.get("genuine_n_rail", False))
        if addressable:
            mzi_count = int(addressable.get("cell_count", mzi_count))
            phase_shifter_count = int(
                addressable.get(
                    "phase_shifter_count",
                    PHASE_SHIFTERS_PER_MZI * mzi_count,
                )
            )

        mesh_rect = QRectF(point(mesh_left, 0.16), point(mesh_right, 0.86))
        painter.setPen(QPen(QColor("#63ddff"), 2.0))
        painter.setBrush(QColor(35, 149, 188, 22))
        painter.drawRoundedRect(mesh_rect, 6.0, 6.0)
        painter.setFont(QFont("Arial", 8, QFont.Weight.Bold))
        painter.setPen(QColor("#edf7fb"))
        painter.drawText(
            QRectF(point(mesh_left, 0.135), point(mesh_right, 0.17)),
            Qt.AlignmentFlag.AlignCenter,
            (
                f"{channel_count} x {channel_count} integrated directional-coupler lattice"
                if integrated
                else f"Addressable {str(addressable.get('layout_kind', 'clements')).title()} mesh"
                if addressable
                else "N x N mesh scaffold"
            ),
        )

        painter.setFont(QFont("Arial", 7))
        painter.setPen(QColor("#9db3bf"))
        painter.drawText(
            QRectF(point(mesh_left, 0.855), point(mesh_right, 0.895)),
            Qt.AlignmentFlag.AlignCenter,
            (
                f"{addressable.get('directional_coupler_count', 0)} MZIs = N(N-1)/2 | "
                f"{addressable.get('phase_shifter_count', 0)} phase shifters = 2N(N-1)"
                if integrated
                else f"rank {addressable.get('reachable_rank', 0)}/{addressable.get('required_su_rank', 0)} | "
                f"{addressable.get('addressing', '')} | {phase_shifter_count} phase shifters"
                if addressable
                else f"{mzi_count} MZIs = N(N-1)/2, {phase_shifter_count} phase shifters"
            ),
        )

        for port, y_value in enumerate(channel_y):
            source_index = min(port, len(source_y) - 1)
            input_start = point(0.10, float(source_y[source_index]))
            mesh_in = point(mesh_left, float(y_value))
            mesh_out = point(mesh_right, float(y_value))
            output_end = point(0.94, float(y_value))
            amplitude = result.output_amplitudes[port]
            self._draw_wave_line(
                painter,
                input_start,
                mesh_in,
                result.input_amplitudes[port],
                result.input_amplitudes,
                packet_interval=(0.00, 0.22),
            )
            self._draw_wave_line(
                painter,
                mesh_in,
                mesh_out,
                amplitude,
                result.output_amplitudes,
                packet_interval=(0.22, 0.82),
            )
            self._draw_wave_line(
                painter,
                mesh_out,
                output_end,
                amplitude,
                result.output_amplitudes,
                packet_interval=(0.82, 1.00),
            )
            selected = port == result.params.selected_output_port
            painter.setPen(QPen(QColor("#ffcf5a" if selected else "#79d6ff"), 2.0))
            painter.setBrush(QColor(255, 207, 90, 45) if selected else QColor(65, 151, 192, 35))
            painter.drawEllipse(output_end, 10.0, 10.0)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setFont(QFont("Arial", 7, QFont.Weight.Bold))
            painter.drawText(
                QPointF(output_end.x() - 58.0, output_end.y() - 15.0),
                f"port {port + 1}  P={result.port_probabilities[port]:.3f}",
            )

        for column_index, column in enumerate(coupler_columns):
            if addressable:
                layer_pairs = tuple(
                    int(row["modes"][0]) - 1
                    for row in addressable.get("settings", ())
                    if int(row["layer"]) == column_index + 1
                )
            else:
                layer_pairs = tuple(
                    range(column_index % 2, channel_count - 1, 2)
                )
            column_spacing = (
                float(coupler_columns[1] - coupler_columns[0])
                if len(coupler_columns) > 1
                else 0.12
            )
            phase_offset = min(0.045, max(0.031, 0.32 * column_spacing))
            phase_half_width = min(0.011, max(0.006, 0.08 * column_spacing))
            for upper_port in layer_pairs:
                upper_y = float(channel_y[upper_port])
                lower_y = float(channel_y[upper_port + 1])
                center_y = 0.5 * (upper_y + lower_y)
                cell = QRectF(
                    point(column - 0.027, center_y - 0.5 * (lower_y - upper_y) - 0.012),
                    point(column + 0.027, center_y + 0.5 * (lower_y - upper_y) + 0.012),
                )
                painter.setPen(QPen(QColor("#63ddff"), 1.6))
                painter.setBrush(QColor(35, 149, 188, 72))
                painter.drawRoundedRect(cell, 4.0, 4.0)
                path_a = QPainterPath(point(column - 0.021, upper_y))
                path_a.cubicTo(
                    point(column - 0.007, upper_y),
                    point(column + 0.007, lower_y),
                    point(column + 0.021, lower_y),
                )
                path_b = QPainterPath(point(column - 0.021, lower_y))
                path_b.cubicTo(
                    point(column - 0.007, lower_y),
                    point(column + 0.007, upper_y),
                    point(column + 0.021, upper_y),
                )
                painter.setPen(QPen(QColor("#a8ecff"), 1.3))
                painter.drawPath(path_a)
                painter.drawPath(path_b)
                phase_locations = tuple(
                    (side_column, rail_y)
                    for side_column in (column - phase_offset, column + phase_offset)
                    for rail_y in (upper_y, lower_y)
                )
                for side_column, rail_y in phase_locations:
                    phase_rect = QRectF(
                        point(side_column - phase_half_width, rail_y - 0.017),
                        point(side_column + phase_half_width, rail_y + 0.017),
                    )
                    painter.setPen(QPen(QColor("#ffd447"), 1.15))
                    painter.setBrush(QColor(255, 212, 71, 74))
                    painter.drawRoundedRect(phase_rect, 2.5, 2.5)
                    if layer_count <= 6:
                        painter.setPen(QColor("#ffe47c"))
                        painter.setFont(QFont("Arial", 5, QFont.Weight.Bold))
                        painter.drawText(phase_rect, Qt.AlignmentFlag.AlignCenter, "phi")
                if layer_count <= 8:
                    painter.setFont(QFont("Arial", 6, QFont.Weight.Bold))
                    painter.setPen(QColor("#edf7fb"))
                    cell_label = "50/50"
                    if addressable:
                        setting = next(
                            (
                                row
                                for row in addressable.get("settings", ())
                                if int(row["layer"]) == column_index + 1
                                and int(row["modes"][0]) == upper_port + 1
                            ),
                            None,
                        )
                        if setting is not None:
                            cell_label = (
                                f"R={float(setting.get('reflectivity', 0.0)):.2f}"
                                if integrated
                                else f"t={float(setting.get('theta_physical', setting['theta'])):.2f}"
                            )
                    painter.drawText(cell, Qt.AlignmentFlag.AlignCenter, cell_label)

        if self.height() >= 180:
            painter.setFont(QFont("Arial", 8))
            painter.setPen(QColor("#9db3bf"))
            painter.drawText(
                point(0.30, 0.91),
                (
                    "Each calibrated MZI carries two phase shifters before it and two after it."
                    if integrated
                    else "Ideal controls remain unitary; calibrated loss produces a passive physical transfer."
                    if addressable
                    else "Each active MZI carries two phase shifters before it and two after it."
                ),
            )

    @staticmethod
    def _mesh_layer_count(result) -> int:
        report = _physical_mesh_report(result)
        if int(report.get("layer_count", 0)) > 0:
            return int(report["layer_count"])
        requested = int(getattr(result.params, "mesh_coupler_layers", 0))
        if requested > 0:
            return requested
        channel_count = int(result.params.num_sources)
        if channel_count <= 1:
            return 0
        return channel_count

    @staticmethod
    def _mesh_mzi_count(channel_count: int, layer_count: int) -> int:
        total_pairs = 0
        for layer_index in range(layer_count):
            start_pair = layer_index % 2
            total_pairs += max(0, (channel_count - start_pair) // 2)
        return total_pairs

    @staticmethod
    def _mesh_phase_shifter_count(channel_count: int, layer_count: int) -> int:
        return PHASE_SHIFTERS_PER_MZI * _InterferometerDiagram._mesh_mzi_count(
            channel_count,
            layer_count,
        )

    def _draw_wave_line(
        self,
        painter: QPainter,
        start: QPointF,
        end: QPointF,
        amplitude: complex,
        stage_values: np.ndarray,
        packet_interval: tuple[float, float] = (0.0, 1.0),
    ) -> None:
        painter.setPen(QPen(QColor(40, 75, 91), 5.0))
        painter.drawLine(start, end)
        peak = float(np.max(np.abs(stage_values))) + 1e-15
        magnitude = float(abs(amplitude) / peak)
        packet_progress = self._packet_progress(self.phase_offset)
        packet_start, packet_stop = packet_interval
        if self.display_mode in {"Photon number / HOM", "Photon number / collapse"}:
            if packet_start <= packet_progress <= packet_stop:
                fraction = (packet_progress - packet_start) / max(packet_stop - packet_start, 1e-15)
                position = start + fraction * (end - start)
                color = QColor("#72e0a8")
                color.setAlpha(int(80 + 175 * magnitude))
                painter.setPen(QPen(color, 1.6))
                painter.setBrush(QColor(114, 224, 168, int(45 + 130 * magnitude)))
                painter.drawEllipse(position, 6.0, 6.0)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            return
        if self.display_mode == "Photon intensity":
            intensity_color = QColor(255, 202, 100, int(70 + 185 * magnitude))
            painter.setPen(QPen(intensity_color, 1.5 + 5.5 * magnitude))
            painter.drawLine(start, end)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            return
        samples = max(8, int(abs(end.x() - start.x()) / 13.0))
        packet_width = 0.055
        for index in range(samples + 1):
            fraction = index / max(samples, 1)
            position = start + fraction * (end - start)
            phase = np.angle(amplitude) + 7.0 * np.pi * fraction - self.phase_offset
            path_progress = packet_start + fraction * (packet_stop - packet_start)
            packet_weight = float(
                np.exp(-0.5 * ((path_progress - packet_progress) / packet_width) ** 2)
            )
            brightness = magnitude * (0.16 + 0.84 * packet_weight)
            color = QColor.fromHsvF(
                float((phase / (2.0 * np.pi)) % 1.0),
                0.88,
                0.20 + 0.80 * brightness,
                0.28 + 0.72 * packet_weight,
            )
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            radius = 1.5 + 1.2 * magnitude + 3.2 * magnitude * packet_weight
            painter.drawEllipse(position, radius, radius)
            if packet_weight > 0.72:
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(QColor(225, 250, 255, int(190 * packet_weight)), 1.2))
                painter.drawEllipse(position, radius + 2.2, radius + 2.2)
        painter.setBrush(Qt.BrushStyle.NoBrush)

    @staticmethod
    def _packet_progress(phase_offset: float) -> float:
        return float((float(phase_offset) % (2.0 * np.pi)) / (2.0 * np.pi))

    @staticmethod
    def _draw_directional_coupler(
        painter: QPainter,
        center: QPointF,
        label: str,
        reflectivity: float,
    ) -> None:
        painter.save()
        painter.translate(center)
        painter.setPen(QPen(QColor("#63ddff"), 2.0))
        painter.setBrush(QColor(35, 149, 188, 45))
        painter.drawRoundedRect(QRectF(-31.0, -38.0, 62.0, 76.0), 6.0, 6.0)
        upper = QPainterPath(QPointF(-24.0, -20.0))
        upper.cubicTo(QPointF(-5.0, -20.0), QPointF(5.0, 20.0), QPointF(24.0, 20.0))
        lower = QPainterPath(QPointF(-24.0, 20.0))
        lower.cubicTo(QPointF(-5.0, 20.0), QPointF(5.0, -20.0), QPointF(24.0, -20.0))
        painter.drawPath(upper)
        painter.drawPath(lower)
        painter.restore()
        painter.setFont(QFont("Arial", 8, QFont.Weight.Bold))
        painter.setPen(QColor("#edf7fb"))
        painter.drawText(QPointF(center.x() - 18.0, center.y() - 42.0), f"{label}  R={reflectivity:.2f}")

    @staticmethod
    def _phase_color(amplitude: complex, peak: float, phase_offset: float) -> QColor:
        magnitude = float(abs(amplitude) / peak)
        phase = float(np.angle(amplitude) - phase_offset)
        return QColor.fromHsvF(
            (phase / (2.0 * np.pi)) % 1.0,
            0.90,
            0.35 + 0.65 * magnitude,
            1.0,
        )


class _GBSProgramPanel(QWidget):
    """Compact target-unitary compiler and GBS comparison workspace."""

    programRequested = pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        self.result = None
        self.decomposition = None
        self.graph_adjacency = None
        self._preset_target_matrix = None
        self._input_target_matrix = None
        self._editor_mode_count = 0
        self._theta_controls: list[QDoubleSpinBox] = []
        self._phase_controls: list[QDoubleSpinBox] = []
        self._output_phase_controls: list[QDoubleSpinBox] = []
        self.validation_pool: tuple[np.ndarray, ...] = ()
        self.validation_pool_path = ""
        self.audit_report = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(4)
        controls = QHBoxLayout()
        controls.setSpacing(4)
        self.preset_combo = QComboBox()
        self.preset_combo.addItems(
            (
                "Custom matrix",
                "Identity",
                "Fourier",
                "Path graph",
                "Ring graph",
                "Star graph",
                "Complete graph",
            )
        )
        self.preset_combo.currentTextChanged.connect(self._preset_changed)
        self.method_combo = QComboBox()
        self.method_combo.addItems(("Clements", "Reck"))
        self.build_button = QPushButton("Decompose")
        self.build_button.setToolTip("Project to the nearest unitary and compile all MZI settings")
        self.build_button.clicked.connect(self.build_program)
        self.apply_button = QPushButton("Apply to mesh")
        self.apply_button.setEnabled(False)
        self.apply_button.setToolTip("Load the compiled cell and output phases into the calibrated addressable mesh")
        self.apply_button.clicked.connect(self.apply_program)
        self.reset_button = QPushButton("Reset cells")
        self.reset_button.setEnabled(False)
        self.reset_button.setToolTip("Restore every cell and output phase to the compiled values")
        self.reset_button.clicked.connect(self.reset_cell_controls)
        self.measured_scattering_check = QCheckBox("Calibrate to input S")
        self.measured_scattering_check.setToolTip(
            "Treat the original soft matrix as measured scattering data while its polar "
            "unitary remains the programming target"
        )
        controls.addWidget(QLabel("Target"))
        controls.addWidget(self.preset_combo)
        controls.addWidget(QLabel("Layout"))
        controls.addWidget(self.method_combo)
        controls.addWidget(self.build_button)
        controls.addWidget(self.apply_button)
        controls.addWidget(self.reset_button)
        controls.addWidget(self.measured_scattering_check)
        controls.addStretch(1)
        layout.addLayout(controls)

        audit_controls = QHBoxLayout()
        audit_controls.setSpacing(4)
        self.pool_label = QLabel("Pool: built-in deterministic Haar M=3...8")
        self.pool_label.setToolTip("Choose a JSON, NPY, or NPZ file containing square target matrices")
        self.pool_button = QPushButton("Choose pool...")
        self.pool_button.clicked.connect(self.choose_validation_pool)
        self.validate_pool_button = QPushButton("Validate pool")
        self.validate_pool_button.setEnabled(False)
        self.validate_pool_button.clicked.connect(self.validate_selected_pool)
        self.regression_button = QPushButton("Run M=3...8 regression")
        self.regression_button.setToolTip(
            "Validate deterministic Haar targets for every mode count from 3 through 8 "
            "with both Reck and Clements decompositions"
        )
        self.regression_button.clicked.connect(self.run_mode_regression)
        self.save_audit_button = QPushButton("Save audit...")
        self.save_audit_button.setEnabled(False)
        self.save_audit_button.clicked.connect(self.save_audit_report)
        audit_controls.addWidget(self.pool_label, stretch=1)
        audit_controls.addWidget(self.pool_button)
        audit_controls.addWidget(self.validate_pool_button)
        audit_controls.addWidget(self.regression_button)
        audit_controls.addWidget(self.save_audit_button)
        layout.addLayout(audit_controls)

        self.audit_progress = QProgressBar()
        self.audit_progress.setRange(0, 1)
        self.audit_progress.setValue(0)
        self.audit_progress.setFormat("Unitary pool audit: %v / %m")
        self.audit_progress.setTextVisible(True)
        layout.addWidget(self.audit_progress)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        input_panel = QWidget()
        input_layout = QVBoxLayout(input_panel)
        input_layout.setContentsMargins(0, 0, 0, 0)
        input_layout.setSpacing(3)
        input_layout.addWidget(QLabel("Target matrix / graph Takagi unitary"))
        self.matrix_edit = QPlainTextEdit()
        self.matrix_edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.matrix_edit.setPlaceholderText("Rows separated by new lines; use entries such as 0.5+0.5j")
        self.matrix_edit.setMaximumHeight(108)
        input_layout.addWidget(self.matrix_edit)
        self.target_table = self._matrix_table("Target unitary")
        input_layout.addWidget(self.target_table, stretch=1)
        splitter.addWidget(input_panel)

        settings_panel = QWidget()
        settings_layout = QVBoxLayout(settings_panel)
        settings_layout.setContentsMargins(0, 0, 0, 0)
        settings_layout.setSpacing(3)
        settings_layout.addWidget(QLabel("Automatically assigned MZI settings"))
        self.settings_table = QTableWidget()
        self.settings_table.setColumnCount(5)
        self.settings_table.setHorizontalHeaderLabels(("Cell", "Layer", "Modes", "theta", "phi"))
        self._configure_table(self.settings_table)
        for column in range(3):
            self.settings_table.horizontalHeader().setSectionResizeMode(
                column,
                QHeaderView.ResizeMode.ResizeToContents,
            )
        for column in (3, 4):
            self.settings_table.horizontalHeader().setSectionResizeMode(
                column,
                QHeaderView.ResizeMode.Stretch,
            )
        self.settings_table.setToolTip(
            "Each theta and phi control is independently addressable. Output rows edit the "
            "terminal phase on that mode."
        )
        settings_layout.addWidget(self.settings_table, stretch=1)
        splitter.addWidget(settings_panel)

        analysis_panel = QWidget()
        analysis_layout = QVBoxLayout(analysis_panel)
        analysis_layout.setContentsMargins(0, 0, 0, 0)
        analysis_layout.setSpacing(3)
        analysis_layout.addWidget(QLabel("Actual A = U diag(tanh r) U^T"))
        self.adjacency_table = self._matrix_table("Actual GBS A matrix")
        analysis_layout.addWidget(self.adjacency_table, stretch=1)
        self.probability_label = QLabel("Target versus realized probability")
        analysis_layout.addWidget(self.probability_label)
        self.probability_table = QTableWidget()
        self.probability_table.setColumnCount(4)
        self.probability_table.setHorizontalHeaderLabels(("Port", "Target", "Realized", "Delta"))
        self._configure_table(self.probability_table)
        analysis_layout.addWidget(self.probability_table, stretch=1)
        splitter.addWidget(analysis_panel)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 3)
        splitter.setStretchFactor(2, 4)
        layout.addWidget(splitter, stretch=1)

        self.audit_table = QTableWidget()
        self.audit_table.setColumnCount(6)
        self.audit_table.setHorizontalHeaderLabels(
            ("M", "Target", "Layout", "Recovery", "Unitarity", "Status")
        )
        self._configure_table(self.audit_table)
        self.audit_table.setMaximumHeight(150)
        layout.addWidget(self.audit_table)

        self.status_label = QLabel("Choose a matrix or graph preset, then decompose it.")
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

    def choose_validation_pool(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Choose unitary validation pool",
            "",
            "Unitary pools (*.npz *.npy *.json)",
        )
        if path:
            self.load_validation_pool(path)

    def load_validation_pool(self, path: str) -> None:
        try:
            pool = load_unitary_pool(path)
        except Exception as exc:
            self.validation_pool = ()
            self.validation_pool_path = ""
            self.validate_pool_button.setEnabled(False)
            self.status_label.setText(f"Pool load error: {exc}")
            return
        self.validation_pool = pool
        self.validation_pool_path = str(path)
        dimensions = sorted({int(matrix.shape[0]) for matrix in pool})
        self.pool_label.setText(
            f"Pool: {str(path).split('/')[-1]} | {len(pool)} targets | M={dimensions}"
        )
        self.validate_pool_button.setEnabled(True)
        self.status_label.setText("Pool loaded. Choose Validate pool to run both mesh conventions.")

    def _audit_progress_changed(
        self,
        completed: int,
        total: int,
        case: dict[str, object],
    ) -> None:
        self.audit_progress.setRange(0, max(1, int(total)))
        self.audit_progress.setValue(int(completed))
        self.status_label.setText(
            f"Validating target {int(case['target_index']) + 1}, M={case['mode_count']}, "
            f"{str(case['method']).title()}: recovery={float(case['recovery_residual']):.3g}"
        )
        QApplication.processEvents()

    def _set_audit_running(self, running: bool) -> None:
        self.pool_button.setEnabled(not running)
        self.validate_pool_button.setEnabled(not running and bool(self.validation_pool))
        self.regression_button.setEnabled(not running)
        self.save_audit_button.setEnabled(not running and self.audit_report is not None)

    def _display_audit_report(self, report) -> None:
        self.audit_report = report
        self.audit_table.setRowCount(len(report.cases))
        for row_index, case in enumerate(report.cases):
            values = (
                case["mode_count"],
                int(case["target_index"]) + 1,
                str(case["method"]).title(),
                f"{float(case['recovery_residual']):.3e}",
                f"{float(case['unitarity_residual']):.3e}",
                "PASS" if case["passed"] else "FAIL",
            )
            for column, value in enumerate(values):
                self.audit_table.setItem(row_index, column, QTableWidgetItem(str(value)))
        self.save_audit_button.setEnabled(True)
        self.status_label.setText(
            f"Audit complete: {report.passed} passed, {report.failed} failed; "
            f"worst recovery={report.worst_recovery_residual:.3g}. Save audit preserves the details."
        )

    def validate_selected_pool(self) -> None:
        if not self.validation_pool:
            self.status_label.setText("Choose a unitary pool before validation.")
            return
        self._set_audit_running(True)
        self.audit_progress.setRange(0, 2 * len(self.validation_pool))
        self.audit_progress.setValue(0)
        try:
            report = validate_unitary_pool(
                self.validation_pool,
                source=self.validation_pool_path or "GUI-selected pool",
                progress_callback=self._audit_progress_changed,
            )
        except Exception as exc:
            self.status_label.setText(f"Pool audit error: {exc}")
            self._set_audit_running(False)
            return
        self._display_audit_report(report)
        self._set_audit_running(False)

    def run_mode_regression(self) -> None:
        self._set_audit_running(True)
        self.audit_progress.setRange(0, 12)
        self.audit_progress.setValue(0)
        try:
            report = run_unitary_mode_regression(
                progress_callback=self._audit_progress_changed
            )
        except Exception as exc:
            self.status_label.setText(f"M=3...8 regression error: {exc}")
            self._set_audit_running(False)
            return
        self._display_audit_report(report)
        self._set_audit_running(False)

    def save_audit_report(self, path: str | None = None) -> None:
        if self.audit_report is None:
            self.status_label.setText("Run a pool audit before saving a report.")
            return
        if not path:
            path, _ = QFileDialog.getSaveFileName(
                self,
                "Save unitary pool audit",
                "unitary_pool_audit.json",
                "JSON report (*.json)",
            )
        if not path:
            return
        if not str(path).lower().endswith(".json"):
            path = f"{path}.json"
        try:
            saved = save_unitary_audit_report(self.audit_report, path)
        except Exception as exc:
            self.status_label.setText(f"Audit save error: {exc}")
            return
        self.status_label.setText(f"Audit report saved: {saved}")

    @staticmethod
    def _configure_table(table: QTableWidget) -> None:
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.setMinimumWidth(0)
        table.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)

    @classmethod
    def _matrix_table(cls, accessible_name: str) -> QTableWidget:
        table = QTableWidget()
        table.setAccessibleName(accessible_name)
        cls._configure_table(table)
        table.setFont(QFont("Courier New", 8))
        table.horizontalHeader().setMinimumSectionSize(88)
        table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        return table

    def set_result(self, result) -> None:
        self.result = result
        mode_count = int(result.params.num_sources)
        if (
            self.decomposition is not None
            and self.decomposition.target_unitary.shape != result.transfer_matrix.shape
        ):
            self.decomposition = None
            self.apply_button.setEnabled(False)
            self.reset_button.setEnabled(False)
            self.settings_table.setRowCount(0)
            self._clear_cell_controls()
            self.probability_table.setRowCount(0)
            self.status_label.setText(
                "QD cavity count changed; rebuild the target for the new mesh dimension."
            )
        if self._editor_mode_count != mode_count and self.decomposition is None:
            self._editor_mode_count = mode_count
            if self.preset_combo.currentText() == "Custom matrix":
                self._preset_target_matrix = None
                self.matrix_edit.setPlainText(format_complex_matrix(np.eye(mode_count)))
            else:
                self._preset_changed(self.preset_combo.currentText())
        if self.decomposition is not None:
            target = np.asarray(self.decomposition.target_unitary)
            if target.shape == result.transfer_matrix.shape:
                self._update_realized_analysis(result.transfer_matrix)

    def _preset_changed(self, preset: str) -> None:
        if preset == "Custom matrix" or self.result is None:
            self.matrix_edit.setReadOnly(False)
            self._preset_target_matrix = None
            return
        self.matrix_edit.setReadOnly(True)
        try:
            matrix, adjacency, _ = graph_preset(self.result.params.num_sources, preset)
        except ValueError as exc:
            self.status_label.setText(str(exc))
            return
        self.graph_adjacency = adjacency
        self._preset_target_matrix = matrix
        self._editor_mode_count = matrix.shape[0]
        self.matrix_edit.setPlainText(format_complex_matrix(matrix))

    def build_program(self) -> None:
        try:
            matrix = (
                np.asarray(self._preset_target_matrix, dtype=np.complex128)
                if self._preset_target_matrix is not None
                else parse_complex_matrix(self.matrix_edit.toPlainText())
            )
            if matrix.shape[0] > 16:
                raise ValueError("the GUI compiler supports at most 16 optical modes")
            method = self.method_combo.currentText().lower()
            self.status_label.setText(f"Compiling {matrix.shape[0]}-mode {method.title()} mesh...")
            self.decomposition = decompose_unitary(matrix, method)
            self._input_target_matrix = np.asarray(matrix, dtype=np.complex128).copy()
        except Exception as exc:
            self.decomposition = None
            self.apply_button.setEnabled(False)
            self.reset_button.setEnabled(False)
            self.status_label.setText(f"Program error: {exc}")
            return
        self.apply_button.setEnabled(bool(self.decomposition.success))
        self.reset_button.setEnabled(bool(self.decomposition.success))
        self._populate_matrix(self.target_table, self.decomposition.target_unitary)
        settings = self.decomposition.as_dict()["settings"]
        output_phases = self.decomposition.output_phases
        self._clear_cell_controls()
        self.settings_table.setRowCount(len(settings) + len(output_phases))
        for row_index, setting in enumerate(settings):
            values = (
                setting["cell"],
                setting["layer"],
                f"{setting['modes'][0]}-{setting['modes'][1]}",
            )
            for column, value in enumerate(values):
                self.settings_table.setItem(row_index, column, QTableWidgetItem(str(value)))
            theta = self._phase_spin(float(setting["theta"]), theta=True)
            phi = self._phase_spin(float(setting["phi"]))
            self._theta_controls.append(theta)
            self._phase_controls.append(phi)
            self.settings_table.setCellWidget(row_index, 3, theta)
            self.settings_table.setCellWidget(row_index, 4, phi)
        for mode, phase in enumerate(output_phases):
            row_index = len(settings) + mode
            values = (f"Out {mode + 1}", "output", str(mode + 1), "-")
            for column, value in enumerate(values):
                self.settings_table.setItem(row_index, column, QTableWidgetItem(str(value)))
            output_phase = self._phase_spin(float(phase))
            self._output_phase_controls.append(output_phase)
            self.settings_table.setCellWidget(row_index, 4, output_phase)
        self._update_realized_analysis(self.decomposition.realized_unitary)
        self.status_label.setText(
            f"{self.decomposition.method.title()} projection residual="
            f"{self.decomposition.projection_residual:.3g}; decomposition residual="
            f"{self.decomposition.decomposition_residual:.3g}; "
            f"{len(settings)} cells assigned."
        )

    def apply_program(self) -> None:
        if self.decomposition is None or not self.decomposition.success:
            return
        mixing_angles, cell_phases, output_phases = self._controlled_settings()
        realized_unitary = self._controlled_program().transfer_matrix()
        probability_rows = target_realized_probability_rows(
            self.decomposition.target_unitary,
            realized_unitary,
            self._input_vector(self.decomposition.target_unitary.shape[0]),
        )
        measured_scattering = ()
        if self.measured_scattering_check.isChecked() and self._input_target_matrix is not None:
            measured_scattering = tuple(
                tuple(complex(value) for value in row)
                for row in self._input_target_matrix
            )
        self.programRequested.emit(
            {
                "mode_count": int(self.decomposition.target_unitary.shape[0]),
                "method": self.decomposition.method,
                "mixing_angles": mixing_angles,
                "cell_phases": cell_phases,
                "output_phases": output_phases,
                "target_unitary": tuple(
                    tuple(complex(value) for value in row)
                    for row in self.decomposition.target_unitary
                ),
                "target_probabilities": tuple(
                    float(row["target"]) for row in probability_rows
                ),
                "measured_scattering_matrix": measured_scattering,
            }
        )
        calibration_note = (
            " Measured input S enabled for closed-loop calibration."
            if measured_scattering
            else ""
        )
        self.status_label.setText(
            "Per-cell phases sent to the calibrated addressable mesh." + calibration_note
        )

    def _phase_spin(self, value: float, *, theta: bool = False) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setDecimals(6)
        spin.setSingleStep(0.01)
        spin.setRange(-2.0 * np.pi if theta else -np.pi, 2.0 * np.pi if theta else np.pi)
        spin.setValue(float(value))
        spin.setFrame(False)
        spin.setKeyboardTracking(False)
        spin.valueChanged.connect(self._cell_controls_changed)
        return spin

    def _clear_cell_controls(self) -> None:
        self._theta_controls = []
        self._phase_controls = []
        self._output_phase_controls = []

    def _controlled_settings(self) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
        if self.decomposition is None:
            return (), (), ()
        mixing_angles = tuple(spin.value() for spin in self._theta_controls)
        cell_phases = tuple(spin.value() for spin in self._phase_controls)
        output_phases = tuple(spin.value() for spin in self._output_phase_controls)
        if not mixing_angles and self.decomposition.mixing_angles:
            mixing_angles = self.decomposition.mixing_angles
            cell_phases = self.decomposition.cell_phases
        if not output_phases:
            output_phases = self.decomposition.output_phases
        return mixing_angles, cell_phases, output_phases

    def _controlled_program(self):
        if self.decomposition is None:
            raise ValueError("decompose a target before editing cells")
        mixing_angles, cell_phases, output_phases = self._controlled_settings()
        return create_addressable_mesh_program(
            self.decomposition.target_unitary.shape[0],
            layout_kind=self.decomposition.method,
            addressing="independent",
            mixing_angles=mixing_angles,
            cell_phases=cell_phases,
            output_phases=output_phases,
        )

    def _cell_controls_changed(self, _value: float) -> None:
        if self.decomposition is None:
            return
        try:
            realized = self._controlled_program().transfer_matrix()
        except ValueError as exc:
            self.apply_button.setEnabled(False)
            self.status_label.setText(f"Cell setting error: {exc}")
            return
        self.apply_button.setEnabled(True)
        self._update_realized_analysis(realized)
        residual = global_phase_aligned_unitary_residual(
            realized,
            self.decomposition.target_unitary,
            normalized=True,
        )
        self.status_label.setText(
            f"Editable cell preview: target residual={residual:.3g}. Apply to update the live mesh."
        )

    def reset_cell_controls(self) -> None:
        if self.decomposition is None:
            return
        controls_and_values = (
            (self._theta_controls, self.decomposition.mixing_angles),
            (self._phase_controls, self.decomposition.cell_phases),
            (self._output_phase_controls, self.decomposition.output_phases),
        )
        for controls, values in controls_and_values:
            for spin, value in zip(controls, values, strict=False):
                spin.blockSignals(True)
                spin.setValue(float(value))
                spin.blockSignals(False)
        self.apply_button.setEnabled(True)
        self._update_realized_analysis(self.decomposition.realized_unitary)
        self.status_label.setText("Per-cell controls restored to the compiled decomposition.")

    def _update_realized_analysis(self, realized_unitary: np.ndarray) -> None:
        if self.decomposition is None:
            return
        mode_count = self.decomposition.target_unitary.shape[0]
        squeezes = self._squeeze_profile(mode_count)
        adjacency = gbs_adjacency_matrix(realized_unitary, squeezes)
        self._populate_matrix(self.adjacency_table, adjacency)
        if (
            self.result is not None
            and self.result.input_covariance is not None
            and self.result.input_covariance.shape == (2 * mode_count, 2 * mode_count)
        ):
            target_report = self._gaussian_probability_for_transfer(
                self.decomposition.target_unitary
            )
            realized_report = self._gaussian_probability_for_transfer(realized_unitary)
            target_probabilities = target_report["pnr_probabilities"]
            realized_probabilities = realized_report["pnr_probabilities"]
            patterns = sorted(
                set(target_probabilities) | set(realized_probabilities),
                key=lambda pattern: (
                    -max(
                        float(target_probabilities.get(pattern, 0.0)),
                        float(realized_probabilities.get(pattern, 0.0)),
                    ),
                    pattern,
                ),
            )[:12]
            self.probability_label.setText(
                "Target versus realized hafnian PNR probability "
                f"(total cutoff {target_report['effective_total_cutoff']})"
            )
            self.probability_table.setHorizontalHeaderLabels(
                ("Outcome", "Target", "Realized", "Delta")
            )
            self.probability_table.setRowCount(len(patterns))
            for row_index, pattern in enumerate(patterns):
                target_probability = float(target_probabilities.get(pattern, 0.0))
                realized_probability = float(realized_probabilities.get(pattern, 0.0))
                values = (
                    "|" + ",".join(str(value) for value in pattern) + ">",
                    f"{target_probability:.6f}",
                    f"{realized_probability:.6f}",
                    f"{realized_probability - target_probability:+.2e}",
                )
                for column, value in enumerate(values):
                    self.probability_table.setItem(
                        row_index,
                        column,
                        QTableWidgetItem(str(value)),
                    )
            return

        rows = target_realized_probability_rows(
            self.decomposition.target_unitary,
            realized_unitary,
            self._input_vector(mode_count),
        )
        self.probability_label.setText("Target versus realized port probability")
        self.probability_table.setHorizontalHeaderLabels(("Port", "Target", "Realized", "Delta"))
        self.probability_table.setRowCount(len(rows))
        for row_index, row in enumerate(rows):
            values = (
                row["port"],
                f"{float(row['target']):.6f}",
                f"{float(row['realized']):.6f}",
                f"{float(row['residual']):+.2e}",
            )
            for column, value in enumerate(values):
                self.probability_table.setItem(row_index, column, QTableWidgetItem(str(value)))

    def _gaussian_probability_for_transfer(self, transfer: np.ndarray) -> dict[str, object]:
        covariance = apply_passive_gaussian_transfer(
            self.result.input_covariance,
            transfer,
        )
        detected = gaussian_detector_channel(
            covariance,
            self.result.params.detector_efficiency,
            self.result.params.photon_indistinguishability,
            gram_matrix=(
                np.asarray(
                    self.result.params.photon_overlap_gram_matrix,
                    dtype=np.complex128,
                )
                if self.result.params.photon_overlap_gram_matrix
                else None
            ),
        )
        return gaussian_probability_report(
            detected,
            min(int(self.result.params.gaussian_sampling_cutoff), 6),
            max_pnr_patterns=min(
                int(self.result.params.gaussian_sampling_max_patterns),
                2000,
            ),
        )

    def _input_vector(self, mode_count: int) -> np.ndarray:
        if self.result is not None and self.result.input_amplitudes.shape == (mode_count,):
            return np.asarray(self.result.input_amplitudes, dtype=np.complex128)
        fallback = np.zeros(mode_count, dtype=np.complex128)
        fallback[0] = 1.0
        return fallback

    def _squeeze_profile(self, mode_count: int) -> np.ndarray:
        profile = np.zeros(mode_count, dtype=float)
        if self.result is None:
            return profile
        covariance = self.result.gaussian_covariance_derivation or {}
        values = np.asarray(covariance.get("source_squeeze_profile", ()), dtype=float)
        profile[: min(mode_count, values.size)] = values[: min(mode_count, values.size)]
        return profile

    @staticmethod
    def _populate_matrix(table: QTableWidget, matrix: np.ndarray) -> None:
        matrix = np.asarray(matrix, dtype=np.complex128)
        table.setRowCount(matrix.shape[0])
        table.setColumnCount(matrix.shape[1])
        table.setHorizontalHeaderLabels(tuple(str(index + 1) for index in range(matrix.shape[1])))
        table.setVerticalHeaderLabels(tuple(str(index + 1) for index in range(matrix.shape[0])))
        table.verticalHeader().setVisible(True)
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                value = matrix[row, column]
                item = QTableWidgetItem(
                    f"{_GBSProgramPanel._matrix_component(value.real)} "
                    f"{_GBSProgramPanel._matrix_component(value.imag)}i"
                )
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setToolTip(f"{value.real:+.10g} {value.imag:+.10g}i")
                table.setItem(row, column, item)
        table.resizeColumnsToContents()

    @staticmethod
    def _matrix_component(value: float) -> str:
        value = float(value)
        if value != 0.0 and abs(value) < 5e-4:
            return f"{value:+.2e}"
        return f"{value:+.4f}"


class _ParameterStudyPanel(QWidget):
    """Bounded two-parameter Cartesian design-of-experiments workspace."""

    studyRequested = pyqtSignal(dict)
    cancelRequested = pyqtSignal()

    _PARAMETERS = (
        ("Arm phase", "arm_phase", -np.pi, np.pi, False),
        ("Source phase step", "source_phase_step", -np.pi, np.pi, False),
        ("Source coupling J", "source_coupling", 0.0, 0.8, False),
        ("Detuning gradient", "detuning_gradient", -0.30, 0.30, False),
        ("Mean photons", "mean_photon_number", 0.0, 5.0, False),
        ("Squeeze r", "squeeze_parameter", 0.0, 1.5, False),
        ("Squeeze dB", "amplitude_squeeze_db", 0.0, 12.0, False),
        ("Collection efficiency", "collection_efficiency", 0.50, 1.0, False),
        ("Detector efficiency", "detector_efficiency", 0.50, 1.0, False),
        ("Photon overlap", "photon_indistinguishability", 0.0, 1.0, False),
        ("BS1 reflectivity", "bs1_reflectivity", 0.0, 1.0, False),
        ("BS2 reflectivity", "bs2_reflectivity", 0.0, 1.0, False),
        ("DC1 coupling", "coupler_1_coupling", 0.0, np.pi / 2.0, False),
        ("DC2 coupling", "coupler_2_coupling", 0.0, np.pi / 2.0, False),
        ("DC1 length", "coupler_1_length", 0.25, 2.0, False),
        ("DC2 length", "coupler_2_length", 0.25, 2.0, False),
        ("Propagation loss", "propagation_loss", 0.0, 0.25, False),
        ("Guide separation", "guide_separation", 0.60, 1.80, False),
        ("Coupling gap", "coupling_gap", 0.10, 0.40, False),
        ("Guide width", "guide_width", 0.08, 0.25, False),
        ("Core index", "waveguide_core_index", 1.50, 3.20, False),
        ("Cladding index", "waveguide_cladding_index", 1.0, 2.0, False),
        ("Wavelength", "waveguide_wavelength", 1.30, 1.70, False),
        ("Heater delta T", "phase_shifter_temperature_delta", -20.0, 60.0, False),
        ("Material loss", "material_loss_db_per_length", 0.0, 0.50, False),
        ("Coupler loss", "coupler_insertion_loss_db", 0.0, 0.50, False),
        ("Polyrobin order", "begehr_poly_order", 1.0, 8.0, True),
        ("Fock convergence cutoff", "convergence_fock_cutoff_max", 2.0, 12.0, True),
    )
    _OBJECTIVES = (
        ("Pareto rank (performance + fidelity)", "pareto_rank", "minimize"),
        ("Selected-port probability", "selected_port_probability", "maximize"),
        ("Visibility", "visibility", "maximize"),
        ("PNR herald probability", "pnr_herald_probability", "maximize"),
        ("Output power", "output_power", "maximize"),
        ("Loaded Q", "loaded_q", "maximize"),
        ("Total residual", "total_residual", "minimize"),
        ("Unitary residual", "unitary_residual", "minimize"),
        ("Fock residual", "fock_residual", "minimize"),
        ("Maxwell residual", "maxwell_residual", "minimize"),
        ("Boundary residual", "boundary_residual", "minimize"),
        ("Q residual", "q_residual", "minimize"),
        ("Conservation error", "conservation_error", "minimize"),
    )

    def __init__(self):
        super().__init__()
        self.records: list[dict[str, object]] = []
        self._current_configuration: dict[str, object] | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)
        controls = QGridLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setHorizontalSpacing(5)
        controls.setVerticalSpacing(3)

        self.x_parameter = self._parameter_combo(0)
        self.y_parameter = self._parameter_combo(1)
        self.x_min = self._value_spin()
        self.x_max = self._value_spin()
        self.y_min = self._value_spin()
        self.y_max = self._value_spin()
        self.x_steps = self._step_spin()
        self.y_steps = self._step_spin()
        self.objective_combo = QComboBox()
        for label, key, direction in self._OBJECTIVES:
            self.objective_combo.addItem(label, (key, direction))
        self.objective_combo.setToolTip(
            "Pareto rank jointly maximizes selected-port probability, visibility, "
            "PNR heralding, and output power while minimizing total residual and "
            "conservation error. Rank 1 is nondominated."
        )

        controls.addWidget(QLabel("X parameter"), 0, 0)
        controls.addWidget(self.x_parameter, 0, 1)
        controls.addWidget(QLabel("From"), 0, 2)
        controls.addWidget(self.x_min, 0, 3)
        controls.addWidget(QLabel("To"), 0, 4)
        controls.addWidget(self.x_max, 0, 5)
        controls.addWidget(QLabel("Steps"), 0, 6)
        controls.addWidget(self.x_steps, 0, 7)
        controls.addWidget(QLabel("Y parameter"), 1, 0)
        controls.addWidget(self.y_parameter, 1, 1)
        controls.addWidget(QLabel("From"), 1, 2)
        controls.addWidget(self.y_min, 1, 3)
        controls.addWidget(QLabel("To"), 1, 4)
        controls.addWidget(self.y_max, 1, 5)
        controls.addWidget(QLabel("Steps"), 1, 6)
        controls.addWidget(self.y_steps, 1, 7)
        controls.addWidget(QLabel("Objective"), 2, 0)
        controls.addWidget(self.objective_combo, 2, 1, 1, 3)

        self.run_button = QPushButton("Run combinations")
        self.run_button.setToolTip("Evaluate the full X by Y Cartesian parameter grid")
        self.run_button.clicked.connect(self._request_study)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self.cancelRequested.emit)
        self.copy_button = QPushButton("Copy CSV")
        self.copy_button.setEnabled(False)
        self.copy_button.clicked.connect(self._copy_csv)
        controls.addWidget(self.run_button, 2, 4, 1, 2)
        controls.addWidget(self.cancel_button, 2, 6)
        controls.addWidget(self.copy_button, 2, 7)
        layout.addLayout(controls)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        layout.addWidget(self.progress)

        results = QSplitter(Qt.Orientation.Horizontal)
        results.setChildrenCollapsible(False)
        self.heatmap = pg.PlotWidget()
        self.heatmap.setBackground("#090d10")
        self.heatmap.showGrid(x=True, y=True, alpha=0.12)
        self.heatmap.getAxis("bottom").enableAutoSIPrefix(False)
        self.heatmap.getAxis("left").enableAutoSIPrefix(False)
        self.heatmap_image = pg.ImageItem(axisOrder="row-major")
        color_map = pg.ColorMap(
            np.array([0.0, 0.52, 1.0]),
            np.array([[17, 43, 49], [24, 163, 181], [255, 197, 83]], dtype=np.ubyte),
        )
        self.heatmap_image.setLookupTable(color_map.getLookupTable(0.0, 1.0, 256))
        self.heatmap.addItem(self.heatmap_image)
        results.addWidget(self.heatmap)

        self.ranking_table = QTableWidget()
        self.ranking_table.setColumnCount(7)
        self.ranking_table.setHorizontalHeaderLabels(
            ("Rank", "X", "Y", "Objective", "P(selected)", "RFock", "Rphysical")
        )
        self.ranking_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.ranking_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.ranking_table.verticalHeader().setVisible(False)
        self.ranking_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.ranking_table.horizontalHeader().setStretchLastSection(True)
        results.addWidget(self.ranking_table)
        results.setStretchFactor(0, 3)
        results.setStretchFactor(1, 4)
        layout.addWidget(results, stretch=1)

        self.status_label = QLabel(
            "Choose two parameters. Every other source, mesh, detector, and calibration setting remains fixed."
        )
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        self.x_parameter.currentIndexChanged.connect(lambda: self._load_axis_defaults("x"))
        self.y_parameter.currentIndexChanged.connect(lambda: self._load_axis_defaults("y"))
        self.objective_combo.currentIndexChanged.connect(self._refresh_results)
        self._load_axis_defaults("x")
        self._load_axis_defaults("y")

    def _parameter_combo(self, index: int) -> QComboBox:
        combo = QComboBox()
        for label, key, minimum, maximum, integer in self._PARAMETERS:
            combo.addItem(label, (key, minimum, maximum, integer))
        combo.setCurrentIndex(index)
        return combo

    @staticmethod
    def _value_spin() -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(-1000.0, 1000.0)
        spin.setDecimals(5)
        spin.setSingleStep(0.05)
        return spin

    @staticmethod
    def _step_spin() -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(2, 25)
        spin.setValue(3)
        return spin

    def _load_axis_defaults(self, axis: str) -> None:
        combo = self.x_parameter if axis == "x" else self.y_parameter
        minimum_spin = self.x_min if axis == "x" else self.y_min
        maximum_spin = self.x_max if axis == "x" else self.y_max
        _, minimum, maximum, integer = combo.currentData()
        for spin in (minimum_spin, maximum_spin):
            spin.setDecimals(0 if integer else 5)
            spin.setSingleStep(1.0 if integer else max((maximum - minimum) / 20.0, 0.001))
        minimum_spin.setValue(float(minimum))
        maximum_spin.setValue(float(maximum))

    def _axis_values(self, axis: str) -> tuple[float | int, ...]:
        combo = self.x_parameter if axis == "x" else self.y_parameter
        minimum = self.x_min.value() if axis == "x" else self.y_min.value()
        maximum = self.x_max.value() if axis == "x" else self.y_max.value()
        steps = self.x_steps.value() if axis == "x" else self.y_steps.value()
        integer = bool(combo.currentData()[3])
        values = np.linspace(minimum, maximum, steps)
        if integer:
            return tuple(dict.fromkeys(int(round(value)) for value in values))
        return tuple(float(value) for value in values)

    def _request_study(self) -> None:
        x_key = self.x_parameter.currentData()[0]
        y_key = self.y_parameter.currentData()[0]
        if x_key == y_key:
            self.status_label.setText("Choose two different parameters for the combination grid.")
            return
        x_values = self._axis_values("x")
        y_values = self._axis_values("y")
        objective_key, direction = self.objective_combo.currentData()
        configuration = {
            "x_key": x_key,
            "x_label": self.x_parameter.currentText(),
            "x_values": x_values,
            "y_key": y_key,
            "y_label": self.y_parameter.currentText(),
            "y_values": y_values,
            "objective_key": objective_key,
            "objective_label": self.objective_combo.currentText(),
            "direction": direction,
        }
        self.studyRequested.emit(configuration)

    def begin(self, configuration: dict[str, object], total: int) -> None:
        self.records = []
        self._current_configuration = dict(configuration)
        self.ranking_table.setRowCount(0)
        self.heatmap_image.clear()
        self.progress.setRange(0, max(1, int(total)))
        self.progress.setValue(0)
        self.run_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.copy_button.setEnabled(False)
        self.status_label.setText(f"Evaluating 0 of {total} parameter combinations...")

    def add_record(self, record: dict[str, object], completed: int, total: int) -> None:
        self.records.append(record)
        self.progress.setValue(int(completed))
        self.status_label.setText(
            f"Evaluating {completed} of {total} parameter combinations..."
        )

    def finish(self, *, cancelled: bool = False) -> None:
        self.run_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        self.copy_button.setEnabled(bool(self.records))
        self._refresh_results()
        valid = sum(np.isfinite(float(row.get("objective", np.nan))) for row in self.records)
        state = "cancelled" if cancelled else "complete"
        self.status_label.setText(
            f"Study {state}: {valid} valid of {len(self.records)} evaluated combinations. "
            "The live interferometer configuration was not changed."
        )

    def _refresh_results(self) -> None:
        if not self.records or self._current_configuration is None:
            return
        self._assign_pareto_ranks()
        objective_key, direction = self.objective_combo.currentData()
        for record in self.records:
            metrics = record.get("metrics", {})
            record["objective"] = float(metrics.get(objective_key, np.nan))
        valid = [row for row in self.records if np.isfinite(float(row["objective"]))]
        valid.sort(key=lambda row: float(row["objective"]), reverse=direction == "maximize")
        displayed = valid[: min(15, len(valid))]
        self.ranking_table.setRowCount(len(displayed))
        for row_index, record in enumerate(displayed):
            metrics = record["metrics"]
            physical = max(
                float(metrics.get("maxwell_residual", 0.0)),
                float(metrics.get("boundary_residual", 0.0)),
                float(metrics.get("q_residual", 0.0)),
            )
            values = (
                row_index + 1,
                record["x"],
                record["y"],
                record["objective"],
                metrics.get("selected_port_probability"),
                metrics.get("fock_residual"),
                physical,
            )
            for column, value in enumerate(values):
                text = str(value) if isinstance(value, int) else f"{float(value):.6g}"
                self.ranking_table.setItem(row_index, column, QTableWidgetItem(text))
        self._refresh_heatmap(objective_key)

    def _assign_pareto_ranks(self) -> None:
        """Assign deterministic nondominated-front ranks to valid study records."""

        objectives = (
            ("selected_port_probability", "maximize"),
            ("visibility", "maximize"),
            ("pnr_herald_probability", "maximize"),
            ("output_power", "maximize"),
            ("total_residual", "minimize"),
            ("conservation_error", "minimize"),
        )
        candidates: list[tuple[dict[str, object], np.ndarray]] = []
        for record in self.records:
            metrics = record.get("metrics", {})
            values = np.asarray(
                [
                    -float(metrics.get(key, np.nan))
                    if direction == "maximize"
                    else float(metrics.get(key, np.nan))
                    for key, direction in objectives
                ],
                dtype=float,
            )
            metrics["pareto_rank"] = float("nan")
            if np.all(np.isfinite(values)):
                candidates.append((record, values))

        remaining = list(range(len(candidates)))
        rank = 1
        while remaining:
            front: list[int] = []
            for candidate_index in remaining:
                candidate = candidates[candidate_index][1]
                dominated = any(
                    np.all(candidates[other_index][1] <= candidate)
                    and np.any(candidates[other_index][1] < candidate)
                    for other_index in remaining
                    if other_index != candidate_index
                )
                if not dominated:
                    front.append(candidate_index)
            for candidate_index in front:
                candidates[candidate_index][0]["metrics"]["pareto_rank"] = float(rank)
            front_set = set(front)
            remaining = [index for index in remaining if index not in front_set]
            rank += 1

    def _refresh_heatmap(self, objective_key: str) -> None:
        config = self._current_configuration or {}
        x_values = tuple(config.get("x_values", ()))
        y_values = tuple(config.get("y_values", ()))
        if not x_values or not y_values:
            return
        matrix = np.full((len(y_values), len(x_values)), np.nan, dtype=float)
        x_lookup = {value: index for index, value in enumerate(x_values)}
        y_lookup = {value: index for index, value in enumerate(y_values)}
        for record in self.records:
            if record["x"] in x_lookup and record["y"] in y_lookup:
                matrix[y_lookup[record["y"]], x_lookup[record["x"]]] = float(
                    record.get("metrics", {}).get(objective_key, np.nan)
                )
        self.heatmap_image.setImage(matrix, autoLevels=True)
        x0, x1 = float(x_values[0]), float(x_values[-1])
        y0, y1 = float(y_values[0]), float(y_values[-1])
        dx = (x1 - x0) / max(len(x_values) - 1, 1)
        dy = (y1 - y0) / max(len(y_values) - 1, 1)
        self.heatmap_image.setRect(
            QRectF(x0 - 0.5 * dx, y0 - 0.5 * dy, (x1 - x0) + dx, (y1 - y0) + dy)
        )
        self.heatmap.setLabel("bottom", str(config.get("x_label", "X")))
        self.heatmap.setLabel("left", str(config.get("y_label", "Y")))
        self.heatmap.setTitle(self.objective_combo.currentText(), color="#dce8ef", size="9pt")
        self.heatmap.autoRange()

    def _copy_csv(self) -> None:
        if not self.records or self._current_configuration is None:
            return
        metric_keys = tuple(key for _, key, _ in self._OBJECTIVES)
        lines = [
            ",".join(
                (
                    str(self._current_configuration["x_key"]),
                    str(self._current_configuration["y_key"]),
                    *metric_keys,
                    "status",
                )
            )
        ]
        for record in self.records:
            metrics = record.get("metrics", {})
            lines.append(
                ",".join(
                    (
                        str(record["x"]),
                        str(record["y"]),
                        *(str(metrics.get(key, "")) for key in metric_keys),
                        str(record.get("status", "ok")),
                    )
                )
            )
        QApplication.clipboard().setText("\n".join(lines))
        self.status_label.setText(f"Copied {len(self.records)} combinations as CSV.")


class MachZehnderQDWidget(QWidget):
    programRequested = pyqtSignal(dict)
    parameterStudyRequested = pyqtSignal(dict)
    parameterStudyCancelRequested = pyqtSignal()
    """Dedicated network, detector, fringe, and source-supermode inspection panel."""

    _METRIC_HEADERS = (
        "Source",
        "Power",
        "Quantum",
        "Calibration",
    )
    _METRIC_TITLES = (
        (
            "State / circuit",
            "Source / collected / output",
            "Density / purity",
            "Total / Fock / tail",
        ),
        (
            "Mode / couplers",
            "Loss / detector / visibility",
            "Wigner / HOM / mismatch",
            "Maxwell / boundary",
        ),
        (
            "Field / phase",
            "Port probabilities",
            "Fock / covariance / GBS",
            "Index / Q / next",
        ),
    )

    def __init__(self):
        super().__init__()
        self.result = None
        self.quantum_display_mode = "Probability amplitude"

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)

        self.metrics_table = QTableWidget(
            len(self._METRIC_TITLES),
            len(self._METRIC_HEADERS),
        )
        self.metrics_table.setObjectName("mziMetricsTable")
        self.metrics_table.setAccessibleName("Mach-Zehnder summary statistics")
        self.metrics_table.setHorizontalHeaderLabels(self._METRIC_HEADERS)
        self.metrics_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.metrics_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.metrics_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.metrics_table.setWordWrap(True)
        self.metrics_table.setCornerButtonEnabled(False)
        self.metrics_table.verticalHeader().setVisible(False)
        self.metrics_table.verticalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Fixed
        )
        self.metrics_table.verticalHeader().setDefaultSectionSize(52)
        self.metrics_table.horizontalHeader().setMinimumSectionSize(70)
        self.metrics_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.metrics_table.setMinimumWidth(0)
        self.metrics_table.setMinimumHeight(184)
        self.metrics_table.setMaximumHeight(205)
        self.metrics_table.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.metrics_table.setStyleSheet(
            """
            QTableWidget#mziMetricsTable {
                background: #090e11;
                border: 1px solid #2a3a40;
                gridline-color: #26373d;
            }
            QTableWidget#mziMetricsTable QHeaderView::section {
                background: #172329;
                color: #bcd0d6;
                border: 0;
                border-right: 1px solid #30444b;
                border-bottom: 1px solid #30444b;
                padding: 4px;
                font-weight: 700;
            }
            """
        )
        self._metric_cells: dict[tuple[int, int], QLabel] = {}
        for row, titles in enumerate(self._METRIC_TITLES):
            background = "#0c1317" if row % 2 == 0 else "#10191d"
            for column, title in enumerate(titles):
                cell = QLabel()
                cell.setWordWrap(True)
                cell.setAlignment(
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
                )
                cell.setTextFormat(Qt.TextFormat.RichText)
                cell.setStyleSheet(
                    f"background: {background}; padding: 2px 5px;"
                )
                self.metrics_table.setCellWidget(row, column, cell)
                self._metric_cells[(row, column)] = cell
        self._set_metric_values(
            tuple(tuple("-" for _ in self._METRIC_HEADERS) for _ in self._METRIC_TITLES)
        )
        layout.addWidget(self.metrics_table)

        self.tabs = QTabWidget()
        self.tabs.setMinimumWidth(0)
        layout.addWidget(self.tabs, stretch=1)

        self.diagram = _InterferometerDiagram()
        network_panel = QWidget()
        network_layout = QHBoxLayout(network_panel)
        network_layout.setContentsMargins(0, 0, 0, 0)
        network_layout.setSpacing(3)
        network_layout.addWidget(self.diagram, stretch=5)
        self.network_sampling_histogram = _SamplingHistogram()
        network_layout.addWidget(self.network_sampling_histogram, stretch=1)
        self.tabs.addTab(network_panel, "Network")

        self.field_plot = self._new_plot("propagation coordinate x", "transverse coordinate y")
        self.field_plot.setAspectLocked(False)
        self.field_image = pg.ImageItem(axisOrder="row-major")
        self.field_plot.addItem(self.field_image)
        self.hom_field_labels = (
            pg.TextItem(color="#ffca64", anchor=(0.5, 1.0)),
            pg.TextItem(color="#ff7f8f", anchor=(0.5, 0.5)),
            pg.TextItem(color="#ffca64", anchor=(0.5, 0.0)),
        )
        for label in self.hom_field_labels:
            label.setVisible(False)
            self.field_plot.addItem(label)
        self.upper_guide_curve = self.field_plot.plot(pen=pg.mkPen("#e8fbff", width=1.2))
        self.lower_guide_curve = self.field_plot.plot(pen=pg.mkPen("#e8fbff", width=1.2))
        self.multimode_guide_curves = []
        self.coupler_regions = [
            pg.LinearRegionItem(
                orientation=pg.LinearRegionItem.Vertical,
                movable=False,
                brush=pg.mkBrush(60, 210, 255, 28),
                pen=pg.mkPen(80, 220, 255, 130),
            )
            for _ in range(2)
        ]
        for region in self.coupler_regions:
            self.field_plot.addItem(region)
        self.multimode_coupler_regions = []
        self.phase_region = pg.LinearRegionItem(
            orientation=pg.LinearRegionItem.Vertical,
            movable=False,
            brush=pg.mkBrush(255, 205, 70, 28),
            pen=pg.mkPen(255, 210, 70, 150),
        )
        self.field_plot.addItem(self.phase_region)
        field_panel = QWidget()
        field_layout = QHBoxLayout(field_panel)
        field_layout.setContentsMargins(0, 0, 0, 0)
        field_layout.setSpacing(3)
        field_layout.addWidget(self.field_plot, stretch=5)
        self.field_sampling_histogram = _SamplingHistogram()
        field_layout.addWidget(self.field_sampling_histogram, stretch=1)
        self.tabs.addTab(field_panel, "Integrated field 2D")

        surface_panel = QWidget()
        surface_layout = QHBoxLayout(surface_panel)
        surface_layout.setContentsMargins(0, 0, 0, 0)
        surface_left = QWidget()
        surface_left_layout = QVBoxLayout(surface_left)
        surface_left_layout.setContentsMargins(0, 0, 0, 0)
        self.surface_label = QLabel(
            "3D display surface: height is normalized vector-field intensity; color is complex phase."
        )
        self.surface_label.setWordWrap(True)
        surface_left_layout.addWidget(self.surface_label)
        self.field_surface_view = gl.GLViewWidget()
        self.field_surface_view.setBackgroundColor("#05080b")
        self.field_surface_view.setCameraPosition(
            pos=QVector3D(6.0, 0.0, 0.2),
            distance=14.0,
            elevation=31.0,
            azimuth=-72.0,
        )
        self.field_surface = gl.GLSurfacePlotItem(shader="shaded", smooth=True)
        self.field_surface_view.addItem(self.field_surface)
        surface_left_layout.addWidget(self.field_surface_view, stretch=1)
        surface_layout.addWidget(surface_left, stretch=5)
        self.surface_sampling_histogram = _SamplingHistogram()
        surface_layout.addWidget(self.surface_sampling_histogram, stretch=1)
        self.tabs.addTab(surface_panel, "Intensity surface 3D")

        detector_panel = QWidget()
        detector_layout = QVBoxLayout(detector_panel)
        detector_layout.setContentsMargins(0, 0, 0, 0)
        self.detector_label = QLabel("No detector state")
        self.detector_label.setWordWrap(True)
        detector_layout.addWidget(self.detector_label)
        self.detector_waveform = WaveformWidget()
        detector_layout.addWidget(self.detector_waveform, stretch=1)
        self.tabs.addTab(detector_panel, "Waveform detector")

        partial_panel = QWidget()
        partial_layout = QVBoxLayout(partial_panel)
        partial_layout.setContentsMargins(0, 0, 0, 0)
        self.partial_measurement_label = QLabel("No partial measurement state")
        self.partial_measurement_label.setWordWrap(True)
        partial_layout.addWidget(self.partial_measurement_label)
        self.partial_measurement_plot = self._new_plot("measured quadrature q", "marginal probability")
        self.gkp_grid_plot = self._new_plot("q lattice coordinate", "finite-energy GKP weight")
        partial_layout.addWidget(self.partial_measurement_plot, stretch=2)
        partial_layout.addWidget(self.gkp_grid_plot, stretch=1)
        self.tabs.addTab(partial_panel, "Partial measurement / GKP")

        port_panel = QWidget()
        port_layout = QHBoxLayout(port_panel)
        port_layout.setContentsMargins(0, 0, 0, 0)
        port_layout.setSpacing(4)
        self.fringe_plot = self._new_plot("differential phase (rad)", "output probability / power")
        self.port_plot = self._new_plot("output port", "probability / power")
        self.fringe_plot.setMinimumWidth(0)
        self.port_plot.setMinimumWidth(0)
        self.fringe_plot.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self.port_plot.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        port_layout.addWidget(self.fringe_plot, stretch=3)
        port_layout.addWidget(self.port_plot, stretch=2)
        self.tabs.addTab(port_panel, "Port response")

        source_panel = QWidget()
        source_layout = QVBoxLayout(source_panel)
        source_layout.setContentsMargins(0, 0, 0, 0)
        self.source_spectrum_plot = self._new_plot("array mode", "relative eigenfrequency")
        self.source_profile_plot = self._new_plot("QD cavity index", "selected mode weight")
        self.input_number_plot = self._new_plot("photon number n", "probability P(n)")
        source_layout.addWidget(self.source_spectrum_plot)
        source_layout.addWidget(self.source_profile_plot)
        source_layout.addWidget(self.input_number_plot)
        self.tabs.addTab(source_panel, "Source supermodes")

        comparison_panel = QWidget()
        comparison_layout = QVBoxLayout(comparison_panel)
        comparison_layout.setContentsMargins(0, 0, 0, 0)
        self.source_comparison_table = QTableWidget()
        self.source_comparison_table.setColumnCount(7)
        self.source_comparison_table.setHorizontalHeaderLabels(
            [
                "Source",
                "Density",
                "Covariance",
                "Fock basis",
                "Herald/GKP",
                "GBS",
                "Current",
            ]
        )
        self.source_comparison_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.source_comparison_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.source_comparison_table.verticalHeader().setVisible(False)
        self.source_comparison_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.source_comparison_table.horizontalHeader().setStretchLastSection(True)
        comparison_layout.addWidget(self.source_comparison_table)
        self.tabs.addTab(comparison_panel, "Source comparison")

        self.gbs_program = _GBSProgramPanel()
        self.gbs_program.programRequested.connect(self.programRequested.emit)
        self.tabs.addTab(self.gbs_program, "GBS Program")

        self.parameter_study = _ParameterStudyPanel()
        self.parameter_study.studyRequested.connect(self.parameterStudyRequested.emit)
        self.parameter_study.cancelRequested.connect(
            self.parameterStudyCancelRequested.emit
        )
        self.tabs.addTab(self.parameter_study, "Parameter Study")

        convergence_panel = QWidget()
        convergence_layout = QVBoxLayout(convergence_panel)
        convergence_layout.setContentsMargins(0, 0, 0, 0)
        self.convergence_label = QLabel("No residual convergence study")
        self.convergence_label.setWordWrap(True)
        convergence_layout.addWidget(self.convergence_label)
        self.convergence_table = QTableWidget()
        self.convergence_table.setColumnCount(6)
        self.convergence_table.setHorizontalHeaderLabels(
            [
                "Family",
                "Sweep step",
                "Residual",
                "Tail / order delta",
                "Q residual",
                "State",
            ]
        )
        self.convergence_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.convergence_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.convergence_table.verticalHeader().setVisible(False)
        self.convergence_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.convergence_table.horizontalHeader().setStretchLastSection(True)
        convergence_layout.addWidget(self.convergence_table)
        self.tabs.addTab(convergence_panel, "Residual convergence")

        tab_tooltips = (
            "Interferometer network and sampled PNR outputs",
            "Integrated complex field in two dimensions",
            "Three-dimensional optical intensity surface",
            "Detector waveform and reconstructed state",
            "Partial measurement and GKP conditioning",
            "Output-port response and phase fringe",
            "QD-array source modes and photon statistics",
            "Source-state model comparison",
            "Target unitary, graph, decomposition, and GBS program",
            "Systematic Cartesian combinations of two model parameters",
            "Fock and physical residual convergence",
        )
        for index, tooltip in enumerate(tab_tooltips):
            self.tabs.setTabToolTip(index, tooltip)

        self.interpretation_label = QLabel(
            "Directional couplers are linear optical elements. Gaussian resources come from the "
            "squeezed source model. The detector Wigner map is reconstructed from the tracked "
            "state and detector efficiency; optical intensity alone does not determine it."
        )
        self.interpretation_label.setWordWrap(True)
        layout.addWidget(self.interpretation_label)

    def set_quantum_display_mode(self, mode: str) -> None:
        allowed = {
            "Probability amplitude",
            "Photon number / HOM",
            "Photon number / collapse",
            "Photon intensity",
        }
        self.quantum_display_mode = mode if mode in allowed else "Probability amplitude"
        self.diagram.set_display_mode(self.quantum_display_mode)

    def set_compact_mode(self, enabled: bool) -> None:
        """Reduce minimum geometry for laptop-height displays."""

        histograms = (
            self.network_sampling_histogram,
            self.field_sampling_histogram,
            self.surface_sampling_histogram,
        )
        if enabled:
            self.setMinimumHeight(210)
            self.setMinimumWidth(0)
            self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
            self.diagram.setMinimumHeight(145)
            self.diagram.setMinimumWidth(0)
            self.metrics_table.verticalHeader().setDefaultSectionSize(36)
            self.metrics_table.horizontalHeader().setMinimumSectionSize(40)
            self.metrics_table.setMinimumHeight(128)
            self.metrics_table.setMaximumHeight(139)
            self.metrics_table.setSizePolicy(
                QSizePolicy.Policy.Ignored,
                QSizePolicy.Policy.Fixed,
            )
            self.tabs.setMinimumHeight(125)
            self.tabs.tabBar().setUsesScrollButtons(True)
            self.tabs.tabBar().setElideMode(Qt.TextElideMode.ElideRight)
            self.tabs.tabBar().setExpanding(False)
            short_tabs = (
                "Network",
                "Field 2D",
                "Surface 3D",
                "Detector",
                "GKP / PNR",
                "Ports",
                "Sources",
                "Comparison",
                "GBS Program",
                "Study",
                "Convergence",
            )
            for index, text in enumerate(short_tabs):
                self.tabs.setTabText(index, text)
            self.tabs.setSizePolicy(
                QSizePolicy.Policy.Ignored,
                QSizePolicy.Policy.Ignored,
            )
            self.interpretation_label.setMaximumHeight(26)
            for histogram in histograms:
                histogram.setMinimumWidth(96)
                histogram.setMaximumWidth(145)
        else:
            self.setMinimumHeight(360)
            self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
            self.diagram.setMinimumHeight(360)
            self.metrics_table.verticalHeader().setDefaultSectionSize(52)
            self.metrics_table.horizontalHeader().setMinimumSectionSize(70)
            self.metrics_table.setMinimumHeight(184)
            self.metrics_table.setMaximumHeight(205)
            self.metrics_table.setSizePolicy(
                QSizePolicy.Policy.Expanding,
                QSizePolicy.Policy.Preferred,
            )
            self.tabs.setMinimumHeight(0)
            self.tabs.tabBar().setExpanding(True)
            full_tabs = (
                "Network",
                "Integrated field 2D",
                "Intensity surface 3D",
                "Waveform detector",
                "Partial measurement / GKP",
                "Port response",
                "Source supermodes",
                "Source comparison",
                "GBS Program",
                "Parameter Study",
                "Residual convergence",
            )
            for index, text in enumerate(full_tabs):
                self.tabs.setTabText(index, text)
            self.tabs.setSizePolicy(
                QSizePolicy.Policy.Preferred,
                QSizePolicy.Policy.Preferred,
            )
            self.interpretation_label.setMaximumHeight(16777215)
            for histogram in histograms:
                histogram.setMinimumWidth(118)
                histogram.setMaximumWidth(190)

    @staticmethod
    def _new_plot(x_label: str, y_label: str) -> pg.PlotWidget:
        plot = pg.PlotWidget()
        plot.setBackground("#090d10")
        plot.showGrid(x=True, y=True, alpha=0.14)
        plot.setLabel("bottom", x_label)
        plot.setLabel("left", y_label)
        for axis_name in ("bottom", "left", "top", "right"):
            axis = plot.getAxis(axis_name)
            axis.setPen(pg.mkPen("#4a5c63"))
            axis.setTextPen(pg.mkPen("#9babb1"))
        return plot

    def _set_metric_values(self, values: tuple[tuple[str, ...], ...]) -> None:
        if len(values) != len(self._METRIC_TITLES):
            raise ValueError("metric rows must match the summary-table layout")
        for row, row_values in enumerate(values):
            if len(row_values) != len(self._METRIC_HEADERS):
                raise ValueError("metric columns must match the summary-table layout")
            for column, value in enumerate(row_values):
                title = self._METRIC_TITLES[row][column]
                text = str(value)
                cell = self._metric_cells[(row, column)]
                cell.setText(
                    '<span style="color:#8fa6b3;font-size:8pt;">'
                    f"{escape(title)}:</span> "
                    '<span style="color:#edf7fb;font-size:9pt;font-weight:600;">'
                    f"{escape(text)}</span>"
                )
                cell.setToolTip(f"{title}: {text}")

    def set_result(self, result, phase_offset: float = 0.0) -> None:
        changed = result is not self.result
        self.result = result
        self.diagram.set_result(result, phase_offset)
        self.network_sampling_histogram.set_result(result)
        self.field_sampling_histogram.set_result(result)
        self.surface_sampling_histogram.set_result(result)
        self.gbs_program.set_result(result)
        self._update_circuit_field(phase_offset)
        self._update_wigner(phase_offset)
        self._update_partial_measurement(phase_offset)
        if self.quantum_display_mode == "Photon number / HOM":
            self.interpretation_label.setText(
                "Joint photon-number view: after a balanced first coupler, indistinguishable "
                "|1,1> inputs form a coherent |2,0>/|0,2> superposition. P11 measures the "
                "coincidence channel and vanishes at the ideal Hong-Ou-Mandel point."
            )
        elif self.quantum_display_mode == "Photon number / collapse":
            self.interpretation_label.setText(
                "Measurement view: the state remains a coherent Fock superposition inside "
                "the MZI, then the output display selects one possible number-resolving "
                "detector result. The selected branch is an illustrative Born-rule outcome; "
                "the probabilities remain visible in the labels."
            )
        elif self.quantum_display_mode == "Photon intensity":
            self.interpretation_label.setText(
                "First-order intensity view: <n_top>=<n_bottom>=1 after an ideal balanced "
                "coupler for both the HOM state and an apparent one-per-arm pattern. Intensity "
                "alone cannot determine P11; use Photon number / HOM for joint statistics."
            )
        elif source_state_spec(result.params.source_state).single_excitation:
            stats = result.input_photon_statistics or {}
            entering = tuple(stats.get("mzi_input_probabilities", (0.0, 1.0, 0.0)))
            self.interpretation_label.setText(
                "Coherent single-photon view: brightness is |psi(x,y,t)|^2 and hue is "
                "the complex phase. Simultaneous packets on several rails are amplitudes "
                "of one photon in quantum superposition, not multiple classical photons. "
                f"The pulse mixture entering this MZI is P0={entering[0]:.3f}, "
                f"P1={entering[1]:.3f}, P2={entering[2]:.3f}."
            )
        else:
            mode_description = (
                "occupied supermode set"
                if result.params.source_sampling_mode == "simultaneous_modes"
                else "occupied spatiotemporal mode"
            )
            self.interpretation_label.setText(
                f"{_source_packet_label(result.params.source_state).capitalize()}: the moving "
                f"brightness shows the {mode_description} and hue shows its complex "
                "phase. For zero-mean squeezed and GKP resources this is a mode/covariance "
                "envelope, not a classical mean electric field."
            )
        if changed:
            self._update_static_plots()
            self._update_metrics()
            self._update_source_comparison_table()
            self._update_convergence_table()

    def _update_wigner(self, phase_offset: float) -> None:
        if self.result is None:
            return
        if self.result.params.circuit_kind in {"multimode_identity", "addressable_mesh"} or (
            self.result.params.circuit_kind == "integrated_directional_coupler"
            and self.result.output_amplitudes.size > 2
        ):
            self._update_multimode_wigner(phase_offset)
            return
        wigner = self.result.wigner_at_phase(phase_offset)
        xmin, xmax = self.result.alpha_real[[0, -1]]
        ymin, ymax = self.result.alpha_imag[[0, -1]]
        self.detector_waveform.setData(self._signed_rgba(wigner))
        self.detector_waveform.setOverlay(
            {
                "overlay_kind": "phase_space_detector",
                "title": (
                    f"Effective detector {self.result.params.selected_output_port + 1}: "
                    f"eta={self.result.params.detector_efficiency:.3f}, "
                    f"<n>={self.result.detector_mean_photons:.4f}"
                ),
                "x_min": float(xmin),
                "x_max": float(xmax),
                "y_min": float(ymin),
                "y_max": float(ymax),
            }
        )
        self.detector_label.setText(
            f"Selected detector receives <n>={self.result.detector_mean_photons:.5f}. "
            f"Wmin={float(np.min(wigner)):.5f}; "
            f"negative volume={self.result.wigner_negativity:.5f}. "
            "This phase-space observable uses the "
            "mode's tracked amplitude/covariance and detector loss, not intensity alone."
        )

    def _update_multimode_wigner(self, phase_offset: float) -> None:
        result = self.result
        mosaic, port_wigners, _ = self._multimode_wigner_mosaic(phase_offset)
        selected_wigner = port_wigners[result.params.selected_output_port]
        selected_negativity = self._wigner_negativity(selected_wigner)
        global_min = float(np.min(mosaic))
        global_negativity = self._wigner_negativity(mosaic)
        self.detector_waveform.setData(self._signed_rgba(mosaic))
        port_summary = ", ".join(
            f"{value:.3f}" for value in result.params.detector_efficiency * result.port_probabilities
        )
        self.detector_waveform.setOverlay(
            {
                "overlay_kind": "multimode_phase_space_detector",
                "title": (
                    f"Multimode detector strip: eta={result.params.detector_efficiency:.3f}, "
                    f"selected port {result.params.selected_output_port + 1}"
                ),
            }
        )
        self.detector_label.setText(
            f"Mesh detector modes <n>=[{port_summary}]. "
            f"Selected port {result.params.selected_output_port + 1} receives "
            f"<n>={result.detector_mean_photons:.5f}; "
            f"Wmin={float(np.min(selected_wigner)):.5f}; "
            f"selected negative volume={selected_negativity:.5f}; "
            f"strip Wmin={global_min:.5f}; "
            f"strip negative volume={global_negativity:.5f}."
        )

    def _multimode_wigner_mosaic(self, phase_offset: float) -> tuple[np.ndarray, list[np.ndarray], list[str]]:
        result = self.result
        port_wigners = []
        tile_labels = [f"p{index + 1}" for index in range(result.output_amplitudes.size)]
        if result.params.source_state in {"squeezed_gaussian", "amplitude_squeezed_array"}:
            for port in range(result.output_amplitudes.size):
                covariance = result.params.detector_efficiency * result.output_covariance[
                    2 * port : 2 * port + 2,
                    2 * port : 2 * port + 2,
                ] + (1.0 - result.params.detector_efficiency) * 0.25 * np.eye(2)
                rotated = self._rotate_single_covariance(covariance, -float(phase_offset))
                port_wigners.append(gaussian_wigner(rotated, result.alpha_real, result.alpha_imag))
        elif result.params.source_state == "heralded_gkp":
            total_count = sum(int(max(0, count)) for count in result.params.pnr_herald_pattern)
            for port in range(result.output_amplitudes.size):
                gkp_wigner = finite_energy_gkp_wigner(
                    result.alpha_real,
                    result.alpha_imag,
                    logical_bit=(port + total_count) % 2,
                    squeeze_db=result.params.amplitude_squeeze_db,
                    phase_offset=phase_offset + result.gkp_feedforward_phase,
                )
                covariance = result.params.detector_efficiency * result.output_covariance[
                    2 * port : 2 * port + 2,
                    2 * port : 2 * port + 2,
                ] + (1.0 - result.params.detector_efficiency) * 0.25 * np.eye(2)
                background = gaussian_wigner(
                    self._rotate_single_covariance(covariance, -float(phase_offset)),
                    result.alpha_real,
                    result.alpha_imag,
                )
                port_wigners.append(
                    result.pnr_herald_weight * gkp_wigner
                    + (1.0 - result.pnr_herald_weight) * background
                )
        else:
            for port, amplitude in enumerate(result.output_amplitudes):
                detector_amplitude = (
                    np.sqrt(result.params.detector_efficiency)
                    * amplitude
                    * np.exp(-1j * float(phase_offset))
                )
                detector_photons = float(
                    result.params.detector_efficiency * result.port_probabilities[port]
                )
                if source_state_spec(result.params.source_state).single_excitation:
                    port_wigners.append(
                        fock_mixture_wigner(
                            self._detected_number_distribution(detector_photons),
                            result.alpha_real,
                            result.alpha_imag,
                        )
                    )
                else:
                    port_wigners.append(
                        output_wigner(
                            result.params.source_state,
                            detector_amplitude,
                            detector_photons,
                            result.alpha_real,
                            result.alpha_imag,
                        )
                    )
            if source_state_spec(result.params.source_state).single_excitation:
                collective_mean = float(
                    result.params.detector_efficiency * np.sum(result.port_probabilities)
                )
                port_wigners.append(
                    fock_mixture_wigner(
                        self._detected_number_distribution(collective_mean),
                        result.alpha_real,
                        result.alpha_imag,
                    )
                )
                tile_labels.append("mesh")
        spacer = np.zeros((result.alpha_imag.size, 3), dtype=float)
        pieces = []
        for index, wigner in enumerate(port_wigners):
            pieces.append(wigner)
            if index + 1 < len(port_wigners):
                pieces.append(spacer)
        return np.concatenate(pieces, axis=1), port_wigners, tile_labels

    def _detected_number_distribution(self, detected_mean: float) -> tuple[float, ...]:
        statistics = self.result.input_photon_statistics or {}
        source = tuple(statistics.get("source_probabilities", (0.0, 1.0, 0.0)))
        source_mean = float(statistics.get("source_mean_photons", 1.0))
        throughput = (
            float(np.clip(detected_mean / source_mean, 0.0, 1.0))
            if source_mean > 1e-15
            else 0.0
        )
        p0, p1, p2 = source
        return (
            p0 + p1 * (1.0 - throughput) + p2 * (1.0 - throughput) ** 2,
            p1 * throughput + 2.0 * p2 * throughput * (1.0 - throughput),
            p2 * throughput**2,
        )

    def _wigner_negativity(self, wigner: np.ndarray) -> float:
        result = self.result
        if result.alpha_real.size < 2:
            return 0.0
        spacing = float(result.alpha_real[1] - result.alpha_real[0])
        return float(np.sum(np.clip(-wigner, 0.0, None)) * spacing**2)

    @staticmethod
    def _rotate_single_covariance(covariance: np.ndarray, angle: float) -> np.ndarray:
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        return rotation @ covariance @ rotation.T

    def _update_partial_measurement(self, phase_offset: float) -> None:
        if self.result is None:
            return
        result = self.result
        wigner = self._selected_port_wigner(phase_offset)
        q_axis = result.alpha_real
        p_axis = result.alpha_imag
        if q_axis.size < 2 or p_axis.size < 2:
            return

        dp = float(p_axis[1] - p_axis[0])
        dq = float(q_axis[1] - q_axis[0])
        q_marginal = np.sum(wigner, axis=0) * dp
        q_marginal = np.clip(q_marginal, 0.0, None)
        norm = float(np.sum(q_marginal) * dq)
        if norm > 1e-15:
            q_marginal = q_marginal / norm

        p_marginal = np.sum(wigner, axis=1) * dq
        p_marginal = np.clip(p_marginal, 0.0, None)
        p_norm = float(np.sum(p_marginal) * dp)
        if p_norm > 1e-15:
            p_marginal = p_marginal / p_norm

        logical_spacing = float(np.sqrt(np.pi / 2.0))
        stabilizer_spacing = 2.0 * logical_spacing
        peak_width, envelope_width = self._finite_gkp_widths(result, logical_spacing)
        nearest_index = int(round(float(np.sum(q_axis * q_marginal) * dq) / logical_spacing))
        target_center = logical_spacing * nearest_index
        logical_bit = nearest_index % 2
        relation = result.gkp_codeword_herald_relation or {}
        relation_bit = int(relation.get("codeword_bit", logical_bit))
        relation_formula = str(relation.get("formula", "b_code = k_selected mod 2"))
        bin_half_width = 0.22 * logical_spacing
        in_window = np.abs(q_axis - target_center) <= bin_half_width
        post_probability = float(np.sum(q_marginal[in_window]) * dq)
        q_mean = float(np.sum(q_axis * q_marginal) * dq)
        q_variance = float(np.sum((q_axis - q_mean) ** 2 * q_marginal) * dq)
        q_sigma = float(np.sqrt(max(q_variance, 0.0)))
        modular_error = float(
            abs(
                ((q_mean - target_center + 0.5 * stabilizer_spacing) % stabilizer_spacing)
                - 0.5 * stabilizer_spacing
            )
        )
        correction_shift = float(target_center - q_mean)
        code_zero = self._finite_energy_gkp_codeword(
            q_axis,
            logical_bit=0,
            logical_spacing=logical_spacing,
            peak_width=peak_width,
            envelope_width=envelope_width,
        )
        code_one = self._finite_energy_gkp_codeword(
            q_axis,
            logical_bit=1,
            logical_spacing=logical_spacing,
            peak_width=peak_width,
            envelope_width=envelope_width,
        )
        zero_overlap = float(np.sum(q_marginal * code_zero) * dq)
        one_overlap = float(np.sum(q_marginal * code_one) * dq)
        overlap_total = zero_overlap + one_overlap + 1e-15
        zero_likelihood = zero_overlap / overlap_total
        one_likelihood = one_overlap / overlap_total
        p_grid = self._finite_energy_gkp_comb(
            p_axis,
            spacing=logical_spacing,
            peak_width=peak_width,
            envelope_width=envelope_width,
        )
        p_grid_overlap = float(np.sum(p_marginal * p_grid) * dp)
        p_nearest = logical_spacing * round(float(np.sum(p_axis * p_marginal) * dp) / logical_spacing)
        p_window = np.abs(p_axis - p_nearest) <= bin_half_width
        p_stabilizer_probability = float(np.sum(p_marginal[p_window]) * dp)

        self.partial_measurement_plot.clear()
        self.partial_measurement_plot.plot(
            q_axis,
            q_marginal,
            pen=pg.mkPen("#69d2ff", width=2.0),
            fillLevel=0.0,
            brush=pg.mkBrush(105, 210, 255, 45),
        )
        window_region = pg.LinearRegionItem(
            values=(target_center - bin_half_width, target_center + bin_half_width),
            orientation=pg.LinearRegionItem.Vertical,
            movable=False,
            brush=pg.mkBrush(255, 205, 70, 42),
            pen=pg.mkPen(255, 210, 70, 150),
        )
        self.partial_measurement_plot.addItem(window_region)
        mean_line = pg.InfiniteLine(
            pos=q_mean,
            angle=90,
            pen=pg.mkPen("#ffffff", width=1.2, style=Qt.PenStyle.DashLine),
        )
        self.partial_measurement_plot.addItem(mean_line)
        self.partial_measurement_plot.setTitle(
            f"GKP q syndrome | port {result.params.selected_output_port + 1}, "
            f"decode={logical_bit}, herald code={relation_bit}, correction={correction_shift:+.4f}, "
            f"ff phase={result.gkp_feedforward_phase:+.3f}",
            color="#dce8ef",
            size="10pt",
        )

        self.gkp_grid_plot.clear()
        min_k = int(np.floor((q_axis[0] - logical_spacing) / logical_spacing))
        max_k = int(np.ceil((q_axis[-1] + logical_spacing) / logical_spacing))
        for k_value in range(min_k, max_k + 1):
            logical_family = k_value % 2
            color = (105, 210, 255, 70) if logical_family == 0 else (255, 202, 100, 70)
            self.gkp_grid_plot.addItem(
                pg.InfiniteLine(
                    pos=k_value * logical_spacing,
                    angle=90,
                    pen=pg.mkPen(color, width=1.0, style=Qt.PenStyle.DotLine),
                )
            )
        self.gkp_grid_plot.plot(
            q_axis,
            code_zero / (float(np.max(code_zero)) + 1e-15),
            pen=pg.mkPen("#69d2ff", width=2.0),
        )
        self.gkp_grid_plot.plot(
            q_axis,
            code_one / (float(np.max(code_one)) + 1e-15),
            pen=pg.mkPen("#ffca64", width=2.0),
        )
        self.gkp_grid_plot.plot(
            q_axis,
            q_marginal / (float(np.max(q_marginal)) + 1e-15),
            pen=pg.mkPen("#bd9cff", width=1.5),
        )
        self.gkp_grid_plot.setYRange(0.0, 1.08, padding=0.0)
        self.gkp_grid_plot.setTitle(
            f"Finite-energy GKP over ideal comb overlay | P(0_L)={zero_likelihood:.3f}, P(1_L)={one_likelihood:.3f}",
            color="#dce8ef",
            size="10pt",
        )
        readiness = self._gkp_readiness_label(
            post_probability,
            p_stabilizer_probability,
            modular_error,
            q_sigma,
            logical_spacing,
        )
        self.partial_measurement_label.setText(
            f"Selected port {result.params.selected_output_port + 1} finite-energy square GKP decode. "
            "Dotted blue/gold markers are the perfect infinite-energy comb reference only; "
            f"Logical spacing={logical_spacing:.4f}, stabilizer spacing={stabilizer_spacing:.4f}. "
            f"Nearest code bin q={target_center:.4f} -> logical |{logical_bit}_L>; "
            f"herald relation {relation_formula} -> |{relation_bit}_L>; "
            f"q post-selection={post_probability:.5f}; p stabilizer window={p_stabilizer_probability:.5f}; "
            f"PNR pattern={result.params.pnr_herald_pattern} on modes="
            f"{tuple(mode + 1 for mode in result.pnr_herald_modes)}; "
            f"P_PNR={result.pnr_herald_probability:.5g}; "
            f"GKP weight={result.pnr_herald_weight:.4f}; "
            f"P(0_L)={zero_likelihood:.4f}, P(1_L)={one_likelihood:.4f}; "
            f"q mean={q_mean:.4f}; sigma={q_sigma:.4f}; "
            f"modular offset={modular_error:.4f}; correction shift={correction_shift:+.4f}; "
            f"feedforward phase={result.gkp_feedforward_phase:+.5f} rad; "
            f"phase multiplier={result.params.gkp_phase_multiplier:.3f}; "
            f"p-grid overlap={p_grid_overlap:.5f}. {readiness}"
        )

    def _finite_gkp_widths(self, result, logical_spacing: float) -> tuple[float, float]:
        if result.params.source_state == "squeezed_gaussian":
            resource_squeezing = float(result.params.squeeze_parameter)
        elif result.params.source_state in {"amplitude_squeezed_array", "heralded_gkp"}:
            resource_squeezing = float(result.params.amplitude_squeeze_db) * np.log(10.0) / 20.0
        elif source_state_spec(result.params.source_state).single_excitation:
            resource_squeezing = 0.85
        else:
            resource_squeezing = 0.45
        detector_broadening = np.sqrt(max(1.0 - result.params.detector_efficiency, 0.0))
        peak_width = logical_spacing * (0.10 + 0.30 * np.exp(-resource_squeezing))
        peak_width += 0.08 * logical_spacing * detector_broadening
        peak_width = float(np.clip(peak_width, 0.045 * logical_spacing, 0.42 * logical_spacing))
        envelope_width = float(
            max(
                3.0 * logical_spacing,
                result.params.wigner_extent,
                logical_spacing * (2.6 + 1.4 * resource_squeezing),
            )
        )
        return peak_width, envelope_width

    def _finite_energy_gkp_codeword(
        self,
        axis: np.ndarray,
        *,
        logical_bit: int,
        logical_spacing: float,
        peak_width: float,
        envelope_width: float,
    ) -> np.ndarray:
        centers = self._gkp_centers(axis, logical_spacing, offset=logical_bit)
        distribution = np.zeros_like(axis, dtype=float)
        for center in centers:
            envelope = np.exp(-0.5 * (center / envelope_width) ** 2)
            distribution += envelope * np.exp(-0.5 * ((axis - center) / peak_width) ** 2)
        return self._normalize_density(axis, distribution)

    def _finite_energy_gkp_comb(
        self,
        axis: np.ndarray,
        *,
        spacing: float,
        peak_width: float,
        envelope_width: float,
    ) -> np.ndarray:
        min_k = int(np.floor((axis[0] - spacing) / spacing))
        max_k = int(np.ceil((axis[-1] + spacing) / spacing))
        distribution = np.zeros_like(axis, dtype=float)
        for k_value in range(min_k, max_k + 1):
            center = k_value * spacing
            envelope = np.exp(-0.5 * (center / envelope_width) ** 2)
            distribution += envelope * np.exp(-0.5 * ((axis - center) / peak_width) ** 2)
        return self._normalize_density(axis, distribution)

    @staticmethod
    def _gkp_centers(axis: np.ndarray, logical_spacing: float, *, offset: int) -> list[float]:
        min_k = int(np.floor((axis[0] / logical_spacing - offset) / 2.0)) - 1
        max_k = int(np.ceil((axis[-1] / logical_spacing - offset) / 2.0)) + 1
        return [(2 * k_value + offset) * logical_spacing for k_value in range(min_k, max_k + 1)]

    @staticmethod
    def _normalize_density(axis: np.ndarray, distribution: np.ndarray) -> np.ndarray:
        if axis.size < 2:
            return distribution
        spacing = float(axis[1] - axis[0])
        area = float(np.sum(distribution) * spacing)
        if area <= 1e-15:
            return distribution
        return distribution / area

    def _selected_port_wigner(self, phase_offset: float) -> np.ndarray:
        result = self.result
        if result.params.source_state in {"squeezed_gaussian", "amplitude_squeezed_array"}:
            if result.params.circuit_kind in {"multimode_identity", "addressable_mesh"} or (
                result.params.circuit_kind == "integrated_directional_coupler"
                and result.output_amplitudes.size > 2
            ):
                port = result.params.selected_output_port
                covariance = result.params.detector_efficiency * result.output_covariance[
                    2 * port : 2 * port + 2,
                    2 * port : 2 * port + 2,
                ] + (1.0 - result.params.detector_efficiency) * 0.25 * np.eye(2)
                covariance = self._rotate_single_covariance(covariance, -float(phase_offset))
                return gaussian_wigner(covariance, result.alpha_real, result.alpha_imag)
            return result.wigner_at_phase(phase_offset)
        if result.params.source_state == "heralded_gkp":
            relation = result.gkp_codeword_herald_relation or {}
            gkp_wigner = finite_energy_gkp_wigner(
                result.alpha_real,
                result.alpha_imag,
                logical_bit=int(relation.get("codeword_bit", result.params.selected_output_port % 2)),
                squeeze_db=result.params.amplitude_squeeze_db,
                phase_offset=phase_offset + result.gkp_feedforward_phase,
            )
            port = result.params.selected_output_port
            covariance = result.params.detector_efficiency * result.output_covariance[
                2 * port : 2 * port + 2,
                2 * port : 2 * port + 2,
            ] + (1.0 - result.params.detector_efficiency) * 0.25 * np.eye(2)
            background = gaussian_wigner(
                self._rotate_single_covariance(covariance, -float(phase_offset)),
                result.alpha_real,
                result.alpha_imag,
            )
            return (
                result.pnr_herald_weight * gkp_wigner
                + (1.0 - result.pnr_herald_weight) * background
            )
        selected_alpha = self._selected_alpha(phase_offset)
        selected_photons = float(
            result.params.detector_efficiency
            * result.port_probabilities[result.params.selected_output_port]
        )
        if source_state_spec(result.params.source_state).single_excitation:
            return fock_mixture_wigner(
                self._detected_number_distribution(selected_photons),
                result.alpha_real,
                result.alpha_imag,
            )
        return output_wigner(
            result.params.source_state,
            selected_alpha,
            selected_photons,
            result.alpha_real,
            result.alpha_imag,
        )

    def _selected_alpha(self, phase_offset: float) -> complex:
        result = self.result
        if result.params.source_state in {
            "squeezed_gaussian",
            "amplitude_squeezed_array",
            "heralded_gkp",
        }:
            return 0.0j
        return (
            np.sqrt(result.params.detector_efficiency)
            * result.output_amplitudes[result.params.selected_output_port]
            * np.exp(-1j * float(phase_offset))
        )

    @staticmethod
    def _gkp_readiness_label(
        q_post_probability: float,
        p_stabilizer_probability: float,
        modular_error: float,
        q_sigma: float,
        logical_spacing: float,
    ) -> str:
        if (
            q_post_probability > 0.30
            and p_stabilizer_probability > 0.20
            and modular_error < 0.12 * logical_spacing
        ):
            return "GKP status: accepted finite-energy code bin with a defined correction syndrome."
        if q_sigma < 0.28 * logical_spacing and q_post_probability > 0.18:
            return "GKP status: candidate bin; p-stabilizer evidence is still weak."
        return "GKP status: rejected or low-confidence bin; apply more squeezing, mesh tuning, or post-selection."

    def _update_circuit_field(self, phase_offset: float) -> None:
        if self.result is None:
            return
        if self.result.params.circuit_kind in {"multimode_identity", "addressable_mesh"} or (
            self.result.params.circuit_kind == "integrated_directional_coupler"
            and self.result.output_amplitudes.size > 2
        ):
            self._update_multimode_field(phase_offset)
            return
        field = self.result.circuit_field
        animated = field.psi * np.exp(-1j * float(phase_offset))
        animated = animated * self._traveling_packet_envelope(
            field.grid.x,
            phase_offset,
            self.result.params.source_state,
        )[np.newaxis, :]
        two_photon = (self.result.anti_classical_diagnostics or {}).get("two_photon", {})
        first_hom = two_photon.get("first_coupler_hom")
        number_view = self.quantum_display_mode in {
            "Photon number / HOM",
            "Photon number / collapse",
            "Photon intensity",
        }
        if number_view and first_hom:
            if self.quantum_display_mode == "Photon intensity":
                displayed_intensity = self._two_photon_rail_intensity(
                    field,
                    phase_offset,
                    first_hom,
                    two_photon.get("quantum_probabilities", {}),
                )
                rgba = self._intensity_rgba(displayed_intensity)
            else:
                rgba, displayed_intensity = self._two_photon_fock_visual(
                    field,
                    phase_offset,
                    first_hom,
                    two_photon.get("quantum_probabilities", {}),
                    collapse=self.quantum_display_mode == "Photon number / collapse",
                )
        else:
            displayed_intensity = np.abs(animated) ** 2
            rgba = self._phase_intensity_rgba(animated)
        self.field_image.setImage(rgba, autoLevels=False)
        x0, x1 = field.grid.x[[0, -1]]
        y0, y1 = field.grid.y[[0, -1]]
        self.field_image.setRect(QRectF(x0, y0, x1 - x0, y1 - y0))
        metadata = field.metadata
        for label in self.hom_field_labels:
            label.setVisible(False)
        self._set_multimode_regions([], [])
        self._set_multimode_channel_curves(field.grid.x, [])
        self.upper_guide_curve.setData(field.grid.x, metadata["upper_center"])
        self.lower_guide_curve.setData(field.grid.x, metadata["lower_center"])
        for region, limits in zip(self.coupler_regions, metadata["coupler_regions"]):
            region.setRegion(limits)
        self.phase_region.setVisible(True)
        self.phase_region.setRegion(metadata["phase_region"])
        reflectivities = metadata["effective_reflectivities"]
        mode_report = metadata.get("waveguide_mode_report", {})
        loss_report = metadata.get("loss_dispersion_report", {})
        vector_report = metadata.get("vector_maxwell_report", {})
        q_report = metadata.get("begehr_robin_q_report", {})
        if source_state_spec(self.result.params.source_state).single_excitation:
            entering = tuple(
                (self.result.input_photon_statistics or {}).get(
                    "mzi_input_probabilities",
                    (0.0, 1.0, 0.0),
                )
            )
            state_title = (
                "coherent |1> wave packet "
                f"Pin=({entering[0]:.2f},{entering[1]:.2f},{entering[2]:.2f})"
            )
        else:
            state_title = _source_packet_label(self.result.params.source_state)
        input_rails = np.abs(self.result.input_amplitudes[:2]) ** 2
        input_rails /= float(np.sum(input_rails)) + 1e-15
        output_rails = np.asarray(self.result.port_probabilities[:2], dtype=float)
        output_rails /= float(np.sum(output_rails)) + 1e-15
        state_title += (
            f" | rails T/B {input_rails[0]:.2f}/{input_rails[1]:.2f}"
            f" -> {output_rails[0]:.2f}/{output_rails[1]:.2f}"
        )
        if first_hom and number_view:
            first_probabilities = first_hom["output_probabilities"]
            arm_top = float(first_hom["mean_top_photons"])
            arm_bottom = float(first_hom["mean_bottom_photons"])
            if self.quantum_display_mode in {
                "Photon number / HOM",
                "Photon number / collapse",
            }:
                state_title = (
                    "joint Fock superposition after BS1: "
                    f"P20={float(first_probabilities.get((2, 0), 0.0)):.2f}, "
                    f"P11={float(first_probabilities.get((1, 1), 0.0)):.2g}, "
                    f"P02={float(first_probabilities.get((0, 2), 0.0)):.2f}"
                )
                arm_x = 0.5 * (
                    float(metadata["coupler_regions"][0][1])
                    + float(metadata["coupler_regions"][1][0])
                )
                arm_index = int(np.argmin(np.abs(field.grid.x - arm_x)))
                upper_y = float(metadata["upper_center"][arm_index])
                lower_y = float(metadata["lower_center"][arm_index])
                labels = self.hom_field_labels
                labels[0].setText(f"|2,0>  P={float(first_probabilities.get((2, 0), 0.0)):.3f}")
                labels[1].setText(f"|1,1>  P={float(first_probabilities.get((1, 1), 0.0)):.3g}")
                labels[2].setText(f"|0,2>  P={float(first_probabilities.get((0, 2), 0.0)):.3f}")
                labels[0].setPos(arm_x, upper_y)
                labels[1].setPos(arm_x, 0.5 * (upper_y + lower_y))
                labels[2].setPos(arm_x, lower_y)
                for label in labels:
                    label.setVisible(True)
                if self.quantum_display_mode == "Photon number / collapse":
                    selected = self._select_fock_outcome(
                        two_photon.get("quantum_probabilities", {}),
                        prefer_port=self.result.params.selected_output_port,
                    )
                    state_title += f" | detector collapse -> |{selected[0]},{selected[1]}>"
            else:
                state_title = (
                    f"first-order photon intensity after BS1: <nT,nB>=({arm_top:.2f},{arm_bottom:.2f}); "
                    "intensity alone cannot reveal P11"
                )
        title = (
            f"{state_title} | R1={reflectivities[0]:.3f}, "
            f"R2={reflectivities[1]:.3f}, n_eff={float(loss_report.get('n_eff', 0.0)):.3f}, "
            f"Q_L={float(q_report.get('q_loaded', 0.0)):.3g}, vector={vector_report.get('solver', 'n/a')}"
        )
        self.field_plot.setTitle(title, color="#dce8ef", size="10pt")

        electric = metadata.get("electric_field")
        if number_view and first_hom:
            intensity = displayed_intensity
        elif electric is not None:
            intensity = np.sum(np.abs(electric) ** 2, axis=-1)
        else:
            intensity = field.intensity
        normalized = intensity / (float(np.max(intensity)) + 1e-15)
        surface_rgba = np.moveaxis(rgba.astype(float) / 255.0, 0, 1)
        self.field_surface.setData(
            x=field.grid.x,
            y=field.grid.y,
            z=0.95 * normalized.T,
            colors=surface_rgba,
        )
        surface_quantity = (
            "joint Fock occupation density (not vector-field amplitude)"
            if self.quantum_display_mode in {"Photon number / HOM", "Photon number / collapse"}
            else "normalized |E|^2 from the TE-like vector reconstruction"
        )
        self.surface_label.setText(
            f"3D display surface: height is {surface_quantity}; "
            f"mode confinement={float(mode_report.get('confinement', 0.0)):.3f}, "
            f"loss={float(loss_report.get('loss_db_per_length', 0.0)):.4f} dB/length, "
            f"dispersion beta2={float(loss_report.get('dispersion_beta2', 0.0)):.4g}, "
            f"Begehr/Robin Q loaded={float(q_report.get('q_loaded', 0.0)):.4g}."
        )

    def _update_multimode_field(self, phase_offset: float) -> None:
        for label in self.hom_field_labels:
            label.setVisible(False)
        field = self._multimode_field(phase_offset)
        if self.quantum_display_mode == "Probability amplitude":
            displayed_intensity = np.abs(field["psi"]) ** 2
            rgba = self._phase_intensity_rgba(field["psi"])
        else:
            displayed_intensity = field["occupation_density"]
            if self.quantum_display_mode == "Photon number / collapse":
                displayed_intensity = field["collapsed_occupation_density"]
            rgba = self._intensity_rgba(displayed_intensity)
        phase_mask = np.asarray(field.get("phase_shifter_mask", ()), dtype=bool)
        has_local_phase_mask = (
            phase_mask.shape == rgba.shape[:2] and bool(np.any(phase_mask))
        )
        if has_local_phase_mask:
            rgba = np.asarray(rgba).copy()
            heater_color = np.array([255.0, 212.0, 71.0])
            rgba[phase_mask, :3] = (
                0.48 * rgba[phase_mask, :3].astype(float)
                + 0.52 * heater_color
            ).astype(np.uint8)
            rgba[phase_mask, 3] = 255
        self.field_image.setImage(rgba, autoLevels=False)
        x0, x1 = field["x"][[0, -1]]
        y0, y1 = field["y"][[0, -1]]
        self.field_image.setRect(QRectF(x0, y0, x1 - x0, y1 - y0))

        self.upper_guide_curve.setData([], [])
        self.lower_guide_curve.setData([], [])
        for region in self.coupler_regions:
            region.setRegion((0.0, 0.0))
        self._set_multimode_regions(
            field["coupler_columns"],
            () if has_local_phase_mask else field["phase_columns"],
        )
        self._set_multimode_channel_curves(field["x"], field["paths"])
        first_hom = (
            (self.result.anti_classical_diagnostics or {})
            .get("two_photon", {})
            .get("first_coupler_hom")
        )
        if (
            first_hom
            and self.quantum_display_mode
            in {"Photon number / HOM", "Photon number / collapse"}
            and len(field["coupler_columns"]) > 0
            and np.asarray(field["paths"]).shape[0] >= 2
        ):
            probabilities = first_hom["output_probabilities"]
            label_x = float(field["coupler_columns"][0]) + 0.32
            x_index = int(np.argmin(np.abs(field["x"] - label_x)))
            paths = np.asarray(field["paths"])
            upper_y = float(paths[0, x_index])
            lower_y = float(paths[1, x_index])
            labels = self.hom_field_labels
            labels[0].setText(
                f"|2,0> P={float(probabilities.get((2, 0), 0.0)):.3f}"
            )
            labels[1].setText(
                f"|1,1> P={float(probabilities.get((1, 1), 0.0)):.3g}"
            )
            labels[2].setText(
                f"|0,2> P={float(probabilities.get((0, 2), 0.0)):.3f}"
            )
            labels[0].setPos(label_x, upper_y)
            labels[1].setPos(label_x, 0.5 * (upper_y + lower_y))
            labels[2].setPos(label_x, lower_y)
            for label in labels:
                label.setVisible(True)
        entering = tuple(
            (self.result.input_photon_statistics or {}).get(
                "mzi_input_probabilities",
                (0.0, 1.0, 0.0),
            )
        )
        packet_title = _source_packet_label(self.result.params.source_state)
        if source_state_spec(self.result.params.source_state).single_excitation:
            packet_title += f" Pin=({entering[0]:.2f},{entering[1]:.2f},{entering[2]:.2f})"
        view_title = {
            "Probability amplitude": "complex probability amplitude",
            "Photon intensity": "marginal photon intensity",
            "Photon number / HOM": "Fock occupation density (local-pair HOM diagnostic)",
            "Photon number / collapse": "PNR collapse outcome after the mesh",
        }.get(self.quantum_display_mode, self.quantum_display_mode)
        layer_kind = (
            "DC layers"
            if self.result.params.circuit_kind == "integrated_directional_coupler"
            else "BS layers"
        )
        self.field_plot.setTitle(
            packet_title + f" | {view_title} | "
            f"{self.result.output_amplitudes.size} channels, "
            f"{len(field['coupler_columns'])} {layer_kind}"
            + (
                f" | worst cell R_M={float(field.get('worst_cell_maxwell', 0.0)):.3g}"
                if _physical_mesh_report(self.result)
                else ""
            ),
            color="#dce8ef",
            size="10pt",
        )

        intensity = displayed_intensity
        normalized = intensity / (float(np.max(intensity)) + 1e-15)
        surface_rgba = np.moveaxis(rgba.astype(float) / 255.0, 0, 1)
        self.field_surface.setData(
            x=field["x"],
            y=field["y"],
            z=0.95 * normalized.T,
            colors=surface_rgba,
        )
        physical_suffix = ""
        if _physical_mesh_report(self.result):
            physical_suffix = (
                f" Cellwise Maxwell max={float(field.get('worst_cell_maxwell', 0.0)):.4g}; "
                f"minimum cell transmission={float(field.get('minimum_cell_transmission', 1.0)):.4f}."
            )
        self.surface_label.setText(
            f"3D display surface: height is {view_title}; phase color is used only in "
            f"Probability amplitude view.{physical_suffix}"
        )

    def _multimode_field(self, phase_offset: float) -> dict:
        result = self.result
        stored = result.circuit_field
        stored_metadata = stored.metadata
        if stored_metadata.get("field_kind") in {
            "addressable_mesh_n_rail_scalar_envelope",
            "integrated_directional_mesh_n_rail_scalar_envelope",
        }:
            packet = self._traveling_packet_envelope(
                stored.grid.x,
                phase_offset,
                result.params.source_state,
            )
            vector_report = stored_metadata.get("vector_maxwell_report", {})
            physical = (
                stored_metadata.get("integrated_directional_mesh_physical_report", {})
                or stored_metadata.get("addressable_mesh_physical_report", {})
            )
            return {
                "x": stored.grid.x,
                "y": stored.grid.y,
                "centers": np.asarray(stored_metadata.get("channel_centers", ())),
                "paths": np.asarray(stored_metadata.get("channel_paths", ())),
                "psi": (
                    stored.psi
                    * np.exp(-1j * float(phase_offset))
                    * packet[np.newaxis, :]
                ),
                "occupation_density": (
                    np.asarray(stored_metadata.get("occupation_density", stored.intensity))
                    * packet[np.newaxis, :] ** 2
                ),
                "collapsed_occupation_density": (
                    np.asarray(
                        stored_metadata.get(
                            "collapsed_occupation_density",
                            stored.intensity,
                        )
                    )
                    * packet[np.newaxis, :] ** 2
                ),
                "phase_columns": tuple(stored_metadata.get("phase_columns", ())),
                "phase_shifter_centers": tuple(
                    stored_metadata.get("phase_shifter_centers", ())
                ),
                "phase_shifter_elements": tuple(
                    stored_metadata.get("phase_shifter_elements", ())
                ),
                "coupler_columns": tuple(stored_metadata.get("coupler_columns", ())),
                "worst_cell_maxwell": float(
                    vector_report.get("worst_cell_equation_residual", 0.0)
                ),
                "minimum_cell_transmission": float(
                    physical.get("minimum_cell_power_transmission", 1.0)
                ),
                "phase_shifter_mask": np.asarray(
                    stored_metadata.get("phase_shifter_mask", ()),
                    dtype=bool,
                ),
            }
        channel_count = result.output_amplitudes.size
        x = np.linspace(0.0, 12.0, max(160, result.params.field_nx))
        y_extent = max(1.6, 0.22 * channel_count + 0.6)
        y = np.linspace(-y_extent, y_extent, max(80, result.params.field_ny))
        x_grid, y_grid = np.meshgrid(x, y)
        centers = np.linspace(-0.72 * y_extent, 0.72 * y_extent, channel_count)
        if channel_count > 1:
            spacing = float(np.min(np.diff(centers)))
            guide_width = min(result.params.guide_width, 0.34 * spacing)
        else:
            guide_width = result.params.guide_width
        guide_width = max(0.055, guide_width)

        carrier = np.exp(1j * (result.params.propagation_beta * x - float(phase_offset)))
        carrier = carrier * self._traveling_packet_envelope(
            x,
            phase_offset,
            result.params.source_state,
        )
        psi = np.zeros((y.size, x.size), dtype=np.complex128)
        layer_count = _InterferometerDiagram._mesh_layer_count(result)
        coupler_columns = tuple(np.linspace(3.2, 8.8, layer_count))
        split_index = max(1, layer_count // 2)
        if split_index < layer_count:
            phase_columns = (
                float(0.5 * (coupler_columns[split_index - 1] + coupler_columns[split_index])),
            )
        else:
            phase_columns = (6.0,)
        integrated_directional = (
            result.params.circuit_kind == "integrated_directional_coupler"
        )
        phase_sigma = 0.16
        coupler_sigma = max(0.18, min(0.32, 2.0 / max(layer_count, 1)))
        transition_width = max(0.22, min(0.48, 1.75 / max(layer_count, 1)))

        def smooth_switch(center: float, width: float) -> np.ndarray:
            t = np.clip((x - (center - width)) / (2.0 * width), 0.0, 1.0)
            return t * t * (3.0 - 2.0 * t)

        def smooth_bump(center: float, width: float) -> np.ndarray:
            t = np.clip((x - (center - width)) / (2.0 * width), 0.0, 1.0)
            active = ((x >= center - width) & (x <= center + width)).astype(float)
            return active * np.sin(np.pi * t) ** 2

        stage_amplitudes = np.repeat(result.input_amplitudes[:, np.newaxis], x.size, axis=1)
        current = result.input_amplitudes.astype(np.complex128)
        for layer_index, column in enumerate(coupler_columns[:split_index]):
            next_state = self._programmed_coupler_layer(current, layer_index)
            mix = smooth_switch(column, transition_width)
            stage_amplitudes = (
                (1.0 - mix)[np.newaxis, :] * stage_amplitudes
                + mix[np.newaxis, :] * next_state[:, np.newaxis]
            )
            current = next_state

        phase_mix = smooth_switch(phase_columns[0], 0.35)
        stage_amplitudes = (
            (1.0 - phase_mix)[np.newaxis, :] * stage_amplitudes
            + phase_mix[np.newaxis, :] * result.after_phase[:, np.newaxis]
        )

        current = result.after_phase.astype(np.complex128)
        for layer_index, column in enumerate(coupler_columns[split_index:], start=split_index):
            next_state = self._programmed_coupler_layer(current, layer_index)
            mix = smooth_switch(column, transition_width)
            stage_amplitudes = (
                (1.0 - mix)[np.newaxis, :] * stage_amplitudes
                + mix[np.newaxis, :] * next_state[:, np.newaxis]
            )
            current = next_state

        if len(coupler_columns) > 0:
            final_mix = smooth_switch(coupler_columns[-1], transition_width)
            stage_amplitudes = (
                (1.0 - final_mix)[np.newaxis, :] * stage_amplitudes
                + final_mix[np.newaxis, :] * result.output_amplitudes[:, np.newaxis]
            )

        paths = np.repeat(centers[:, np.newaxis], x.size, axis=1)
        for column_index, column in enumerate(coupler_columns):
            start_pair = column_index % 2
            bend = 0.46 * smooth_bump(column, transition_width)
            for upper_port in range(start_pair, channel_count - 1, 2):
                lower_port = upper_port + 1
                separation = centers[lower_port] - centers[upper_port]
                paths[upper_port] += separation * bend
                paths[lower_port] -= separation * bend

        for port in range(channel_count):
            profile = np.exp(
                -0.5 * ((y_grid - paths[port][np.newaxis, :]) / guide_width) ** 2
            )
            psi += stage_amplitudes[port][np.newaxis, :] * carrier[np.newaxis, :] * profile
        for port in range(channel_count):
            profile = np.exp(
                -0.5 * ((y_grid - paths[port][np.newaxis, :]) / guide_width) ** 2
            )
            for column_index, column in enumerate(phase_columns):
                window = np.exp(-0.5 * ((x_grid - column) / phase_sigma) ** 2)
                phase_marker = np.exp(1j * (0.65 + 0.22 * port + 0.18 * column_index))
                psi += (
                    0.42
                    * stage_amplitudes[port][np.newaxis, :]
                    * carrier[np.newaxis, :]
                    * window
                    * profile
                    * phase_marker
                )
        for column_index, column in enumerate(coupler_columns):
            start_pair = column_index % 2
            fraction = smooth_switch(column, transition_width)[np.newaxis, :]
            window = np.exp(-0.5 * ((x_grid - column) / coupler_sigma) ** 2)
            for upper_port in range(start_pair, channel_count - 1, 2):
                lower_port = upper_port + 1
                upper_center = paths[upper_port][np.newaxis, :]
                lower_center = paths[lower_port][np.newaxis, :]
                local_index = int(np.argmin(np.abs(x - column)))
                upper_amp = stage_amplitudes[upper_port, local_index]
                lower_amp = stage_amplitudes[lower_port, local_index]
                path_down = upper_center + (lower_center - upper_center) * fraction
                path_up = lower_center + (upper_center - lower_center) * fraction
                profile_down = np.exp(-0.5 * ((y_grid - path_down) / guide_width) ** 2)
                profile_up = np.exp(-0.5 * ((y_grid - path_up) / guide_width) ** 2)
                block = self._programmed_cell_matrix(
                    column_index,
                    upper_port,
                )
                mixed_down, mixed_up = block @ np.array([upper_amp, lower_amp])
                psi += (
                    0.78
                    * carrier[np.newaxis, :]
                    * window
                    * (mixed_down * profile_down + mixed_up * profile_up)
                )
        packet_intensity = np.abs(carrier) ** 2
        occupation_density = np.zeros_like(psi.real)
        collapsed_density = np.zeros_like(psi.real)
        phase_shifter_mask = np.zeros_like(psi.real, dtype=bool)
        phase_shifter_elements = []
        phase_half_length = 0.15
        phase_offset = transition_width + phase_half_length + 0.06
        for column_index, column in enumerate(coupler_columns):
            start_pair = column_index % 2
            for upper_port in range(start_pair, channel_count - 1, 2):
                for side, arm, port, direction in (
                    ("input", "upper", upper_port, -1.0),
                    ("input", "lower", upper_port + 1, -1.0),
                    ("output", "upper", upper_port, 1.0),
                    ("output", "lower", upper_port + 1, 1.0),
                ):
                    center = float(column + direction * phase_offset)
                    profile = np.exp(
                        -0.5
                        * ((y_grid - paths[port][np.newaxis, :]) / guide_width) ** 2
                    )
                    phase_shifter_mask |= (
                        (profile >= np.exp(-0.5 * 1.45**2))
                        & (np.abs(x_grid - center) <= phase_half_length)
                    )
                    phase_shifter_elements.append(
                        {
                            "layer": column_index + 1,
                            "side": side,
                            "arm": arm,
                            "mode": port + 1,
                            "center_x": center,
                        }
                    )
        dominant_output = int(np.argmax(np.abs(result.output_amplitudes) ** 2))
        final_column = float(coupler_columns[-1]) if len(coupler_columns) else 0.72 * x[-1]
        final_switch = smooth_switch(final_column, transition_width)
        output_photons = float(np.sum(np.abs(result.output_amplitudes) ** 2))
        for port in range(channel_count):
            profile = np.exp(
                -0.5 * ((y_grid - paths[port][np.newaxis, :]) / guide_width) ** 2
            )
            weight = np.abs(stage_amplitudes[port]) ** 2
            occupation_density += (
                weight[np.newaxis, :] * packet_intensity[np.newaxis, :] * profile
            )
            collapsed_weight = (1.0 - final_switch) * weight
            if port == dominant_output:
                collapsed_weight += final_switch * output_photons
            collapsed_density += (
                collapsed_weight[np.newaxis, :]
                * packet_intensity[np.newaxis, :]
                * profile
            )
        return {
            "x": x,
            "y": y,
            "centers": centers,
            "paths": paths,
            "psi": psi,
            "occupation_density": occupation_density,
            "collapsed_occupation_density": collapsed_density,
            "phase_columns": phase_columns,
            "phase_shifter_centers": tuple(
                float(element["center_x"]) for element in phase_shifter_elements
            ),
            "phase_shifter_elements": tuple(phase_shifter_elements),
            "coupler_columns": coupler_columns,
            "phase_shifter_mask": phase_shifter_mask,
        }

    @staticmethod
    def _traveling_packet_envelope(
        coordinate: np.ndarray,
        phase_offset: float,
        source_state: str = "single_excitation",
        width_fraction: float = 0.085,
    ) -> np.ndarray:
        """Return a unit-peak longitudinal envelope for coherent packet display."""

        coordinate = np.asarray(coordinate, dtype=float)
        if coordinate.size == 0:
            return np.array([], dtype=float)
        span = float(coordinate[-1] - coordinate[0])
        if abs(span) <= 1e-15:
            return np.ones_like(coordinate)
        normalized = (coordinate - coordinate[0]) / span
        progress = _InterferometerDiagram._packet_progress(phase_offset)
        width = max(float(width_fraction), 1e-4)
        if source_state in {"squeezed_gaussian", "amplitude_squeezed_array"}:
            width *= 1.45
        if source_state == "coherent":
            width *= 1.15
        if source_state == "heralded_gkp":
            offsets = (-0.085, 0.0, 0.085)
            envelope = sum(
                np.exp(-0.5 * ((normalized - progress - offset) / (0.58 * width)) ** 2)
                for offset in offsets
            )
            envelope /= float(np.max(envelope)) + 1e-15
        else:
            envelope = np.exp(-0.5 * ((normalized - progress) / width) ** 2)
        return 0.045 + 0.955 * envelope

    @staticmethod
    def _visual_coupler_layer(amplitudes: np.ndarray, start_pair: int) -> np.ndarray:
        output = amplitudes.astype(np.complex128).copy()
        splitter = np.array([[1.0, 1j], [1j, 1.0]], dtype=np.complex128) / np.sqrt(2.0)
        for upper in range(start_pair, output.size - 1, 2):
            output[upper : upper + 2] = splitter @ output[upper : upper + 2]
        return output

    def _programmed_coupler_layer(
        self,
        amplitudes: np.ndarray,
        layer_index: int,
    ) -> np.ndarray:
        report = _physical_mesh_report(self.result)
        if not report:
            return self._visual_coupler_layer(amplitudes, layer_index % 2)
        output = amplitudes.astype(np.complex128).copy()
        for row in report.get("settings", ()):
            if int(row["layer"]) != layer_index + 1:
                continue
            upper = int(row["modes"][0]) - 1
            block = self._programmed_cell_matrix(layer_index, upper)
            output[upper : upper + 2] = block @ output[upper : upper + 2]
        return output

    def _programmed_cell_matrix(self, layer_index: int, upper_mode: int) -> np.ndarray:
        report = _physical_mesh_report(self.result)
        for row in report.get("settings", ()):
            if (
                int(row["layer"]) == layer_index + 1
                and int(row["modes"][0]) == upper_mode + 1
            ):
                physical_matrix = row.get("physical_scattering_matrix")
                if physical_matrix is not None:
                    matrix = np.asarray(physical_matrix, dtype=np.complex128)
                    if matrix.shape == (2, 2):
                        return matrix
                theta = float(row["theta"])
                phase = float(row["phi"])
                return np.array(
                    [
                        [np.exp(1j * phase) * np.cos(theta), 1j * np.sin(theta)],
                        [1j * np.exp(1j * phase) * np.sin(theta), np.cos(theta)],
                    ],
                    dtype=np.complex128,
                )
        return np.array([[1.0, 1j], [1j, 1.0]], dtype=np.complex128) / np.sqrt(2.0)

    def _set_multimode_regions(self, coupler_columns, phase_columns) -> None:
        for _ in range(len(self.multimode_coupler_regions), len(coupler_columns)):
            region = pg.LinearRegionItem(
                orientation=pg.LinearRegionItem.Vertical,
                movable=False,
                brush=pg.mkBrush(60, 210, 255, 24),
                pen=pg.mkPen(80, 220, 255, 115),
            )
            self.multimode_coupler_regions.append(region)
            self.field_plot.addItem(region)
        for index, region in enumerate(self.multimode_coupler_regions):
            if index < len(coupler_columns):
                column = float(coupler_columns[index])
                region.setRegion((column - 0.28, column + 0.28))
            else:
                region.setRegion((0.0, 0.0))
        if len(phase_columns) > 0:
            phase_center = float(np.mean(phase_columns))
            self.phase_region.setVisible(True)
            self.phase_region.setRegion((phase_center - 0.24, phase_center + 0.24))
        else:
            self.phase_region.setVisible(False)
            self.phase_region.setRegion((0.0, 0.0))

    def _set_multimode_channel_curves(self, x: np.ndarray, paths: np.ndarray) -> None:
        path_count = 0 if len(paths) == 0 else int(np.asarray(paths).shape[0])
        for _ in range(len(self.multimode_guide_curves), path_count):
            self.multimode_guide_curves.append(
                self.field_plot.plot(pen=pg.mkPen("#e8fbff", width=1.0))
            )
        for index, curve in enumerate(self.multimode_guide_curves):
            if index < path_count:
                pen = pg.mkPen(
                    "#ffcf5a" if index == self.result.params.selected_output_port else "#e8fbff",
                    width=1.3 if index == self.result.params.selected_output_port else 1.0,
                )
                curve.setPen(pen)
                curve.setData(x, np.asarray(paths)[index])
            else:
                curve.setData([], [])

    @staticmethod
    def _phase_intensity_rgba(field: np.ndarray) -> np.ndarray:
        intensity = np.abs(field) ** 2
        scale = float(np.percentile(intensity, 99.5)) + 1e-15
        value = np.clip(np.sqrt(intensity / scale), 0.0, 1.0)
        hue = (np.angle(field) + np.pi) / (2.0 * np.pi)
        hsv = np.stack((hue, 0.88 * np.ones_like(hue), value), axis=-1)
        rgb = (255.0 * hsv_to_rgb(hsv)).astype(np.uint8)
        alpha = np.full((*rgb.shape[:2], 1), 255, dtype=np.uint8)
        return np.ascontiguousarray(np.concatenate((rgb, alpha), axis=-1))

    @staticmethod
    def _intensity_rgba(intensity: np.ndarray) -> np.ndarray:
        intensity = np.clip(np.asarray(intensity, dtype=float), 0.0, None)
        scale = float(np.percentile(intensity, 99.5)) + 1e-15
        value = np.clip(np.sqrt(intensity / scale), 0.0, 1.0)
        rgb = np.stack(
            (
                255.0 * value,
                210.0 * value**0.78,
                70.0 + 185.0 * value,
            ),
            axis=-1,
        ).astype(np.uint8)
        alpha = np.full((*rgb.shape[:2], 1), 255, dtype=np.uint8)
        return np.ascontiguousarray(np.concatenate((rgb, alpha), axis=-1))

    def _two_photon_rail_intensity(
        self,
        field,
        phase_offset: float,
        first_hom: dict[str, object],
        output_probabilities: dict[tuple[int, ...], float],
    ) -> np.ndarray:
        metadata = field.metadata
        x = np.asarray(field.grid.x, dtype=float)
        y = np.asarray(field.grid.y, dtype=float)
        y_grid = y[:, np.newaxis]
        upper = np.asarray(metadata["upper_center"], dtype=float)[np.newaxis, :]
        lower = np.asarray(metadata["lower_center"], dtype=float)[np.newaxis, :]
        width = max(float(self.result.params.guide_width), 0.035)
        upper_profile = np.exp(-((y_grid - upper) / width) ** 2)
        lower_profile = np.exp(-((y_grid - lower) / width) ** 2)

        arm_top = float(first_hom["mean_top_photons"])
        arm_bottom = float(first_hom["mean_bottom_photons"])
        output_top = (
            2.0 * float(output_probabilities.get((2, 0), 0.0))
            + float(output_probabilities.get((1, 1), 0.0))
        )
        output_bottom = (
            2.0 * float(output_probabilities.get((0, 2), 0.0))
            + float(output_probabilities.get((1, 1), 0.0))
        )
        first_center = float(np.mean(metadata["coupler_regions"][0]))
        second_center = float(np.mean(metadata["coupler_regions"][1]))
        transition = max(0.03 * float(x[-1] - x[0]), 1e-4)
        first_switch = 0.5 * (1.0 + np.tanh((x - first_center) / transition))
        second_switch = 0.5 * (1.0 + np.tanh((x - second_center) / transition))
        top_number = (1.0 - first_switch) + first_switch * arm_top
        bottom_number = (1.0 - first_switch) + first_switch * arm_bottom
        top_number = (1.0 - second_switch) * top_number + second_switch * output_top
        bottom_number = (1.0 - second_switch) * bottom_number + second_switch * output_bottom
        packet = self._traveling_packet_envelope(
            x,
            phase_offset,
            self.result.params.source_state,
        )
        return (
            top_number[np.newaxis, :] * upper_profile
            + bottom_number[np.newaxis, :] * lower_profile
        ) * packet[np.newaxis, :] ** 2

    @staticmethod
    def _select_fock_outcome(
        probabilities: dict[tuple[int, ...], float],
        *,
        prefer_port: int = 0,
    ) -> tuple[int, int]:
        """Choose a stable representative PNR outcome, resolving ties by port."""

        candidates = ((2, 0), (1, 1), (0, 2))
        tie_bias = (1e-12, 0.0, -1e-12) if prefer_port == 0 else (-1e-12, 0.0, 1e-12)
        return max(
            candidates,
            key=lambda state: (
                float(probabilities.get(state, 0.0))
                + tie_bias[candidates.index(state)]
            ),
        )

    def _two_photon_fock_visual(
        self,
        field,
        phase_offset: float,
        first_hom: dict[str, object],
        output_probabilities: dict[tuple[int, ...], float],
        *,
        collapse: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Render joint Fock branches without reducing them to rail marginals."""

        metadata = field.metadata
        x = np.asarray(field.grid.x, dtype=float)
        y = np.asarray(field.grid.y, dtype=float)
        y_grid = y[:, np.newaxis]
        upper = np.asarray(metadata["upper_center"], dtype=float)[np.newaxis, :]
        lower = np.asarray(metadata["lower_center"], dtype=float)[np.newaxis, :]
        width = max(float(self.result.params.guide_width), 0.035)

        def rail_profile(center: np.ndarray, count: int) -> np.ndarray:
            if count <= 0:
                return np.zeros((y.size, x.size), dtype=float)
            offsets = (0.0,) if count == 1 else (-0.48 * width, 0.48 * width)
            return sum(
                np.exp(-0.5 * ((y_grid - center - offset) / (0.34 * width)) ** 2)
                for offset in offsets
            )

        state_density = {
            (2, 0): rail_profile(upper, 2),
            (1, 1): rail_profile(upper, 1) + rail_profile(lower, 1),
            (0, 2): rail_profile(lower, 2),
        }
        colors = {
            (2, 0): np.array([255.0, 198.0, 70.0]),
            (1, 1): np.array([255.0, 92.0, 118.0]),
            (0, 2): np.array([112.0, 214.0, 255.0]),
        }
        first_center = float(np.mean(metadata["coupler_regions"][0]))
        second_center = float(np.mean(metadata["coupler_regions"][1]))
        transition = max(0.025 * float(x[-1] - x[0]), 1e-4)
        first_switch = 0.5 * (1.0 + np.tanh((x - first_center) / transition))
        second_switch = 0.5 * (1.0 + np.tanh((x - second_center) / transition))
        stage_masks = (
            1.0 - first_switch,
            first_switch * (1.0 - second_switch),
            second_switch,
        )
        input_distribution = {(1, 1): 1.0}
        arm_distribution = first_hom.get("output_probabilities", {})
        output_distribution = output_probabilities
        selected = None
        if collapse:
            selected = self._select_fock_outcome(
                output_distribution,
                prefer_port=self.result.params.selected_output_port,
            )
            output_distribution = {selected: 1.0}

        packet = self._traveling_packet_envelope(
            x,
            phase_offset,
            self.result.params.source_state,
        ) ** 2
        rgb = np.zeros((y.size, x.size, 3), dtype=float)
        density = np.zeros((y.size, x.size), dtype=float)
        for mask, probabilities in zip(
            stage_masks,
            (input_distribution, arm_distribution, output_distribution),
        ):
            for state, profile in state_density.items():
                probability = float(probabilities.get(state, 0.0))
                component = (
                    probability
                    * profile
                    * mask[np.newaxis, :]
                    * packet[np.newaxis, :]
                )
                density += component
                rgb += component[..., np.newaxis] * colors[state]
        scale = float(np.percentile(density, 99.5)) + 1e-15
        rgb = np.clip(rgb / scale, 0.0, 255.0).astype(np.uint8)
        if selected is not None:
            detector_window = np.exp(
                -0.5
                * (
                    (x - (x[-1] - 0.018 * (x[-1] - x[0])))
                    / (0.008 * (x[-1] - x[0]) + 1e-15)
                )
                ** 2
            )
            detector_hits = state_density[selected] * detector_window[np.newaxis, :]
            hit_mask = detector_hits > 0.45 * float(np.max(detector_hits) + 1e-15)
            rgb[hit_mask] = np.array([105, 255, 170], dtype=np.uint8)
        alpha = np.full((*rgb.shape[:2], 1), 255, dtype=np.uint8)
        return np.ascontiguousarray(np.concatenate((rgb, alpha), axis=-1)), density

    @staticmethod
    def _signed_rgba(values: np.ndarray) -> np.ndarray:
        limit = max(float(np.max(np.abs(values))), 1e-15)
        scaled = np.clip(0.5 + 0.5 * values / limit, 0.0, 1.0)
        stops = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        colors = np.array(
            [
                [28, 71, 153],
                [70, 145, 210],
                [235, 240, 244],
                [245, 176, 65],
                [165, 44, 42],
            ],
            dtype=float,
        )
        rgb = np.stack(
            [np.interp(scaled, stops, colors[:, channel]) for channel in range(3)],
            axis=-1,
        ).astype(np.uint8)
        alpha = np.full((*rgb.shape[:2], 1), 255, dtype=np.uint8)
        return np.ascontiguousarray(np.concatenate((rgb, alpha), axis=-1))

    def _update_static_plots(self) -> None:
        result = self.result
        if result is None:
            return
        self.fringe_plot.clear()
        self.fringe_plot.addLegend(offset=(8, 8))
        colors = ["#69d2ff", "#ffca64", "#bd9cff", "#72e0a8", "#ff7f8f", "#a9d66f"]
        for port in range(result.phase_scan_port_probabilities.shape[0]):
            self.fringe_plot.plot(
                result.phase_scan,
                result.phase_scan_port_probabilities[port],
                pen=pg.mkPen(colors[port % len(colors)], width=2.0),
                name=f"port {port + 1}",
            )
        phase_peak = float(np.max(result.phase_scan_port_probabilities))
        self.fringe_plot.setTitle("Phase response", color="#dce8ef", size="9pt")
        self.fringe_plot.setXRange(
            float(result.phase_scan[0]),
            float(result.phase_scan[-1]),
            padding=0.0,
        )
        self.fringe_plot.setYRange(0.0, max(1e-3, 1.08 * phase_peak), padding=0.0)
        phase_line = pg.InfiniteLine(
            pos=result.params.arm_phase,
            angle=90,
            pen=pg.mkPen("#ffffff", width=1.2, style=Qt.PenStyle.DashLine),
        )
        self.fringe_plot.addItem(phase_line)

        self.port_plot.clear()
        ports = np.arange(1.0, result.port_probabilities.size + 1.0)
        bars = pg.BarGraphItem(
            x=ports,
            height=result.port_probabilities,
            width=0.55,
            brushes=[pg.mkBrush(colors[index % len(colors)]) for index in range(ports.size)],
        )
        self.port_plot.addItem(bars)
        self.port_plot.setTitle("Current outputs", color="#dce8ef", size="9pt")
        self.port_plot.setXRange(0.4, ports.size + 0.6, padding=0.0)
        self.port_plot.setYRange(
            0.0,
            max(1e-3, 1.12 * float(np.max(result.port_probabilities))),
            padding=0.0,
        )

        self.source_spectrum_plot.clear()
        mode_indices = np.arange(1, result.params.num_sources + 1)
        self.source_spectrum_plot.plot(
            mode_indices,
            result.source_eigenvalues,
            pen=None,
            symbol="o",
            symbolSize=8,
            symbolBrush="#a98aff",
        )
        active_modes = tuple(
            int(index)
            for index in (result.output_sampling_report or {}).get(
                "active_source_mode_indices",
                (result.params.source_mode_index,),
            )
        )
        self.source_spectrum_plot.plot(
            [index + 1 for index in active_modes],
            [result.source_eigenvalues[index] for index in active_modes],
            pen=None,
            symbol="o",
            symbolSize=14,
            symbolBrush="#ffca64",
        )

        self.source_profile_plot.clear()
        weights = np.abs(result.source_amplitudes) ** 2
        self.source_profile_plot.plot(
            mode_indices,
            weights,
            pen=pg.mkPen("#bd9cff", width=2.0),
            symbol="o",
            symbolSize=6,
            symbolBrush="#bd9cff",
        )

        self.input_number_plot.clear()
        number_statistics = result.input_photon_statistics or {}
        if number_statistics.get("applicable"):
            emitted = np.asarray(number_statistics["source_probabilities"], dtype=float)
            entering = np.asarray(number_statistics["mzi_input_probabilities"], dtype=float)
            numbers = np.arange(emitted.size, dtype=float)
            self.input_number_plot.addLegend(offset=(8, 8))
            self.input_number_plot.addItem(
                pg.BarGraphItem(
                    x=numbers - 0.16,
                    height=emitted,
                    width=0.28,
                    brush=pg.mkBrush("#a98aff"),
                    name="emitted",
                )
            )
            self.input_number_plot.addItem(
                pg.BarGraphItem(
                    x=numbers + 0.16,
                    height=entering,
                    width=0.28,
                    brush=pg.mkBrush("#72e0a8"),
                    name="entering MZI",
                )
            )
            self.input_number_plot.setXRange(-0.55, 2.55, padding=0.0)
            self.input_number_plot.setYRange(
                0.0,
                max(1.0, 1.12 * float(max(np.max(emitted), np.max(entering)))),
                padding=0.0,
            )

    def _update_source_comparison_table(self) -> None:
        result = self.result
        rows = source_state_comparison_rows()
        self.source_comparison_table.setRowCount(len(rows))
        current_state = result.params.source_state if result is not None else None
        density = (result.density_matrix_formalism or {}) if result is not None else {}
        covariance = (result.gaussian_covariance_derivation or {}) if result is not None else {}
        relation = (result.gkp_codeword_herald_relation or {}) if result is not None else {}
        for row_index, row in enumerate(rows):
            is_current = row["value"] == current_state
            current_text = ""
            if is_current:
                details = [
                    f"density={density.get('representation', 'n/a')}",
                    f"cov={covariance.get('kind', 'n/a')}",
                ]
                if relation:
                    details.append(f"b={relation.get('codeword_bit')}")
                current_text = "; ".join(details)
            values = [
                row["label"],
                row["density"],
                row["covariance"],
                row["fock_basis"],
                row["heralding"],
                "yes" if row["gbs_resource"] else "no",
                current_text,
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if is_current:
                    item.setBackground(QColor("#16384a"))
                    item.setForeground(QColor("#edf7fb"))
                self.source_comparison_table.setItem(row_index, column, item)
        self.source_comparison_table.resizeRowsToContents()

    def _update_convergence_table(self) -> None:
        result = self.result
        study = result.residual_convergence_study if result is not None else None
        if study is None:
            self.convergence_label.setText("No residual convergence study")
            self.convergence_table.setRowCount(0)
            return

        statistical = study.residual_families.get("statistical", {})
        physical = study.residual_families.get("physical", {})
        anti = study.anti_classical_observables
        calibration = study.geometry_fit
        accepted_updates = int(calibration.get("accepted_update_count", 0))
        measured_scattering_enabled = bool(
            result.params.calibration_measured_scattering_matrix
        )
        measured_scattering_residual = float(
            calibration.get("final_measured_scattering_residual", 0.0)
        )
        boundary_state = str(physical.get("boundary_classification", "unclassified"))
        boundary_summary = {
            "converged": "BC converged",
            "boundary_satisfied_regularization_floor": "BC satisfied; regularization floor",
            "tolerance_limited": "BC tolerance-limited",
            "coefficient_calibration_limited": "BC coefficient-limited",
            "order_refinement_required": "BC order unresolved",
        }.get(boundary_state, "BC unclassified")
        cell_maxwell = tuple(physical.get("cell_maxwell_residuals", ()))
        cell_boundary = tuple(physical.get("cell_boundary_residuals", ()))
        cell_suffix = ""
        if cell_maxwell or cell_boundary:
            worst_maxwell_cell = physical.get("worst_maxwell_cell")
            worst_boundary_cell = (
                int(np.argmax(cell_boundary)) + 1 if cell_boundary else None
            )
            cell_suffix = (
                f" Cell limits M/B/Q={worst_maxwell_cell or '-'}"
                f"/{worst_boundary_cell or '-'}/{physical.get('limiting_q_cell') or '-'}."
            )
        self.convergence_label.setText(
            f"Rtotal={study.total_residual:.4g}; "
            f"physical={'converged' if physical.get('converged') else 'continue'}; "
            f"statistics={'converged' if statistical.get('converged') else 'continue'}; "
            f"{boundary_summary} at tol={float(physical.get('convergence_tolerance', 0.0)):.2g}; "
            f"BC defect={float(physical.get('boundary_equation_residual', 0.0)):.3g}, "
            f"penalty floor={float(physical.get('boundary_regularization_floor', 0.0)):.3g}; "
            f"next={study.recommended_next_parameter}.{cell_suffix} "
            f"Closed-loop accepts={accepted_updates}; "
            f"R_S={'%.3g' % measured_scattering_residual if measured_scattering_enabled else 'off'}; "
            f"HOM={float(anti.get('hom_visibility', 0.0)):.4f} remains an observable, "
            "not an optimization penalty."
        )

        vector_report = result.circuit_field.metadata.get("vector_maxwell_report", {})
        grid_sweep = vector_report.get("grid_convergence_sweep", ())
        grid_error = (
            float(grid_sweep[-1].get("discretization_convergence_residual", 0.0))
            if grid_sweep
            else 0.0
        )
        rows: list[tuple[str, str, float, float, float | None, str]] = [
            (
                "Physical",
                "global-phase unitary fit",
                float(study.unitary_residual),
                float(study.geometry_fit.get("final_unitary_residual", study.unitary_residual)),
                None,
                (
                    f"{accepted_updates} accepted; fields refreshed"
                    if calibration.get("physics_recomputed_after_each_accept")
                    else "fitted" if calibration.get("attempted") else "frozen target"
                ),
            ),
            (
                "Physical",
                "Maxwell curl/interface",
                float(study.maxwell_residual),
                grid_error,
                None,
                "absolute defect",
            ),
        ]
        if measured_scattering_enabled:
            rows.append(
                (
                    "Physical",
                    "measured scattering S",
                    measured_scattering_residual,
                    float(calibration.get("initial_measured_scattering_residual", 0.0)),
                    None,
                    "included in geometry/material fit",
                )
            )
        for entry in study.fock_cutoff_sweep:
            rows.append(
                (
                    "Statistical",
                    f"Full PNR TV, N <= {entry['effective_cutoff']}",
                    float(entry["fock_residual"]),
                    float(entry["truncation_tail"]),
                    float(entry["classical_fidelity"]),
                    (
                        f"F={float(entry['classical_fidelity']):.4f}; "
                        f"H={float(entry['hellinger_distance']):.3g}; "
                        + ("converged" if entry.get("converged") else "increase support")
                    ),
                )
            )
        for entry in study.polyrobin_order_sweep:
            classification = str(entry.get("classification", "unclassified"))
            state = {
                "converged": "converged",
                "boundary_satisfied_regularization_floor": "BC pass; penalty floor",
                "tolerance_limited": "review tolerance",
                "coefficient_calibration_limited": "recalibrate coefficients",
                "order_refinement_required": "increase order",
            }.get(classification, str(entry.get("recommendation", "unclassified")))
            rows.append(
                (
                    "Physical",
                    f"Polyrobin order {entry['poly_order']}",
                    float(entry["boundary_residual"]),
                    float(entry.get("order_to_order_profile_delta", 0.0)),
                    float(entry.get("q_residual", 0.0)),
                    state,
                )
            )

        self.convergence_table.setRowCount(len(rows))
        for row_index, row in enumerate(rows):
            for column, value in enumerate(row):
                if isinstance(value, float):
                    text = "n/a" if not np.isfinite(value) else f"{value:.6g}"
                elif value is None:
                    text = "-"
                else:
                    text = str(value)
                item = QTableWidgetItem(text)
                if row[0] == "Statistical":
                    item.setBackground(QColor("#102f34"))
                else:
                    item.setBackground(QColor("#222d3a"))
                item.setForeground(QColor("#edf7fb"))
                self.convergence_table.setItem(row_index, column, item)
        self.convergence_table.resizeRowsToContents()

    def _update_metrics(self) -> None:
        result = self.result
        if result is None:
            return

        def readable(value: object, fallback: str = "n/a") -> str:
            text = str(value).strip() if value is not None else ""
            aliases = {
                "integrated_directional_coupler": "int. DC mesh",
                "ideal_matrix": "ideal MZI",
                "multimode_identity": "mesh",
                "te_like_maxwell_consistent_envelope": "TE field",
                "integrated_effective_index_mode_solver": "eff-index",
                "two_level_fock_density_matrix": "2-level Fock",
                "truncated_fock_density_matrix": "Fock matrix",
                "gaussian_covariance_density_operator": "Gaussian",
                "conditioned_gkp_gaussian_mixture": "GKP mixture",
                "finite_energy_gkp_with_count_conditioned_squeezed_proxy": "GKP Fock",
                "squeezed_vacuum_fock_basis": "sq. Fock",
                "array_squeezed_multimode_gaussian_covariance": "MM squeezed",
                "coherent_vacuum_covariance_with_displacement": "displaced vac.",
                "heralded_gkp_background_multimode_gaussian_covariance": "GKP bg.",
                "non_gaussian_fock_state_no_covariance_closure": "non-Gauss.",
                "nonideal_three_level_fock_density_matrix": "3-level Fock",
                "single_collected_supermode_gaussian_covariance": "1-mode Gaussian",
                "not_gbs_resource": "not GBS",
                "comfortable": "easy",
                "exploratory": "explore",
                "guide_width_or_material_index": "width/index",
                "polyrobin_segment_coefficients": "Robin coeffs",
                "loss_terms_or_target_q": "loss/Q",
                "coupler_lengths_gaps_and_arm_phase": "coupler/phase",
                "fock_cutoff": "Fock cutoff",
            }
            return aliases.get(text, (text or fallback).replace("_", " "))

        state_label = source_state_spec(result.params.source_state).display_name
        state_short = {
            "coherent": "Coherent",
            "single_excitation": "Single photon",
            "squeezed_gaussian": "Squeezed",
            "amplitude_squeezed_array": "Array squeezed",
            "heralded_gkp": "Heralded GKP",
        }.get(result.params.source_state, state_label)
        reflectivities = result.circuit_field.metadata["effective_reflectivities"]
        port_summary = ", ".join(
            f"{value:.4f}"
            for value in result.port_probabilities[
                : min(6, result.port_probabilities.size)
            ]
        )
        if result.port_probabilities.size > 6:
            port_summary += ", ..."

        gbs = result.gbs_tractability or {}
        density = result.density_matrix_formalism or {}
        fock = density.get("fock_basis_expansion", {}) if isinstance(density, dict) else {}
        covariance = result.gaussian_covariance_derivation or {}
        anti = result.anti_classical_diagnostics or {}
        anti_residuals = anti.get("classical_residuals", {}) if isinstance(anti, dict) else {}
        anti_two = anti.get("two_photon", {}) if isinstance(anti, dict) else {}
        sampling = result.output_sampling_report or {}
        representative_mode = int(
            sampling.get("representative_mode_index", result.params.source_mode_index)
        )
        sampling_mode = str(sampling.get("sampling_mode", "fixed_mode")).replace("_", " ")
        active_modes = tuple(
            int(index) + 1
            for index in sampling.get("active_source_mode_indices", (representative_mode,))
        )

        convergence = result.residual_convergence_study
        if convergence is None:
            convergence_total = "n/a"
            convergence_tail = "n/a"
            convergence_next = "n/a"
            convergence_physical = "n/a"
        else:
            statistical = convergence.residual_families.get("statistical", {})
            convergence_total = (
                f"Rtot={convergence.total_residual:.3g} | "
                f"RFock={convergence.fock_residual:.3g}"
            )
            convergence_tail = (
                f"tail={float(statistical.get('fock_truncation_tail', 0.0)):.3g}"
            )
            convergence_next = readable(convergence.recommended_next_parameter)
            convergence_physical = (
                f"RMaxwell={convergence.maxwell_residual:.3g} | "
                f"Rboundary={convergence.boundary_residual:.3g}"
            )

        field_meta = result.circuit_field.metadata
        mode_report = field_meta.get("waveguide_mode_report", {})
        loss_report = field_meta.get("loss_dispersion_report", {})
        phase_response = field_meta.get("phase_shifter_response", {})
        vector_report = field_meta.get("vector_maxwell_report", {})
        q_report = field_meta.get("begehr_robin_q_report", {})
        if convergence is None:
            maxwell_metric = float(
                vector_report.get(
                    "maxwell_equation_residual",
                    vector_report.get("maxwell_residual_proxy", 0.0),
                )
            )
            convergence_physical = f"RMaxwell={maxwell_metric:.3g} | Rboundary=n/a"

        fock_kind = readable(fock.get("kind")) if fock else "n/a"
        fock_cutoff = fock.get("cutoff", "n/a") if fock else "n/a"
        field_kind = readable(
            field_meta.get("vector_field_kind", field_meta.get("field_kind"))
        )
        solver_kind = readable(mode_report.get("solver"))
        circuit_kind = readable(result.params.circuit_kind)
        gbs_class = readable(gbs.get("class"), "unknown")
        exact_cutoff = sampling.get("pnr_effective_total_cutoff")
        captured_mass = sampling.get("pnr_captured_probability")
        threshold_sum = sampling.get("threshold_probability_sum")
        if exact_cutoff is None:
            exact_summary = f"{gbs_class} N{gbs.get('photon_cutoff', 'n/a')}"
        else:
            exact_summary = (
                f"Haf N{exact_cutoff} M={float(captured_mass):.3f} | "
                f"Tor={float(threshold_sum):.3f}"
            )

        self._set_metric_values(
            (
                (
                    f"{state_short} | {circuit_kind}",
                    f"{result.source_power:.4f} / {result.collected_power:.4f} / "
                    f"{result.output_power:.4f}",
                    f"{readable(density.get('representation'), 'unknown')} | "
                    f"Tr={float(density.get('trace', 0.0)):.3f} | "
                    f"P={float(density.get('purity', 0.0)):.3f}",
                    f"{convergence_total} | {convergence_tail}",
                ),
                (
                    f"m{'+'.join(str(index) for index in active_modes)}/{result.params.num_sources} "
                    f"{sampling_mode} | "
                    f"R={reflectivities[0]:.3f}/{reflectivities[1]:.3f}",
                    f"uncol={result.uncollected_power:.4f} | "
                    f"loss={result.circuit_loss:.4f} | "
                    f"n={result.detector_mean_photons:.4f} | "
                    f"V={result.selected_port_visibility:.3f}",
                    f"Wmin={result.wigner_min:.4f} | neg={result.wigner_negativity:.4f} | "
                    f"HOM={float(anti_two.get('hom_visibility', 0.0)):.3f} | "
                    f"dP={float(anti_residuals.get('max_abs_probability_residual', 0.0)):.2g}",
                    convergence_physical,
                ),
                (
                    f"{field_kind} | {solver_kind} | "
                    f"phi={float(phase_response.get('phase_shift', 0.0)):.3f} | "
                    f"err={result.network_conservation_error:.1e}",
                    port_summary or "n/a",
                    f"{fock_kind} N{fock_cutoff} | "
                    f"{readable(covariance.get('kind'), 'n/a')} | "
                    f"{exact_summary}",
                    f"n_eff={float(loss_report.get('n_eff', 0.0)):.3f} | "
                    f"loss={float(loss_report.get('loss_db_per_length', 0.0)):.3g} | "
                    f"QL={float(q_report.get('q_loaded', 0.0)):.3g} | "
                    f"next={convergence_next}",
                ),
            )
        )

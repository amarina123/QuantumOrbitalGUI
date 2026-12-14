"""Longitudinal diagnostics for the dielectric-slab benchmark."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QLabel, QTabWidget, QVBoxLayout, QWidget

from shared_wave import ComplexField2D


class EMBarrierAnalysisWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.field: ComplexField2D | None = None
        self.phase_offset = 0.0
        self._syncing_probe = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)

        self.metrics_label = QLabel()
        self.metrics_label.setWordWrap(True)
        layout.addWidget(self.metrics_label)

        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, stretch=1)

        self.field_plot = self._new_plot("x", "E / E_inc")
        self.intensity_plot = self._new_plot("x", "electric intensity / |E_inc|^2")
        self.power_plot = self._new_plot("x", "power / P_inc")
        self.tabs.addTab(self.field_plot, "Field decomposition")
        self.tabs.addTab(self.intensity_plot, "Electric intensity")
        self.tabs.addTab(self.power_plot, "Directional power")

        self.field_curves = {
            "total": self.field_plot.plot(pen=pg.mkPen("#ffffff", width=2.2), name="total E"),
            "incident": self.field_plot.plot(pen=pg.mkPen("#00e5ff", width=1.5), name="incident"),
            "reflected": self.field_plot.plot(pen=pg.mkPen("#ff6666", width=1.5), name="reflected"),
            "slab_forward": self.field_plot.plot(pen=pg.mkPen("#ffd84d", width=1.3), name="slab forward"),
            "slab_backward": self.field_plot.plot(pen=pg.mkPen("#ff66e5", width=1.3), name="slab backward"),
            "transmitted": self.field_plot.plot(pen=pg.mkPen("#69ff85", width=1.5), name="transmitted"),
        }
        self.intensity_curves = {
            "total": self.intensity_plot.plot(
                pen=pg.mkPen("#ffb347", width=2.2),
                name="total local |E|^2",
            ),
            "incident": self.intensity_plot.plot(
                pen=pg.mkPen("#00e5ff", width=1.3),
                name="incident |E_i|^2",
            ),
            "reflected": self.intensity_plot.plot(
                pen=pg.mkPen("#ff6666", width=1.3),
                name="reflected |E_r|^2",
            ),
            "slab_forward": self.intensity_plot.plot(
                pen=pg.mkPen("#ffd84d", width=1.3),
                name="slab forward |E_+|^2",
            ),
            "slab_backward": self.intensity_plot.plot(
                pen=pg.mkPen("#ff66e5", width=1.3),
                name="slab backward |E_-|^2",
            ),
            "transmitted": self.intensity_plot.plot(
                pen=pg.mkPen("#69ff85", width=1.8),
                name="transmitted |E_t|^2",
            ),
        }
        self.power_curves = {
            "net_flux": self.power_plot.plot(pen=pg.mkPen("#ffffff", width=2.2), name="net S / S_inc"),
            "incident": self.power_plot.plot(pen=pg.mkPen("#00e5ff", width=1.3), name="+ incident power"),
            "reflected": self.power_plot.plot(pen=pg.mkPen("#ff6666", width=1.3), name="- reflected power"),
            "slab_forward": self.power_plot.plot(pen=pg.mkPen("#ffd84d", width=1.3), name="+ slab power"),
            "slab_backward": self.power_plot.plot(pen=pg.mkPen("#ff66e5", width=1.3), name="- slab power"),
            "transmitted": self.power_plot.plot(pen=pg.mkPen("#69ff85", width=1.3), name="+ transmitted power"),
        }

        self.field_probe = pg.InfiniteLine(angle=90, movable=True, pen=pg.mkPen("#b8f2ff", width=1.2))
        self.intensity_probe = pg.InfiniteLine(angle=90, movable=True, pen=pg.mkPen("#b8f2ff", width=1.2))
        self.power_probe = pg.InfiniteLine(angle=90, movable=True, pen=pg.mkPen("#b8f2ff", width=1.2))
        self.field_plot.addItem(self.field_probe)
        self.intensity_plot.addItem(self.intensity_probe)
        self.power_plot.addItem(self.power_probe)
        self.field_probe.sigPositionChanged.connect(lambda: self._probe_moved(self.field_probe))
        self.intensity_probe.sigPositionChanged.connect(lambda: self._probe_moved(self.intensity_probe))
        self.power_probe.sigPositionChanged.connect(lambda: self._probe_moved(self.power_probe))

        self.interface_lines = []
        for plot in (self.field_plot, self.intensity_plot, self.power_plot):
            left_line = pg.InfiniteLine(
                angle=90,
                movable=False,
                pen=pg.mkPen("#ffd84d", width=1.5, style=Qt.PenStyle.DashLine),
            )
            right_line = pg.InfiniteLine(
                angle=90,
                movable=False,
                pen=pg.mkPen("#ffd84d", width=1.5, style=Qt.PenStyle.DashLine),
            )
            plot.addItem(left_line)
            plot.addItem(right_line)
            self.interface_lines.append((left_line, right_line))

        self.probe_label = QLabel("Probe: no field")
        self.probe_label.setWordWrap(True)
        self.interface_label = QLabel()
        self.interface_label.setWordWrap(True)
        self.interpretation_label = QLabel(
            "For this lossless steady-state slab, net power flux should be flat. "
            "Reflection appears in the directional powers; interference appears in local |E|^2."
        )
        self.interpretation_label.setWordWrap(True)
        layout.addWidget(self.probe_label)
        layout.addWidget(self.interface_label)
        layout.addWidget(self.interpretation_label)
        self.setMinimumHeight(260)
        self.setMaximumHeight(390)

    @staticmethod
    def _new_plot(x_label: str, y_label: str) -> pg.PlotWidget:
        plot = pg.PlotWidget()
        plot.setBackground("#090b0d")
        plot.showGrid(x=True, y=True, alpha=0.20)
        plot.setLabel("bottom", x_label)
        plot.setLabel("left", y_label)
        plot.addLegend(offset=(8, 8))
        return plot

    def set_field(self, field: ComplexField2D, phase_offset: float = 0.0) -> None:
        had_field = self.field is not None
        self.field = field
        self.phase_offset = float(phase_offset)
        self._update_metrics()
        self._update_profiles()

        params = field.metadata["params"]
        left = float(params["barrier_center"]) - 0.5 * float(params["barrier_width"])
        right = float(params["barrier_center"]) + 0.5 * float(params["barrier_width"])
        for left_line, right_line in self.interface_lines:
            left_line.setPos(left)
            right_line.setPos(right)

        current_probe = float(self.field_probe.value())
        if not had_field:
            current_probe = left - 0.25 * (left - float(field.grid.x.min()))
        elif current_probe < field.grid.x.min() or current_probe > field.grid.x.max():
            current_probe = left
        self._set_probe_position(current_probe)

    def _update_profiles(self) -> None:
        if self.field is None:
            return
        field = self.field
        x = field.grid.x
        row = field.grid.shape[0] // 2
        maps = field.metadata["maps"]
        phase = np.exp(-1j * self.phase_offset)
        nan = np.full_like(x, np.nan, dtype=float)

        left_mask = maps["left_mask"][row]
        slab_mask = maps["barrier_mask"][row]
        right_mask = maps["right_mask"][row]

        def instantaneous(name: str, mask: np.ndarray) -> np.ndarray:
            values = np.real(maps[name][row] * phase)
            return np.where(mask, values, nan)

        self.field_curves["total"].setData(x, np.real(field.psi[row] * phase))
        self.field_curves["incident"].setData(x, instantaneous("incident", left_mask))
        self.field_curves["reflected"].setData(x, instantaneous("reflected", left_mask))
        self.field_curves["slab_forward"].setData(x, instantaneous("internal_forward", slab_mask))
        self.field_curves["slab_backward"].setData(x, instantaneous("internal_backward", slab_mask))
        self.field_curves["transmitted"].setData(x, instantaneous("transmitted", right_mask))

        power = field.metadata["coefficients"]["power"]
        magnetic = field.metadata["magnetic_field_normalized"][row]
        net_flux = np.real(field.psi[row] * np.conjugate(magnetic))

        self.intensity_curves["total"].setData(x, np.abs(field.psi[row]) ** 2)
        self.intensity_curves["incident"].setData(
            x,
            np.where(left_mask, np.abs(maps["incident"][row]) ** 2, nan),
        )
        self.intensity_curves["reflected"].setData(
            x,
            np.where(left_mask, np.abs(maps["reflected"][row]) ** 2, nan),
        )
        self.intensity_curves["slab_forward"].setData(
            x,
            np.where(slab_mask, np.abs(maps["internal_forward"][row]) ** 2, nan),
        )
        self.intensity_curves["slab_backward"].setData(
            x,
            np.where(slab_mask, np.abs(maps["internal_backward"][row]) ** 2, nan),
        )
        self.intensity_curves["transmitted"].setData(
            x,
            np.where(right_mask, np.abs(maps["transmitted"][row]) ** 2, nan),
        )

        self.power_curves["net_flux"].setData(x, net_flux)
        self.power_curves["incident"].setData(x, np.where(left_mask, power["incident"], nan))
        self.power_curves["reflected"].setData(x, np.where(left_mask, -power["reflected"], nan))
        self.power_curves["slab_forward"].setData(x, np.where(slab_mask, power["slab_forward"], nan))
        self.power_curves["slab_backward"].setData(x, np.where(slab_mask, -power["slab_backward"], nan))
        self.power_curves["transmitted"].setData(x, np.where(right_mask, power["transmitted"], nan))

        power_limit = max(
            power["incident"],
            power["slab_forward"],
            power["transmitted"],
            1.0,
        )
        negative_limit = max(power["reflected"], power["slab_backward"], 0.1)
        self.power_plot.setYRange(-1.2 * negative_limit, 1.15 * power_limit, padding=0.0)

    def _update_metrics(self) -> None:
        if self.field is None:
            return
        coefficients = self.field.metadata["coefficients"]
        power = coefficients["power"]
        r = complex(coefficients["r"])
        t = complex(coefficients["t"])
        potential = self.field.metadata.get("barrier_kind") == "potential_barrier"
        if potential:
            self.metrics_label.setText(
                "Probability current normalized to incident current: "
                f"Jinc={power['incident']:.6f}   Jrefl={power['reflected']:.6f}   "
                f"Jbarrier,net={power['slab_net']:.6f}   Jtrans={power['transmitted']:.6f}   "
                f"|1-R-T|={coefficients['energy_balance_error']:.2e}    "
                f"|r|={abs(r):.5f}, arg(r)={np.angle(r):.4f} rad   "
                f"|t|={abs(t):.5f}, arg(t)={np.angle(t):.4f} rad"
            )
        else:
            self.metrics_label.setText(
                "Power normalized to incident flux: "
                f"Pinc={power['incident']:.6f}   Prefl={power['reflected']:.6f}   "
                f"Pslab+={power['slab_forward']:.6f}   Pslab-={power['slab_backward']:.6f}   "
                f"Pslab,net={power['slab_net']:.6f}   Ptrans={power['transmitted']:.6f}   "
                f"|1-R-T|={coefficients['energy_balance_error']:.2e}    "
                f"|r|={abs(r):.5f}, arg(r)={np.angle(r):.4f} rad   "
                f"|t|={abs(t):.5f}, arg(t)={np.angle(t):.4f} rad"
            )

        interfaces = coefficients["interfaces"]
        left = interfaces["left"]
        right = interfaces["right"]
        if potential:
            self.interface_label.setText(
                "Interface continuity (analytic scalar potential): "
                f"left |dpsi|={left['E_residual']:.2e}, |dpsi'|={left['H_residual']:.2e}; "
                f"right |dpsi|={right['E_residual']:.2e}, |dpsi'|={right['H_residual']:.2e}. "
                f"psi_left={self._complex_text(left['E_outer'])}, "
                f"psi_right={self._complex_text(right['E_outer'])}"
            )
            self.interpretation_label.setText(
                "This is an analytic piecewise-continuous scattering solve. "
                "Probability current should remain flat while probability density can form interference fringes."
            )
        else:
            self.interface_label.setText(
                "Interface continuity (normalized scalar EM): "
                f"left |dE|={left['E_residual']:.2e}, |dH|={left['H_residual']:.2e}; "
                f"right |dE|={right['E_residual']:.2e}, |dH|={right['H_residual']:.2e}. "
                f"Eleft={self._complex_text(left['E_outer'])}, "
                f"Erot={self._complex_text(right['E_outer'])}"
            )
            self.interpretation_label.setText(
                "For this lossless steady-state slab, net power flux should be flat. "
                "Reflection appears in the directional powers; interference appears in local |E|^2."
            )

    def _probe_moved(self, source: pg.InfiniteLine) -> None:
        if self._syncing_probe:
            return
        self._set_probe_position(float(source.value()))

    def _set_probe_position(self, position: float) -> None:
        if self.field is None:
            return
        position = float(np.clip(position, self.field.grid.x.min(), self.field.grid.x.max()))
        self._syncing_probe = True
        self.field_probe.setValue(position)
        self.intensity_probe.setValue(position)
        self.power_probe.setValue(position)
        self._syncing_probe = False
        self._update_probe_label(position)

    def _update_probe_label(self, position: float) -> None:
        if self.field is None:
            return
        field = self.field
        idx = int(np.argmin(np.abs(field.grid.x - position)))
        row = field.grid.shape[0] // 2
        x = float(field.grid.x[idx])
        value = complex(field.psi[row, idx])
        magnetic = complex(field.metadata["magnetic_field_normalized"][row, idx])
        instantaneous = float(np.real(value * np.exp(-1j * self.phase_offset)))
        intensity = float(abs(value) ** 2)
        flux = float(np.real(value * np.conjugate(magnetic)))
        maps = field.metadata["maps"]
        potential = field.metadata.get("barrier_kind") == "potential_barrier"

        if bool(maps["left_mask"][row, idx]):
            region = "source / incident + reflected"
        elif bool(maps["barrier_mask"][row, idx]):
            region = "potential barrier" if potential else "dielectric slab"
        else:
            region = "transmission region"

        if potential:
            derivative = complex(field.metadata["derivative_field"][row, idx])
            self.probe_label.setText(
                f"Probe x={x:.5f} ({region}): "
                f"psi={self._complex_text(value)}, psi'={self._complex_text(derivative)}, "
                f"phase(psi)={np.angle(value):.5f} rad, "
                f"Re[psi exp(-i omega t)]={instantaneous:.6f}, |psi|^2={intensity:.6f}, "
                f"J/Jinc={flux:.6f}"
            )
        else:
            self.probe_label.setText(
                f"Probe x={x:.5f} ({region}): "
                f"E={self._complex_text(value)}, H/Hinc={self._complex_text(magnetic)}, "
                f"phase(E)={np.angle(value):.5f} rad, "
                f"Re[E exp(-i omega t)]={instantaneous:.6f}, |E|^2={intensity:.6f}, "
                f"S/Sinc={flux:.6f}"
            )

    @staticmethod
    def _complex_text(value: complex) -> str:
        z = complex(value)
        return f"{z.real:.5f}{z.imag:+.5f}i"

from __future__ import annotations

import numpy as np

from ..config import DomainParams, QDSource
from ..geometry import make_grid
from ..metrics import phase_gradient_complex


def straight_waveguide_field(p: DomainParams, s: QDSource | None = None) -> dict:
    xs, ys, uv = make_grid(p.grid_n, p.radius_clip)
    x, y = uv[..., 0], uv[..., 1]
    transverse = np.exp(-((y - p.guide_y) / max(p.guide_width, 1e-9)) ** 2)
    psi = transverse * np.exp(1j * p.k * x)
    return {"xs": xs, "ys": ys, "complex_field": psi, "transverse": transverse}


def straight_waveguide_report(p: DomainParams) -> dict:
    field = straight_waveguide_field(p)
    xs, ys, psi = field["xs"], field["ys"], field["complex_field"]
    dx = float(xs[1] - xs[0])
    dy = float(ys[1] - ys[0])
    power_by_x = np.sum(np.abs(psi) ** 2, axis=0) * dy
    gx, _ = phase_gradient_complex(psi, dx, dy)
    return {
        "power_flux_relative_std": float(np.std(power_by_x) / (np.mean(power_by_x) + 1e-12)),
        "mean_phase_gradient_x": float(np.mean(gx)),
        "expected_k": float(p.k),
        "max_intensity": float(np.max(np.abs(psi) ** 2)),
    }

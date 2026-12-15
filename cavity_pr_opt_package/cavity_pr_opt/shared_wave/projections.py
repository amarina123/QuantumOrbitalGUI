from __future__ import annotations

import numpy as np


def stereographic_area_weight(uv: np.ndarray) -> np.ndarray:
    """Area scale for inverse stereographic pullback from plane to unit sphere."""
    u = uv[..., 0]
    v = uv[..., 1]
    r2 = u * u + v * v
    return 4.0 / (1.0 + r2) ** 2

from __future__ import annotations

import numpy as np
from matplotlib.colors import hsv_to_rgb

from .normalization import normalize_percentile


def complex_hsv_image(psi: np.ndarray) -> np.ndarray:
    hue = (np.angle(psi) + np.pi) / (2.0 * np.pi)
    value = normalize_percentile(np.abs(psi))
    saturation = np.ones_like(value)
    return hsv_to_rgb(np.stack((np.clip(hue, 0, 1), saturation, value), axis=-1))

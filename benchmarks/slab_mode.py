from __future__ import annotations

import numpy as np


def gaussian_slab_mode(y: np.ndarray, center: float, width: float) -> np.ndarray:
    mode = np.exp(-((y - center) / max(width, 1e-12)) ** 2)
    norm = np.sqrt(np.trapz(np.abs(mode) ** 2, y))
    return mode / (norm + 1e-12)


def evanescent_coupling(distance: np.ndarray | float, kappa0: float = 1.0, decay_length: float = 0.25) -> np.ndarray:
    return kappa0 * np.exp(-np.asarray(distance) / max(decay_length, 1e-12))

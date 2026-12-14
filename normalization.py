from __future__ import annotations

import numpy as np


def normalize_percentile(values: np.ndarray, percentiles: tuple[float, float] = (1.0, 99.0)) -> np.ndarray:
    arr = np.nan_to_num(np.asarray(values, dtype=float))
    lo, hi = np.percentile(arr, percentiles)
    return np.clip((arr - lo) / (hi - lo + 1e-12), 0.0, 1.0)


def normalize_total_power(psi: np.ndarray, dx: float, dy: float, target_power: float = 1.0) -> np.ndarray:
    power = float(np.sum(np.abs(psi) ** 2) * dx * dy)
    if power <= 1e-15:
        return psi
    return psi * np.sqrt(target_power / power)

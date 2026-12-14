from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class UnitSystem:
    length_unit_um: float = 1.0
    wavelength_um: float = 1.55
    n_eff: float = 2.0

    @property
    def k0(self) -> float:
        return 2.0 * np.pi / self.wavelength_um

    @property
    def beta(self) -> float:
        return self.n_eff * self.k0

    @property
    def k_model(self) -> float:
        return self.beta * self.length_unit_um

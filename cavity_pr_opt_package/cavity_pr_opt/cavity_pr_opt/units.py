from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class UnitSystem:
    """Normalized-unit convention for the reduced photonics models.

    Current geometry is dimensionless unless a physical scale is supplied. The
    model wavenumber maps from physical units as k_model = beta * L0, where L0
    is length_unit_um.
    """

    length_unit_um: float = 1.0
    wavelength_um: float = 1.55
    n_eff: float = 2.0
    units: str = "normalized"

    @property
    def k0(self) -> float:
        return 2.0 * np.pi / self.wavelength_um

    @property
    def beta(self) -> float:
        return self.n_eff * self.k0

    @property
    def k_model(self) -> float:
        return self.beta * self.length_unit_um

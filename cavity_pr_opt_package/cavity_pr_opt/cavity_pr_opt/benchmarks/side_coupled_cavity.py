from __future__ import annotations

import numpy as np

from ..config import SweepSpec
from ..kernels import coupled_mode_amplitude, coupled_mode_transmission


def side_coupled_cavity_reference(sweep: SweepSpec, omega0: float = 5.0, kappa_i: float = 0.08, kappa_e: float = 0.16):
    omega = np.linspace(sweep.start, sweep.stop, sweep.steps)
    return {
        "omega": omega,
        "amplitude": coupled_mode_amplitude(omega, omega0=omega0, kappa_i=kappa_i, kappa_e=kappa_e),
        "transmission": coupled_mode_transmission(omega, omega0=omega0, kappa_i=kappa_i, kappa_e=kappa_e),
        "model_level": "reduced_photonic_reference",
    }

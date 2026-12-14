from __future__ import annotations

import numpy as np

from shared_wave import make_grid2d

from ..config import DomainParams, QDSource
from .base import PhotonicKernel
from .coupled_mode import CoupledModeReferenceModel, coupled_mode_amplitude, coupled_mode_transmission
from .emission import GuidedEmissionKernel, qd_guided_emission_field
from .helmholtz import Helmholtz2DGreenKernel, helmholtz_free_asymptotic, helmholtz_green_2d
from .heuristic import HeuristicCavityWaveguideKernel, cavity_qd_transport_heuristic
from .parqueting import ParquetingKernel, ParquetingReflectionKernel
from .poly_robin import PolyharmonicRobinKernel

Array = np.ndarray


def kernel_for_params(params: DomainParams, use_kernel: bool = True) -> PhotonicKernel:
    if not use_kernel or params.kernel_kind == "heuristic":
        return HeuristicCavityWaveguideKernel()
    if params.kernel_kind == "parqueting":
        return ParquetingReflectionKernel()
    if params.kernel_kind == "helmholtz_2d":
        return Helmholtz2DGreenKernel()
    if params.kernel_kind == "coupled_mode":
        return CoupledModeReferenceModel()
    if params.kernel_kind == "guided_emission":
        return GuidedEmissionKernel()
    if params.kernel_kind == "poly_robin":
        return PolyharmonicRobinKernel()
    raise ValueError(f"Unsupported kernel_kind: {params.kernel_kind}")


def field_from_params(uv: Array, p: DomainParams, s: QDSource, use_kernel: bool = True):
    return kernel_for_params(p, use_kernel=use_kernel).legacy_field(uv, p, s)


def complex_field_from_params(p: DomainParams, s: QDSource, use_kernel: bool = True):
    grid = make_grid2d(p.grid_n, p.radius_clip, units=p.unit_system.units)
    return kernel_for_params(p, use_kernel=use_kernel).field(grid, p, s)


def build_kernel_for_interface(interface_kind: str, p: DomainParams, s: QDSource) -> ParquetingKernel:
    q = DomainParams(**p.__dict__)
    q.interface_kind = interface_kind
    return ParquetingKernel(q, s)


__all__ = [
    "CoupledModeReferenceModel",
    "GuidedEmissionKernel",
    "HeuristicCavityWaveguideKernel",
    "Helmholtz2DGreenKernel",
    "ParquetingKernel",
    "ParquetingReflectionKernel",
    "PhotonicKernel",
    "PolyharmonicRobinKernel",
    "build_kernel_for_interface",
    "cavity_qd_transport_heuristic",
    "complex_field_from_params",
    "coupled_mode_amplitude",
    "coupled_mode_transmission",
    "field_from_params",
    "helmholtz_free_asymptotic",
    "helmholtz_green_2d",
    "kernel_for_params",
    "qd_guided_emission_field",
]

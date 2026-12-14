"""Adapter for reduced guided-volume mode solving and 3D reconstruction."""

from __future__ import annotations

import sys
from pathlib import Path


def _ensure_local_packages() -> None:
    root = Path(__file__).resolve().parents[2]
    cavity_path = root / "cavity_pr_opt_package" / "cavity_pr_opt"
    if cavity_path.exists() and str(cavity_path) not in sys.path:
        sys.path.insert(0, str(cavity_path))


_ensure_local_packages()

from cavity_pr_opt.benchmarks import (
    GuidedMode2D,
    GuidedModeSolveResult,
    GuidedVolumeParams,
    reconstruct_guided_mode_field,
    solve_guided_volume_modes,
)


class GuidedVolumeAdapter:
    @staticmethod
    def build_params(params: dict | None = None) -> GuidedVolumeParams:
        values = params or {}
        allowed = set(GuidedVolumeParams.__dataclass_fields__)
        return GuidedVolumeParams(**{key: value for key, value in values.items() if key in allowed})

    def solve(self, params: dict | None = None, num_modes: int = 6) -> GuidedModeSolveResult:
        model_params = self.build_params(params)
        return solve_guided_volume_modes(model_params, num_modes=num_modes)

    def reconstruct(self, params: dict, mode: GuidedMode2D):
        return reconstruct_guided_mode_field(self.build_params(params), mode)


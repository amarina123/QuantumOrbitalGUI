"""Adapter for the reduced QD-array Mach-Zehnder benchmark."""

from __future__ import annotations

import sys
from pathlib import Path


def _ensure_package_paths() -> None:
    root = Path(__file__).resolve().parents[2]
    cavity_path = root / "cavity_pr_opt_package" / "cavity_pr_opt"
    if cavity_path.exists() and str(cavity_path) not in sys.path:
        sys.path.insert(0, str(cavity_path))


_ensure_package_paths()

from cavity_pr_opt.benchmarks import (
    MachZehnderQDParams,
    source_state_labels,
    source_state_spec,
    solve_mach_zehnder_qd,
)


class MachZehnderQDAdapter:
    @staticmethod
    def source_state_labels() -> tuple[str, ...]:
        return source_state_labels()

    @staticmethod
    def source_state_value(label_or_value: str) -> str:
        return source_state_spec(label_or_value).value

    @staticmethod
    def source_state_spec(label_or_value: str):
        return source_state_spec(label_or_value)

    @staticmethod
    def build_params(params: dict | None = None) -> MachZehnderQDParams:
        values = {} if params is None else dict(params)
        allowed = set(MachZehnderQDParams.__dataclass_fields__)
        return MachZehnderQDParams(
            **{key: value for key, value in values.items() if key in allowed}
        )

    def simulate(self, params: dict | None = None):
        return solve_mach_zehnder_qd(self.build_params(params))

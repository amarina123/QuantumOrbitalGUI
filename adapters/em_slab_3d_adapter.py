"""GUI adapter for the analytic 3D Maxwell dielectric-slab benchmark."""

from __future__ import annotations

import sys
from pathlib import Path


def _ensure_local_packages() -> None:
    root = Path(__file__).resolve().parents[2]
    cavity_path = root / "cavity_pr_opt_package" / "cavity_pr_opt"
    if cavity_path.exists() and str(cavity_path) not in sys.path:
        sys.path.insert(0, str(cavity_path))


_ensure_local_packages()

from cavity_pr_opt.benchmarks import EMVectorField3D, VectorSlab3DParams, vector_slab_field_3d


class EMSlab3DAdapter:
    def generate_field(self, params: dict | None = None) -> EMVectorField3D:
        values = params or {}
        allowed = set(VectorSlab3DParams.__dataclass_fields__)
        model_params = VectorSlab3DParams(**{key: value for key, value in values.items() if key in allowed})
        return vector_slab_field_3d(model_params)

    @staticmethod
    def metrics(field: EMVectorField3D) -> dict:
        coefficients = field.metadata["coefficients"]
        interfaces = coefficients["interfaces"]
        return {
            "R": float(coefficients["R"]),
            "T": float(coefficients["T"]),
            "energy_balance_error": float(coefficients["energy_balance_error"]),
            "max_interface_residual": max(
                float(interfaces["left"]["E_residual"]),
                float(interfaces["left"]["H_residual"]),
                float(interfaces["right"]["E_residual"]),
                float(interfaces["right"]["H_residual"]),
            ),
        }

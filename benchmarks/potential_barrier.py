from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Any

import numpy as np

from shared_wave import ComplexField2D, Grid2D


@dataclass(frozen=True)
class PotentialBarrierParams:
    """Analytic scalar plane-wave scattering by a 1D rectangular potential.

    Units are normalized so hbar^2 / 2m = 1 and the stationary equation is
    psi'' + (energy - potential) psi = 0 in each constant-potential region.
    """

    energy: float = 6.0
    potential_left: float = 0.0
    potential_barrier: float = 4.0
    potential_right: float = 0.0
    barrier_center: float = 0.0
    barrier_width: float = 0.8
    x_extent: float = 4.0
    y_extent: float = 2.0
    grid_nx: int = 320
    grid_ny: int = 160
    array_backend: str = "numpy"

    def __post_init__(self) -> None:
        if self.energy <= self.potential_left or self.energy <= self.potential_right:
            raise ValueError("energy must exceed left and right lead potentials")
        if self.barrier_width <= 0:
            raise ValueError("barrier_width must be positive")
        if self.x_extent <= 0 or self.y_extent <= 0:
            raise ValueError("domain extents must be positive")
        if self.grid_nx < 4 or self.grid_ny < 4:
            raise ValueError("grid sizes must be at least 4")
        if abs(self.barrier_center) + 0.5 * self.barrier_width >= self.x_extent:
            raise ValueError("potential barrier must fit inside the x domain")
        if self.array_backend not in {"numpy", "auto", "cupy"}:
            raise ValueError("array_backend must be numpy, auto, or cupy")


def _array_namespace(backend: str) -> tuple[Any, str]:
    if backend in {"auto", "cupy"}:
        try:
            import cupy as cp  # type: ignore

            return cp, "cupy"
        except Exception:
            if backend == "cupy":
                raise RuntimeError("CuPy backend requested but cupy is not available")
    return np, "numpy"


def _as_numpy(values):
    if hasattr(values, "get"):
        return values.get()
    return np.asarray(values)


def _wave_number(energy: float, potential: float) -> complex:
    return complex(np.sqrt(complex(float(energy) - float(potential), 0.0)))


def solve_potential_barrier_coefficients(params: PotentialBarrierParams) -> dict[str, complex | float | dict]:
    """Solve exact piecewise-continuous scattering coefficients."""

    k1 = _wave_number(params.energy, params.potential_left)
    k2 = _wave_number(params.energy, params.potential_barrier)
    k3 = _wave_number(params.energy, params.potential_right)
    width = float(params.barrier_width)
    forward = np.exp(1j * k2 * width)
    backward = np.exp(-1j * k2 * width)

    matrix = np.array(
        [
            [1.0, -1.0, -1.0, 0.0],
            [-k1, -k2, k2, 0.0],
            [0.0, forward, backward, -1.0],
            [0.0, k2 * forward, -k2 * backward, -k3],
        ],
        dtype=np.complex128,
    )
    rhs = np.array([-1.0, -k1, 0.0, 0.0], dtype=np.complex128)
    reflection_amplitude, internal_forward, internal_backward, transmission_amplitude = np.linalg.solve(matrix, rhs)

    k1_real = max(float(np.real(k1)), 1e-12)
    k3_real = max(float(np.real(k3)), 0.0)
    reflection = float(abs(reflection_amplitude) ** 2)
    transmission = float((k3_real / k1_real) * abs(transmission_amplitude) ** 2)
    barrier_propagating = abs(float(np.imag(k2))) < 1e-12 and float(np.real(k2)) > 0.0
    if barrier_propagating:
        barrier_forward_current = float((np.real(k2) / k1_real) * abs(internal_forward) ** 2)
        barrier_backward_current = float((np.real(k2) / k1_real) * abs(internal_backward) ** 2)
    else:
        barrier_forward_current = 0.0
        barrier_backward_current = 0.0
    barrier_net_current = float(1.0 - reflection)

    psi_left_outer = 1.0 + reflection_amplitude
    psi_left_inner = internal_forward + internal_backward
    dpsi_left_outer = 1j * k1 * (1.0 - reflection_amplitude)
    dpsi_left_inner = 1j * k2 * (internal_forward - internal_backward)

    psi_right_inner = internal_forward * forward + internal_backward * backward
    psi_right_outer = transmission_amplitude
    dpsi_right_inner = 1j * k2 * (internal_forward * forward - internal_backward * backward)
    dpsi_right_outer = 1j * k3 * transmission_amplitude

    return {
        "r": reflection_amplitude,
        "a": internal_forward,
        "b": internal_backward,
        "t": transmission_amplitude,
        "R": reflection,
        "T": transmission,
        "energy_balance_error": float(abs(1.0 - reflection - transmission)),
        "power": {
            "incident": 1.0,
            "reflected": reflection,
            "slab_forward": barrier_forward_current,
            "slab_backward": barrier_backward_current,
            "slab_net": barrier_net_current,
            "transmitted": transmission,
        },
        "interfaces": {
            "left": {
                "E_outer": psi_left_outer,
                "E_inner": psi_left_inner,
                "H_outer_normalized": dpsi_left_outer,
                "H_inner_normalized": dpsi_left_inner,
                "E_residual": float(abs(psi_left_outer - psi_left_inner)),
                "H_residual": float(abs(dpsi_left_outer - dpsi_left_inner)),
            },
            "right": {
                "E_inner": psi_right_inner,
                "E_outer": psi_right_outer,
                "H_inner_normalized": dpsi_right_inner,
                "H_outer_normalized": dpsi_right_outer,
                "E_residual": float(abs(psi_right_inner - psi_right_outer)),
                "H_residual": float(abs(dpsi_right_inner - dpsi_right_outer)),
            },
        },
        "k_left": k1,
        "k_barrier": k2,
        "k_right": k3,
        "barrier_propagating": bool(barrier_propagating),
    }


def potential_barrier_field(params: PotentialBarrierParams) -> ComplexField2D:
    """Return the analytic stationary wavefunction across a rectangular barrier."""

    xp, backend_used = _array_namespace(params.array_backend)
    coefficients = solve_potential_barrier_coefficients(params)
    x = xp.linspace(-params.x_extent, params.x_extent, params.grid_nx)
    y = xp.linspace(-params.y_extent, params.y_extent, params.grid_ny)
    X, Y = xp.meshgrid(x, y)

    left_edge = params.barrier_center - 0.5 * params.barrier_width
    right_edge = params.barrier_center + 0.5 * params.barrier_width
    left_mask = X < left_edge
    barrier_mask = (X >= left_edge) & (X <= right_edge)
    right_mask = X > right_edge

    r = complex(coefficients["r"])
    a = complex(coefficients["a"])
    b = complex(coefficients["b"])
    t = complex(coefficients["t"])
    k1 = complex(coefficients["k_left"])
    k2 = complex(coefficients["k_barrier"])
    k3 = complex(coefficients["k_right"])

    incident = xp.exp(1j * k1 * (X - left_edge))
    reflected = r * xp.exp(-1j * k1 * (X - left_edge))
    internal_forward = a * xp.exp(1j * k2 * (X - left_edge))
    internal_backward = b * xp.exp(-1j * k2 * (X - left_edge))
    transmitted = t * xp.exp(1j * k3 * (X - right_edge))

    psi = xp.zeros_like(X, dtype=xp.complex128)
    psi = xp.where(left_mask, incident + reflected, psi)
    psi = xp.where(barrier_mask, internal_forward + internal_backward, psi)
    psi = xp.where(right_mask, transmitted, psi)

    derivative_incident = 1j * k1 * incident
    derivative_reflected = -1j * k1 * reflected
    derivative_internal_forward = 1j * k2 * internal_forward
    derivative_internal_backward = -1j * k2 * internal_backward
    derivative_transmitted = 1j * k3 * transmitted
    derivative = xp.zeros_like(X, dtype=xp.complex128)
    derivative = xp.where(left_mask, derivative_incident + derivative_reflected, derivative)
    derivative = xp.where(barrier_mask, derivative_internal_forward + derivative_internal_backward, derivative)
    derivative = xp.where(right_mask, derivative_transmitted, derivative)

    k1_real = max(float(np.real(k1)), 1e-12)
    flux_field = -1j * derivative / k1_real
    current_density = xp.imag(xp.conjugate(psi) * derivative) / k1_real
    potential_map = xp.zeros_like(X, dtype=float)
    potential_map = xp.where(left_mask, float(params.potential_left), potential_map)
    potential_map = xp.where(barrier_mask, float(params.potential_barrier), potential_map)
    potential_map = xp.where(right_mask, float(params.potential_right), potential_map)

    x_np = _as_numpy(x)
    y_np = _as_numpy(y)
    X_np = _as_numpy(X)
    Y_np = _as_numpy(Y)
    grid = Grid2D(
        x=x_np,
        y=y_np,
        X=X_np,
        Y=Y_np,
        dx=float(x_np[1] - x_np[0]),
        dy=float(y_np[1] - y_np[0]),
        units="normalized",
    )

    metadata = {
        "model_level": "analytic_piecewise_continuous",
        "kernel_kind": "plane_wave_potential_barrier",
        "barrier_kind": "potential_barrier",
        "physical_status": "analytic scalar Schrodinger potential-barrier benchmark",
        "params": asdict(params),
        "coefficients": coefficients | {"array_backend_used": backend_used},
        "magnetic_field_normalized": _as_numpy(flux_field),
        "derivative_field": _as_numpy(derivative),
        "probability_current_density": _as_numpy(current_density),
        "maps": {
            "incident": _as_numpy(incident),
            "reflected": _as_numpy(reflected),
            "internal_forward": _as_numpy(internal_forward),
            "internal_backward": _as_numpy(internal_backward),
            "transmitted": _as_numpy(transmitted),
            "derivative_incident": _as_numpy(derivative_incident),
            "derivative_reflected": _as_numpy(derivative_reflected),
            "derivative_internal_forward": _as_numpy(derivative_internal_forward),
            "derivative_internal_backward": _as_numpy(derivative_internal_backward),
            "derivative_transmitted": _as_numpy(derivative_transmitted),
            "probability_current_density": _as_numpy(current_density),
            "potential": _as_numpy(potential_map),
            "left_mask": _as_numpy(left_mask),
            "barrier_mask": _as_numpy(barrier_mask),
            "right_mask": _as_numpy(right_mask),
        },
    }
    return ComplexField2D(grid=grid, psi=_as_numpy(psi), metadata=metadata)


def benchmark_potential_barrier_backend(
    params: PotentialBarrierParams | None = None,
    repeats: int = 3,
) -> dict[str, float | bool | str]:
    """Measure the analytic renderer on NumPy and, when available, CuPy.

    This is intentionally a small opt-in probe rather than a test-suite
    requirement, because many development machines will not have a CUDA runtime.
    """

    params = params or PotentialBarrierParams(grid_nx=640, grid_ny=320)
    repeats = max(1, int(repeats))

    def run_once(backend: str) -> float:
        values = asdict(params)
        values["array_backend"] = backend
        local_params = PotentialBarrierParams(**values)
        start = perf_counter()
        potential_barrier_field(local_params)
        return perf_counter() - start

    numpy_seconds = min(run_once("numpy") for _ in range(repeats))
    report: dict[str, float | bool | str] = {
        "numpy_seconds": float(numpy_seconds),
        "cupy_available": False,
        "cupy_seconds": float("nan"),
        "speedup": float("nan"),
        "recommended_backend": "numpy",
    }
    try:
        cupy_seconds = min(run_once("cupy") for _ in range(repeats))
    except Exception as exc:
        report["cupy_error"] = str(exc)
        return report

    report["cupy_available"] = True
    report["cupy_seconds"] = float(cupy_seconds)
    report["speedup"] = float(numpy_seconds / max(cupy_seconds, 1e-12))
    report["recommended_backend"] = "cupy" if cupy_seconds < numpy_seconds else "numpy"
    return report

import warnings

import numpy as np
from .config import DomainParams

Array = np.ndarray

def make_grid(n: int, radius_clip: float):
    xs = np.linspace(-radius_clip, radius_clip, n)
    ys = np.linspace(-radius_clip, radius_clip, n)
    xg, yg = np.meshgrid(xs, ys)
    uv = np.stack([xg, yg], axis=-1)
    return xs, ys, uv

def grid_spacing(xs: Array, ys: Array) -> tuple[float, float]:
    return float(xs[1] - xs[0]), float(ys[1] - ys[0])

def inverse_stereographic(uv: Array) -> Array:
    u, v = uv[..., 0], uv[..., 1]
    r2 = u*u + v*v
    x = 2.0 * u / (1.0 + r2)
    y = 2.0 * v / (1.0 + r2)
    z = (r2 - 1.0) / (1.0 + r2)
    return np.stack([x, y, z], axis=-1)

def stereographic_project(xyz: Array) -> Array:
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    denom = 1.0 - z
    px = np.full_like(x, np.nan, dtype=float)
    py = np.full_like(y, np.nan, dtype=float)
    mask = np.abs(denom) > 1e-10
    px[mask] = x[mask] / denom[mask]
    py[mask] = y[mask] / denom[mask]
    return np.stack([px, py], axis=-1)

def apply_projection(uv: Array, projection: str) -> Array:
    uv_eff, _ = apply_projection_with_weights(uv, projection, use_jacobian=False)
    return uv_eff

def stereographic_area_weight(uv: Array) -> Array:
    u, v = uv[..., 0], uv[..., 1]
    r2 = u*u + v*v
    return 4.0 / (1.0 + r2) ** 2

def apply_projection_with_weights(uv: Array, projection: str, use_jacobian: bool = False):
    if projection == "stereographic":
        return uv, np.ones(uv.shape[:2], dtype=float)
    if projection == "inverse_stereographic_pullback":
        xyz = inverse_stereographic(uv)
        uv_eff = stereographic_project(np.stack([xyz[..., 0], xyz[..., 1], -xyz[..., 2]], axis=-1))
        if use_jacobian:
            return uv_eff, stereographic_area_weight(uv)
        warnings.warn(
            "Projection comparison is using inverse_stereographic_pullback without "
            "Jacobian area weights; metric differences may include coordinate distortion.",
            RuntimeWarning,
            stacklevel=2,
        )
        return uv_eff, np.ones(uv.shape[:2], dtype=float)
    raise ValueError(f"Unsupported projection: {projection}")

def cavity_mask(x: Array, y: Array, p: DomainParams) -> Array:
    return np.sqrt(x*x + y*y) <= p.cavity_radius

def rim_weight(x: Array, y: Array, p: DomainParams, sigma: float = 0.12) -> Array:
    r = np.sqrt(x*x + y*y)
    return np.exp(-((r - p.cavity_radius) / sigma) ** 2)

def interface_fields(x: Array, y: Array, p: DomainParams):
    R = p.cavity_radius
    gy = p.guide_y
    gw = p.guide_width
    theta = np.arctan2(y, x)
    r = np.sqrt(x*x + y*y)
    rim_env = np.exp(-((r - R) / 0.12) ** 2)

    if p.interface_kind == "through_cavity":
        waveguide_env = np.exp(-(y / gw) ** 4)
        interface_env = waveguide_env
        guide_offset = 0.0
    elif p.interface_kind == "sidecoupled_unidirectional":
        waveguide_env = np.exp(-((y - gy) / gw) ** 4)
        coupling_window = np.exp(-((x - 0.10) / 0.85) ** 2)
        interface_env = waveguide_env * coupling_window * np.exp(-((r - R) / 0.18) ** 2)
        guide_offset = gy
    elif p.interface_kind == "tapered_collector":
        local_width = gw * (0.7 + 0.65 * np.clip(x + 0.4, 0.0, None))
        centerline = -0.82 + 0.10 * np.tanh(1.8 * (x - 0.15))
        waveguide_env = np.exp(-((y - centerline) / (local_width + 1e-9)) ** 4)
        interface_env = waveguide_env * np.exp(-((x - 0.55) / 1.3) ** 2) * np.exp(-((r - R) / 0.20) ** 2)
        guide_offset = -0.82
    elif p.interface_kind == "arc_coupler":
        target_radius = R + 0.22
        target_theta = -0.55
        waveguide_env = np.exp(-((r - target_radius) / 0.12) ** 2) * np.exp(-((theta - target_theta) / 0.85) ** 2)
        interface_env = waveguide_env * rim_env
        guide_offset = gy
    elif p.interface_kind == "evanescent_notch":
        notch = np.exp(-(((x - (R + 0.16)) / 0.22) ** 2 + (y / 0.22) ** 2))
        stem = np.exp(-((y + 0.02) / gw) ** 4) * np.exp(-((x - 1.55) / 0.85) ** 2)
        waveguide_env = stem
        interface_env = notch * rim_env + 0.75 * stem * np.exp(-((x - 1.05) / 0.55) ** 2)
        guide_offset = 0.0
    else:
        raise ValueError(f"Unsupported interface_kind: {p.interface_kind}")

    return {"waveguide_env": waveguide_env, "interface_env": interface_env, "guide_offset": np.array(guide_offset, dtype=float), "rim_env": rim_env}

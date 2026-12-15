import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb

from .config import DomainParams, QDSource
from .geometry import make_grid, apply_projection_with_weights, interface_fields
from .kernels import field_from_params

def render_field(p: DomainParams, s: QDSource, use_kernel: bool = True):
    xs, ys, uv = make_grid(p.grid_n, p.radius_clip)
    uv_eff, _ = apply_projection_with_weights(uv, p.projection, use_jacobian=p.use_projection_jacobian)
    field = field_from_params(uv_eff, p, s, use_kernel=use_kernel)
    hue = (np.angle(field["complex_field"]) + np.pi) / (2.0 * np.pi)
    sat = 0.70 * field["coupling"] + 0.30 * np.abs(field["directionality"])
    sat = sat / (np.nanmax(sat) + 1e-12)
    val = field["amplitude"] / (np.nanmax(field["amplitude"]) + 1e-12)
    rgb = hsv_to_rgb(np.stack([np.clip(hue,0,1), np.clip(sat,0,1), np.clip(val,0,1)], axis=-1))
    return xs, ys, rgb, field

def observable_image(field: dict, mode: str = "hsv") -> np.ndarray:
    psi = field["complex_field"]
    if mode == "intensity":
        arr = np.abs(psi) ** 2
        return _normalize(arr)
    if mode == "phase":
        return (np.angle(psi) + np.pi) / (2.0 * np.pi)
    if mode == "amplitude":
        return _normalize(np.abs(psi))
    if mode == "hsv":
        hue = (np.angle(psi) + np.pi) / (2.0 * np.pi)
        sat = _normalize(field.get("coupling", np.abs(psi)))
        val = _normalize(np.abs(psi))
        return hsv_to_rgb(np.stack([np.clip(hue, 0, 1), np.clip(sat, 0, 1), np.clip(val, 0, 1)], axis=-1))
    raise ValueError(f"Unsupported field display mode: {mode}")

def _normalize(values):
    arr = np.nan_to_num(np.asarray(values, dtype=float))
    lo, hi = np.percentile(arr, [1, 99])
    return np.clip((arr - lo) / (hi - lo + 1e-12), 0.0, 1.0)

def plot_field(p: DomainParams, s: QDSource, use_kernel: bool = True, ax=None, title=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    xs, ys, rgb, field = render_field(p, s, use_kernel=use_kernel)
    ax.imshow(rgb, origin="lower", extent=[xs.min(), xs.max(), ys.min(), ys.max()], aspect="equal")
    add_geometry_overlay(ax, p, s, xs, ys)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title or f"{p.interface_kind} / {p.projection}")
    return ax

def add_geometry_overlay(ax, p: DomainParams, s: QDSource, xs, ys) -> None:
    t = np.linspace(0, 2*np.pi, 400)
    ax.plot(p.cavity_radius * np.cos(t), p.cavity_radius * np.sin(t), linewidth=1.0, color="white", alpha=0.8)
    ax.scatter([s.x], [s.y], s=24, color="white", edgecolor="black", linewidth=0.5)
    xg, yg = np.meshgrid(xs, ys)
    ifields = interface_fields(xg, yg, p)
    waveguide = ifields["waveguide_env"] > np.exp(-1.0)
    interface = ifields["interface_env"] > np.percentile(ifields["interface_env"], 92)
    ax.contour(xg, yg, waveguide.astype(float), levels=[0.5], colors=["cyan"], linewidths=0.8, alpha=0.65)
    ax.contour(xg, yg, interface.astype(float), levels=[0.5], colors=["yellow"], linewidths=0.8, alpha=0.75)

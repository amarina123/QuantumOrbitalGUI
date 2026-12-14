import numpy as np
from .config import DomainParams, QDSource, SweepSpec
from .geometry import make_grid, apply_projection_with_weights, cavity_mask, interface_fields, rim_weight
from .kernels import field_from_params

Array = np.ndarray

def _curvature_proxy(field: Array, dx: float, dy: float) -> Array:
    fy, fx = np.gradient(field, dy, dx)
    fyy, fyx = np.gradient(fy, dy, dx)
    fxy, fxx = np.gradient(fx, dy, dx)
    return np.sqrt(fxx**2 + 2.0 * fxy**2 + fyy**2)

def phase_gradient_complex(psi: Array, dx: float, dy: float, eps: float = 1e-12) -> tuple[Array, Array]:
    dpsi_dy, dpsi_dx = np.gradient(psi, dy, dx)
    denom = psi + eps
    gx = np.imag(dpsi_dx / denom)
    gy = np.imag(dpsi_dy / denom)
    return gx, gy

def mode_overlap(psi: Array, target_mode: Array, weights: Array, dx: float, dy: float) -> float:
    numerator = abs(np.sum(np.conjugate(target_mode) * psi * weights) * dx * dy) ** 2
    psi_norm = np.sum(np.abs(psi) ** 2 * weights) * dx * dy
    mode_norm = np.sum(np.abs(target_mode) ** 2 * weights) * dx * dy
    return float(numerator / (psi_norm * mode_norm + 1e-12))

def phase_winding_number(psi: Array, xg: Array, yg: Array, radius: float) -> float:
    theta = np.arctan2(yg, xg)
    r = np.sqrt(xg*xg + yg*yg)
    ring = np.abs(r - radius) < max(radius * 0.04, 1e-3)
    if np.count_nonzero(ring) < 8:
        return 0.0
    angles = theta[ring]
    phases = np.angle(psi[ring])
    order = np.argsort(angles)
    unwrapped = np.unwrap(phases[order])
    return float((unwrapped[-1] - unwrapped[0]) / (2.0 * np.pi))

def boundary_residuals(psi: Array, xg: Array, yg: Array, p: DomainParams, dx: float, dy: float) -> dict:
    r = np.sqrt(xg*xg + yg*yg)
    rim = np.abs(r - p.cavity_radius) < max(1.5 * max(dx, dy), p.cavity_radius * 0.025)
    if not np.any(rim):
        return {"R_D": 0.0, "R_N": 0.0, "R_R": 0.0}

    dpsi_dy, dpsi_dx = np.gradient(psi, dy, dx)
    nx = xg / (r + 1e-12)
    ny = yg / (r + 1e-12)
    normal_derivative = nx * dpsi_dx + ny * dpsi_dy
    ds = max(dx, dy)
    alpha = float(getattr(p, "robin_alpha", 1.0))
    beta = float(getattr(p, "robin_beta", p.robin_lambda))
    R_D = float(np.sum(np.abs(psi[rim]) ** 2) * ds)
    R_N = float(np.sum(np.abs(normal_derivative[rim]) ** 2) * ds)
    R_R = float(np.sum(np.abs(alpha * psi[rim] + beta * normal_derivative[rim]) ** 2) * ds)
    return {"R_D": R_D, "R_N": R_N, "R_R": R_R}

def compute_metric_bundle(field, xs: Array, ys: Array, p: DomainParams, area_weights: Array | None = None):
    xg, yg = np.meshgrid(xs, ys)
    dx = float(xs[1] - xs[0])
    dy = float(ys[1] - ys[0])
    psi = field["complex_field"]
    I = np.abs(psi) ** 2
    weights = np.ones_like(I, dtype=float) if area_weights is None else np.asarray(area_weights, dtype=float)

    cav = cavity_mask(xg, yg, p)
    ifields = interface_fields(xg, yg, p)
    wg = ifields["waveguide_env"] > np.exp(-1.0)
    gamma_w = ifields["interface_env"]
    rim_w = rim_weight(xg, yg, p)

    P_total = float(np.sum(I * weights) * dx * dy)
    I_cav = float(np.sum(I * cav * weights) * dx * dy)
    I_wg = float(np.sum(I * wg * weights) * dx * dy)
    R_extract = I_wg / (I_cav + 1e-12)
    O_gamma = float(np.sum(I * gamma_w * weights) * dx * dy)

    right = float(np.sum(I * wg * (xg > 0) * weights) * dx * dy)
    left = float(np.sum(I * wg * (xg < 0) * weights) * dx * dy)
    eta_dir = (right - left) / (right + left + 1e-12)

    dpx, dpy = phase_gradient_complex(psi, dx, dy)
    S_vortex = float(np.sum((dpx**2 + dpy**2) * rim_w * weights) * dx * dy)

    curvature = _curvature_proxy(I, dx, dy)
    C_rim = float(np.sum(curvature * rim_w * weights) * dx * dy)

    target_mode = wg.astype(float) * np.exp(1j * p.k * xg)
    residuals = boundary_residuals(psi, xg, yg, p, dx, dy)
    P_cavity_leakage = float(np.sum(I * rim_w * weights) * dx * dy)

    metrics = {
        "I_cav": I_cav,
        "I_wg": I_wg,
        "R_extract": float(R_extract),
        "O_gamma": O_gamma,
        "eta_dir": float(eta_dir),
        "S_vortex": S_vortex,
        "C_rim": C_rim,
        "P_total": P_total,
        "P_right": right,
        "P_left": left,
        "P_cavity_leakage": P_cavity_leakage,
        "phase_winding_number": phase_winding_number(psi, xg, yg, p.cavity_radius),
        "mode_overlap": mode_overlap(psi, target_mode, weights, dx, dy),
        "boundary_residual": residuals["R_R"],
        "boundary_residual_dirichlet": residuals["R_D"],
        "boundary_residual_neumann": residuals["R_N"],
        "boundary_residual_robin": residuals["R_R"],
        "energy_balance_error": abs(P_total - I_cav - I_wg) / (P_total + 1e-12),
    }
    if "laplacian_residual_norm" in field:
        metrics["poly_laplacian_residual_norm"] = float(field["laplacian_residual_norm"])
    if "robin_boundary_residual_norm" in field:
        metrics["poly_robin_boundary_residual_norm"] = float(field["robin_boundary_residual_norm"])
    if "analytic_kernel_defect_norm" in field:
        metrics["poly_analytic_kernel_defect_norm"] = float(field["analytic_kernel_defect_norm"])
    if "arc_kernel_defect_norm" in field:
        metrics["poly_arc_kernel_defect_norm"] = float(field["arc_kernel_defect_norm"])
    if "transmitted_power" in field and "reflected_power" in field:
        transmitted = float(np.sum(field["transmitted_power"] * weights) * dx * dy)
        reflected = float(np.sum(field["reflected_power"] * weights) * dx * dy)
        incident_channel = (
            float(np.sum(field["incident_power"] * weights) * dx * dy)
            if "incident_power" in field
            else transmitted + reflected
        )
        metrics["poly_transmitted_power"] = transmitted
        metrics["poly_reflected_power"] = reflected
        metrics["poly_channel_transmission"] = transmitted / (transmitted + reflected + 1e-12)
        metrics["poly_channel_reflection"] = reflected / (transmitted + reflected + 1e-12)
        metrics["poly_channel_balance_error"] = abs(incident_channel - transmitted - reflected) / (
            incident_channel + 1e-12
        )
    return metrics

def run_sweep(p: DomainParams, s: QDSource, sweep: SweepSpec, use_kernel: bool = True, projection: str | None = None):
    xs, ys, uv = make_grid(p.grid_n, p.radius_clip)
    proj = p.projection if projection is None else projection
    uv_eff, area_weights = apply_projection_with_weights(uv, proj, use_jacobian=p.use_projection_jacobian)

    metric_names = [
        "I_cav",
        "I_wg",
        "R_extract",
        "O_gamma",
        "eta_dir",
        "S_vortex",
        "C_rim",
        "P_total",
        "P_right",
        "P_left",
        "P_cavity_leakage",
        "phase_winding_number",
        "mode_overlap",
        "boundary_residual",
        "boundary_residual_dirichlet",
        "boundary_residual_neumann",
        "boundary_residual_robin",
        "energy_balance_error",
    ]
    out = {k: [] for k in ["s_values", *metric_names]}
    s_values = np.linspace(sweep.start, sweep.stop, sweep.steps)

    for val in s_values:
        p_local = DomainParams(**p.__dict__)
        s_local = QDSource(**s.__dict__)
        if sweep.name == "k":
            p_local.k = float(val)
        elif sweep.name == "guide_y":
            p_local.guide_y = float(val)
        elif sweep.name == "guide_width":
            p_local.guide_width = float(val)
        elif sweep.name == "qd_x":
            s_local.x = float(val)
        elif sweep.name == "qd_y":
            s_local.y = float(val)
        elif sweep.name == "robin_lambda":
            p_local.robin_lambda = float(val)
        else:
            raise ValueError(f"Unsupported sweep variable: {sweep.name}")

        field = field_from_params(uv_eff, p_local, s_local, use_kernel=use_kernel)
        m = compute_metric_bundle(field, xs, ys, p_local, area_weights=area_weights)
        out["s_values"].append(float(val))
        for k, v in m.items():
            out[k].append(float(v))

    for k, v in out.items():
        out[k] = np.array(v, dtype=float)
    return out

def summarize_sweep(results):
    summary = {}
    s = results["s_values"]
    metric_names = [name for name in results if name != "s_values"]
    for name in metric_names:
        arr = results[name]
        idx = int(np.argmax(np.abs(arr) if name == "eta_dir" else arr))
        peak = arr[idx]
        summary[f"mean_{name}"] = float(np.mean(arr))
        summary[f"max_{name}"] = float(peak)
        summary[f"argmax_{name}"] = float(s[idx])
        summary[f"var_{name}"] = float(np.var(arr))
        thr = 0.8 * np.max(np.abs(arr) if name == "eta_dir" else arr)
        base = np.abs(arr) if name == "eta_dir" else arr
        summary[f"width_{name}"] = int(np.sum(base > thr)) if thr > 0 else 0
    return summary

def projection_discrepancy(sum_a, sum_b):
    out = {}
    for key, a in sum_a.items():
        b = float(sum_b.get(key, 0.0))
        out[key] = abs(float(a) - b) / (abs(float(a)) + abs(b) + 1e-12)
    return out

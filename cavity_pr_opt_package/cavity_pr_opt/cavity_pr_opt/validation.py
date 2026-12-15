import copy
import numpy as np
import matplotlib.pyplot as plt

from .config import DomainParams, QDSource, SweepSpec
from .metrics import run_sweep, summarize_sweep, projection_discrepancy
from .visualization import plot_field
from .ga import _build_params, _fitness_from_summaries
from .kernels import coupled_mode_transmission


def print_configuration(best_params: dict, sweep: SweepSpec) -> None:
    fixed_keys = ["projection", "grid_n", "radius_clip", "qd_size", "qd_strength"]
    print("=== FIXED SETTINGS ===")
    for k in fixed_keys:
        if k in best_params:
            print(f"{k} = {best_params[k]}")
    print(f"sweep = {sweep.name} from {sweep.start} to {sweep.stop} in {sweep.steps} steps")

    print("\n=== WINNING PARAMETERS ===")
    for k, v in best_params.items():
        if k not in fixed_keys:
            print(f"{k} = {v}")


def evaluate_frozen_design(best_params: dict, sweep: SweepSpec, use_kernel: bool = True) -> dict:
    p, s = _build_params(best_params)

    rs = run_sweep(p, s, sweep, use_kernel=use_kernel, projection="stereographic")
    rp = run_sweep(p, s, sweep, use_kernel=use_kernel, projection="inverse_stereographic_pullback")

    ss = summarize_sweep(rs)
    sp = summarize_sweep(rp)
    dd = projection_discrepancy(ss, sp)
    fitness = _fitness_from_summaries(ss, sp, dd)

    return {
        "params": best_params,
        "stereo": rs,
        "pullback": rp,
        "summary_stereo": ss,
        "summary_pullback": sp,
        "discrepancy": dd,
        "fitness": fitness,
        "model_level": p.model_level,
        "physical_status": "heuristic fitness; compare with reduced references before predictive use",
    }


def coupled_mode_reference_curve(sweep: SweepSpec, omega0: float = 5.0, kappa_i: float = 0.08, kappa_e: float = 0.16) -> dict:
    values = np.linspace(sweep.start, sweep.stop, sweep.steps)
    return {
        "s_values": values,
        "T": coupled_mode_transmission(values, omega0=omega0, kappa_i=kappa_i, kappa_e=kappa_e),
        "model_level": "reduced_photonic_reference",
    }


def print_summary(result: dict) -> None:
    print("\n=== SUMMARY METRICS (stereographic) ===")
    for k, v in result["summary_stereo"].items():
        print(f"{k} = {v}")

    print("\n=== SUMMARY METRICS (pullback) ===")
    for k, v in result["summary_pullback"].items():
        print(f"{k} = {v}")

    print("\n=== PROJECTION DISCREPANCY ===")
    for k, v in result["discrepancy"].items():
        print(f"{k} = {v}")

    print(f"\n=== FITNESS ===\nfitness = {result['fitness']}")


def plot_winner_fields(best_params: dict, use_kernel: bool = True) -> None:
    p, s = _build_params(best_params)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    p1 = copy.deepcopy(p)
    p1.projection = "stereographic"
    plot_field(p1, s, use_kernel=use_kernel, ax=axes[0], title="Winner / stereographic")

    p2 = copy.deepcopy(p)
    p2.projection = "inverse_stereographic_pullback"
    plot_field(p2, s, use_kernel=use_kernel, ax=axes[1], title="Winner / pullback")

    plt.tight_layout()
    plt.show()


def plot_metric_waveforms(result: dict) -> None:
    names = ["I_cav", "I_wg", "R_extract", "O_gamma", "eta_dir", "S_vortex", "C_rim"]
    svals = result["stereo"]["s_values"]

    fig, axes = plt.subplots(4, 2, figsize=(12, 12))
    axes = axes.flatten()

    for ax, name in zip(axes, names):
        ax.plot(svals, result["stereo"][name], label="stereo")
        ax.plot(svals, result["pullback"][name], label="pullback")
        ax.set_title(name)
        ax.legend()

    axes[-1].axis("off")
    plt.tight_layout()
    plt.show()


def local_sensitivity_scan(
    best_params: dict,
    sweep: SweepSpec,
    param_name: str,
    frac: float = 0.15,
    steps: int = 9,
    use_kernel: bool = True,
) -> dict:
    center = best_params[param_name]
    if not isinstance(center, (int, float)):
        raise ValueError(f"{param_name} must be continuous for sensitivity scan")

    values = np.linspace(center * (1 - frac), center * (1 + frac), steps)
    fits = []

    for val in values:
        trial = dict(best_params)
        trial[param_name] = float(val)
        res = evaluate_frozen_design(trial, sweep, use_kernel=use_kernel)
        fits.append(res["fitness"])

    return {"param": param_name, "values": values, "fitness": np.array(fits)}


def plot_sensitivity(scan: dict) -> None:
    plt.figure(figsize=(6, 4))
    plt.plot(scan["values"], scan["fitness"], marker="o")
    plt.xlabel(scan["param"])
    plt.ylabel("fitness")
    plt.title(f"Sensitivity: {scan['param']}")
    plt.tight_layout()
    plt.show()


def geometry_ablation(best_params: dict, sweep: SweepSpec, use_kernel: bool = True) -> list[dict]:
    kinds = [
        "through_cavity",
        "sidecoupled_unidirectional",
        "tapered_collector",
        "arc_coupler",
        "evanescent_notch",
    ]
    out = []
    for kind in kinds:
        trial = dict(best_params)
        trial["interface_kind"] = kind
        res = evaluate_frozen_design(trial, sweep, use_kernel=use_kernel)
        out.append({
            "interface_kind": kind,
            "fitness": res["fitness"],
            "mean_R_extract": res["summary_stereo"]["mean_R_extract"],
            "max_eta_dir": res["summary_stereo"]["max_eta_dir"],
            "mean_O_gamma": res["summary_stereo"]["mean_O_gamma"],
            "max_S_vortex": res["summary_stereo"]["max_S_vortex"],
            "mean_C_rim": res["summary_stereo"]["mean_C_rim"],
        })
    return out


def print_geometry_ablation(rows: list[dict]) -> None:
    print("\n=== GEOMETRY ABLATION ===")
    for row in sorted(rows, key=lambda r: r["fitness"], reverse=True):
        print(row)

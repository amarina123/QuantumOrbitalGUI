import json
from cavity_pr_opt.config import SweepSpec
from cavity_pr_opt.validation import (
    print_configuration,
    evaluate_frozen_design,
    print_summary,
    plot_winner_fields,
    plot_metric_waveforms,
    local_sensitivity_scan,
    plot_sensitivity,
    geometry_ablation,
    print_geometry_ablation,
)

best_params = {
    "projection": "stereographic",
    "grid_n": 180,
    "radius_clip": 3.0,
    "qd_size": 0.07,
    "qd_strength": 1.0,
    "cavity_radius": 0.9501412725518531,
    "guide_y": -1.1022027168822968,
    "guide_width": 0.31497141212733315,
    "robin_lambda": 0.8613291398025396,
    "eta_img": 1.1,
    "eta_guide": 0.06864917390178667,
    "k": 4.645264218144061,
    "qd_x": 0.24791786020389533,
    "qd_y": 0.030605548564722335,
    "interface_kind": "tapered_collector",
}

sweep = SweepSpec(name="k", start=3.0, stop=7.5, steps=8)

print_configuration(best_params, sweep)

result = evaluate_frozen_design(best_params, sweep, use_kernel=True)
print_summary(result)

plot_winner_fields(best_params, use_kernel=True)
plot_metric_waveforms(result)

for pname in ["cavity_radius", "guide_y", "guide_width", "robin_lambda", "eta_img", "eta_guide", "qd_x", "k"]:
    scan = local_sensitivity_scan(best_params, sweep, pname, frac=0.15, steps=7, use_kernel=True)
    plot_sensitivity(scan)

rows = geometry_ablation(best_params, sweep, use_kernel=True)
print_geometry_ablation(rows)

def save_validation_report(path: str, result: dict) -> None:
    serializable = {
        "params": result["params"],
        "summary_stereo": result["summary_stereo"],
        "summary_pullback": result["summary_pullback"],
        "discrepancy": result["discrepancy"],
        "fitness": result["fitness"],
    }
    with open(path, "w") as f:
        json.dump(serializable, f, indent=2)

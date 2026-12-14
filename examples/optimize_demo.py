from cavity_pr_opt.config import GAConfig, SweepSpec
from cavity_pr_opt.ga import genetic_optimize

best = genetic_optimize(
    fixed={"projection": "stereographic", "grid_n": 180, "radius_clip": 3.0, "qd_size": 0.07, "qd_strength": 1.0},
    free_bounds={
        "cavity_radius": (0.95, 1.25),
        "guide_y": (-1.45, -0.75),
        "guide_width": (0.12, 0.32),
        "robin_lambda": (0.0, 1.0),
        "eta_img": (0.1, 1.1),
        "eta_guide": (0.05, 1.0),
        "k": (2.5, 8.5),
        "qd_x": (-0.25, 0.25),
        "qd_y": (-0.15, 0.15),
    },
    free_categories={"interface_kind": ["through_cavity", "sidecoupled_unidirectional", "tapered_collector", "arc_coupler", "evanescent_notch"]},
    ga=GAConfig(population_size=10, generations=4, seed=11),
    sweep=SweepSpec(name="k", start=3.0, stop=7.5, steps=8),
    use_kernel=True,
)
print("Best fitness:", best["fitness"])
print(best["params"])

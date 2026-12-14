import random
from dataclasses import asdict, dataclass
from .config import DomainParams, QDSource, SweepSpec, GAConfig
from .metrics import run_sweep, summarize_sweep, projection_discrepancy

@dataclass
class OptimizationResult:
    best_params: dict
    best_fitness: float
    history: list[dict]
    model_level: str
    validation_summary: dict

def _build_params(params_dict):
    p = DomainParams(
        cavity_radius=params_dict["cavity_radius"],
        guide_y=params_dict["guide_y"],
        guide_width=params_dict["guide_width"],
        robin_lambda=params_dict["robin_lambda"],
        eta_img=params_dict["eta_img"],
        eta_guide=params_dict["eta_guide"],
        k=params_dict["k"],
        interface_kind=params_dict["interface_kind"],
        projection=params_dict.get("projection", "stereographic"),
        kernel_kind=params_dict.get("kernel_kind", "parqueting"),
        model_level=params_dict.get("model_level", "kernel_inspired"),
        boundary_condition_kind=params_dict.get("boundary_condition_kind", "robin_placeholder"),
        grid_n=int(params_dict.get("grid_n", 220)),
        radius_clip=float(params_dict.get("radius_clip", 3.0)),
        use_projection_jacobian=bool(params_dict.get("use_projection_jacobian", False)),
    )
    s = QDSource(
        x=params_dict["qd_x"],
        y=params_dict["qd_y"],
        size=float(params_dict.get("qd_size", 0.07)),
        strength=float(params_dict.get("qd_strength", 1.0)),
    )
    return p, s

def validate_params(params: DomainParams, source: QDSource) -> list[str]:
    warnings = []
    if params.cavity_radius <= 0:
        warnings.append("cavity_radius must be > 0")
    if params.guide_width <= 0:
        warnings.append("guide_width must be > 0")
    if params.k <= 0:
        warnings.append("k must be > 0")
    if params.grid_n < 32:
        warnings.append("grid_n is likely too coarse for stable metrics")
    dx = 2.0 * params.radius_clip / max(params.grid_n - 1, 1)
    if params.guide_width / max(dx, 1e-12) < 4:
        warnings.append("guide_width is sampled by fewer than four grid cells")
    source_radius = (source.x**2 + source.y**2) ** 0.5
    if source_radius > 1.2 * params.cavity_radius:
        warnings.append("QD source is far outside the cavity region")
    if params.radius_clip <= params.cavity_radius:
        warnings.append("radius_clip should exceed cavity_radius")
    return warnings

def _fitness_from_summaries(sa, sb, d):
    avg_extract = 0.5 * (sa["mean_R_extract"] + sb["mean_R_extract"])
    peak_dir = 0.5 * (abs(sa["max_eta_dir"]) + abs(sb["max_eta_dir"]))
    avg_overlap = 0.5 * (sa["mean_O_gamma"] + sb["mean_O_gamma"])
    peak_vortex = 0.5 * (sa["max_S_vortex"] + sb["max_S_vortex"])
    avg_rim = 0.5 * (sa["mean_C_rim"] + sb["mean_C_rim"])
    proj_pen = sum(v for k, v in d.items() if k.startswith(("mean_", "max_"))) / max(1, len(d))
    return float(2.5*avg_extract + 2.0*peak_dir + 1.5*avg_overlap + 1.0*peak_vortex + 0.5*avg_rim - 1.5*proj_pen)

def _sample_individual(fixed, free_bounds, free_categories, rng):
    x = dict(fixed)
    for k, (lo, hi) in free_bounds.items():
        x[k] = lo + (hi - lo) * rng.random()
    for k, vals in free_categories.items():
        x[k] = rng.choice(list(vals))
    return x

def _mutate(ind, free_bounds, free_categories, cfg, rng):
    child = dict(ind)
    for k, (lo, hi) in free_bounds.items():
        if rng.random() < cfg.mutation_rate:
            sigma = 0.15 * (hi - lo)
            child[k] = min(hi, max(lo, child[k] + rng.gauss(0.0, sigma)))
    for k, vals in free_categories.items():
        if rng.random() < cfg.mutation_rate:
            child[k] = rng.choice(list(vals))
    return child

def _crossover(a, b, free_bounds, free_categories, cfg, rng):
    ca, cb = dict(a), dict(b)
    for k in free_bounds:
        if rng.random() < cfg.crossover_rate:
            alpha = rng.random()
            va = alpha * a[k] + (1 - alpha) * b[k]
            vb = alpha * b[k] + (1 - alpha) * a[k]
            lo, hi = free_bounds[k]
            ca[k] = min(hi, max(lo, va))
            cb[k] = min(hi, max(lo, vb))
    for k in free_categories:
        if rng.random() < cfg.crossover_rate:
            ca[k], cb[k] = b[k], a[k]
    return ca, cb

def _tournament(pop_eval, cfg, rng):
    picks = rng.sample(pop_eval, min(cfg.tournament_size, len(pop_eval)))
    return max(picks, key=lambda z: z["fitness"])["params"]

def genetic_optimize(fixed, free_bounds, free_categories, ga: GAConfig, sweep: SweepSpec, use_kernel: bool = True):
    rng = random.Random(ga.seed)
    population = [_sample_individual(fixed, free_bounds, free_categories, rng) for _ in range(ga.population_size)]
    best = None
    history = []
    for generation in range(ga.generations):
        evaluated = []
        for individual in population:
            p, s = _build_params(individual)
            constraint_warnings = validate_params(p, s)
            rs = run_sweep(p, s, sweep, use_kernel=use_kernel, projection="stereographic")
            rp = run_sweep(p, s, sweep, use_kernel=use_kernel, projection="inverse_stereographic_pullback")
            ss = summarize_sweep(rs)
            sp = summarize_sweep(rp)
            dd = projection_discrepancy(ss, sp)
            fit = _fitness_from_summaries(ss, sp, dd)
            if constraint_warnings:
                fit -= 0.25 * len(constraint_warnings)
            rec = {
                "params": individual,
                "fitness": fit,
                "summary_stereo": ss,
                "summary_pullback": sp,
                "discrepancy": dd,
                "constraint_warnings": constraint_warnings,
                "model_level": p.model_level,
            }
            evaluated.append(rec)
            if best is None or fit > best["fitness"]:
                best = rec
        evaluated.sort(key=lambda z: z["fitness"], reverse=True)
        history.append({
            "generation": generation,
            "best_fitness": float(evaluated[0]["fitness"]),
            "mean_fitness": float(sum(e["fitness"] for e in evaluated) / len(evaluated)),
            "best_params": dict(evaluated[0]["params"]),
            "best_warnings": list(evaluated[0]["constraint_warnings"]),
        })
        new_pop = [dict(evaluated[i]["params"]) for i in range(min(ga.elite_count, len(evaluated)))]
        while len(new_pop) < ga.population_size:
            p1 = _tournament(evaluated, ga, rng)
            p2 = _tournament(evaluated, ga, rng)
            c1, c2 = _crossover(p1, p2, free_bounds, free_categories, ga, rng)
            c1 = _mutate(c1, free_bounds, free_categories, ga, rng)
            c2 = _mutate(c2, free_bounds, free_categories, ga, rng)
            new_pop.append(c1)
            if len(new_pop) < ga.population_size:
                new_pop.append(c2)
        population = new_pop
    best["history"] = history
    best["optimization_result"] = asdict(OptimizationResult(
        best_params=dict(best["params"]),
        best_fitness=float(best["fitness"]),
        history=history,
        model_level=best.get("model_level", "kernel_inspired"),
        validation_summary={
            "projection_discrepancy": best.get("discrepancy", {}),
            "constraint_warnings": best.get("constraint_warnings", []),
            "heuristic_fitness": True,
        },
    ))
    return best

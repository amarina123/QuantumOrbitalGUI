from dataclasses import dataclass, field

from .units import UnitSystem

@dataclass
class DomainParams:
    cavity_radius: float = 1.1
    guide_y: float = -1.28
    guide_width: float = 0.20
    robin_lambda: float = 0.25
    robin_alpha: float = 1.0
    robin_beta: float = 0.25
    poly_order: int = 3
    poly_solver_kind: str = "analytic_arc"
    eta_img: float = 0.55
    eta_guide: float = 0.35
    k: float = 5.0
    interface_kind: str = "sidecoupled_unidirectional"
    projection: str = "stereographic"
    kernel_kind: str = "parqueting"
    model_level: str = "kernel_inspired"
    boundary_condition_kind: str = "robin_placeholder"
    grid_n: int = 300
    radius_clip: float = 3.0
    use_projection_jacobian: bool = False
    phase_offset: float = 0.0
    unit_system: UnitSystem = field(default_factory=UnitSystem)

@dataclass
class QDSource:
    x: float = 0.18
    y: float = 0.0
    size: float = 0.07
    strength: float = 1.0

@dataclass
class SweepSpec:
    name: str = "k"
    start: float = 3.0
    stop: float = 8.0
    steps: int = 10

@dataclass
class GAConfig:
    population_size: int = 16
    generations: int = 8
    elite_count: int = 2
    tournament_size: int = 3
    crossover_rate: float = 0.7
    mutation_rate: float = 0.2
    seed: int | None = None

"""Shared names and ordering for the multi-module workbench."""

ANALYTIC_ORBITAL_MODE = "Analytic Orbital"
NUMERICAL_EVOLUTION_MODE = "Numerical Evolution"
PHOTONIC_RESPONSE_MODE = "Cavity / Waveguide Photonic Response"
POLY_ROBIN_MODE = "Polyharmonic Robin Boundary Design"
EM_BARRIER_MODE = "Plane Wave / Dielectric Barrier Test"
POTENTIAL_BARRIER_MODE = "Plane Wave / Potential Barrier Test"
VAN_DER_PAUW_MODE = "Van der Pauw / Hall Sheet Solver"
EM_SLAB_3D_MODE = "3D Maxwell E/H/B Dielectric Slab"
GUIDED_VOLUME_3D_MODE = "3D Guided Volume Modes / Fiber"
COUPLED_CAVITY_3D_MODE = "3D Coupled Cavity / Waveguide Modes"
MZI_MODE = "QD Array / Mach-Zehnder Wigner Modes"

PHOTONIC_SURFACE_MODES = frozenset(
    {PHOTONIC_RESPONSE_MODE, POLY_ROBIN_MODE}
)

SIMULATION_MODES = (
    MZI_MODE,
    COUPLED_CAVITY_3D_MODE,
    GUIDED_VOLUME_3D_MODE,
    EM_SLAB_3D_MODE,
    PHOTONIC_RESPONSE_MODE,
    POLY_ROBIN_MODE,
    EM_BARRIER_MODE,
    POTENTIAL_BARRIER_MODE,
    VAN_DER_PAUW_MODE,
    ANALYTIC_ORBITAL_MODE,
    NUMERICAL_EVOLUTION_MODE,
)

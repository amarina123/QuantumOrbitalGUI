from __future__ import annotations

import numpy as np
import pytest

from cavity_pr_opt.benchmarks.coupled_cavity_solver import (
    VECTOR_PML_BACKEND,
    CoupledCavitySolverConfig,
)
from cavity_pr_opt.benchmarks.coupled_cavity_volume import (
    CoupledCavityVolumeParams,
)
from cavity_pr_opt.benchmarks.qd_cavity_coupling import (
    analyze_qd_vector_mode,
)
from cavity_pr_opt.benchmarks.qd_confinement_3d import (
    QDConfinement3DParams,
    solve_qd_confinement_3d,
)
from cavity_pr_opt.benchmarks.vector_pml_qnm_2d import (
    _passive_square_roots,
    assemble_variable_divergence,
    assemble_vector_pml_operator,
    reconstruct_vector_pml_field,
    solve_vector_pml_modes,
)


def _sampled_dirichlet_mode(
    nx: int,
    ny: int,
    mode_x: int,
    mode_y: int,
) -> np.ndarray:
    x_index = np.arange(1, nx - 1, dtype=float)
    y_index = np.arange(1, ny - 1, dtype=float)
    return (
        np.sin(np.pi * mode_x * x_index[:, None] / (nx - 1))
        * np.sin(np.pi * mode_y * y_index[None, :] / (ny - 1))
    ).ravel()


def _discrete_dirichlet_eigenvalue(
    *,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    mode_x: int,
    mode_y: int,
    coefficient_x: complex,
    coefficient_y: complex,
) -> complex:
    return (
        4.0
        * coefficient_x
        * np.sin(np.pi * mode_x / (2.0 * (nx - 1))) ** 2
        / dx**2
        + 4.0
        * coefficient_y
        * np.sin(np.pi * mode_y / (2.0 * (ny - 1))) ** 2
        / dy**2
    )


def _vector_config(grid_n: int = 31) -> CoupledCavitySolverConfig:
    return CoupledCavitySolverConfig(
        backend_id=VECTOR_PML_BACKEND,
        vector_grid_n=grid_n,
        pml_thickness_um=0.65,
        pml_strength=3.0,
        pml_order=3,
        eigensolver_tolerance=1e-8,
        eigensolver_maxiter=1500,
    )


@pytest.fixture(scope="module")
def vector_result():
    return solve_vector_pml_modes(
        CoupledCavityVolumeParams(grid_n=25),
        num_modes=1,
        solver_config=_vector_config(),
    )


def test_constant_coefficient_operator_matches_rectangular_pec_spectrum():
    """A sampled sine mode is an exact oracle for the assembled stencil."""

    nx, ny = 19, 23
    length_x, length_y = 2.3, 1.7
    dx = length_x / (nx - 1)
    dy = length_y / (ny - 1)
    coefficient_x = 1.4
    coefficient_y = 0.8
    mode_x, mode_y = 2, 3
    shape = (nx, ny)
    operator = assemble_variable_divergence(
        np.full(shape, coefficient_x),
        np.full(shape, coefficient_y),
        dx,
        dy,
    )
    mode = _sampled_dirichlet_mode(nx, ny, mode_x, mode_y)
    expected = _discrete_dirichlet_eigenvalue(
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        mode_x=mode_x,
        mode_y=mode_y,
        coefficient_x=coefficient_x,
        coefficient_y=coefficient_y,
    )

    residual = np.linalg.norm(operator @ mode - expected * mode)
    scale = abs(expected) * np.linalg.norm(mode)
    assert residual / scale < 2e-14
    hermitian_defect = operator - operator.getH()
    assert (
        hermitian_defect.nnz == 0
        or np.max(np.abs(hermitian_defect.data)) < 1e-14
    )


def test_constant_coefficient_operator_converges_at_second_order():
    """The finite-difference eigenvalue approaches the continuum PEC oracle."""

    length_x, length_y = 2.0, 1.5
    coefficient_x, coefficient_y = 1.2, 0.7
    mode_x, mode_y = 1, 2
    continuum = (
        coefficient_x * (np.pi * mode_x / length_x) ** 2
        + coefficient_y * (np.pi * mode_y / length_y) ** 2
    )
    errors = []
    for nx in (17, 33, 65):
        ny = nx
        dx = length_x / (nx - 1)
        dy = length_y / (ny - 1)
        operator = assemble_variable_divergence(
            np.full((nx, ny), coefficient_x),
            np.full((nx, ny), coefficient_y),
            dx,
            dy,
        )
        mode = _sampled_dirichlet_mode(nx, ny, mode_x, mode_y)
        numerical = np.vdot(mode, operator @ mode) / np.vdot(mode, mode)
        errors.append(abs(float(np.real(numerical)) - continuum))

    assert errors[1] < 0.27 * errors[0]
    assert errors[2] < 0.27 * errors[1]


def test_uniform_complex_permittivity_has_passive_analytic_q():
    """Positive dielectric loss must produce Im(k) < 0 with the stated sign."""

    nx, ny = 21, 25
    dx, dy = 0.11, 0.09
    mode_x, mode_y = 2, 1
    epsilon = 2.25 * (1.0 + 0.04j)
    coefficient = 1.0 / epsilon
    operator = assemble_variable_divergence(
        np.full((nx, ny), coefficient),
        np.full((nx, ny), coefficient),
        dx,
        dy,
    )
    mode = _sampled_dirichlet_mode(nx, ny, mode_x, mode_y)
    expected_lambda = _discrete_dirichlet_eigenvalue(
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        mode_x=mode_x,
        mode_y=mode_y,
        coefficient_x=coefficient,
        coefficient_y=coefficient,
    )
    residual = np.linalg.norm(operator @ mode - expected_lambda * mode)
    assert residual / (abs(expected_lambda) * np.linalg.norm(mode)) < 2e-14

    complex_k = _passive_square_roots(
        np.asarray([expected_lambda])
    )[0]
    expected_k = np.sqrt(
        _discrete_dirichlet_eigenvalue(
            nx=nx,
            ny=ny,
            dx=dx,
            dy=dy,
            mode_x=mode_x,
            mode_y=mode_y,
            coefficient_x=1.0,
            coefficient_y=1.0,
        )
        / epsilon
    )
    if np.imag(expected_k) > 0.0:
        expected_k = np.conjugate(expected_k)

    assert complex_k == pytest.approx(expected_k, rel=2e-14)
    assert np.real(complex_k) > 0.0
    assert np.imag(complex_k) < 0.0
    quality = np.real(complex_k) / (-2.0 * np.imag(complex_k))
    expected_quality = np.real(expected_k) / (-2.0 * np.imag(expected_k))
    assert quality == pytest.approx(expected_quality, rel=2e-14)


def test_public_pml_assembly_has_a_matched_passive_stretch():
    params = CoupledCavityVolumeParams(
        grid_n=25,
        material_loss_tangent=0.0,
    )
    config = _vector_config()
    assembly = assemble_vector_pml_operator(
        params,
        solver_config=config,
    )
    cells = config.pml_cells(params.radius_clip, config.vector_grid_n)
    expected_physical = np.zeros_like(assembly.pml_mask)
    expected_physical[cells:-cells, cells:-cells] = True

    for stretch in (assembly.stretch_x, assembly.stretch_y):
        assert stretch == pytest.approx(stretch[::-1], abs=1e-15)
        assert stretch[cells:-cells] == pytest.approx(1.0, abs=1e-15)
        assert np.real(stretch) == pytest.approx(1.0, abs=1e-15)
        assert np.all(np.imag(stretch) >= 0.0)
        assert np.imag(stretch[0]) == pytest.approx(config.pml_strength)
        assert np.imag(stretch[-1]) == pytest.approx(config.pml_strength)

    assert np.array_equal(~assembly.pml_mask, expected_physical)
    assert assembly.operator.shape == ((config.vector_grid_n - 2) ** 2,) * 2
    assert np.all(np.imag(assembly.epsilon) == 0.0)
    assert np.linalg.norm(
        (assembly.stiffness - assembly.stiffness.getH()).data
    ) > 0.0


def test_vector_backend_exposes_q_provenance_and_flux_audit(vector_result):
    assert vector_result.backend_id == VECTOR_PML_BACKEND
    assert vector_result.model_level == "open_boundary_vector_effective_index_qnm"
    assert vector_result.solver_report.q_source == (
        "complex_eigenfrequency_and_pre_pml_flux_partition"
    )
    assert len(vector_result.modes) == 1
    mode = vector_result.modes[0]
    quality = mode.quality_factors

    assert np.real(mode.complex_k) > 0.0
    assert np.imag(mode.complex_k) < 0.0
    assert mode.residual < 1e-7
    assert quality["q_loaded_complex_frequency"] == pytest.approx(
        np.real(mode.complex_k) / (-2.0 * np.imag(mode.complex_k)),
        rel=1e-12,
    )
    assert quality["q_loaded"] == quality["q_loaded_complex_frequency"]
    assert quality["q_loaded_flux_raw"] > 0.0
    assert np.isfinite(quality["raw_flux_q_disagreement_fraction"])

    powers = [
        quality["power_port_plus_raw"],
        quality["power_port_minus_raw"],
        quality["power_radiation_raw"],
        quality["power_absorption_raw"],
    ]
    assert all(power >= 0.0 for power in powers)
    assert quality["power_total_raw"] == pytest.approx(sum(powers), rel=1e-13)
    assert sum(
        quality[name]
        for name in (
            "port_plus_loss_fraction",
            "port_minus_loss_fraction",
            "radiation_loss_fraction",
            "absorption_loss_fraction",
        )
    ) == pytest.approx(1.0, abs=2e-14)
    assert quality["inverse_q_closure_error"] < 1e-12
    assert quality["flux_discretization"] == (
        "native_staggered_finite_volume_faces"
    )
    assert (
        quality["electric_magnetic_energy_disagreement_fraction"]
        < 0.01
    )


def test_directionality_metadata_never_claims_an_unavailable_port_solve(
    vector_result,
):
    """Availability, numerical value, and provenance must tell one story."""

    mode = vector_result.modes[0]
    report = mode.selection_report
    selected = report["selected_transition"]
    if selected["directionality_available"]:
        plus_weight = selected["reciprocal_port_plus_coupling"]
        minus_weight = selected["reciprocal_port_minus_coupling"]
        expected = (plus_weight - minus_weight) / (
            plus_weight + minus_weight
        )
        assert np.isfinite(mode.directionality_value)
        assert -1.0 <= mode.directionality_value <= 1.0
        assert mode.directionality_value == pytest.approx(expected, abs=1e-14)
        assert report["directionality_source"] == "solved_reciprocal_port_fields"
        assert mode.directionality_kind == "solved_reciprocal_port_fields"
        assert mode.port_normalization_report["available"] is True
        assert set(mode.reciprocal_port_fields) == {"plus", "minus"}
        assert all(
            np.all(np.isfinite(field))
            and np.linalg.norm(field) > 0.0
            for field in mode.reciprocal_port_fields.values()
        )
    else:
        assert np.isnan(mode.directionality_value)
        assert report["directionality_source"] == "unavailable"
        assert mode.directionality_kind == "unavailable"


def test_nonuniform_port_geometry_reports_directionality_unavailable():
    result = solve_vector_pml_modes(
        CoupledCavityVolumeParams(
            interface_kind="arc_coupler",
            grid_n=25,
        ),
        num_modes=1,
        solver_config=_vector_config(),
    )
    assert len(result.modes) == 1
    mode = result.modes[0]
    selected = mode.selection_report["selected_transition"]

    assert selected["directionality_available"] is False
    assert np.isnan(mode.directionality_value)
    assert mode.directionality_kind == "unavailable"
    assert mode.port_normalization_report["available"] is False
    assert mode.reciprocal_port_fields == {}
    assert any(
        "directionality is unavailable" in warning
        for warning in result.solver_report.warnings
    )


def test_mirror_symmetric_through_cavity_has_zero_directionality():
    result = solve_vector_pml_modes(
        CoupledCavityVolumeParams(
            interface_kind="through_cavity",
            qd_x=0.0,
            qd_y=0.0,
            grid_n=25,
        ),
        num_modes=1,
        solver_config=_vector_config(),
    )
    assert len(result.modes) == 1
    transitions = {
        transition["key"]: transition
        for transition in result.modes[0].selection_report["transitions"]
    }

    for key in ("bright_x", "bright_y", "sigma_plus", "sigma_minus"):
        transition = transitions[key]
        assert transition["directionality_available"] is True
        assert abs(transition["directionality_field_estimate"]) < 1e-10


def test_reciprocal_circular_fields_reverse_qd_directionality():
    """Conjugate circular envelope dipoles must exchange reciprocal ports."""

    confinement = solve_qd_confinement_3d(
        QDConfinement3DParams(irregularity=0.0)
    )
    circular_plus = np.asarray([1.0, 1.0j, 0.0]) / np.sqrt(2.0)
    reciprocal_fields = {
        "plus": circular_plus,
        "minus": np.conjugate(circular_plus),
    }
    quality = {
        "q_loaded": 1000.0,
        "waveguide_extraction_fraction": 0.4,
    }

    def selected(transition: str):
        return analyze_qd_vector_mode(
            CoupledCavityVolumeParams(qd_transition=transition),
            confinement,
            complex_k=5.0 - 0.0025j,
            local_electric=np.asarray([1.0, 0.0, 0.0]),
            peak_electric=1.0,
            electric_energy_integral_um3=0.1,
            effective_volume_um3=0.1,
            quality_report=quality,
            reciprocal_port_fields=reciprocal_fields,
            port_normalization_report={"available": True},
        )["selected_transition"]

    sigma_plus = selected("sigma_plus")
    sigma_minus = selected("sigma_minus")
    assert sigma_plus["directionality_available"] is True
    assert sigma_minus["directionality_available"] is True
    assert abs(sigma_plus["directionality_field_estimate"]) > 0.999999
    assert sigma_plus["directionality_field_estimate"] == pytest.approx(
        -sigma_minus["directionality_field_estimate"],
        abs=1e-12,
    )
    assert sigma_plus["beta_plus_field_estimate"] == pytest.approx(
        sigma_minus["beta_minus_field_estimate"],
        rel=1e-12,
    )
    assert sigma_plus["beta_minus_field_estimate"] == pytest.approx(
        sigma_minus["beta_plus_field_estimate"],
        rel=1e-12,
    )


def test_fixed_helicity_separates_cavity_and_emission_contractions():
    """The stored d_ge phasor uses d_ge*·E for g and d_ge·E_recip for emission."""

    confinement = solve_qd_confinement_3d(QDConfinement3DParams())
    circular_plus = np.asarray([1.0, 1.0j, 0.0]) / np.sqrt(2.0)
    report = analyze_qd_vector_mode(
        CoupledCavityVolumeParams(
            qd_transition="sigma_plus",
            qd_irregularity=0.0,
        ),
        confinement,
        complex_k=5.0 - 0.0025j,
        local_electric=circular_plus,
        peak_electric=1.0,
        electric_energy_integral_um3=0.1,
        effective_volume_um3=0.1,
        quality_report={
            "q_loaded": 1000.0,
            "waveguide_extraction_fraction": 0.4,
            "fundamental_waveguide_extraction_fraction": 0.3,
        },
        reciprocal_port_fields={
            "plus": circular_plus,
            "minus": np.conjugate(circular_plus),
        },
        port_normalization_report={
            "available": True,
            "directionality_scope": "fundamental_guided_te_mode_only",
        },
    )
    transitions = {
        transition["key"]: transition
        for transition in report["transitions"]
    }

    assert transitions["sigma_plus"]["g_field_ghz"] > 0.0
    assert transitions["sigma_minus"]["g_field_ghz"] == pytest.approx(
        0.0,
        abs=1e-12,
    )
    assert transitions["sigma_plus"][
        "directionality_field_estimate"
    ] == pytest.approx(-1.0, abs=1e-12)
    assert report["coupling_overlap_convention"].startswith(
        "absorption/cavity coupling"
    )
    assert report["reciprocal_emission_overlap_convention"].startswith(
        "spontaneous emission"
    )


def test_unvalidated_reciprocal_fields_cannot_publish_directional_betas():
    confinement = solve_qd_confinement_3d(QDConfinement3DParams())
    report = analyze_qd_vector_mode(
        CoupledCavityVolumeParams(qd_transition="bright_x"),
        confinement,
        complex_k=5.0 - 0.0025j,
        local_electric=np.asarray([1.0, 0.0, 0.0]),
        peak_electric=1.0,
        electric_energy_integral_um3=0.1,
        effective_volume_um3=0.1,
        quality_report={
            "q_loaded": 1000.0,
            "waveguide_extraction_fraction": 0.4,
        },
        reciprocal_port_fields={
            "plus": np.asarray([1.0, 0.0, 0.0]),
            "minus": np.asarray([0.5, 0.0, 0.0]),
        },
        port_normalization_report={"available": False},
    )
    selected = report["selected_transition"]

    assert report["directionality_available"] is False
    assert report["directionality_source"] == "unavailable"
    assert np.isnan(selected["directionality_field_estimate"])
    assert np.isnan(selected["beta_plus_field_estimate"])
    assert np.isnan(selected["beta_minus_field_estimate"])


def test_vector_g_scales_with_dipole_and_rejects_orthogonal_transition():
    confinement = solve_qd_confinement_3d(
        QDConfinement3DParams(irregularity=0.0)
    )
    common = {
        "complex_k": 5.0 - 0.0025j,
        "local_electric": np.asarray([1.0, 0.0, 0.0]),
        "peak_electric": 1.0,
        "electric_energy_integral_um3": 0.1,
        "effective_volume_um3": 0.1,
        "quality_report": {
            "q_loaded": 1000.0,
            "waveguide_extraction_fraction": 0.4,
        },
        "reciprocal_port_fields": {
            "plus": np.asarray([1.0, 0.0, 0.0]),
            "minus": np.asarray([1.0, 0.0, 0.0]),
        },
        "port_normalization_report": {"available": True},
    }
    base = analyze_qd_vector_mode(
        CoupledCavityVolumeParams(
            qd_transition="bright_x",
            qd_dipole_debye=10.0,
        ),
        confinement,
        **common,
    )["selected_transition"]
    doubled = analyze_qd_vector_mode(
        CoupledCavityVolumeParams(
            qd_transition="bright_x",
            qd_dipole_debye=20.0,
        ),
        confinement,
        **common,
    )["selected_transition"]
    orthogonal = analyze_qd_vector_mode(
        CoupledCavityVolumeParams(
            qd_transition="z_mixed",
            qd_dipole_debye=20.0,
        ),
        confinement,
        **common,
    )["selected_transition"]

    assert doubled["g_field_ghz"] == pytest.approx(
        2.0 * base["g_field_ghz"],
        rel=1e-12,
    )
    assert orthogonal["g_field_ghz"] == pytest.approx(0.0, abs=1e-14)
    assert orthogonal["selection_field_strength"] == pytest.approx(
        0.0,
        abs=1e-14,
    )


def test_reconstruction_is_an_explicitly_te_2p5d_extrusion(vector_result):
    params = vector_result.params
    mode = vector_result.modes[0]
    field = reconstruct_vector_pml_field(params, mode)
    outside = np.abs(field.z) > 0.5 * params.slab_thickness

    assert field.electric.shape == (
        len(mode.x),
        len(mode.y),
        params.grid_nz,
        3,
    )
    assert np.all(field.electric[..., 2] == 0.0)
    assert np.all(field.magnetic_h[..., :2] == 0.0)
    assert np.all(field.electric[:, :, outside, :] == 0.0)
    assert np.all(field.magnetic_h[:, :, outside, :] == 0.0)
    assert np.all(field.poynting[..., 2] == 0.0)
    assert field.metadata["model_level"] == (
        "open_boundary_vector_effective_index_qnm"
    )

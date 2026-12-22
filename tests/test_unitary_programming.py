import numpy as np
import pytest
import json

from cavity_pr_opt.benchmarks import (
    create_addressable_mesh_program,
    decompose_unitary,
    deterministic_haar_unitary_pool,
    format_complex_matrix,
    gbs_adjacency_matrix,
    graph_preset,
    load_unitary_pool,
    parse_complex_matrix,
    run_unitary_mode_regression,
    save_unitary_audit_report,
    target_realized_probability_rows,
    validate_unitary_pool,
)


def test_matrix_parser_accepts_complex_rows_and_python_lists():
    expected = np.array([[1.0, 1.0j], [-1.0j, 0.5]], dtype=np.complex128)
    np.testing.assert_allclose(parse_complex_matrix(format_complex_matrix(expected)), expected)
    np.testing.assert_allclose(
        parse_complex_matrix("[[1, 1j], [-1j, 0.5]]"),
        expected,
    )
    with pytest.raises(ValueError, match="square"):
        parse_complex_matrix("1 0 0\n0 1 0")


def test_graph_presets_return_unitaries_and_valid_takagi_factors():
    for preset in ("Identity", "Fourier", "Path graph", "Ring graph", "Star graph", "Complete graph"):
        unitary, adjacency, _ = graph_preset(5, preset)
        np.testing.assert_allclose(unitary.conj().T @ unitary, np.eye(5), atol=1e-12, rtol=0)
        if adjacency is not None:
            eigenvalues = np.linalg.eigvalsh(adjacency)
            reconstructed = unitary @ np.diag(np.abs(eigenvalues)) @ unitary.T
            np.testing.assert_allclose(reconstructed, adjacency, atol=1e-12)


def test_reck_and_clements_compile_random_unitary_to_cell_settings():
    rng = np.random.default_rng(72)
    soft = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    target = np.linalg.qr(soft)[0]
    for method in ("reck", "clements"):
        decomposition = decompose_unitary(target, method)
        assert decomposition.success
        assert decomposition.decomposition_residual < 1e-8
        assert len(decomposition.mixing_angles) == 10
        assert len(decomposition.cell_phases) == 10
        assert len(decomposition.output_phases) == 5
        np.testing.assert_allclose(
            decomposition.program().transfer_matrix(),
            decomposition.realized_unitary,
            atol=1e-12,
        )


def test_reck_program_uses_triangular_layout_and_clements_uses_n_layers():
    reck = create_addressable_mesh_program(5, layout_kind="reck")
    clements = create_addressable_mesh_program(5, layout_kind="clements")
    assert len(reck.cells) == len(clements.cells) == 10
    assert max(cell.layer for cell in reck.cells) + 1 == 10
    assert max(cell.layer for cell in clements.cells) + 1 == 5


def test_gbs_adjacency_and_probability_comparison_use_realized_program():
    target, _, _ = graph_preset(4, "Fourier")
    decomposition = decompose_unitary(target, "reck")
    squeezes = np.array([0.2, 0.4, 0.6, 0.8])
    adjacency = gbs_adjacency_matrix(decomposition.realized_unitary, squeezes)
    np.testing.assert_allclose(adjacency, adjacency.T, atol=1e-12)

    input_vector = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    rows = target_realized_probability_rows(
        decomposition.target_unitary,
        decomposition.realized_unitary,
        input_vector,
    )
    assert abs(sum(float(row["target"]) for row in rows) - 1.0) < 1e-12
    assert max(abs(float(row["residual"])) for row in rows) < 1e-12


def test_pool_validation_load_progress_and_saved_audit_round_trip(tmp_path):
    pool = deterministic_haar_unitary_pool((3,), samples_per_mode=2, seed=19)
    pool_path = tmp_path / "pool.npy"
    np.save(pool_path, np.stack(pool))
    loaded = load_unitary_pool(pool_path)
    progress = []

    report = validate_unitary_pool(
        loaded,
        methods=("reck", "clements"),
        progress_callback=lambda completed, total, case: progress.append(
            (completed, total, case["passed"])
        ),
    )

    assert report.success
    assert report.passed == 4
    assert report.failed == 0
    assert progress[-1][:2] == (4, 4)
    audit_path = save_unitary_audit_report(report, tmp_path / "audit.json")
    saved = json.loads(audit_path.read_text(encoding="utf-8"))
    assert saved["schema"] == "mzi_unitary_pool_audit/v1"
    assert saved["passed"] == 4
    assert len(saved["cases"]) == 4


def test_automatic_mode_regression_covers_requested_dimensions():
    report = run_unitary_mode_regression(
        mode_counts=(3, 4),
        methods=("reck",),
        seed=31,
    )

    assert report.success
    assert report.mode_counts == (3, 4)
    assert report.passed == 2

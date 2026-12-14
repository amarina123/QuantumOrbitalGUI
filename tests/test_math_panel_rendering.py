"""Math panel: structured blocks, plaintext back-compat, and typeset rendering."""

import os
import sys

import pytest

import math_explanations as me

ALL_MODES = [
    me.VAN_DER_PAUW_MODE,
    me.POTENTIAL_BARRIER_MODE,
    me.PHOTONIC_RESPONSE_MODE,
    me.POLY_ROBIN_MODE,
    "Plane Wave / Dielectric Barrier Test",
    "3D Maxwell E/H/B Dielectric Slab",
    "3D Guided Volume Modes / Fiber",
    "3D Coupled Cavity / Waveguide Modes",
    "QD Array / Mach-Zehnder Wigner Modes",
    "Numerical Evolution",
    "Analytic Orbital",
]


def test_formula_for_matches_flattened_blocks():
    # The legacy plaintext string must equal the flattened block view.
    for mode in ALL_MODES:
        blocks = me.formula_blocks(mode, variant="demo")
        assert me.formula_for(mode, variant="demo") == me.blocks_to_plaintext(blocks)


def test_every_mode_emits_equation_blocks():
    for mode in ALL_MODES:
        blocks = me.formula_blocks(mode, variant="demo")
        equations = [b for b in blocks if b[0] == "eq"]
        assert equations, f"{mode} produced no equation blocks"
        for kind, latex, plain in equations:
            assert latex.strip(), f"{mode} has empty LaTeX"
            assert plain.strip(), f"{mode} has empty plaintext fallback"


def test_poly_robin_uses_begehr_convolution():
    blocks = me.formula_blocks(
        me.POLY_ROBIN_MODE,
        params={"kernel": "poly_robin", "poly_order": 3, "robin_alpha": 1.0, "robin_beta": 0.5},
    )
    latex = "\n".join(b[1] for b in blocks if b[0] == "eq")
    # Iterated Robin convolution kernel and solvability density from the paper.
    assert r"-\frac{1}{\pi}\int_D" in latex
    assert r"\tau_{n-1}" in latex
    assert r"\partial_\nu" in latex


def test_photonic_blocks_surface_arc_geometry_from_metrics():
    # When the adapter supplies arc descriptors + defects, the photonic panel
    # renders the parquet arcs, reflection maps, and per-arc Robin continuity.
    metrics = {
        "arc_descriptors": [
            {
                "name": "cavity rim",
                "role": "cavity",
                "curve_latex": r"|z| = 1.1",
                "curve_plain": "|z| = 1.1",
                "reflection_latex": r"z \mapsto 1.1^2/\bar z",
                "reflection_plain": "z -> 1.1^2 / conj(z)",
            }
        ],
        "arc_per_defect": {"cavity rim": 0.0187},
        "arc_cavity_defect": 0.0187,
        "arc_max_defect": 0.95,
        "arc_interface_continuity_defect": 0.0004,
        "arc_legacy_blend_defect": 1.23,
        "arc_reflection_images": 15,
        "arc_reflection_converged": True,
        "arc_reflectivity": 0.55,
        "arc_qd_guide_overlap": 0.048,
    }
    blocks = me.formula_blocks(
        me.POLY_ROBIN_MODE, params={"kernel": "poly_robin", "interface_kind": "sidecoupled_unidirectional"}, metrics=metrics
    )
    text = me.blocks_to_plaintext(blocks)
    assert "Parquet-reflection arcs" in text
    assert "Generalized-circle reflections" in text
    assert "Arc-image Robin kernel" in text
    assert "interface continuity defect" in text
    assert "reflection images" in text
    assert "QD->guide overlap" in text
    latex = "\n".join(b[1] for b in blocks if b[0] == "eq")
    assert r"\sigma_C(z)" in latex
    assert r"R_{\mathrm{arc}}(z,\zeta)" in latex
    assert r"\alpha\,R_{1;\alpha,\beta}" in latex


def test_photonic_blocks_without_arc_metrics_stay_generic():
    blocks = me.formula_blocks(me.POLY_ROBIN_MODE, params={"kernel": "poly_robin"})
    text = me.blocks_to_plaintext(blocks)
    assert "Parquet-reflection arcs" not in text  # gracefully omitted


def test_coupled_3d_blocks_expose_selection_q_and_directionality_contract():
    blocks = me.formula_blocks(
        "3D Coupled Cavity / Waveguide Modes",
        metrics={
            "q_loaded": 5e4,
            "g_estimate_ghz": 8.0,
            "purcell_estimate": 12.0,
            "cooperativity_estimate": 4.0,
            "beta_plus_estimate": 0.7,
            "beta_minus_estimate": 0.1,
            "directionality_prior": 0.75,
        },
    )
    latex = "\n".join(block[1] for block in blocks if block[0] == "eq")
    text = me.blocks_to_plaintext(blocks)

    assert r"\mathbf{d}_{if}" in latex
    assert r"\frac{1}{Q_L}" in latex
    assert r"F_{P,\mathrm{est}}" in latex
    assert r"\xi_{\mathrm{pol}}^{\mathrm{prior}}" in latex
    assert r"\beta_{\pm}" in latex
    assert "calibrated CMT estimates" in text


def test_vdp_tdgl_backend_adds_ginzburg_landau_equation():
    blocks = me.formula_blocks(
        me.VAN_DER_PAUW_MODE, params={"solver_backend": "tdgl_relaxation"}
    )
    latex = "\n".join(b[1] for b in blocks if b[0] == "eq")
    assert r"\partial_t\psi" in latex


def test_renderer_produces_image_for_each_equation():
    pytest.importorskip("PyQt6")
    pytest.importorskip("matplotlib")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication

    from gui.math_render import render_latex_to_qimage, rendering_available

    assert rendering_available()
    QApplication.instance() or QApplication(sys.argv)

    for mode in ALL_MODES:
        for params in ({}, {"kernel": "poly_robin", "poly_order": 2}):
            for block in me.formula_blocks(mode, params=params):
                if block[0] != "eq":
                    continue
                image = render_latex_to_qimage(block[1], "#202020")
                assert image is not None and not image.isNull(), (
                    f"failed to render: {block[1]!r}"
                )


def test_render_cache_returns_same_object():
    pytest.importorskip("PyQt6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication

    from gui.math_render import render_latex_to_qimage

    QApplication.instance() or QApplication(sys.argv)
    first = render_latex_to_qimage(r"\alpha + \beta", "#000000")
    second = render_latex_to_qimage(r"\alpha + \beta", "#000000")
    assert first is second

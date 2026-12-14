"""Curated symbolic explanations for GUI modes.

The panel intentionally keeps SymPy usage small: compact governing equations
and local validation identities, not full sparse operators.

Two views of the same content are produced:

* :func:`formula_blocks` returns a structured list of typed blocks. Equation
  blocks carry both a LaTeX string (for typeset rendering in the GUI) and a
  plaintext fallback.
* :func:`formula_for` flattens those blocks back into the plaintext string the
  panel has always shown, so existing callers/tests keep working.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

from simulation_modes import (
    COUPLED_CAVITY_3D_MODE,
    PHOTONIC_RESPONSE_MODE,
    POLY_ROBIN_MODE,
    POTENTIAL_BARRIER_MODE,
    VAN_DER_PAUW_MODE,
)

try:
    import sympy as sp
except Exception:  # pragma: no cover - exercised only when SymPy is unavailable.
    sp = None

try:
    from cavity_pr_opt.benchmarks import source_state_spec as _shared_source_state_spec
except Exception:  # pragma: no cover - math panel can still render without package imports.
    _shared_source_state_spec = None

# ---------------------------------------------------------------------------
# Block model
# ---------------------------------------------------------------------------
# Blocks are lightweight tuples so the module stays dependency-free:
#   ("h", text)            section heading / title
#   ("t", text)            plain text line (kept verbatim, including indent)
#   ("blank",)             blank separator line
#   ("eq", latex, plain)   equation: LaTeX for typeset render, plain fallback
Block = tuple


def H(text: str) -> Block:
    return ("h", text)


def T(text: str) -> Block:
    return ("t", text)


def B() -> Block:
    return ("blank",)


def E(latex: str, plain: str) -> Block:
    return ("eq", latex, plain)


def _source_state_spec(value: str):
    if _shared_source_state_spec is None:
        return None
    try:
        return _shared_source_state_spec(value)
    except ValueError:
        return None


def block_to_plaintext(block: Block) -> str:
    kind = block[0]
    if kind == "blank":
        return ""
    if kind == "eq":
        return f"  {block[2]}"
    return block[1]


def blocks_to_plaintext(blocks: list[Block]) -> str:
    return "\n".join(block_to_plaintext(block) for block in blocks)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def formula_blocks(
    mode: str,
    *,
    variant: str = "",
    params: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> list[Block]:
    """Return structured equation blocks for the requested mode."""

    params = params or {}
    metrics = metrics or {}
    metadata = metadata or {}
    if mode == VAN_DER_PAUW_MODE:
        return _vdp_blocks(variant, params, metrics, metadata)
    if mode == "Plane Wave / Dielectric Barrier Test":
        return _em_barrier_blocks(variant, params, metrics)
    if mode == POTENTIAL_BARRIER_MODE:
        return _potential_barrier_blocks(variant, params, metrics)
    if mode in {PHOTONIC_RESPONSE_MODE, POLY_ROBIN_MODE}:
        return _photonic_blocks(mode, variant, params, metrics)
    if mode == "3D Maxwell E/H/B Dielectric Slab":
        return _em_3d_blocks(variant, params, metrics)
    if mode == "3D Guided Volume Modes / Fiber":
        return _guided_blocks(variant, params, metrics)
    if mode == COUPLED_CAVITY_3D_MODE:
        return _coupled_blocks(variant, params, metrics)
    if mode == "QD Array / Mach-Zehnder Wigner Modes":
        return _mzi_blocks(variant, params, metrics)
    if mode == "Numerical Evolution":
        return _numerical_blocks(variant, params, metrics)
    return _orbital_blocks(variant, params, metrics)


def formula_for(
    mode: str,
    *,
    variant: str = "",
    params: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
) -> str:
    """Flatten :func:`formula_blocks` into the legacy plaintext string."""

    return blocks_to_plaintext(
        formula_blocks(
            mode,
            variant=variant,
            params=params,
            metrics=metrics,
            metadata=metadata,
        )
    )


# ---------------------------------------------------------------------------
# Per-mode block builders
# ---------------------------------------------------------------------------
def _vdp_blocks(
    variant: str,
    params: dict[str, Any],
    metrics: dict[str, Any],
    metadata: dict[str, Any],
) -> list[Block]:
    backend = params.get("solver_backend", metrics.get("solver_backend", "sheet"))
    blocks: list[Block] = [
        H("Van der Pauw / Hall Sheet"),
        T(f"Variant: {variant or backend}"),
        B(),
        H("Governing equations:"),
        E(r"e^{-\pi R_A/R_s} + e^{-\pi R_B/R_s} = 1", "exp(-pi RA/Rs) + exp(-pi RB/Rs) = 1"),
        E(r"\rho = R_s\, t", "rho = Rs t"),
        E(r"\nabla\cdot(G\,\nabla V) = -q_{\mathrm{contact}}", "div(G grad V) = -q_contact"),
    ]
    if backend == "tdgl_relaxation":
        blocks.extend(
            [
                E(
                    r"\partial_t\psi = \alpha\psi - \beta|\psi|^2\psi + \xi^2(\nabla - iA)^2\psi",
                    "d psi / dt = alpha psi - beta |psi|^2 psi + xi^2 (grad - i A)^2 psi",
                ),
                E(
                    r"J_s = \mathrm{Im}\!\left(\bar\psi\,(\nabla - iA)\psi\right)",
                    "Js = Im(conj(psi) (grad - i A) psi)",
                ),
                E(
                    r"J_j = J_c\,\sin\!\left(\Delta\theta - \oint A\cdot dl\right)",
                    "Jj = Jc sin(delta theta - integral A dl)",
                ),
            ]
        )
    blocks.extend(
        [
            B(),
            H("Current lead configuration:"),
            T(f"  {metadata.get('lead_configuration', params.get('lead_case', 'case unavailable'))}"),
            B(),
            H("Validation:"),
            T(
                f"  Rs assigned/extracted = {_fmt(metrics.get('sheet_resistance_true'))} / "
                f"{_fmt(metrics.get('sheet_resistance_extracted'))} ohm/sq"
            ),
            T(f"  rho recovery error = {_pct(metrics.get('resistivity_recovery_error'))}"),
            T(f"  RA/RB symmetry error = {_pct(metrics.get('resistance_symmetry_error'))}"),
            T(f"  finite-contact correction = {_fmt(metrics.get('finite_contact_correction_factor'))}"),
            T(f"  VdP check = {'OK' if metrics.get('vdp_validation_pass') else 'WARN/diagnostic'}"),
        ]
    )
    if backend == "tdgl_relaxation":
        blocks.extend(
            [
                B(),
                H("TDGL diagnostics:"),
                T(f"  phase-jump fraction = {_pct(metrics.get('gl_phase_jump_fraction'))}"),
                T(f"  raw phase wrap fraction = {_pct(metrics.get('gl_raw_phase_wrap_fraction'))}"),
                T(f"  |vorticity| sum = {_fmt(metrics.get('gl_vorticity_abs_sum'))}"),
                T(f"  London residual RMS = {_fmt(metrics.get('gl_london_residual_rms'))}"),
            ]
        )
    blocks.extend(
        _param_block(params, ("temperature", "film_thickness", "rho_normal", "magnetic_field", "lead_case"))
    )
    return blocks


def _em_barrier_blocks(variant: str, params: dict[str, Any], metrics: dict[str, Any]) -> list[Block]:
    return (
        [
            H("Plane Wave / Dielectric Barrier"),
            T(f"Variant: {variant}"),
            B(),
            H("Governing equations:"),
            E(r"E(x) = A\,e^{ikx} + B\,e^{-ikx}", "E(x) = A exp(i k x) + B exp(-i k x)"),
            E(r"\mathbf{H} = \frac{1}{Z}\,\hat{k}\times\mathbf{E}", "H = (1 / Z) khat x E"),
            T("  continuity: E_parallel and H_parallel match at interfaces"),
            E(r"R + T = 1\quad(\text{lossless slabs})", "R + T = 1 for lossless slabs"),
            B(),
            H("Validation:"),
            T(f"  R = {_fmt(metrics.get('R'))}"),
            T(f"  T = {_fmt(metrics.get('T'))}"),
            T(f"  energy balance error = {_fmt(metrics.get('energy_balance_error'))}"),
        ]
        + _param_block(params, ("n_left", "n_barrier", "n_right", "wavelength", "barrier_width"))
    )


def _potential_barrier_blocks(variant: str, params: dict[str, Any], metrics: dict[str, Any]) -> list[Block]:
    return (
        [
            H("Plane Wave / Potential Barrier"),
            T(f"Variant: {variant}"),
            B(),
            H("Governing equations:"),
            E(r"-\frac{d^2\psi}{dx^2} + V(x)\,\psi = E\,\psi", "-d^2 psi/dx^2 + V(x) psi = E psi"),
            E(r"\psi = A\,e^{ikx} + B\,e^{-ikx}", "psi = A exp(i k x) + B exp(-i k x)"),
            E(r"j = \mathrm{Im}\!\left(\bar\psi\,\frac{d\psi}{dx}\right)", "probability current j = Im(conj(psi) dpsi/dx)"),
            E(r"R + T = 1\quad(\text{real piecewise-constant }V)", "R + T = 1 for real piecewise-constant V"),
            B(),
            H("Validation:"),
            T(f"  R = {_fmt(metrics.get('R'))}"),
            T(f"  T = {_fmt(metrics.get('T'))}"),
            T(f"  energy balance error = {_fmt(metrics.get('energy_balance_error'))}"),
        ]
        + _param_block(params, ("energy", "potential_left", "potential_barrier", "potential_right", "barrier_width"))
    )


def _photonic_blocks(mode: str, variant: str, params: dict[str, Any], metrics: dict[str, Any]) -> list[Block]:
    poly = mode == POLY_ROBIN_MODE or params.get("kernel") == "poly_robin"
    blocks: list[Block] = [
        H("Photonic Surface Response"),
        T(f"Variant: {variant}"),
        B(),
        H("Governing equations:"),
    ]
    if poly:
        # Begehr (2026), "Polyharmonicity: Robin functions": the kernel iterates
        # the harmonic Robin Green operator by area convolution.
        order = _int_or(params.get("poly_order"), 1)
        blocks.extend(
            [
                E(
                    r"(\partial_z\partial_{\bar z})^{n}\,w = f \;\text{in}\; D",
                    "(d_z d_zbar)^n w = f in D  (polyharmonic Poisson-n)",
                ),
                E(
                    r"(\alpha_k + \beta_k\,\partial_\nu)(\partial_z\partial_{\bar z})^{k-1} w = \gamma_k "
                    r"\;\text{on}\; \partial D",
                    "(alpha_k + beta_k d_nu)(d_z d_zbar)^(k-1) w = gamma_k on dD",
                ),
                E(
                    r"R_{n+1}(z,\zeta) = -\frac{1}{\pi}\int_D R_{1;\alpha,\beta}(z,\tilde\zeta)\,"
                    r"R_{n;\alpha,\beta}(\tilde\zeta,\zeta)\,d\tilde\xi\,d\tilde\eta",
                    "R_{n+1}(z,zeta) = -(1/pi) integral_D R_1(z,zt) R_n(zt,zeta) dxt deta",
                ),
                E(
                    r"\partial_z\partial_{\bar z}\,R_{n;\alpha,\beta} = R_{n-1;\alpha',\beta'}",
                    "d_z d_zbar R_n = R_{n-1}  (Laplacian ladder)",
                ),
                E(
                    r"R_1(z,\zeta) = \log\frac{|1-z\bar\zeta|^2}{|z-\zeta|^2} "
                    r"+ \sum_{k\geq 1}\frac{4\beta}{\alpha+k\beta}\,\mathrm{Re}\,(z\bar\zeta)^k",
                    "R_1 = log(|1-z zbar_zeta|^2 / |z-zeta|^2) + sum_k 4 beta Re((z zbar_zeta)^k)/(alpha+k beta)",
                ),
                E(
                    r"(\alpha_n + \beta_n\,\partial_\nu)\,R_{n} = \beta_n\,\sigma(z)\,\tau_{n-1}(\zeta)",
                    "(alpha_n + beta_n d_nu) R_n = beta_n sigma(z) tau_{n-1}(zeta)  (Robin trace)",
                ),
                E(
                    r"\tau_{n-1}(\zeta) = -\frac{1}{\pi}\int_D R_{n-1}(\tilde\zeta,\zeta)\,d\tilde\xi\,d\tilde\eta,"
                    r"\quad \tau_0 = 1",
                    "tau_{n-1}(zeta) = -(1/pi) integral_D R_{n-1}(zt,zeta) dxt deta,  tau_0 = 1",
                ),
                E(
                    r"\text{residual} = \alpha\,u + \beta\,\partial_\nu u - g",
                    "residual = alpha u + beta d_nu u - g",
                ),
                E(
                    r"g_{\mathrm{EM}}(s) \equiv \partial_\nu E_\parallel(s)"
                    r"\quad\Rightarrow\quad"
                    r"\alpha\,u(s)+\beta\,\partial_\nu u(s)=g_{\mathrm{EM}}(s)",
                    "g_EM(s) = normal flux of tangential E; alpha u + beta d_nu u = g_EM on boundary",
                ),
                E(
                    r"u_n(z)=\int_D R_{n;\alpha,\beta}(z,\zeta)\,f(\zeta)\,dA_\zeta",
                    "u_n(z) = integral_D R_n(z,zeta) f(zeta) dA_zeta",
                ),
                E(
                    r"Q_{\mathrm{red}} \approx \omega_0\,"
                    r"\frac{\int_D \varepsilon |E|^2\,dA}"
                    r"{\int_{\partial D_{\mathrm{loss}}} |S_\nu|\,ds + P_{\mathrm{wg}} + P_{\mathrm{rad}}}",
                    "Q_red ~= omega0 stored energy / (boundary flux loss + waveguide power + radiation proxy)",
                ),
                T(f"  iteration order n = {order} (cavity/waveguide design domain D)"),
            ]
        )
    else:
        blocks.extend(
            [
                E(
                    r"(\nabla^2 + k^2 n(\mathbf{r})^2)\,u = s",
                    "(nabla^2 + k^2 n(r)^2) u = source",
                ),
                E(
                    r"\partial_\nu u + \lambda\,u = g \;\text{on designed boundary}",
                    "partial_n u + lambda u = g on designed boundary",
                ),
                E(
                    r"\text{overlap} = \int \overline{u_{\mathrm{mode}}}\;s\,dA",
                    "overlap = integral conj(mode) source dA",
                ),
            ]
        )
    blocks.extend(_arc_geometry_blocks(params, metrics))
    blocks.extend(
        [
            B(),
            H("Validation / metrics:"),
            T(f"  directionality = {_fmt(metrics.get('directionality'))}"),
            T(f"  interface residual = {_fmt(metrics.get('interface_residual'))}"),
            T(f"  solvability residual = {_fmt(metrics.get('solvability_residual'))}"),
        ]
    )
    blocks.extend(
        _param_block(params, ("kernel", "interface_kind", "k", "cavity_radius", "guide_y", "guide_width"))
    )
    if poly:
        blocks.extend(_param_block(params, ("poly_order", "robin_alpha", "robin_beta", "poly_solver_kind")))
    return blocks


def _arc_geometry_blocks(params: dict[str, Any], metrics: dict[str, Any]) -> list[Block]:
    """Per-variant Begehr parquet-reflection arcs, disk Green/Neumann/Robin
    kernels, per-arc Robin continuity with live defects, and QD coupling.

    The arc descriptors and defect values are supplied by the cavity adapter
    (``cavity_pr_opt.arc_geometry``); when absent the section is skipped.
    """

    descriptors = metrics.get("arc_descriptors")
    if not descriptors:
        return []

    blocks: list[Block] = [
        B(),
        H("Parquet-reflection arcs (Begehr-Wang):"),
        T("  Generalized-circle reflections and per-arc Robin defects:"),
    ]
    per_defect = metrics.get("arc_per_defect", {}) or {}
    for desc in descriptors:
        role = desc.get("role", "")
        name = desc.get("name", role)
        blocks.append(T(f"  {name} [{role}]:"))
        blocks.append(E(desc.get("curve_latex", ""), desc.get("curve_plain", "")))
        blocks.append(
            E(
                rf"\sigma:\; {desc.get('reflection_latex', '')}",
                f"reflect: {desc.get('reflection_plain', '')}",
            )
        )
        if name in per_defect:
            blocks.append(T(f"    Robin defect = {_fmt(per_defect[name])}"))

    blocks.extend(
        [
            B(),
            H("Arc-image Robin kernel:"),
            E(
                r"\sigma_C(z)=R_C^2/\bar z,\qquad z\notin C",
                "generalized-circle image map: sigma_C(z) = R_C^2 / conj(z)",
            ),
            E(
                r"R_{\mathrm{arc}}(z,\zeta)=\sum_s\chi_s(\zeta)\,R_s"
                r"\!\left(z,\sigma_{C_s}(\zeta);\alpha_s,\beta_s\right)",
                "arc-image Robin kernel: sum_s chi_s(zeta) R_s(z, sigma_Cs(zeta); alpha_s, beta_s)",
            ),
            B(),
            H("Disk Green / Neumann / Robin (Begehr-Wang Sec. 4.1):"),
            E(
                r"G_1(z,\zeta) = \log\left|\frac{1-z\bar\zeta}{\zeta-z}\right|^2",
                "G_1(z,zeta) = log|(1 - z conj(zeta))/(zeta - z)|^2",
            ),
            E(
                r"N_1(z,\zeta) = -\log\left|(\zeta-z)(1-z\bar\zeta)\right|^2",
                "N_1(z,zeta) = -log|(zeta - z)(1 - z conj(zeta))|^2",
            ),
            E(
                r"R_{1;\alpha,0} = G_1,\quad R_{1;0,\beta} = N_1",
                "R_{1;alpha,0} = G_1,  R_{1;0,beta} = N_1  (Robin interpolation)",
            ),
            E(
                r"\sigma_C:\; z \mapsto R^2/\bar\zeta \;\;(\text{cavity image of QD }\zeta)",
                "cavity image of QD: zeta -> R^2 / conj(zeta)",
            ),
            B(),
            H("Reflection-group kernel (no chart blend):"),
            E(
                r"R_{\mathrm{grp}}(z,\zeta) = \sum_{g\in\mathcal{G}} r^{\,\ell(g)-1}\,"
                r"w_g\,\log|z - g(\zeta)|^2",
                "R_grp(z,zeta) = sum_g r^(len-1) w_g log|z - g(zeta)|^2",
            ),
            E(
                r"w_g = \frac{\alpha(-1)^{\ell(g)} + \beta}{\alpha+\beta},\quad"
                r"\mathcal{G} = \langle \sigma_{\mathrm{arc}} \rangle",
                "w_g = (alpha(-1)^len + beta)/(alpha+beta);  G = <arc reflections>",
            ),
            T(f"    reflection images = {_fmt(metrics.get('arc_reflection_images'))}"
              f" (converged = {metrics.get('arc_reflection_converged')}, r = {_fmt(metrics.get('arc_reflectivity'))})"),
            B(),
            H("Robin boundary continuity (per arc):"),
            E(
                r"\alpha\,R_{1;\alpha,\beta}(z,\zeta) + \beta\,\partial_{\nu_z} R_{1;\alpha,\beta}(z,\zeta)"
                r" = \beta\,\sigma(s),\quad z\in\partial D",
                "alpha R + beta d_nu R = beta sigma(s) on dD",
            ),
            T(f"    cavity-arc defect = {_fmt(metrics.get('arc_cavity_defect'))}"),
            T(f"    max per-arc defect = {_fmt(metrics.get('arc_max_defect'))}"),
            T(
                f"    interface continuity defect = {_fmt(metrics.get('arc_interface_continuity_defect'))}"
                f" (was {_fmt(metrics.get('arc_legacy_blend_defect'))} with chart blend)"
            ),
            B(),
            H("QD-waveguide coupling (Robin convolution):"),
            E(
                r"O_{QD} = -\frac{1}{\pi}\int_D R_{1;\alpha,\beta}(z,\zeta_{QD})\,w_{\mathrm{guide}}(z)\,dA",
                "O_QD = -(1/pi) integral_D R_1(z, zeta_QD) w_guide(z) dA",
            ),
            T(f"    QD->guide overlap = {_fmt(metrics.get('arc_qd_guide_overlap'))}"),
            T("  reduced TE/TM Helmholtz; extensible to full-vector Maxwell in this framework"),
        ]
    )
    return blocks


def _em_3d_blocks(variant: str, params: dict[str, Any], metrics: dict[str, Any]) -> list[Block]:
    return (
        [
            H("3D Maxwell Slab"),
            T(f"Variant: {variant}"),
            B(),
            H("Governing equations:"),
            E(r"\nabla\times\mathbf{E} = -\partial_t\mathbf{B}", "curl E = -dB/dt"),
            E(r"\nabla\times\mathbf{H} = \partial_t\mathbf{D}", "curl H = dD/dt"),
            E(r"\mathbf{S} = \mathbf{E}\times\mathbf{H}", "S = E x H"),
            T("  tangential E/H continuity at slab interfaces"),
            B(),
            H("Validation:"),
            T(f"  max interface residual = {_fmt(metrics.get('max_interface_residual'))}"),
            T(f"  energy balance error = {_fmt(metrics.get('energy_balance_error'))}"),
        ]
        + _param_block(params, ("n_left", "n_barrier", "n_right", "wavelength", "barrier_width"))
    )


def _guided_blocks(variant: str, params: dict[str, Any], metrics: dict[str, Any]) -> list[Block]:
    return (
        [
            H("3D Guided Volume Modes / Fiber"),
            T(f"Variant: {variant}"),
            B(),
            H("Governing equations:"),
            T("  transverse Helmholtz eigenproblem"),
            E(
                r"\left(\nabla_\perp^2 + n^2 k_0^2\right)\psi = \beta^2\,\psi",
                "beta^2 mode = (n^2 k0^2 + nabla_perp^2) mode",
            ),
            E(
                r"V = k_0\,a\,\sqrt{n_{\mathrm{core}}^2 - n_{\mathrm{clad}}^2}",
                "V = k0 a sqrt(n_core^2 - n_cladding^2)",
            ),
            B(),
            H("Mode metrics:"),
            T(f"  selected n_eff = {_fmt(metrics.get('n_eff'))}"),
            T(f"  mode count = {_fmt(metrics.get('mode_count'))}"),
        ]
        + _param_block(params, ("n_core", "n_cladding", "core_radius", "wavelength"))
    )


def _coupled_blocks(variant: str, params: dict[str, Any], metrics: dict[str, Any]) -> list[Block]:
    backend_id = str(
        metrics.get(
            "backend_id",
            params.get("solver_backend", params.get("backend_id", "reduced_preview")),
        )
    )
    vector_backend = (
        backend_id == "vector_pml_2p5d"
        or bool(metrics.get("field_coupling_available", False))
    )
    blocks = [
        H("3D QD / Cavity / Waveguide Selection Model"),
        T(f"Variant: {variant}"),
        T(
            "Backend: "
            + str(
                metrics.get(
                    "backend_label",
                    "Vector effective-index QNM + PML"
                    if vector_backend
                    else "Reduced calibrated preview",
                )
            )
        ),
        B(),
        H("QD confinement and envelope selection rules:"),
        E(
            r"H_{\mathrm{QD}}=-\nabla\!\cdot\!\frac{\hbar^2}{2m^*}\nabla"
            r"+V_{\mathrm{conf}}+V_{\mathrm{irr}}",
            "H_QD = -div[hbar^2/(2m*) grad] + V_conf + V_irregularity",
        ),
        E(
            r"\mathbf{d}_{if}=-e\langle\psi_i|\mathbf{r}|\psi_f\rangle,\qquad "
            r"f_{if,\alpha}=\frac{2m^*\omega_{fi}}{\hbar e^2}|d_{if,\alpha}|^2",
            "d_if = -e <psi_i|r|psi_f>; the catalogued complex transition phasor is used consistently in the overlap convention",
        ),
        B(),
    ]

    if vector_backend:
        blocks.extend(
            [
                H("TE H_z effective-index QNM with stretched-coordinate PML:"),
                E(
                    r"-\nabla_s\!\cdot\!\left(\epsilon^{-1}\nabla_s H_z\right)"
                    r"=\widetilde{k}^{\,2}H_z,\qquad "
                    r"\mathbf{E}_{\parallel}\ \mathrm{derived\ from}\ H_z",
                    "-div_s(epsilon^-1 grad_s H_z) = complex_k^2 H_z; in-plane E is derived from H_z",
                ),
                E(
                    r"Q_{\mathrm{QNM}}=-\frac{\mathrm{Re}\,\widetilde{\omega}}"
                    r"{2\,\mathrm{Im}\,\widetilde{\omega}},\qquad "
                    r"\frac{1}{Q_L}\equiv\frac{1}{Q_{\mathrm{rad,part}}}"
                    r"+\frac{1}{Q_{\mathrm{abs,part}}}+\frac{1}{Q_{\mathrm{ext,part}}}",
                    "Q_QNM = -Re(omega)/(2 Im(omega)); partial Q values partition that pole-loss rate, so their closure is a bookkeeping identity",
                ),
                E(
                    r"g_{ge,\mathrm{local}}=\hbar^{-1}\mathbf{d}_{ge}^{*}\!\cdot"
                    r"\mathbf{E}_{\mathrm{zpf}}(\mathbf{r}_{\mathrm{QD}})",
                    "g_local,est = d_ge* dot E_zpf(r_QD) / hbar; reciprocal emission separately uses d_ge dot E_recip; rigorous PML/QNM normalization is pending",
                ),
                E(
                    r"\beta_{\pm,0}=\frac{\Gamma_{\pm,0}}{\Gamma_{\mathrm{tot}}},\qquad "
                    r"D_{0,\mathrm{field}}=\frac{P_{+,0}-P_{-,0}}{P_{+,0}+P_{-,0}}",
                    "beta+/- and D use the solved reciprocal fundamental-port pair; total waveguide extraction separately sums all detected bound TE modes",
                ),
                E(
                    r"\delta X_\ell=\frac{|X_\ell-X_{\ell-1}|}"
                    r"{\max(|X_\ell|,|X_{\ell-1}|)}\leq\epsilon_{\mathrm{conv}}",
                    "relative refinement change delta X_l must be no larger than the convergence tolerance",
                ),
                B(),
                H("Selected vector-mode metrics:"),
                T(f"  Re(k) = {_fmt(metrics.get('k'))}"),
                T(f"  complex k = {_fmt(metrics.get('complex_k'))}"),
                T(f"  mode count = {_fmt(metrics.get('mode_count'))}"),
                T(
                    "  QNM Q loaded / partitioned intrinsic / external = "
                    f"{_fmt(metrics.get('q_loaded'))} / "
                    f"{_fmt(metrics.get('q_intrinsic'))} / "
                    f"{_fmt(metrics.get('q_external'))}"
                ),
                T(
                    "  local-field g / Purcell / cooperativity estimates = "
                    f"{_fmt(metrics.get('g_ghz'))} GHz / "
                    f"{_fmt(metrics.get('purcell'))} / "
                    f"{_fmt(metrics.get('cooperativity'))}"
                ),
                T(
                    "  fundamental reciprocal beta+ / beta- / directionality estimates = "
                    f"{_fmt(metrics.get('beta_plus'))} / "
                    f"{_fmt(metrics.get('beta_minus'))} / "
                    f"{_fmt(metrics.get('directionality'))}"
                ),
                T(
                    "  total-guided / fundamental-guided beta estimates = "
                    f"{_fmt(metrics.get('beta_waveguide'))} / "
                    f"{_fmt(metrics.get('beta_fundamental_waveguide'))}"
                ),
                T(
                    "  flux-Q disagreement / inverse-Q closure = "
                    f"{_fmt(metrics.get('q_flux_disagreement'))} / "
                    f"{_fmt(metrics.get('inverse_q_closure_error'))}"
                ),
                T(
                    "  refinement converged = "
                    f"{_fmt(metrics.get('solver_converged'))}; "
                    f"guide cells = {_fmt(metrics.get('guide_points_across_width'))}"
                ),
                T(
                    "  This is a solved 2.5D vector effective-index QNM/PML "
                    "reference. Quantitative release still requires a full-3D "
                    "vector or measured reference and passed refinement gates."
                ),
            ]
        )
    else:
        blocks.extend(
            [
                H("Cavity preview and calibrated cavity-QED screening estimates:"),
                E(
                    r"H_{\mathrm{eff}}\,\mathbf{c} = k^2\,\mathbf{c}",
                    "H_eff c = k^2 c",
                ),
                E(
                    r"\frac{1}{Q_L}=\frac{1}{Q_{\mathrm{rad}}}+\frac{1}{Q_{\mathrm{abs}}}"
                    r"+\frac{1}{Q_{\mathrm{scat}}}+\frac{1}{Q_{\mathrm{ext}}}",
                    "1/Q_L = 1/Q_rad + 1/Q_abs + 1/Q_scat + 1/Q_ext",
                ),
                E(
                    r"g_{\mathrm{est}}=g_{\mathrm{zpf,peak}}"
                    r"\sqrt{f_{\mathrm{rel}}\,\xi_{\mathrm{sp}}\,\xi_{\mathrm{pol}}^{\mathrm{prior}}}",
                    "g_est = g_zpf,peak sqrt(f_relative xi_spatial xi_polarization_prior)",
                ),
                E(
                    r"F_{P,\mathrm{est}}=\frac{3}{4\pi^2}\frac{Q_L}{V/(\lambda/n)^3}\,"
                    r"\xi_{\mathrm{sp}}\xi_{\mathrm{pol}}^{\mathrm{prior}}\xi_{\Delta}",
                    "F_P,est = [3/(4 pi^2)] Q_L/[V/(lambda/n)^3] times scalar-spatial, polarization-prior, and spectral overlaps",
                ),
                E(
                    r"C_{\mathrm{est}}=\frac{4|g_{\mathrm{est}}|^2}{\kappa\gamma},\quad "
                    r"\beta_{\pm}^{\mathrm{est}}=\frac{\Gamma_{\pm}^{\mathrm{est}}}{\Gamma_{\mathrm{tot}}^{\mathrm{est}}},\quad "
                    r"D_{\mathrm{prior}}=\frac{\beta_+^{\mathrm{est}}-\beta_-^{\mathrm{est}}}"
                    r"{\beta_+^{\mathrm{est}}+\beta_-^{\mathrm{est}}}",
                    "C_est = 4 |g_est|^2/(kappa gamma); beta+/- estimates use a reciprocal polarization prior; D_prior is their normalized difference",
                ),
                B(),
                H("Selected-mode metrics:"),
                T(f"  selected k = {_fmt(metrics.get('k'))}"),
                T(f"  mode count = {_fmt(metrics.get('mode_count'))}"),
                T(
                    "  calibrated Q loaded / intrinsic / external = "
                    f"{_fmt(metrics.get('q_loaded'))} / "
                    f"{_fmt(metrics.get('q_intrinsic'))} / "
                    f"{_fmt(metrics.get('q_external'))}"
                ),
                T(
                    "  g estimate / Purcell estimate / cooperativity estimate = "
                    f"{_fmt(metrics.get('g_estimate_ghz'))} GHz / "
                    f"{_fmt(metrics.get('purcell_estimate'))} / "
                    f"{_fmt(metrics.get('cooperativity_estimate'))}"
                ),
                T(
                    "  beta+ estimate / beta- estimate / directionality prior = "
                    f"{_fmt(metrics.get('beta_plus_estimate'))} / "
                    f"{_fmt(metrics.get('beta_minus_estimate'))} / "
                    f"{_fmt(metrics.get('directionality_prior'))}"
                ),
                T(
                    "  guide cells / tracked modal overlap = "
                    f"{_fmt(metrics.get('guide_points_across_width'))} / "
                    f"{_fmt(metrics.get('tracking_overlap'))}"
                ),
                T(
                    "  Q values are calibrated CMT estimates; g, beta, and D use "
                    "a polarization prior until vector QNM/FDTD fields and port fluxes are available."
                ),
            ]
        )

    return blocks + _param_block(
        params,
        (
            "interface_kind",
            "cavity_radius",
            "guide_y",
            "guide_width",
            "k_target",
            "qd_transition",
            "qd_confinement_x_nm",
            "qd_confinement_y_nm",
            "qd_confinement_z_nm",
            "qd_irregularity",
            "solver_backend",
            "vector_grid_n",
            "pml_thickness_um",
            "pml_strength",
            "pml_order",
            "convergence_levels",
            "convergence_tolerance",
        ),
    )


def _mzi_blocks(variant: str, params: dict[str, Any], metrics: dict[str, Any]) -> list[Block]:
    n_sources = _int_or(params.get("num_sources"), 0)
    requested_layers = _int_or(params.get("mesh_coupler_layers"), 0)
    auto_layers = n_sources if n_sources > 1 else 0
    mesh_layers = requested_layers if requested_layers > 0 else auto_layers
    if requested_layers == 0 and n_sources > 1:
        mzi_count = n_sources * (n_sources - 1) // 2
    else:
        mzi_count = sum(max(0, (n_sources - (layer % 2)) // 2) for layer in range(mesh_layers))
    phase_shifters = 4 * mzi_count
    source_state = str(params.get("source_state", "single_excitation"))
    source_spec = _source_state_spec(source_state)
    source_group = source_spec.math_group if source_spec is not None else source_state
    gbs = metrics.get("gbs_tractability") if isinstance(metrics.get("gbs_tractability"), dict) else {}
    anti = metrics.get("anti_classical") if isinstance(metrics.get("anti_classical"), dict) else {}
    anti_two = anti.get("two_photon") if isinstance(anti.get("two_photon"), dict) else {}
    first_hom = (
        anti_two.get("first_coupler_hom")
        if isinstance(anti_two.get("first_coupler_hom"), dict)
        else {}
    )
    sympy_parity = (
        first_hom.get("sympy_parity")
        if isinstance(first_hom.get("sympy_parity"), dict)
        else {}
    )
    sampling = (
        metrics.get("output_sampling")
        if isinstance(metrics.get("output_sampling"), dict)
        else {}
    )
    addressable = (
        metrics.get("addressable_mesh")
        if isinstance(metrics.get("addressable_mesh"), dict)
        else {}
    )
    integrated_mesh = (
        metrics.get("integrated_directional_mesh")
        if isinstance(metrics.get("integrated_directional_mesh"), dict)
        else {}
    )
    physical_mesh = addressable or integrated_mesh
    convergence = (
        metrics.get("residual_convergence")
        if isinstance(metrics.get("residual_convergence"), dict)
        else {}
    )
    geometry_fit = (
        convergence.get("geometry_fit")
        if isinstance(convergence.get("geometry_fit"), dict)
        else {}
    )
    source_blocks: list[Block]
    if source_group == "coherent":
        source_blocks = [
            E(
                r"\alpha_j = c_j\,\sqrt{\bar n}\,e^{ij\Delta\varphi_s}",
                "coherent source: alpha_j = c_j sqrt(nbar) exp(i j source_phase_step)",
            )
        ]
    elif source_group == "single_excitation":
        source_blocks = [
            E(
                r"|\psi_{\mathrm{src}}\rangle = \sum_{j=0}^{N-1} c_j\,e^{ij\Delta\varphi_s}\,|1_j\rangle",
                "single excitation: |psi_src> = sum_j c_j exp(i j phase_step) |1_j>",
            )
        ]
    elif source_group in {"squeezed_gaussian", "amplitude_squeezed_array"}:
        source_blocks = [
            E(
                r"V_{q,j}=\frac{1}{4}e^{-2r_j},\qquad V_{p,j}=\frac{1}{4}e^{2r_j}",
                "amplitude squeezing: Vq_j = 1/4 exp(-2 r_j), Vp_j = 1/4 exp(2 r_j)",
            ),
            E(
                r"r_j = \frac{\ln 10}{20}\,S_j^{(\mathrm{dB})}",
                "squeezing conversion: r_j = ln(10) S_dB / 20",
            ),
        ]
    elif source_group == "heralded_gkp":
        source_blocks = [
            E(
                r"V_{q,j}=\frac{1}{4}e^{-2r_j},\qquad r_j=\frac{\ln 10}{20}S_j^{(\mathrm{dB})}",
                "heralded GKP uses amplitude-squeezed resources with r_j = ln(10) S_dB / 20",
            ),
            E(
                r"W_{\mathrm{GKP}}(q,p)\approx W_{\mathrm{comb}}^{(\Delta,\kappa)}(q,p)",
                "finite-energy GKP Wigner: broadened comb with finite peak width and envelope",
            ),
            E(
                r"P(\vec n_H)=\sum_{\vec n_T}P(\vec n_T,\vec n_H),\qquad "
                r"P(\vec n_T|\vec n_H)=\frac{P(\vec n_T,\vec n_H)}{P(\vec n_H)}",
                "multimode PNR heralding: exact hafnian joint and reduced-marginal probabilities condition the target modes",
            ),
        ]
    else:
        source_blocks = [T("  source state uses the selected reduced reference model")]

    blocks: list[Block] = [
        H("QD Array / Mach-Zehnder Wigner Modes"),
        T(f"Variant: {variant}"),
        B(),
        H("QD source array:"),
        E(
            r"H_{ij} = \delta_{ij}\,\Delta_i - J\,(\delta_{i,j+1}+\delta_{i,j-1})",
            "source Hamiltonian: H_ij = delta_ij detuning_i - J nearest-neighbor terms",
        ),
        E(
            r"Hc^{(m)} = \lambda_m c^{(m)},\qquad c_j\mapsto c_j e^{ij\Delta\varphi_s}",
            "source supermode eigenvector c^(m), then apply source phase step exp(i j Delta_phi_s)",
        ),
        *source_blocks,
        B(),
        H("Collection and mesh transfer:"),
        E(
            r"a_{\mathrm{in}} = C_\eta\,a_{\mathrm{src}},\qquad C_\eta=\sqrt{\eta_c}\,I_N"
            r"\;(\mathrm{multimode})",
            "multimode collection: a_in = sqrt(collection_eta) I_N a_src",
        ),
        E(
            r"N_{\mathrm{MZI}}=\frac{N(N-1)}{2},\qquad N_\phi=4N_{\mathrm{MZI}}=2N(N-1)",
            "automatic mesh: MZI count = N(N-1)/2, phase shifters = 2N(N-1)",
        ),
        T(f"  active mesh layers = {mesh_layers}; MZI cells = {mzi_count}; phase shifters = {phase_shifters}"),
        E(
            r"B_{j,j+1}=2^{-1/2}(I+iX)",
            "50/50 cell on adjacent rails j,j+1: (1/sqrt(2)) [[1,i],[i,1]]",
        ),
        E(
            r"U_{\mathrm{mesh}} = B_L\,P(\phi,\rho)\,B_{L-1}\cdots B_1",
            "mesh unitary: product of staggered 50/50 layers and phase profile",
        ),
        E(
            r"a_{\mathrm{out}} = U_{\mathrm{mesh}}\,a_{\mathrm{in}}",
            "output amplitudes: a_out = U_mesh a_in",
        ),
        H("Addressable mesh program:"),
        E(
            r"T_j(\theta_j,\phi_j)=\left(\substack{e^{i\phi_j}\cos\theta_j\quad i\sin\theta_j\\"
            r"ie^{i\phi_j}\sin\theta_j\quad\cos\theta_j}\right),\qquad "
            r"U= D_{\mathrm{out}}\prod_j T_j",
            "addressed cell T_j(theta_j,phi_j); mesh U is the ordered cell product with output phases",
        ),
        E(
            r"G_k=-iU^\dagger\frac{\partial U}{\partial v_k},\qquad "
            r"\operatorname{rank}\{G_k-\operatorname{tr}(G_k)I/N\}=N^2-1",
            "local reachability: traceless tangent-generator rank must equal N^2-1 for SU(N)",
        ),
        E(
            r"\phi_{s+1}=\operatorname{clip}\!\left(g\left[n_d^{(s)}-\bar n_{\neg d}^{(s)}\right]\right)",
            "causal feed-forward: the next shot receives a bounded phase from the previous PNR syndrome",
        ),
        E(
            r"S_j^{(\mathrm{phys})}=\sqrt{T_j}\,e^{i\beta L_j}"
            r"T_j\!\left(f_\kappa\theta_j,\phi_j+\Delta\phi_{\mathrm{TO}}\right)",
            "physical addressable cell: geometry-calibrated mixing and thermo-optic phase with passive loss",
        ),
        E(
            r"R_{\mathrm{fit}}=\sqrt{R_U^2+w_S R_S^2},\qquad "
            r"R_S=\frac{\|S_{\mathrm{model}}-e^{i\phi}S_{\mathrm{meas}}\|_F}"
            r"{\|S_{\mathrm{meas}}\|_F}",
            "closed-loop fit combines the target-unitary residual with optional measured scattering data",
        ),
        E(
            r"\theta^{(k+1)}\ \mathrm{accepted}\Rightarrow "
            r"(E,H,S,Q,\alpha_s,\beta_s)^{(k+1)}="
            r"\mathcal{C}_{\mathrm{phys}}(w,g,n,L,\mathrm{loss};\theta^{(k+1)})",
            "every accepted geometry/material update recomputes Maxwell fields, scattering, Q, and segmented Polyrobin coefficients",
        ),
        T(
            "  closed-loop accepted updates / measured-S residual = "
            f"{_fmt(geometry_fit.get('accepted_update_count'))} / "
            f"{_fmt(geometry_fit.get('final_measured_scattering_residual'))}"
        ),
        E(
            r"R_M^{(\mathrm{mesh})}=\max\!\left(R_M^{(\mathrm{full})},\max_j R_{M,j}\right),"
            r"\qquad Q_{\mathrm{mesh}}=\min_j Q_{L,j}",
            "mesh physical audit: retain both full-field and worst-cell Maxwell residuals; report limiting-cell Q",
        ),
        T(
            (
                "  integrated rails / layers / directional couplers = "
                f"{_fmt(integrated_mesh.get('num_modes'))} / "
                f"{_fmt(integrated_mesh.get('layer_count'))} / "
                f"{_fmt(integrated_mesh.get('directional_coupler_count'))}"
                if integrated_mesh
                else "  addressing / controls / rank = "
                f"{_fmt(addressable.get('addressing'))} / "
                f"{_fmt(addressable.get('independent_control_count'))} / "
                f"{_fmt(addressable.get('reachable_rank'))}/{_fmt(addressable.get('required_su_rank'))}"
            )
        ),
        T(
            (
                "  ideal unitarity / physical passivity residual = "
                f"{_fmt(integrated_mesh.get('ideal_unitarity_residual'))} / "
                f"{_fmt(integrated_mesh.get('physical_passivity_residual'))}"
                if integrated_mesh
                else "  branch unitarity / feed-forward mean = "
                f"{_fmt(addressable.get('unitarity_residual'))} / "
                f"{_fmt(addressable.get('feedback_phase_mean'))}"
            )
        ),
        T(
            "  cell physics: Tmin / max R_M / max R_boundary / limiting Q = "
            f"{_fmt(physical_mesh.get('minimum_cell_power_transmission'))} / "
            f"{_fmt(physical_mesh.get('worst_cell_maxwell_residual'))} / "
            f"{_fmt(physical_mesh.get('worst_cell_boundary_residual'))} / "
            f"{_fmt(physical_mesh.get('limiting_cell_q'))}"
        ),
        E(
            r"\beta_{\mathrm{dim}}=\frac{2\pi}{\lambda}n_{\mathrm{eff}}(w,g),\qquad "
            r"\alpha_{\mathrm{tot}}=\alpha_{\mathrm{prop}}+\alpha_{\mathrm{mat}}+\alpha_{\mathrm{sidewall}}+\alpha_{\mathrm{bend/cross}}",
            "integrated field calibration: effective-index beta and physical loss are derived from waveguide dimensions/material settings",
        ),
        E(
            r"S_{\mathrm{DC}}=10^{-L_c/20}\left(\substack{\cos(\kappa L)\quad i\sin(\kappa L)\\i\sin(\kappa L)\quad\cos(\kappa L)}\right)",
            "directional-coupler scattering matrix with optional insertion loss and fabrication coupling scale",
        ),
        E(
            r"C_\ell=\bigoplus_{(j,j+1)\in\ell}S_{\mathrm{DC},\ell}^{(j,j+1)},\qquad "
            r"U_{\mathrm{int}}=C_L\cdots C_{s+1}P_{\mathrm{rail}}(\phi)C_s\cdots C_1\in\mathbb{C}^{N\times N}",
            "genuine integrated lattice: embed every pairwise directional coupler in one N x N transfer without a two-rail projection",
        ),
        E(
            r"\Delta\phi_{\mathrm{heater}}=\frac{2\pi}{\lambda}\left(\frac{dn}{dT}\Delta T\right)L_\phi",
            "phase-shifter material response from thermo-optic index shift",
        ),
        E(
            r"E_z=\psi(x,y),\qquad B=\frac{\nabla\times E}{i\beta},\qquad S=\frac{1}{2}\operatorname{Re}(E\times H^*)",
            "2D/3D field view: scalar guided envelope is lifted to TE-like E/H/Poynting vectors",
        ),
        E(
            r"Q_i=\frac{\omega_0 U}{P_{\partial D}+P_{\mathrm{rad}}+P_R},\qquad "
            r"Q_e=\frac{\omega_0 U}{P_{\mathrm{wg}}},\qquad "
            r"Q_L^{-1}=Q_i^{-1}+Q_e^{-1}",
            "Begehr/Robin calibrated Q: intrinsic boundary/radiation/residual loss plus external waveguide coupling",
        ),
        B(),
        H("Phase profile and scan variables:"),
        E(
            r"P(\phi,\rho)=\operatorname{diag}\!\left(e^{i\phi\rho_0},\ldots,e^{i\phi\rho_{N-1}}\right)",
            "phase matrix: diag(exp(i phi rho_j))",
        ),
        E(
            r"\rho_j\in\{\mathrm{linear},\mathrm{alternating},\mathrm{quadratic},\mathrm{common}\}",
            "mesh phase profile choices: linear, alternating, quadratic, common",
        ),
        E(
            r"P_k(\phi_{\mathrm{scan}})=\left|[U_{\mathrm{mesh}}(\phi_{\mathrm{scan}})a_{\mathrm{in}}]_k\right|^2",
            "port response: P_k(phase_scan) = |output_k|^2",
        ),
        B(),
        H("Gaussian / GBS covariance path:"),
        E(
            r"V_{\mathrm{out}} = S(U_{\mathrm{mesh}})\,V_{\mathrm{in}}\,S(U_{\mathrm{mesh}})^T + V_{\mathrm{loss}}",
            "Gaussian covariance propagation through passive mesh plus loss noise",
        ),
        E(
            r"V_{\mathrm{src}}=\bigoplus_j R(\theta)\left(\substack{e^{-2r_j}/4\quad 0\\0\quad e^{2r_j}/4}\right)R(\theta)^T",
            "explicit multimode source covariance: one squeezed q,p block per source rail",
        ),
        E(
            r"V_{\mathrm{in}}=S(C_\eta)V_{\mathrm{src}}S(C_\eta)^T+\frac{I-S(C_\eta)S(C_\eta)^T}{4}",
            "collection covariance: lossy passive map from source rails to collected input modes",
        ),
        E(
            r"V_{\mathrm{det},k}=\eta_d[V_{\mathrm{out}}]_{k}+(1-\eta_d)I_2/4",
            "detector covariance: selected output-mode block with detector loss",
        ),
        E(
            r"V_\eta=L_\eta V_{\mathrm{out}}L_\eta^T+\frac{I-L_\eta L_\eta^T}{4},\qquad "
            r"V_\xi=\xi V_\eta+(1-\xi)\bigoplus_k[V_\eta]_k",
            "detector loss and photon-overlap channel: eta injects vacuum and xi attenuates inter-mode Gaussian correlations",
        ),
        E(
            r"A_{\mathrm{GBS}} = U_{\mathrm{mesh}}\,\operatorname{diag}(\tanh r_1,\ldots,\tanh r_N)\,U_{\mathrm{mesh}}^T",
            "GBS adjacency-like matrix: A = U diag(tanh r_j) U^T",
        ),
        E(
            r"Q=Q(V_{\xi}),\quad A=X(I-Q^{-1}),\quad "
            r"P(\vec n)=\frac{\operatorname{haf}(A_{\vec n})}{\sqrt{\det Q}\prod_j n_j!}",
            "exact zero-mean multimode PNR probability: repeated hafnian of the covariance-derived matrix",
        ),
        E(
            r"O=I-Q^{-1},\qquad P(\vec c)=\frac{\operatorname{Tor}(O_{\vec c})}{\sqrt{\det Q}},\quad c_j\in\{0,1\}",
            "exact threshold detector probability: torontonian for each click pattern",
        ),
        E(
            r"D_{\leq N_{\mathrm{cut}}}=\frac{(m+N_{\mathrm{cut}})!}{m!N_{\mathrm{cut}}!},"
            r"\qquad C_{\mathrm{coll}}=\frac{\sum_k \mu_k^2}{(\sum_k\mu_k)^2}",
            "GBS tractability: bounded-total-photon Fock dimension and collision-risk proxy",
        ),
        T(
            "  tractability class = "
            f"{_fmt(gbs.get('class'))}; modes = {_fmt(gbs.get('mode_count'))}; "
            f"photon cutoff = {_fmt(gbs.get('photon_cutoff'))}; "
            f"log10 exact dimension = {_fmt(gbs.get('log10_exact_subspace_dimension'))}"
        ),
        T(
            "  detected mean photons = "
            f"{_fmt(gbs.get('detected_mean_photons'))}; collision risk = "
            f"{_fmt(gbs.get('collision_risk'))}; hafnian dimension estimate = "
            f"{_fmt(gbs.get('hafnian_dimension_estimate'))}"
        ),
        T(f"  tractability recommendation = {_fmt(gbs.get('recommendation'))}"),
        T(
            "  exact backend / cutoff / captured mass = "
            f"{_fmt(gbs.get('probability_backend'))} / {_fmt(gbs.get('exact_pnr_cutoff'))} / "
            f"{_fmt(gbs.get('exact_pnr_captured_probability'))}"
        ),
        B(),
        H("Target unitary / mesh programming:"),
        E(
            r"M=W\Sigma V^\dagger,\qquad U_{\mathrm{target}}=WV^\dagger",
            "soft matrix input is projected to its nearest unitary by the polar SVD factor",
        ),
        E(
            r"U_{\mathrm{target}}=D_{\mathrm{out}}\,T_K(\theta_K,\phi_K)\cdots T_1(\theta_1,\phi_1)",
            "Reck or Clements decomposition assigns one mixing angle and phase per MZI plus output phases",
        ),
        E(
            r"A_{\mathrm{actual}}=U_{\mathrm{physical}}\operatorname{diag}(\tanh r_j)U_{\mathrm{physical}}^T",
            "the GBS Program tab displays the actual calibrated adjacency matrix rather than only its symbolic form",
        ),
        E(
            r"\Delta p_\nu=P_{\mathrm{realized}}(\nu)-P_{\mathrm{target}}(\nu),\qquad "
            r"R_p=\left\|\mathbf{p}_{\mathrm{realized}}-\mathbf{p}_{\mathrm{target}}\right\|_2",
            "target-versus-realized comparison uses hafnian PNR outcomes for Gaussian sources and port probabilities otherwise",
        ),
        T(
            "  programmed layout / target dimension = "
            f"{_fmt(params.get('mesh_layout_kind'))} / "
            f"{len(params.get('convergence_target_unitary', ())) or 'none'}"
        ),
        B(),
        H("Anti-classical Fock-basis diagnostics:"),
        E(
            r"\vec n=(n_0,\ldots,n_{m-1}),\qquad |\vec n\rangle=\prod_j\frac{(a_j^\dagger)^{n_j}}{\sqrt{n_j!}}|0\rangle",
            "Fock input vector: occupation counts define the multimode basis state",
        ),
        E(
            r"a_j^\dagger\mapsto \sum_k U_{kj}b_k^\dagger,\qquad "
            r"B_{50/50}=2^{-1/2}\left(\substack{1\quad i\\i\quad 1}\right)",
            "Gerry-Knight convention: reflected amplitude carries phase i",
        ),
        E(
            r"\langle\vec m|U|\vec n\rangle=\sqrt{\frac{\prod_k m_k!}{\prod_j n_j!}}\,[\vec x^{\,\vec m}]"
            r"\prod_j\left(\sum_k U_{kj}x_k\right)^{n_j}",
            "Fock transition amplitude: polynomial coefficient with normalized occupation factors",
        ),
        E(
            r"r_{\mathrm{cl}}=p_{\mathrm{Fock}}^{(1)}-\frac{P_{\mathrm{classical}}}{\sum_kP_k},\qquad "
            r"\epsilon_\infty=\max_k|r_{\mathrm{cl},k}|",
            "classical residual: normalized one-photon Fock port probabilities minus original MZI intensity probabilities",
        ),
        E(
            r"V_{\mathrm{HOM}}=1-\frac{P_Q(1,1)}{P_D(1,1)},\qquad "
            r"S_{\mathrm{anti}}=\max(0,P_D(1,1)-P_Q(1,1))",
            "two-photon anti-classical signal: indistinguishable coincidence suppression relative to distinguishable photons",
        ),
        E(
            r"B_{50/50}|1,1\rangle=\frac{i}{\sqrt{2}}"
            r"\left(|2,0\rangle+|0,2\rangle\right),\qquad A_{11}=0",
            "balanced HOM transform: |1,1> -> i(|2,0>+|0,2>)/sqrt(2), with zero coincidence amplitude",
        ),
        E(
            r"P_\xi(\vec m)=\xi P_Q(\vec m)+(1-\xi)P_D(\vec m),\qquad 0\leq\xi\leq1",
            "partial distinguishability: wavepacket overlap interpolates between distinguishable and quantum statistics",
        ),
        T(f"  convention = {_fmt(anti.get('convention'))}"),
        T(f"  Fock cutoff / modes = {_fmt(anti.get('max_photons'))} / {_fmt(anti.get('mode_count'))}"),
        T(
            "  first-coupler SymPy/numeric parity = "
            f"{_fmt(sympy_parity.get('passes'))}; max amplitude residual = "
            f"{_fmt(sympy_parity.get('max_amplitude_residual'))}"
        ),
        B(),
        H("Randomized source and PNR output statistics:"),
        E(
            r"V_{\mathrm{det}}^{(s)}=\mathcal{D}_{\eta,\xi}\!\left[S(U^{(s)})V_{\mathrm{in}}S(U^{(s)})^T+V_{\mathrm{loss}}\right]",
            "Gaussian shot branch: propagate every squeezed mode through the addressed transfer, then apply detector loss and overlap",
        ),
        E(
            r"c_\mu=K^{-1/2}e^{i\mu\Delta\phi},\qquad "
            r"a_\psi^\dagger=\sum_{\mu\in\mathcal{M}}c_\mu b_\mu^\dagger"
            r"=\sum_j\!\left(\sum_{\mu\in\mathcal{M}}v_{j\mu}c_\mu\right)a_j^\dagger",
            "Simultaneous source modes: equal-power complex modal coefficients are rotated from the QD eigenmode basis into physical cavity rails",
        ),
        E(
            r"\bar n_k=\frac{1}{N}\sum_{s=1}^{N}n_k^{(s)},\qquad "
            r"\operatorname{SE}(\bar n_k)=\sqrt{\frac{\widehat{\operatorname{Var}}(n_k)}{N}}",
            "CLT estimate: sample port mean with standard error sqrt(sample variance / shots)",
        ),
        E(
            r"z_k=\frac{\bar n_k-\mathbb{E}[n_k]}{\operatorname{SE}(\bar n_k)}",
            "CLT parity score: empirical minus configured expectation in standard-error units",
        ),
        T(
            "  sampling mode / shots / seed = "
            f"{_fmt(sampling.get('sampling_mode'))} / {_fmt(sampling.get('shots'))} / "
            f"{_fmt(sampling.get('seed'))}"
        ),
        T(
            "  active source modes / occupation = "
            f"{_fmt(sampling.get('active_source_modes_one_based'))} / "
            f"{_fmt(sampling.get('mode_occupation_kind'))}"
        ),
        T(f"  photon-number model = {_fmt(sampling.get('photon_number_model'))}"),
        T(f"  phase treatment = {_fmt(sampling.get('phase_treatment'))}"),
        T(
            "  PNR captured / omitted mass = "
            f"{_fmt(sampling.get('pnr_captured_probability'))} / "
            f"{_fmt(sampling.get('pnr_omitted_probability'))}; threshold sum = "
            f"{_fmt(sampling.get('threshold_probability_sum'))}"
        ),
        B(),
        H("Residual convergence study:"),
        E(
            r"R_{\mathrm{total}}=w_F R_{\mathrm{Fock}}+w_M R_{\mathrm{Maxwell}}+w_B R_{\partial D}+w_Q R_Q",
            "total residual = w_F Fock + w_M Maxwell + w_B boundary + w_Q Q",
        ),
        E(
            r"R_U=\min_\phi\left\|U_{\mathrm{physical}}-e^{i\phi}U_{\mathrm{target}}\right\|_F",
            "unitary residual: global-phase-aligned Frobenius distance",
        ),
        E(
            r"\theta=\{L_{c1},L_{c2},g,w,\phi,\Delta L,n,\alpha_{\mathrm{loss}},\alpha_R,\beta_R,N_{\mathrm{cut}},\rho_{\mathrm{src}}\}",
            "freeze geometry, material, loss, Robin, cutoff, and source parameters before solving",
        ),
        E(
            r"\partial D=\bigcup_s\Gamma_s,\qquad \alpha_s\psi+\beta_s\partial_n\psi=g_s\quad(x\in\Gamma_s)",
            "segmented Polyrobin boundary: each sidewall, coupler, bend, crossing, or interface has local coefficients",
        ),
        E(
            r"\alpha_s(t)=\sum_k a_{s,k}B_k(t),\qquad \beta_s(t)=\sum_k b_{s,k}B_k(t)",
            "piecewise-continuous local Chebyshev/spline-style expansion",
        ),
        E(
            r"R_{\partial D}=\|\alpha\psi+\beta\partial_n\psi-g\|+\|\psi_{\mathrm{model}}-\mathcal{K}_R\sigma\|"
            r"+\lambda_s\|\partial_t(\alpha,\beta)\|+\lambda_j\|[\alpha,\beta]\|",
            "boundary objective: Robin defect plus convolution mismatch, smoothness, and segment-jump regularization",
        ),
        E(
            r"P_{N_{\mathrm{cut}}}(\vec m)=\sum_{|\vec n|\leq N_{\mathrm{cut}}}p_{\mathrm{src}}(\vec n)P(\vec m|\vec n)",
            "source-weighted Fock statistics include coherent, squeezed, and PNR-conditioned number support",
        ),
        E(
            r"\left|R_F(N+1)-R_F(N)\right|<\epsilon,\qquad T_N=1-\sum_{|\vec n|\leq N}p_{\mathrm{src}}(\vec n)",
            "Fock convergence requires both a stable residual and a small omitted probability tail",
        ),
        T(
            "  residual families = physical field/geometry and statistical Fock/Gaussian/GBS; "
            "HOM suppression is reported but excluded from the objective"
        ),
        T(f"  recommended next parameter = {_fmt(convergence.get('recommended_next_parameter'))}"),
        B(),
        H("Wigner / detector / GKP diagnostics:"),
        E(
            r"W_k(q,p)=W\!\left(q,p;\,a_{\mathrm{out},k},V_{\mathrm{out},k},\eta_d\right)",
            "selected port Wigner uses output amplitude/covariance and detector efficiency",
        ),
        E(
            r"q_{\mathrm{GKP}}\in\sqrt{\pi/2}\,\mathbb{Z},\qquad"
            r"\Delta q = q_{\mathrm{nearest}}-\langle q\rangle",
            "GKP lattice bins use sqrt(pi/2) spacing; correction shift = nearest bin - q mean",
        ),
        E(
            r"W_{\mathrm{det}} = w_{\mathrm{GKP}}W_{\mathrm{GKP}} + (1-w_{\mathrm{GKP}})W_{\mathrm{bg}}",
            "PNR-conditioned detector Wigner mixes the heralded GKP comb with Gaussian background",
        ),
        E(
            r"b_{\mathrm{code}}=(k_{\mathrm{selected}}+\sum_j n_j)\;\mathrm{mod}\;2,\qquad "
            r"q_\ell=(2\ell+b_{\mathrm{code}})\sqrt{\pi/2}",
            "herald-to-codeword relation: selected port parity plus total PNR count parity selects finite-energy GKP codeword",
        ),
        E(
            r"\rho_{\mathrm{coh}}=|\beta\rangle\langle\beta|,\quad "
            r"\rho_1=(1-p)|0\rangle\langle0|+p|1\rangle\langle1|",
            "density matrices: coherent projector; single-excitation vacuum/one-photon mixture",
        ),
        E(
            r"\rho_G=D(\alpha)R(\theta)S(r)\rho_{\mathrm{th}}(\bar n)S^\dagger R^\dagger D^\dagger,"
            r"\quad \mu=\mathrm{Tr}(\rho^2)=\frac{1}{4\sqrt{\det V}}",
            "Gaussian density operator: displacement/rotation/squeezing/thermal form; purity from covariance",
        ),
        E(
            r"\rho_{\mathrm{GKP|PNR}}=w_{\mathrm{GKP}}\rho_{\mathrm{GKP}}"
            r"+(1-w_{\mathrm{GKP}})\rho_G",
            "Heralded GKP density operator: PNR-conditioned finite-energy GKP and Gaussian background mixture",
        ),
        E(
            r"|0;r,\theta\rangle=\sum_{n=0}^{\infty}c_{2n}|2n\rangle,\quad "
            r"c_{2n}=\frac{\sqrt{(2n)!}}{2^n n!\sqrt{\cosh r}}"
            r"\left[-e^{i\theta}\tanh r\right]^n",
            "squeezed-vacuum Fock expansion: even photon coefficients only",
        ),
        E(
            r"|\psi^{(-m)}\rangle \propto a^m|0;r,\theta\rangle,\quad "
            r"c^{(-m)}_n\propto \sqrt{\frac{(n+m)!}{n!}}\,c_{n+m}",
            "photon-subtracted squeezed state: apply ladder operator and renormalize",
        ),
        E(
            r"P(\vec n_T|\vec n_H)=P(\vec n_T,\vec n_H)/P(\vec n_H),\quad "
            r"W_{\mathrm{display}}\approx W_{\mathrm{GKP}}^{(b_{\mathrm{code}})}",
            "exact multimode PNR number statistics condition the target; the finite-energy GKP Wigner remains a codeword visualization model",
        ),
        B(),
        H("Live metrics:"),
        T(f"  selected port = {_fmt(metrics.get('selected_port'))}"),
        T(f"  port probability = {_fmt(metrics.get('selected_port_probability'))}"),
        T(f"  visibility = {_fmt(metrics.get('visibility'))}"),
        T(f"  output power = {_fmt(metrics.get('output_power'))}"),
        T(f"  GKP feedforward phase = {_fmt(metrics.get('gkp_feedforward_phase'))}"),
        T(f"  GBS tractability = {_fmt(metrics.get('gbs_tractability_class'))}"),
        T(f"  GBS photon cutoff / log10 dimension = {_fmt(metrics.get('gbs_photon_cutoff'))} / {_fmt(metrics.get('gbs_log10_exact_dim'))}"),
        T(f"  GBS collision risk = {_fmt(metrics.get('gbs_collision_risk'))}"),
        T(f"  density representation = {_fmt(metrics.get('density_representation'))}"),
        T(f"  density trace / purity = {_fmt(metrics.get('density_trace'))} / {_fmt(metrics.get('density_purity'))}"),
        T(f"  density entropy = {_fmt(metrics.get('density_entropy'))}"),
        T(f"  Fock expansion / cutoff = {_fmt(metrics.get('fock_basis_kind'))} / {_fmt(metrics.get('fock_cutoff'))}"),
        T(f"  covariance derivation = {_fmt(metrics.get('covariance_derivation_kind'))}"),
        T(f"  covariance input/output shapes = {_fmt(metrics.get('covariance_input_shape'))} / {_fmt(metrics.get('covariance_output_shape'))}"),
        T(f"  legacy classical mismatch max/L2 = {_fmt(metrics.get('anti_classical_max_residual'))} / {_fmt(metrics.get('anti_classical_l2_residual'))}"),
        T(f"  anti-classical HOM visibility / score = {_fmt(metrics.get('anti_classical_hom_visibility'))} / {_fmt(metrics.get('anti_classical_score'))}"),
        T(f"  convergence total / unitary = {_fmt(metrics.get('convergence_total_residual'))} / {_fmt(metrics.get('convergence_unitary_residual'))}"),
        T(f"  convergence Maxwell / boundary / Q = {_fmt(metrics.get('convergence_maxwell_residual'))} / {_fmt(metrics.get('convergence_boundary_residual'))} / {_fmt(metrics.get('convergence_q_residual'))}"),
        T(f"  source-weighted Fock residual / tail = {_fmt(metrics.get('convergence_fock_residual'))} / {_fmt(metrics.get('convergence_fock_tail'))}"),
        T(f"  Gaussian / GBS residual = {_fmt(metrics.get('convergence_gaussian_residual'))} / {_fmt(metrics.get('convergence_gbs_residual'))}"),
        T(f"  physical/statistical convergence = {_fmt(metrics.get('convergence_physical_converged'))} / {_fmt(metrics.get('convergence_statistical_converged'))}"),
        T(f"  recommended next parameter = {_fmt(metrics.get('convergence_next_parameter'))}"),
        T(f"  GKP codeword formula = {_fmt(metrics.get('gkp_codeword_formula'))}"),
        T(f"  GKP codeword bit / herald count = {_fmt(metrics.get('gkp_codeword_bit'))} / {_fmt(metrics.get('gkp_herald_total_count'))}"),
        T(f"  integrated field vector/model = {_fmt(metrics.get('field_vector_kind'))} / {_fmt(metrics.get('field_mode_solver'))}"),
        T(f"  n_eff / group index = {_fmt(metrics.get('field_n_eff'))} / {_fmt(metrics.get('field_group_index'))}"),
        T(f"  physical loss / beta2 = {_fmt(metrics.get('field_loss_db_per_length'))} / {_fmt(metrics.get('field_dispersion_beta2'))}"),
        T(f"  phase-shifter phase / Maxwell residual = {_fmt(metrics.get('field_phase_shifter_phase'))} / {_fmt(metrics.get('field_maxwell_residual'))}"),
        T(f"  Faraday / Ampere / interface residual = {_fmt(metrics.get('field_faraday_residual'))} / {_fmt(metrics.get('field_ampere_residual'))} / {_fmt(metrics.get('field_interface_continuity_residual'))}"),
        T(f"  Begehr/Robin Q loaded / intrinsic / external = {_fmt(metrics.get('begehr_q_loaded'))} / {_fmt(metrics.get('begehr_q_intrinsic'))} / {_fmt(metrics.get('begehr_q_external'))}"),
        T(f"  Begehr/Robin finesse / arc defect / interface defect = {_fmt(metrics.get('begehr_q_finesse'))} / {_fmt(metrics.get('begehr_robin_arc_defect'))} / {_fmt(metrics.get('begehr_robin_interface_defect'))}"),
        T(f"  Polyrobin segments / BC / convolution residual = {_fmt(metrics.get('polyrobin_segment_count'))} / {_fmt(metrics.get('polyrobin_boundary_condition_residual'))} / {_fmt(metrics.get('polyrobin_convolution_residual'))}"),
        T(f"  PNR herald probability / weight = {_fmt(metrics.get('pnr_herald_probability'))} / {_fmt(metrics.get('pnr_herald_weight'))}"),
        T(f"  PNR herald modes = {_fmt(metrics.get('pnr_herald_modes'))}"),
        T(f"  Wigner min / negativity = {_fmt(metrics.get('wigner_min'))} / {_fmt(metrics.get('wigner_negativity'))}"),
        T(f"  network conservation error = {_fmt(metrics.get('network_error'))}"),
    ]
    blocks.extend(
        _param_block(
            params,
            (
                "num_sources",
                "source_state",
                "source_phase_step",
                "source_mode_index",
                "source_mode_indices",
                "source_sampling_mode",
                "source_coupling",
                "detuning_gradient",
                "circuit_kind",
                "mesh_coupler_layers",
                "mesh_phase_profile",
                "arm_phase",
                "amplitude_squeeze_db",
                "secondary_squeeze_db",
                "squeeze_parameter",
                "collection_efficiency",
                "detector_efficiency",
                "gkp_feedforward_enabled",
                "gkp_phase_multiplier",
                "gkp_pnr_enabled",
                "pnr_herald_pattern",
                "anti_classical_max_photons",
                "convergence_fock_cutoff_max",
                "convergence_poly_order_max",
                "convergence_tolerance",
                "convergence_weights",
            ),
        )
    )
    return blocks


def _numerical_blocks(variant: str, params: dict[str, Any], metrics: dict[str, Any]) -> list[Block]:
    return [
        H("Numerical Evolution"),
        T(f"Variant: {variant}"),
        B(),
        H("Governing equations:"),
        E(r"i\,\partial_t\psi = \hat{H}\,\psi", "i dpsi/dt = H psi"),
        E(r"\int |\psi|^2\,dV = 1", "normalization: integral |psi|^2 dV = 1"),
        T("  displayed observable is selected after projection to 2D or 3D"),
        B(),
        H("Metrics:"),
        T(f"  norm = {_fmt(metrics.get('norm'))}"),
    ]


def _orbital_blocks(variant: str, params: dict[str, Any], metrics: dict[str, Any]) -> list[Block]:
    return [
        H("Analytic Orbital"),
        T(f"Variant: {variant}"),
        B(),
        H("Governing equations:"),
        E(
            r"\psi_{n\ell m}(r,\theta,\phi) = R_{n\ell}(r)\,Y_{\ell m}(\theta,\phi)",
            "psi_nlm(r, theta, phi) = R_nl(r) Y_lm(theta, phi)",
        ),
        E(r"\hat{H}\,\psi_{n\ell m} = E_n\,\psi_{n\ell m}", "H psi_nlm = E_n psi_nlm"),
        E(r"\int |\psi|^2\,dV = 1", "normalization: integral |psi|^2 dV = 1"),
        B(),
        H("Selection:"),
        T(f"  n = {_fmt(params.get('n'))}, l = {_fmt(params.get('l'))}, m = {_fmt(params.get('m'))}"),
    ]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _param_block(params: dict[str, Any], keys: tuple[str, ...]) -> list[Block]:
    present = [(key, params[key]) for key in keys if key in params]
    if not present:
        return []
    blocks: list[Block] = [B(), H("Parameter snapshot:")]
    blocks.extend(T(f"  {key} = {_fmt(value)}") for key, value in present)
    return blocks


def _int_or(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, Real):
        numeric = float(value)
        if not math.isfinite(numeric):
            return "n/a"
        return f"{numeric:.6g}"
    return str(value)


def _pct(value: Any) -> str:
    if value is None or not isinstance(value, Real) or not math.isfinite(float(value)):
        return "n/a"
    return f"{100.0 * float(value):.4g}%"

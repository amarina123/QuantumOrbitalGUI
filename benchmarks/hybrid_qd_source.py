"""Reduced filtered-cascade quantum-dot source contract for the MZI benchmark.

The loading, spectral-filter, brightness, and pulsed-g2 equations reproduce the
public ``Alpharceus/qd-photon-sim`` F-series model.  Temporal and spectral mode
arrays are an explicitly labelled transform-limited engineering extension so
that the reduced source can be consumed by the MZI simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


MEV_TO_GHZ = 241.7989242084918
HBAR_MEV_PS = 0.6582119569509067


@dataclass(frozen=True)
class HybridQDSourceParams:
    """Inputs to the cap-2 exciton/biexciton source model."""

    mean_loading: float = 0.5
    biexciton_binding_mev: float = 3.5
    linewidth_mev: float = 0.2
    biexciton_linewidth_ratio: float = 0.72
    filter_width_mev: float = 0.0
    filter_offset_mev: float = 0.0
    background_mean_per_pulse: float = 0.02
    lifetime_ns: float = 1.0
    center_wavelength_nm: float = 930.0
    mode_samples: int = 257

    def __post_init__(self) -> None:
        if not 0.0 <= self.mean_loading <= 1.0:
            raise ValueError("mean_loading must lie in [0, 1] for the reduced source")
        if self.biexciton_binding_mev < 0.0:
            raise ValueError("biexciton_binding_mev must be nonnegative")
        if self.linewidth_mev <= 0.0:
            raise ValueError("linewidth_mev must be positive")
        if self.biexciton_linewidth_ratio <= 0.0:
            raise ValueError("biexciton_linewidth_ratio must be positive")
        if self.filter_width_mev < 0.0:
            raise ValueError("filter_width_mev must be nonnegative; zero selects auto width")
        if self.background_mean_per_pulse < 0.0:
            raise ValueError("background_mean_per_pulse must be nonnegative")
        if self.lifetime_ns <= 0.0 or self.center_wavelength_nm <= 0.0:
            raise ValueError("lifetime and center wavelength must be positive")
        if self.mode_samples < 65:
            raise ValueError("mode_samples must be at least 65")


@dataclass(frozen=True)
class HybridQDSourceContract:
    """MZI-consumable contract for the reduced source."""

    model_id: str
    model_level: str
    mzi_ready: bool
    source_probabilities: tuple[float, float, float]
    emission_probability: float
    conditional_multiphoton_fraction: float
    mean_photons_per_pulse: float
    g2_zero: float
    brightness_per_pulse: float
    linewidth_mev: float
    linewidth_ghz: float
    lifetime_ns: float
    temporal_time_ns: np.ndarray
    temporal_mode: np.ndarray
    spectral_detuning_ghz: np.ndarray
    spectral_mode: np.ndarray
    metadata: dict[str, object]


def _top_hat_lorentzian_transmission(
    detuning_mev: float,
    linewidth_mev: float,
    filter_width_mev: float,
) -> float:
    half_gamma = 0.5 * float(linewidth_mev)
    half_width = 0.5 * float(filter_width_mev)
    return float(
        (
            math.atan((half_width - detuning_mev) / half_gamma)
            + math.atan((half_width + detuning_mev) / half_gamma)
        )
        / math.pi
    )


def _normalized_mode(axis: np.ndarray, amplitude: np.ndarray) -> np.ndarray:
    norm = float(np.trapezoid(np.abs(amplitude) ** 2, axis))
    if norm <= 0.0 or not np.isfinite(norm):
        raise ValueError("photon-mode normalization failed")
    return np.asarray(amplitude / math.sqrt(norm), dtype=np.complex128)


def build_reduced_hybrid_qd_source(
    params: HybridQDSourceParams | None = None,
) -> HybridQDSourceContract:
    """Build the reduced cap-2 QD source and its MZI photon-mode contract."""

    params = HybridQDSourceParams() if params is None else params
    mu = float(params.mean_loading)
    loading_p0 = math.exp(-mu)
    loading_p1 = mu * loading_p0
    loading_p2 = 1.0 - loading_p0 - loading_p1

    filter_width = (
        float(params.linewidth_mev)
        if params.filter_width_mev == 0.0
        else float(params.filter_width_mev)
    )
    t_x = _top_hat_lorentzian_transmission(
        float(params.filter_offset_mev),
        float(params.linewidth_mev),
        filter_width,
    )
    t_xx = _top_hat_lorentzian_transmission(
        float(params.biexciton_binding_mev + params.filter_offset_mev),
        float(params.linewidth_mev * params.biexciton_linewidth_ratio),
        filter_width,
    )
    epsilon = t_xx / max(t_x, 1e-15)
    signal_mean = t_x * (loading_p1 + loading_p2 * (1.0 + epsilon))
    denominator = loading_p1 + loading_p2 * (1.0 + epsilon)
    g2_dot = (
        2.0 * loading_p2 * epsilon / denominator**2
        if denominator > 1e-15
        else 0.0
    )
    background = float(params.background_mean_per_pulse)
    mean_photons = signal_mean + background
    rho = signal_mean / mean_photons if mean_photons > 1e-15 else 1.0
    g2_total = 1.0 - rho**2 * (1.0 - g2_dot)

    # The MZI's reduced non-Gaussian path has |0>, |1>, |2> support.  Preserve
    # the exact first two factorial moments of signal plus Poisson background.
    p2 = 0.5 * g2_total * mean_photons**2
    p1 = mean_photons - 2.0 * p2
    p0 = 1.0 - p1 - p2
    source_probabilities = np.asarray((p0, p1, p2), dtype=float)
    if np.any(source_probabilities < -1e-12):
        raise ValueError(
            "hybrid-QD parameters cannot be represented by the reduced |0>,|1>,|2> contract"
        )
    source_probabilities = np.clip(source_probabilities, 0.0, None)
    source_probabilities /= float(np.sum(source_probabilities))
    emission_probability = float(1.0 - source_probabilities[0])
    conditional_multiphoton = (
        float(source_probabilities[2] / emission_probability)
        if emission_probability > 1e-15
        else 0.0
    )

    temporal_time = np.linspace(0.0, 10.0 * params.lifetime_ns, params.mode_samples)
    temporal_amplitude = np.exp(-temporal_time / (2.0 * params.lifetime_ns))
    temporal_mode = _normalized_mode(temporal_time, temporal_amplitude)

    linewidth_ghz = float(params.linewidth_mev * MEV_TO_GHZ)
    spectral_detuning = np.linspace(-20.0 * linewidth_ghz, 20.0 * linewidth_ghz, params.mode_samples)
    half_width = 0.5 * linewidth_ghz
    spectral_intensity = half_width / (
        math.pi * (spectral_detuning**2 + half_width**2)
    )
    spectral_mode = _normalized_mode(spectral_detuning, np.sqrt(spectral_intensity))
    transform_limited_linewidth_mev = HBAR_MEV_PS / (1000.0 * params.lifetime_ns)

    metadata: dict[str, object] = {
        "contract_version": "1.0",
        "probability_representation": "P0/P1/P2 first-two-factorial-moments matched",
        "loading_probabilities": (loading_p0, loading_p1, loading_p2),
        "filter_width_mev": filter_width,
        "exciton_transmission": t_x,
        "biexciton_transmission": t_xx,
        "epsilon_biexciton_to_exciton": epsilon,
        "signal_mean_per_pulse": signal_mean,
        "background_mean_per_pulse": background,
        "signal_fraction_rho": rho,
        "g2_dot": g2_dot,
        "g2_zero": g2_total,
        "g2_convention": "pulsed zero-delay normalized factorial moment",
        "g2_status": "analytic reduced-model prediction; not a two-time-correlation validation",
        "transform_limited_linewidth_mev": transform_limited_linewidth_mev,
        "coherence_fraction_estimate": min(
            1.0, transform_limited_linewidth_mev / params.linewidth_mev
        ),
        "temporal_mode_model": "normalized causal exponential amplitude from supplied lifetime",
        "spectral_mode_model": "normalized Lorentzian amplitude from supplied FWHM linewidth",
        "mode_extension_status": (
            "engineering extension for MZI consumption; not supplied or validated by upstream model"
        ),
        "provenance": {
            "upstream_repository": "https://github.com/Alpharceus/qd-photon-sim",
            "upstream_model": "F-series cap-2 Poisson loading and filtered X/XX cascade",
            "upstream_license": "MIT",
            "parameter_tag": "[A] assumed/default unless calibrated externally",
        },
        "limitations": (
            "no 16-state charge manifold",
            "no trion or spin-resolved cascades",
            "no transport-derived capture rates",
            "no quantum-regression/two-time dynamics",
            "no spectral diffusion or measured indistinguishability validation",
            "Poisson background is moment-matched onto n<=2 support",
        ),
    }
    return HybridQDSourceContract(
        model_id="qd_photon_sim_f_series_reduced",
        model_level="reduced_cap2_exciton_biexciton_source",
        mzi_ready=True,
        source_probabilities=tuple(float(value) for value in source_probabilities),
        emission_probability=emission_probability,
        conditional_multiphoton_fraction=conditional_multiphoton,
        mean_photons_per_pulse=mean_photons,
        g2_zero=g2_total,
        brightness_per_pulse=signal_mean,
        linewidth_mev=float(params.linewidth_mev),
        linewidth_ghz=linewidth_ghz,
        lifetime_ns=float(params.lifetime_ns),
        temporal_time_ns=temporal_time,
        temporal_mode=temporal_mode,
        spectral_detuning_ghz=spectral_detuning,
        spectral_mode=spectral_mode,
        metadata=metadata,
    )

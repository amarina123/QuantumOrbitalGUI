from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from shared_wave import ComplexField2D

from .anti_classical_mzi import anti_classical_mzi_report
from .addressable_mesh import (
    AddressableMeshProgram,
    addressable_mesh_report,
    create_addressable_mesh_program,
)
from .addressable_mesh_physics import (
    AddressableMeshPhysicalProgram,
    addressable_mesh_physical_report,
    build_addressable_mesh_physical_program,
    reconstruct_addressable_mesh_field,
)
from .integrated_mzi import reconstruct_integrated_mzi_field
from .integrated_directional_mesh import (
    IntegratedDirectionalMeshPhysicalProgram,
    build_integrated_directional_mesh_physical_program,
    create_integrated_directional_mesh_program,
    integrated_directional_mesh_report,
)
from .gaussian_sampling import (
    gaussian_detector_channel,
    gaussian_probability_report,
    multimode_pnr_condition,
    validate_distinguishability_gram,
)
from .unitary_programming import gbs_adjacency_matrix
from .residual_convergence import (
    ResidualConvergenceStudy,
    run_residual_convergence_study,
)
from .hybrid_qd_source import (
    HybridQDSourceContract,
    HybridQDSourceParams,
    build_reduced_hybrid_qd_source,
)


@dataclass(frozen=True)
class SourceStateSpec:
    value: str
    label: str
    display_name: str
    math_group: str
    gaussian: bool = False
    array_squeezed: bool = False
    gkp: bool = False
    coherent: bool = False
    single_excitation: bool = False
    uses_mean_photons: bool = False
    uses_squeeze_r: bool = False
    uses_squeeze_db: bool = False
    gbs_resource: bool = False
    hybrid_qd: bool = False


SOURCE_STATE_SPECS: tuple[SourceStateSpec, ...] = (
    SourceStateSpec(
        value="single_excitation",
        label="Single-excitation array",
        display_name="single-excitation supermode",
        math_group="single_excitation",
        single_excitation=True,
    ),
    SourceStateSpec(
        value="hybrid_qd_reduced",
        label="Hybrid QD (reduced F-series)",
        display_name="reduced filtered-cascade QD photon",
        math_group="single_excitation",
        single_excitation=True,
        hybrid_qd=True,
    ),
    SourceStateSpec(
        value="coherent",
        label="Coherent array",
        display_name="coherent supermode",
        math_group="coherent",
        coherent=True,
        uses_mean_photons=True,
    ),
    SourceStateSpec(
        value="squeezed_gaussian",
        label="Squeezed Gaussian array",
        display_name="squeezed Gaussian supermode",
        math_group="squeezed_gaussian",
        gaussian=True,
        uses_squeeze_r=True,
        gbs_resource=True,
    ),
    SourceStateSpec(
        value="amplitude_squeezed_array",
        label="Amplitude-squeezed array",
        display_name="amplitude-squeezed array",
        math_group="amplitude_squeezed_array",
        gaussian=True,
        array_squeezed=True,
        uses_squeeze_db=True,
        gbs_resource=True,
    ),
    SourceStateSpec(
        value="heralded_gkp",
        label="Heralded GKP array",
        display_name="heralded finite-energy GKP array",
        math_group="heralded_gkp",
        gaussian=True,
        array_squeezed=True,
        gkp=True,
        uses_squeeze_db=True,
        gbs_resource=True,
    ),
)
SOURCE_STATE_BY_VALUE = {spec.value: spec for spec in SOURCE_STATE_SPECS}
SOURCE_STATE_BY_LABEL = {spec.label: spec for spec in SOURCE_STATE_SPECS}


def source_state_spec(value_or_label: str) -> SourceStateSpec:
    key = str(value_or_label)
    if key in SOURCE_STATE_BY_VALUE:
        return SOURCE_STATE_BY_VALUE[key]
    if key in SOURCE_STATE_BY_LABEL:
        return SOURCE_STATE_BY_LABEL[key]
    valid = ", ".join(spec.value for spec in SOURCE_STATE_SPECS)
    raise ValueError(f"source_state must be one of: {valid}")


def source_state_values() -> tuple[str, ...]:
    return tuple(spec.value for spec in SOURCE_STATE_SPECS)


def source_state_labels() -> tuple[str, ...]:
    return tuple(spec.label for spec in SOURCE_STATE_SPECS)


def source_state_comparison_rows() -> tuple[dict[str, object], ...]:
    """Return GUI-ready comparison rows derived from the source-state registry."""

    rows: list[dict[str, object]] = []
    for spec in SOURCE_STATE_SPECS:
        if spec.coherent:
            density = "coherent projector in truncated Fock basis"
            covariance = "vacuum covariance plus displacement"
            fock = "Poisson coherent coefficients"
            herald = "not heralded"
        elif spec.single_excitation:
            density = "three-level |0>, |1>, |2> mixture at detector"
            covariance = "not Gaussian"
            fock = (
                "moment-matched filtered-cascade support"
                if spec.hybrid_qd
                else "single-excitation Fock support with optional two-photon impurity"
            )
            herald = "not heralded"
        elif spec.gkp:
            density = "PNR-conditioned GKP/Gaussian mixture"
            covariance = "array squeezed covariance as Gaussian background"
            fock = "finite-energy GKP proxy plus count-conditioned squeezed expansion"
            herald = "PNR pattern parity selects codeword approximation"
        elif spec.array_squeezed:
            density = "Gaussian covariance density operator"
            covariance = "per-source squeezed covariance blocks"
            fock = "squeezed vacuum plus photon-count proxy"
            herald = "PNR controls available for comparison"
        else:
            density = "single squeezed-supermode Gaussian density operator"
            covariance = "collected squeezed supermode covariance"
            fock = "even squeezed-vacuum expansion"
            herald = "not heralded"
        rows.append(
            {
                "value": spec.value,
                "label": spec.label,
                "density": density,
                "covariance": covariance,
                "fock_basis": fock,
                "heralding": herald,
                "gbs_resource": spec.gbs_resource,
                "uses_squeezing": spec.uses_squeeze_r or spec.uses_squeeze_db,
            }
        )
    return tuple(rows)


def _circuit_mode_count(circuit_kind: str, num_sources: int) -> int:
    if circuit_kind == "integrated_directional_coupler":
        return max(2, int(num_sources))
    if circuit_kind in {"multimode_identity", "addressable_mesh"}:
        return int(num_sources)
    return 2


@dataclass(frozen=True)
class MachZehnderQDParams:
    """Coupled-QD source array feeding a two-port or genuine N-rail MZI."""

    num_sources: int = 5
    source_coupling: float = 0.22
    detuning_gradient: float = 0.03
    source_mode_index: int = 0
    source_mode_indices: tuple[int, ...] = ()
    source_phase_step: float = 0.0
    source_sampling_mode: str = "fixed_mode"
    sampling_shots: int = 512
    sampling_seed: int = 17
    gaussian_sampling_cutoff: int = 6
    gaussian_sampling_max_patterns: int = 5000
    photon_indistinguishability: float = 1.0
    photon_overlap_gram_matrix: tuple[tuple[complex, ...], ...] = ()
    source_state: str = "single_excitation"
    mean_photon_number: float = 1.0
    source_emission_probability: float = 1.0
    source_multiphoton_fraction: float = 0.0
    hybrid_qd_mean_loading: float = 0.5
    hybrid_qd_biexciton_binding_mev: float = 3.5
    hybrid_qd_linewidth_mev: float = 0.2
    hybrid_qd_biexciton_linewidth_ratio: float = 0.72
    hybrid_qd_filter_width_mev: float = 0.0
    hybrid_qd_filter_offset_mev: float = 0.0
    hybrid_qd_background_mean: float = 0.02
    hybrid_qd_lifetime_ns: float = 1.0
    hybrid_qd_center_wavelength_nm: float = 930.0
    squeeze_parameter: float = 0.80
    squeeze_angle: float = 0.0
    amplitude_squeeze_db: float = 10.0
    secondary_squeeze_db: float = 8.0
    collection_efficiency: float = 0.90
    detector_efficiency: float = 0.90
    circuit_kind: str = "integrated_directional_coupler"
    bs1_reflectivity: float = 0.50
    bs2_reflectivity: float = 0.50
    coupler_1_coupling: float = np.pi / 4.0
    coupler_1_length: float = 1.0
    coupler_2_coupling: float = np.pi / 4.0
    coupler_2_length: float = 1.0
    propagation_beta: float = 6.0
    arm_length: float = 4.0
    arm_length_difference: float = 0.0
    propagation_loss: float = 0.0
    arm_phase: float = 0.0
    mesh_phase_profile: str = "linear"
    mesh_coupler_layers: int = 0
    mesh_layout_kind: str = "clements"
    mesh_addressing: str = "independent"
    mesh_mixing_angles: tuple[float, ...] = ()
    mesh_cell_phases: tuple[float, ...] = ()
    mesh_output_phases: tuple[float, ...] = ()
    mesh_phase_limit: float = float(np.pi)
    mesh_phase_quantization: float = 0.0
    mesh_feedforward_enabled: bool = True
    mesh_feedforward_gain: float = 0.18
    gkp_ideal_comb_enabled: bool = True
    gkp_feedforward_enabled: bool = False
    gkp_phase_multiplier: float = 1.0
    gkp_pnr_enabled: bool = True
    pnr_herald_pattern: tuple[int, ...] = (3, 3, 3)
    pnr_background_probability: float = 1e-4
    anti_classical_max_photons: int = 2
    residual_convergence_enabled: bool = True
    convergence_target_unitary: tuple[tuple[complex, ...], ...] = ()
    convergence_target_probabilities: tuple[float, ...] = ()
    calibration_measured_scattering_matrix: tuple[tuple[complex, ...], ...] = ()
    calibration_measured_scattering_weight: float = 1.0
    convergence_target_q: float = 0.0
    convergence_weights: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    convergence_tolerance: float = 1e-5
    convergence_fock_cutoff_max: int = 8
    convergence_poly_order_max: int = 5
    convergence_fit_max_iterations: int = 24
    guide_separation: float = 1.20
    coupling_gap: float = 0.28
    guide_width: float = 0.13
    waveguide_core_index: float = 2.10
    waveguide_cladding_index: float = 1.44
    waveguide_wavelength: float = 1.55
    fabrication_width_bias: float = 0.0
    fabrication_gap_bias: float = 0.0
    fabrication_coupling_scale: float = 1.0
    thermo_optic_coeff: float = 0.0
    phase_shifter_temperature_delta: float = 0.0
    phase_shifter_length: float = 1.0
    material_loss_db_per_length: float = 0.0
    sidewall_loss_db_per_length_per_width: float = 0.0
    coupler_insertion_loss_db: float = 0.0
    bend_loss_db: float = 0.0
    crossing_loss_db: float = 0.0
    crossing_count: int = 0
    begehr_robin_enabled: bool = True
    begehr_robin_loss_coupling: float = 0.0
    begehr_robin_alpha: float = 1.0
    begehr_robin_beta: float = 0.25
    begehr_poly_order: int = 3
    begehr_grid_n: int = 32
    field_nx: int = 360
    field_ny: int = 120
    selected_output_port: int = 1
    wigner_extent: float = 2.5
    wigner_n: int = 181

    def __post_init__(self) -> None:
        if not 1 <= self.num_sources <= 16:
            raise ValueError("num_sources must be between 1 and 16")
        if self.source_coupling < 0:
            raise ValueError("source_coupling must be nonnegative")
        if not 0 <= self.source_mode_index < self.num_sources:
            raise ValueError("source_mode_index must identify an array mode")
        if any(
            int(index) != index or not 0 <= int(index) < self.num_sources
            for index in self.source_mode_indices
        ):
            raise ValueError("source_mode_indices must identify array modes")
        if len(set(int(index) for index in self.source_mode_indices)) != len(
            self.source_mode_indices
        ):
            raise ValueError("source_mode_indices must not contain duplicates")
        if self.source_sampling_mode not in {
            "fixed_mode",
            "simultaneous_modes",
            "random_eigenmode",
            "random_relative_phase",
        }:
            raise ValueError("unsupported source_sampling_mode")
        if not 32 <= self.sampling_shots <= 100_000:
            raise ValueError("sampling_shots must be between 32 and 100000")
        if self.sampling_seed < 0:
            raise ValueError("sampling_seed must be nonnegative")
        if not 1 <= self.gaussian_sampling_cutoff <= 16:
            raise ValueError("gaussian_sampling_cutoff must be between 1 and 16")
        if not 32 <= self.gaussian_sampling_max_patterns <= 100_000:
            raise ValueError("gaussian_sampling_max_patterns must be between 32 and 100000")
        if not 0.0 <= self.photon_indistinguishability <= 1.0:
            raise ValueError("photon_indistinguishability must lie in [0, 1]")
        if self.photon_overlap_gram_matrix:
            gram = np.asarray(self.photon_overlap_gram_matrix, dtype=np.complex128)
            validate_distinguishability_gram(
                gram,
                _circuit_mode_count(self.circuit_kind, self.num_sources),
            )
        source_state_spec(self.source_state)
        if self.mean_photon_number < 0:
            raise ValueError("mean_photon_number must be nonnegative")
        if not 0.0 <= self.source_emission_probability <= 1.0:
            raise ValueError("source_emission_probability must lie in [0, 1]")
        if not 0.0 <= self.source_multiphoton_fraction <= 1.0:
            raise ValueError("source_multiphoton_fraction must lie in [0, 1]")
        HybridQDSourceParams(
            mean_loading=self.hybrid_qd_mean_loading,
            biexciton_binding_mev=self.hybrid_qd_biexciton_binding_mev,
            linewidth_mev=self.hybrid_qd_linewidth_mev,
            biexciton_linewidth_ratio=self.hybrid_qd_biexciton_linewidth_ratio,
            filter_width_mev=self.hybrid_qd_filter_width_mev,
            filter_offset_mev=self.hybrid_qd_filter_offset_mev,
            background_mean_per_pulse=self.hybrid_qd_background_mean,
            lifetime_ns=self.hybrid_qd_lifetime_ns,
            center_wavelength_nm=self.hybrid_qd_center_wavelength_nm,
        )
        if self.squeeze_parameter < 0:
            raise ValueError("squeeze_parameter must be nonnegative")
        if self.amplitude_squeeze_db < 0 or self.secondary_squeeze_db < 0:
            raise ValueError("amplitude squeezing in dB must be nonnegative")
        if not 0 <= self.collection_efficiency <= 1:
            raise ValueError("collection_efficiency must lie in [0, 1]")
        if not 0 <= self.detector_efficiency <= 1:
            raise ValueError("detector_efficiency must lie in [0, 1]")
        if self.circuit_kind not in {
            "ideal_matrix",
            "integrated_directional_coupler",
            "multimode_identity",
            "addressable_mesh",
        }:
            raise ValueError("unsupported circuit_kind")
        if self.mesh_phase_profile not in {"linear", "alternating", "quadratic", "common"}:
            raise ValueError("unsupported mesh_phase_profile")
        if not 0 <= self.mesh_coupler_layers <= 120:
            raise ValueError("mesh_coupler_layers must be between 0 and 120")
        if self.mesh_layout_kind not in {"clements", "reck"}:
            raise ValueError("mesh_layout_kind must be 'clements' or 'reck'")
        if self.mesh_addressing not in {"independent", "layer_shared", "global_shared"}:
            raise ValueError("unsupported mesh_addressing")
        if self.mesh_phase_limit <= 0.0 or self.mesh_phase_quantization < 0.0:
            raise ValueError("mesh phase limit must be positive and quantization nonnegative")
        if not np.isfinite(self.mesh_feedforward_gain):
            raise ValueError("mesh_feedforward_gain must be finite")
        if not np.isfinite(self.gkp_phase_multiplier):
            raise ValueError("gkp_phase_multiplier must be finite")
        if any(int(count) != count or count < 0 for count in self.pnr_herald_pattern):
            raise ValueError("pnr_herald_pattern must contain nonnegative integers")
        if self.pnr_background_probability < 0:
            raise ValueError("pnr_background_probability must be nonnegative")
        if not 1 <= self.anti_classical_max_photons <= 6:
            raise ValueError("anti_classical_max_photons must be between 1 and 6")
        output_mode_count = _circuit_mode_count(self.circuit_kind, self.num_sources)
        if len(self.convergence_target_unitary) > 0:
            target = np.asarray(self.convergence_target_unitary, dtype=np.complex128)
            if target.shape != (output_mode_count, output_mode_count):
                raise ValueError("convergence_target_unitary must match the circuit mode count")
            if not np.all(np.isfinite(target)):
                raise ValueError("convergence_target_unitary must be finite")
        if len(self.convergence_target_probabilities) > 0:
            target_probabilities = np.asarray(
                self.convergence_target_probabilities,
                dtype=float,
            )
            if target_probabilities.shape != (output_mode_count,):
                raise ValueError(
                    "convergence_target_probabilities must match the circuit mode count"
                )
            if np.any(target_probabilities < 0.0) or not np.all(
                np.isfinite(target_probabilities)
            ):
                raise ValueError("convergence target probabilities must be finite and nonnegative")
        if len(self.calibration_measured_scattering_matrix) > 0:
            measured_scattering = np.asarray(
                self.calibration_measured_scattering_matrix,
                dtype=np.complex128,
            )
            if measured_scattering.shape != (output_mode_count, output_mode_count):
                raise ValueError(
                    "calibration_measured_scattering_matrix must match the circuit mode count"
                )
            if not np.all(np.isfinite(measured_scattering)):
                raise ValueError("measured scattering data must be finite")
        if self.calibration_measured_scattering_weight < 0.0:
            raise ValueError("calibration measured-scattering weight must be nonnegative")
        if self.convergence_target_q < 0.0:
            raise ValueError("convergence_target_q must be nonnegative; zero selects an automatic target")
        if (
            len(self.convergence_weights) != 4
            or any(value < 0.0 or not np.isfinite(value) for value in self.convergence_weights)
            or sum(self.convergence_weights) <= 0.0
        ):
            raise ValueError("convergence_weights must contain four nonnegative finite values")
        if self.convergence_tolerance <= 0.0:
            raise ValueError("convergence_tolerance must be positive")
        if not 1 <= self.convergence_fock_cutoff_max <= 96:
            raise ValueError("convergence_fock_cutoff_max must be between 1 and 96")
        if not 1 <= self.convergence_poly_order_max <= 12:
            raise ValueError("convergence_poly_order_max must be between 1 and 12")
        if not 0 <= self.convergence_fit_max_iterations <= 200:
            raise ValueError("convergence_fit_max_iterations must be between 0 and 200")
        if not 0 <= self.bs1_reflectivity <= 1 or not 0 <= self.bs2_reflectivity <= 1:
            raise ValueError("beam-splitter reflectivities must lie in [0, 1]")
        if min(
            self.coupler_1_coupling,
            self.coupler_1_length,
            self.coupler_2_coupling,
            self.coupler_2_length,
            self.propagation_loss,
        ) < 0:
            raise ValueError("coupler and loss parameters must be nonnegative")
        if self.propagation_beta <= 0 or self.arm_length <= 0:
            raise ValueError("propagation_beta and arm_length must be positive")
        if abs(self.arm_length_difference) >= 2.0 * self.arm_length:
            raise ValueError("arm_length_difference leaves a nonpositive arm")
        if self.guide_separation <= 0 or self.coupling_gap <= 0 or self.guide_width <= 0:
            raise ValueError("waveguide geometry values must be positive")
        if self.coupling_gap >= self.guide_separation:
            raise ValueError("coupling_gap must be smaller than guide_separation")
        if self.waveguide_core_index <= self.waveguide_cladding_index or self.waveguide_cladding_index <= 0:
            raise ValueError("waveguide_core_index must exceed positive waveguide_cladding_index")
        if self.waveguide_wavelength <= 0:
            raise ValueError("waveguide_wavelength must be positive")
        if self.fabrication_coupling_scale < 0:
            raise ValueError("fabrication_coupling_scale must be nonnegative")
        if self.phase_shifter_length < 0:
            raise ValueError("phase_shifter_length must be nonnegative")
        if min(
            self.material_loss_db_per_length,
            self.sidewall_loss_db_per_length_per_width,
            self.coupler_insertion_loss_db,
            self.bend_loss_db,
            self.crossing_loss_db,
        ) < 0:
            raise ValueError("physical waveguide loss values must be nonnegative")
        if self.crossing_count < 0:
            raise ValueError("crossing_count must be nonnegative")
        if self.begehr_robin_loss_coupling < 0:
            raise ValueError("begehr_robin_loss_coupling must be nonnegative")
        if self.begehr_robin_beta < 0:
            raise ValueError("begehr_robin_beta must be nonnegative")
        if self.begehr_poly_order < 1:
            raise ValueError("begehr_poly_order must be positive")
        if self.begehr_grid_n < 24:
            raise ValueError("begehr_grid_n must be at least 24")
        if self.field_nx < 80 or self.field_ny < 50:
            raise ValueError("integrated circuit field grid is too coarse")
        output_port_count = _circuit_mode_count(self.circuit_kind, self.num_sources)
        if not 0 <= self.selected_output_port < output_port_count:
            raise ValueError("selected_output_port must identify an output mode")
        if self.wigner_extent <= 0 or self.wigner_n < 41:
            raise ValueError("Wigner grid must have positive extent and at least 41 samples")


@dataclass
class MachZehnderQDResult:
    params: MachZehnderQDParams
    source_eigenvalues: np.ndarray
    source_modes: np.ndarray
    source_amplitudes: np.ndarray
    collection_matrix: np.ndarray
    input_amplitudes: np.ndarray
    after_bs1: np.ndarray
    after_phase: np.ndarray
    output_amplitudes: np.ndarray
    transfer_matrix: np.ndarray
    circuit_field: ComplexField2D
    input_covariance: np.ndarray | None
    output_covariance: np.ndarray | None
    detected_output_covariance: np.ndarray | None
    detector_covariance: np.ndarray | None
    detector_amplitude: complex
    detector_mean_photons: float
    source_power: float
    collected_power: float
    output_power: float
    uncollected_power: float
    circuit_loss: float
    network_conservation_error: float
    input_photon_statistics: dict[str, object]
    output_sampling_report: dict[str, object]
    port_probabilities: np.ndarray
    phase_scan: np.ndarray
    phase_scan_port_probabilities: np.ndarray
    selected_port_visibility: float
    alpha_real: np.ndarray
    alpha_imag: np.ndarray
    wigner: np.ndarray
    wigner_min: float
    wigner_negativity: float
    source_contract: HybridQDSourceContract | None = None
    gkp_feedforward_phase: float = 0.0
    gkp_ideal_comb_spacing: float = float(np.sqrt(np.pi / 2.0))
    pnr_herald_probability: float = 0.0
    pnr_herald_weight: float = 0.0
    pnr_herald_modes: tuple[int, ...] = ()
    multimode_pnr_conditioning: dict[str, object] | None = None
    gbs_tractability: dict[str, object] | None = None
    gbs_adjacency_matrix: np.ndarray | None = None
    density_matrix_formalism: dict[str, object] | None = None
    gaussian_covariance_derivation: dict[str, object] | None = None
    gkp_codeword_herald_relation: dict[str, object] | None = None
    anti_classical_diagnostics: dict[str, object] | None = None
    addressable_mesh_report: dict[str, object] | None = None
    integrated_directional_mesh_report: dict[str, object] | None = None
    residual_convergence_study: ResidualConvergenceStudy | None = None
    external_validation_status: dict[str, object] | None = None
    model_level: str = "reduced_photonic_reference"
    physical_status: str = (
        "coupled-source supermode plus integrated directional-coupler transfer and "
        "scalar field reconstruction with bounded hafnian/torontonian Gaussian output "
        "statistics; not a full-device Maxwell simulation"
    )

    def wigner_at_phase(self, phase_offset: float = 0.0) -> np.ndarray:
        spec = source_state_spec(self.params.source_state)
        if spec.gaussian and not spec.gkp:
            covariance = _rotate_covariance(self.detector_covariance, -float(phase_offset))
            return gaussian_wigner(covariance, self.alpha_real, self.alpha_imag)
        if spec.gkp:
            relation = self.gkp_codeword_herald_relation or {}
            logical_bit = int(relation.get("codeword_bit", _gkp_codeword_bit(self.params)))
            gkp_wigner = finite_energy_gkp_wigner(
                self.alpha_real,
                self.alpha_imag,
                logical_bit=logical_bit,
                squeeze_db=self.params.amplitude_squeeze_db,
                phase_offset=phase_offset + self.gkp_feedforward_phase,
            )
            if self.detector_covariance is None:
                return gkp_wigner
            background = gaussian_wigner(
                _rotate_covariance(self.detector_covariance, -float(phase_offset)),
                self.alpha_real,
                self.alpha_imag,
            )
            return self.pnr_herald_weight * gkp_wigner + (1.0 - self.pnr_herald_weight) * background
        amplitude = self.detector_amplitude * np.exp(-1j * float(phase_offset))
        if spec.single_excitation and self.input_photon_statistics:
            return fock_mixture_wigner(
                self.input_photon_statistics.get("detector_probabilities", (1.0, 0.0, 0.0)),
                self.alpha_real,
                self.alpha_imag,
            )
        return output_wigner(
            self.params.source_state,
            amplitude,
            self.detector_mean_photons,
            self.alpha_real,
            self.alpha_imag,
        )


def beam_splitter_matrix(reflectivity: float) -> np.ndarray:
    """Return a reciprocal, lossless two-port beam-splitter matrix."""

    reflectivity = float(reflectivity)
    if not 0.0 <= reflectivity <= 1.0:
        raise ValueError("reflectivity must lie in [0, 1]")
    transmission = 1.0 - reflectivity
    return np.array(
        [
            [np.sqrt(transmission), 1j * np.sqrt(reflectivity)],
            [1j * np.sqrt(reflectivity), np.sqrt(transmission)],
        ],
        dtype=np.complex128,
    )


def _addressable_program(
    params: MachZehnderQDParams,
    *,
    phase_scale: float | None = None,
) -> AddressableMeshProgram:
    return create_addressable_mesh_program(
        params.num_sources,
        layer_count=params.mesh_coupler_layers,
        addressing=params.mesh_addressing,
        phase_scale=params.arm_phase if phase_scale is None else float(phase_scale),
        phase_profile=params.mesh_phase_profile,
        mixing_angles=params.mesh_mixing_angles,
        cell_phases=params.mesh_cell_phases,
        output_phases=params.mesh_output_phases,
        phase_limit=params.mesh_phase_limit,
        phase_quantization=params.mesh_phase_quantization,
        layout_kind=params.mesh_layout_kind,
    )


def _addressable_physical_program(
    params: MachZehnderQDParams,
    program: AddressableMeshProgram | None = None,
    *,
    boundary_enabled: bool | None = None,
) -> AddressableMeshPhysicalProgram:
    ideal_program = _addressable_program(params) if program is None else program
    robin_enabled = (
        params.begehr_robin_enabled
        if boundary_enabled is None
        else bool(boundary_enabled)
    )
    return build_addressable_mesh_physical_program(
        ideal_program,
        coupler_coupling=0.5
        * (params.coupler_1_coupling + params.coupler_2_coupling),
        propagation_beta=params.propagation_beta,
        arm_length=params.arm_length,
        phase_shifter_length=params.phase_shifter_length,
        propagation_loss=params.propagation_loss,
        guide_width=params.guide_width,
        coupling_gap=params.coupling_gap,
        n_core=params.waveguide_core_index,
        n_cladding=params.waveguide_cladding_index,
        wavelength=params.waveguide_wavelength,
        fabrication_width_bias=params.fabrication_width_bias,
        fabrication_gap_bias=params.fabrication_gap_bias,
        fabrication_coupling_scale=params.fabrication_coupling_scale,
        thermo_optic_coeff=params.thermo_optic_coeff,
        phase_shifter_temperature_delta=params.phase_shifter_temperature_delta,
        material_loss_db_per_length=params.material_loss_db_per_length,
        sidewall_loss_db_per_length_per_width=params.sidewall_loss_db_per_length_per_width,
        coupler_insertion_loss_db=params.coupler_insertion_loss_db,
        bend_loss_db=params.bend_loss_db,
        crossing_loss_db=params.crossing_loss_db,
        crossing_count=params.crossing_count,
        begehr_robin_enabled=robin_enabled,
        begehr_robin_loss_coupling=(
            params.begehr_robin_loss_coupling if robin_enabled else 0.0
        ),
        begehr_robin_alpha=params.begehr_robin_alpha,
        begehr_robin_beta=params.begehr_robin_beta,
        begehr_poly_order=params.begehr_poly_order,
        begehr_grid_n=params.begehr_grid_n,
    )


def _integrated_directional_physical_program(
    params: MachZehnderQDParams,
    *,
    boundary_enabled: bool | None = None,
) -> IntegratedDirectionalMeshPhysicalProgram:
    """Build the calibrated N-rail directional-coupler lattice."""

    program = create_integrated_directional_mesh_program(
        _circuit_mode_count(params.circuit_kind, params.num_sources),
        layer_count=params.mesh_coupler_layers,
        coupler_1_coupling=params.coupler_1_coupling,
        coupler_1_length=params.coupler_1_length,
        coupler_2_coupling=params.coupler_2_coupling,
        coupler_2_length=params.coupler_2_length,
        arm_phase=params.arm_phase,
        phase_profile=params.mesh_phase_profile,
    )
    robin_enabled = (
        params.begehr_robin_enabled
        if boundary_enabled is None
        else bool(boundary_enabled)
    )
    return build_integrated_directional_mesh_physical_program(
        program,
        propagation_beta=params.propagation_beta,
        arm_length=params.arm_length,
        arm_length_difference=params.arm_length_difference,
        propagation_loss=params.propagation_loss,
        phase_shifter_length=params.phase_shifter_length,
        guide_width=params.guide_width,
        coupling_gap=params.coupling_gap,
        n_core=params.waveguide_core_index,
        n_cladding=params.waveguide_cladding_index,
        wavelength=params.waveguide_wavelength,
        fabrication_width_bias=params.fabrication_width_bias,
        fabrication_gap_bias=params.fabrication_gap_bias,
        fabrication_coupling_scale=params.fabrication_coupling_scale,
        thermo_optic_coeff=params.thermo_optic_coeff,
        phase_shifter_temperature_delta=params.phase_shifter_temperature_delta,
        material_loss_db_per_length=params.material_loss_db_per_length,
        sidewall_loss_db_per_length_per_width=params.sidewall_loss_db_per_length_per_width,
        coupler_insertion_loss_db=params.coupler_insertion_loss_db,
        bend_loss_db=params.bend_loss_db,
        crossing_loss_db=params.crossing_loss_db,
        crossing_count=params.crossing_count,
        begehr_robin_enabled=robin_enabled,
        begehr_robin_loss_coupling=(
            params.begehr_robin_loss_coupling if robin_enabled else 0.0
        ),
        begehr_robin_alpha=params.begehr_robin_alpha,
        begehr_robin_beta=params.begehr_robin_beta,
        begehr_poly_order=params.begehr_poly_order,
        begehr_grid_n=params.begehr_grid_n,
    )
def _mzi_network_matrices(
    params: MachZehnderQDParams,
    *,
    boundary_enabled: bool | None = None,
    addressable_physical_program: AddressableMeshPhysicalProgram | None = None,
    integrated_physical_program: IntegratedDirectionalMeshPhysicalProgram | None = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    float,
    float,
    float,
]:
    """Build the circuit matrices without source propagation."""

    if params.circuit_kind == "addressable_mesh":
        physical_program = (
            _addressable_physical_program(
                params,
                boundary_enabled=boundary_enabled,
            )
            if addressable_physical_program is None
            else addressable_physical_program
        )
        transfer, bs1, bs2, phase_matrix = physical_program.stage_matrices()
        return (
            transfer,
            bs1,
            bs2,
            phase_matrix,
            params.coupler_1_coupling,
            params.coupler_1_length,
            params.coupler_2_coupling,
            params.coupler_2_length,
        )

    if params.circuit_kind == "multimode_identity":
        layer_count = _multimode_coupler_layer_count(params)
        split_index = max(1, layer_count // 2)
        bs1 = _multimode_coupler_stack(
            params.num_sources,
            start_layer=0,
            stop_layer=split_index,
        )
        bs2 = _multimode_coupler_stack(
            params.num_sources,
            start_layer=split_index,
            stop_layer=layer_count,
        )
        phase_matrix = _multimode_phase_matrix(
            params.num_sources,
            params.arm_phase,
            params.mesh_phase_profile,
        )
        transfer = bs2 @ phase_matrix @ bs1
        return (
            transfer,
            bs1,
            bs2,
            phase_matrix,
            params.coupler_1_coupling,
            params.coupler_1_length,
            params.coupler_2_coupling,
            params.coupler_2_length,
        )

    if params.circuit_kind == "integrated_directional_coupler":
        physical_program = (
            _integrated_directional_physical_program(
                params,
                boundary_enabled=boundary_enabled,
            )
            if integrated_physical_program is None
            else integrated_physical_program
        )
        transfer, bs1, bs2, phase_matrix = physical_program.stage_matrices()
        return (
            transfer,
            bs1,
            bs2,
            phase_matrix,
            params.coupler_1_coupling,
            params.coupler_1_length,
            params.coupler_2_coupling,
            params.coupler_2_length,
        )

    bs1 = beam_splitter_matrix(params.bs1_reflectivity)
    bs2 = beam_splitter_matrix(params.bs2_reflectivity)
    phase_matrix = np.diag([np.exp(1j * params.arm_phase), 1.0]).astype(
        np.complex128
    )
    transfer = bs2 @ phase_matrix @ bs1
    return (
        transfer,
        bs1,
        bs2,
        phase_matrix,
        float(np.arcsin(np.sqrt(params.bs1_reflectivity))),
        1.0,
        float(np.arcsin(np.sqrt(params.bs2_reflectivity))),
        1.0,
    )


def _closed_loop_physical_snapshot(
    params: MachZehnderQDParams,
    input_amplitudes: np.ndarray,
    feedforward_matrix: np.ndarray,
) -> dict[str, object]:
    """Rebuild transfer, Maxwell field, material, scattering, and Robin data."""

    if params.circuit_kind == "addressable_mesh":
        program = _addressable_program(params)
        physical_program = _addressable_physical_program(
            params,
            program,
            boundary_enabled=True,
        )
        transfer = _mzi_network_matrices(
            params,
            addressable_physical_program=physical_program,
        )[0]
        field = reconstruct_addressable_mesh_field(
            input_amplitudes=input_amplitudes,
            physical_program=physical_program,
            propagation_beta=params.propagation_beta,
            guide_separation=params.guide_separation,
            guide_width=params.guide_width,
            grid_nx=params.field_nx,
            grid_ny=params.field_ny,
        )
        settings = tuple(field.metadata.get("addressable_cell_reports", ()))
        material = dict(settings[0].get("material", {})) if settings else {}
        geometry = dict(settings[0].get("geometry", {})) if settings else {}
        scattering = {
            "kind": "measured_per_cell_scattering_comparison",
            "cell_matrices": tuple(
                np.asarray(row.get("physical_scattering_matrix"), dtype=np.complex128)
                for row in settings
                if row.get("physical_scattering_matrix") is not None
            ),
        }
    elif params.circuit_kind == "integrated_directional_coupler":
        physical_program = _integrated_directional_physical_program(
            params,
            boundary_enabled=True,
        )
        transfer = physical_program.transfer_matrix()
        field = reconstruct_addressable_mesh_field(
            input_amplitudes=input_amplitudes,
            physical_program=physical_program,
            propagation_beta=params.propagation_beta,
            guide_separation=params.guide_separation,
            guide_width=params.guide_width,
            grid_nx=params.field_nx,
            grid_ny=params.field_ny,
        )
        settings = tuple(
            field.metadata.get("integrated_directional_coupler_reports", ())
        )
        material = dict(settings[0].get("material", {})) if settings else {}
        geometry = dict(settings[0].get("geometry", {})) if settings else {}
        scattering = {
            "kind": "integrated_directional_coupler_mesh_scattering",
            "cell_matrices": tuple(
                np.asarray(row.get("physical_scattering_matrix"), dtype=np.complex128)
                for row in settings
                if row.get("physical_scattering_matrix") is not None
            ),
        }
    else:
        transfer = _mzi_network_matrices(params, boundary_enabled=False)[0]
        return {"transfer_matrix": feedforward_matrix @ transfer}

    maxwell = dict(field.metadata.get("vector_maxwell_report", {}))
    q_report = dict(field.metadata.get("begehr_robin_q_report", {}))
    return {
        "transfer_matrix": feedforward_matrix @ transfer,
        "maxwell_report": maxwell,
        "q_report": q_report,
        "polyrobin_context": dict(q_report.get("polyrobin_context", {})),
        "polyrobin_coefficients": dict(
            q_report.get("piecewise_polyrobin_report", {})
        ),
        "material_response": material,
        "scattering_report": scattering,
        "geometry": geometry,
    }


def _binomial_thin_distribution(
    probabilities: tuple[float, ...] | list[float] | np.ndarray,
    efficiency: float,
) -> tuple[float, ...]:
    """Apply independent photon survival to a finite number distribution."""

    source = np.clip(np.asarray(probabilities, dtype=float), 0.0, None)
    source /= float(np.sum(source)) + 1e-15
    efficiency = float(np.clip(efficiency, 0.0, 1.0))
    output = np.zeros_like(source)
    for photon_number, probability in enumerate(source):
        for survivors in range(photon_number + 1):
            output[survivors] += (
                probability
                * math.comb(photon_number, survivors)
                * efficiency**survivors
                * (1.0 - efficiency) ** (photon_number - survivors)
            )
    output /= float(np.sum(output)) + 1e-15
    return tuple(float(value) for value in output)


def _photon_number_moments(
    probabilities: tuple[float, ...] | list[float] | np.ndarray,
) -> dict[str, float]:
    values = np.clip(np.asarray(probabilities, dtype=float), 0.0, None)
    values /= float(np.sum(values)) + 1e-15
    numbers = np.arange(values.size, dtype=float)
    mean = float(np.sum(numbers * values))
    factorial_second = float(np.sum(numbers * (numbers - 1.0) * values))
    return {
        "mean_photons": mean,
        "factorial_second_moment": factorial_second,
        "g2_zero": factorial_second / mean**2 if mean > 1e-15 else 0.0,
        "vacuum_probability": float(values[0]) if values.size else 1.0,
        "single_photon_probability": float(values[1]) if values.size > 1 else 0.0,
        "multiphoton_probability": float(np.sum(values[2:])),
    }


def _input_photon_number_statistics(
    params: MachZehnderQDParams,
    source_spec: SourceStateSpec,
    effective_collection: float,
    hybrid_contract: HybridQDSourceContract | None = None,
) -> dict[str, object]:
    if not source_spec.single_excitation:
        return {
            "model": "native_source_number_statistics",
            "applicable": False,
            "interpretation": (
                "P0/P1/P2 impurity controls apply to the coherent single-photon source."
            ),
        }

    if source_spec.hybrid_qd:
        if hybrid_contract is None:
            raise ValueError("hybrid QD source requires an MZI source contract")
        source_probabilities = hybrid_contract.source_probabilities
    else:
        emission = float(params.source_emission_probability)
        multiphoton_fraction = float(params.source_multiphoton_fraction)
        source_probabilities = (
            1.0 - emission,
            emission * (1.0 - multiphoton_fraction),
            emission * multiphoton_fraction,
        )
    input_probabilities = _binomial_thin_distribution(
        source_probabilities,
        effective_collection,
    )
    source_moments = _photon_number_moments(source_probabilities)
    input_moments = _photon_number_moments(input_probabilities)
    return {
        "model": (
            "hybrid_qd_moment_matched_source_with_binomial_collection"
            if source_spec.hybrid_qd
            else "vacuum_single_two_photon_mixture_with_binomial_collection"
        ),
        "applicable": True,
        "basis": "|0>, |1_psi>, |2_psi>",
        "source_probabilities": source_probabilities,
        "mzi_input_probabilities": input_probabilities,
        "source_mean_photons": source_moments["mean_photons"],
        "mzi_input_mean_photons": input_moments["mean_photons"],
        "source_g2_zero": source_moments["g2_zero"],
        "mzi_input_g2_zero": input_moments["g2_zero"],
        "effective_collection": float(effective_collection),
        "source_statistics": source_moments,
        "mzi_input_statistics": input_moments,
        "equation": (
            "P_in(k)=sum_n P_src(n) C(n,k) eta_col^k "
            "(1-eta_col)^(n-k)"
        ),
        "source_contract_id": (
            hybrid_contract.model_id if hybrid_contract is not None else None
        ),
        "source_contract_mzi_ready": (
            hybrid_contract.mzi_ready if hybrid_contract is not None else None
        ),
    }


def _squeezed_vacuum_pmf(squeeze_r: float, cutoff: int = 32) -> np.ndarray:
    """Exact single-mode squeezed-vacuum number distribution on even support."""

    squeeze_r = max(float(squeeze_r), 0.0)
    probabilities = np.zeros(max(2, int(cutoff) + 1), dtype=float)
    tanh_r = math.tanh(squeeze_r)
    cosh_r = math.cosh(squeeze_r)
    for pairs in range((probabilities.size - 1) // 2 + 1):
        photons = 2 * pairs
        log_coefficient = (
            math.lgamma(2 * pairs + 1)
            - 2.0 * pairs * math.log(2.0)
            - 2.0 * math.lgamma(pairs + 1)
        )
        probabilities[photons] = (
            math.exp(log_coefficient) * tanh_r ** (2 * pairs) / cosh_r
        )
    probabilities /= float(np.sum(probabilities)) + 1e-15
    return probabilities


def _source_number_pmf(
    params: MachZehnderQDParams,
    source_spec: SourceStateSpec,
    input_photon_statistics: dict[str, object],
) -> tuple[np.ndarray, str]:
    """Return the emitted PNR distribution used by the shot sampler."""

    if source_spec.single_excitation:
        return (
            np.asarray(input_photon_statistics["source_probabilities"], dtype=float),
            "exact vacuum/single/two-photon source mixture",
        )
    if source_spec.coherent:
        mean = max(float(params.mean_photon_number), 0.0)
        cutoff = max(12, int(np.ceil(mean + 9.0 * np.sqrt(mean + 1.0))))
        probabilities = np.array(
            [math.exp(-mean) * mean**n / math.factorial(n) for n in range(cutoff + 1)],
            dtype=float,
        )
        probabilities[-1] += max(0.0, 1.0 - float(np.sum(probabilities)))
        return probabilities / (float(np.sum(probabilities)) + 1e-15), "exact coherent Poisson PNR"
    if source_spec.value == "squeezed_gaussian":
        return _squeezed_vacuum_pmf(params.squeeze_parameter), "exact even squeezed-vacuum PNR"
    if source_spec.array_squeezed:
        total = np.array([1.0], dtype=float)
        for squeeze_r in _source_squeeze_profile(params):
            total = np.convolve(total, _squeezed_vacuum_pmf(float(squeeze_r), cutoff=20))[:49]
        total /= float(np.sum(total)) + 1e-15
        fidelity = (
            "exact independent source total-number convolution; output correlations "
            "are evaluated by the multimode hafnian covariance sampler"
        )
        return total, fidelity
    return np.array([1.0], dtype=float), "vacuum fallback"


def _output_sampling_report(
    params: MachZehnderQDParams,
    source_spec: SourceStateSpec,
    source_modes: np.ndarray,
    collection: np.ndarray,
    transfer: np.ndarray,
    input_photon_statistics: dict[str, object],
    addressable_program: AddressableMeshProgram | AddressableMeshPhysicalProgram | None = None,
    input_covariance: np.ndarray | None = None,
) -> dict[str, object]:
    """Generate reproducible source-randomized, phase-aware PNR output shots."""

    if source_spec.gaussian and input_covariance is not None:
        return _gaussian_output_sampling_report(
            params,
            source_modes,
            transfer,
            input_covariance,
            addressable_program,
        )

    rng = np.random.default_rng(int(params.sampling_seed))
    shots = int(params.sampling_shots)
    mode_count = int(transfer.shape[0])
    photon_pmf, number_model = _source_number_pmf(
        params,
        source_spec,
        input_photon_statistics,
    )
    photon_support = np.arange(photon_pmf.size, dtype=int)
    sampled_modes = np.zeros(params.num_sources, dtype=int)
    sampled_mode_sequence = np.zeros(shots, dtype=np.int16)
    occupation_counts: dict[tuple[int, ...], int] = {}
    port_counts = np.zeros((shots, mode_count), dtype=np.int16)
    conditional_means = np.zeros((shots, mode_count), dtype=float)
    source_mean = float(np.dot(photon_support, photon_pmf))
    fixed_phase = np.exp(1j * params.source_phase_step * np.arange(params.num_sources))
    active_mode_indices = _active_source_mode_indices(params)
    feedback_phases = np.zeros(shots, dtype=float)
    feedback_phase = 0.0
    branch_unitarity_residual = 0.0
    branch_passivity_residual = 0.0

    for shot in range(shots):
        if params.source_sampling_mode == "simultaneous_modes":
            mode_index = int(active_mode_indices[0])
            source_shape = _simultaneous_source_shape(
                params,
                source_modes,
                active_mode_indices,
            )
            sampled_modes[list(active_mode_indices)] += 1
        elif params.source_sampling_mode == "random_eigenmode":
            mode_index = int(rng.integers(0, params.num_sources))
            source_shape = source_modes[:, mode_index].astype(np.complex128) * fixed_phase
            sampled_modes[mode_index] += 1
        elif params.source_sampling_mode == "random_relative_phase":
            mode_index = int(params.source_mode_index)
            phases = rng.uniform(-np.pi, np.pi, params.num_sources)
            source_shape = np.abs(source_modes[:, mode_index]) * np.exp(1j * phases)
            sampled_modes[mode_index] += 1
        else:
            mode_index = int(params.source_mode_index)
            source_shape = source_modes[:, mode_index].astype(np.complex128) * fixed_phase
            sampled_modes[mode_index] += 1
        sampled_mode_sequence[shot] = mode_index
        source_shape /= float(np.linalg.norm(source_shape)) + 1e-15

        shot_transfer = transfer
        if addressable_program is not None:
            feedback_phases[shot] = feedback_phase
            shot_transfer = addressable_program.transfer_matrix(feedback_phase)
            branch_unitarity_residual = max(
                branch_unitarity_residual,
                float(
                    np.linalg.norm(
                        shot_transfer.conj().T @ shot_transfer - np.eye(mode_count),
                        ord="fro",
                    )
                ),
            )
            largest_singular = float(np.linalg.svd(shot_transfer, compute_uv=False)[0])
            branch_passivity_residual = max(
                branch_passivity_residual,
                max(0.0, largest_singular - 1.0),
            )
        detected_amplitudes = (
            np.sqrt(params.detector_efficiency)
            * shot_transfer
            @ (collection @ source_shape)
        )
        detector_probabilities = np.clip(np.abs(detected_amplitudes) ** 2, 0.0, 1.0)
        detected_total = float(np.sum(detector_probabilities))
        if detected_total > 1.0:
            detector_probabilities /= detected_total
            detected_total = 1.0
        conditional_means[shot] = source_mean * detector_probabilities

        emitted_photons = int(rng.choice(photon_support, p=photon_pmf))
        outcomes = np.append(detector_probabilities, max(0.0, 1.0 - detected_total))
        outcomes /= float(np.sum(outcomes)) + 1e-15
        sampled = rng.multinomial(emitted_photons, outcomes)
        occupation = tuple(int(value) for value in sampled[:mode_count])
        occupation_counts[occupation] = occupation_counts.get(occupation, 0) + 1
        port_counts[shot] = sampled[:mode_count]
        if addressable_program is not None and params.mesh_feedforward_enabled:
            selected_count = float(sampled[min(params.selected_output_port, mode_count - 1)])
            other_mean = float(
                (np.sum(sampled[:mode_count]) - selected_count) / max(mode_count - 1, 1)
            )
            syndrome = selected_count - other_mean
            feedback_phase = float(
                np.clip(
                    params.mesh_feedforward_gain * syndrome,
                    -params.mesh_phase_limit,
                    params.mesh_phase_limit,
                )
            )

    empirical_mean = np.mean(port_counts, axis=0)
    sample_variance = np.var(port_counts, axis=0, ddof=1) if shots > 1 else np.zeros(mode_count)
    standard_error = np.sqrt(sample_variance / max(shots, 1))
    expected_mean = np.mean(conditional_means, axis=0)
    z_score = np.divide(
        empirical_mean - expected_mean,
        standard_error,
        out=np.zeros_like(empirical_mean),
        where=standard_error > 1e-15,
    )
    sorted_outcomes = sorted(
        occupation_counts.items(),
        key=lambda item: (-item[1], item[0]),
    )
    return {
        "sampling_mode": params.source_sampling_mode,
        "shots": shots,
        "seed": int(params.sampling_seed),
        "photon_number_model": number_model,
        "phase_treatment": (
            "complex source amplitudes propagate through U before Born probabilities; "
            "PNR sampling occurs only at the detector"
        ),
        "occupation_counts": dict(sorted_outcomes),
        "occupation_probabilities": {
            occupation: count / shots for occupation, count in sorted_outcomes
        },
        "port_mean_counts": empirical_mean,
        "expected_port_mean_counts": expected_mean,
        "port_standard_errors": standard_error,
        "port_confidence_95": 1.96 * standard_error,
        "port_clt_z_scores": z_score,
        "sampled_mode_counts": sampled_modes,
        "shot_source_modes": sampled_mode_sequence,
        "active_source_mode_indices": active_mode_indices,
        "active_source_modes_one_based": tuple(index + 1 for index in active_mode_indices),
        "mode_occupation_kind": (
            "simultaneous coherent participation"
            if params.source_sampling_mode == "simultaneous_modes"
            else "one representative mode per shot"
        ),
        "shot_occupations": port_counts,
        "source_mean_photons": source_mean,
        "feedforward_enabled": bool(
            addressable_program is not None and params.mesh_feedforward_enabled
        ),
        "feedforward_gain": float(params.mesh_feedforward_gain),
        "feedback_phase_sequence": feedback_phases,
        "feedback_phase_mean": float(np.mean(feedback_phases)),
        "feedback_phase_std": float(np.std(feedback_phases)),
        "branch_unitarity_residual": branch_unitarity_residual,
        "branch_passivity_residual": branch_passivity_residual,
        "branch_transfer_kind": (
            "lossless unitary"
            if branch_unitarity_residual <= 1e-10
            else "passive physical contraction"
        ),
        "feedforward_ready_record": (
            "per-shot output occupations and source-mode indices are retained; seeded "
            "relative phases are reproducible with the calibrated configuration"
        ),
    }


def _gaussian_output_sampling_report(
    params: MachZehnderQDParams,
    source_modes: np.ndarray,
    transfer: np.ndarray,
    input_covariance: np.ndarray,
    addressable_program: AddressableMeshProgram | AddressableMeshPhysicalProgram | None,
) -> dict[str, object]:
    """Draw cutoff-bounded exact Gaussian PNR shots from hafnian probabilities."""

    rng = np.random.default_rng(int(params.sampling_seed))
    shots = int(params.sampling_shots)
    mode_count = int(transfer.shape[0])
    sampled_modes = np.zeros(params.num_sources, dtype=int)
    sampled_mode_sequence = np.zeros(shots, dtype=np.int16)
    occupation_counts: dict[tuple[int, ...], int] = {}
    port_counts = np.full((shots, mode_count), -1, dtype=np.int16)
    conditional_means = np.full((shots, mode_count), np.nan, dtype=float)
    captured_mask = np.zeros(shots, dtype=bool)
    captured_probability_sequence = np.zeros(shots, dtype=float)
    feedback_phases = np.zeros(shots, dtype=float)
    feedback_phase = 0.0
    branch_unitarity_residual = 0.0
    branch_passivity_residual = 0.0
    probability_cache: dict[
        float,
        tuple[dict[str, object], list[tuple[int, ...] | None], np.ndarray],
    ] = {}
    active_mode_indices = _active_source_mode_indices(params)

    def distribution_for(
        cache_key: float,
        shot_transfer: np.ndarray,
    ) -> tuple[dict[str, object], list[tuple[int, ...] | None], np.ndarray]:
        cached = probability_cache.get(cache_key)
        if cached is not None:
            return cached
        shot_covariance = _passive_gaussian_channel(input_covariance, shot_transfer)
        detected_covariance = gaussian_detector_channel(
            shot_covariance,
            params.detector_efficiency,
            params.photon_indistinguishability,
            gram_matrix=(
                np.asarray(params.photon_overlap_gram_matrix, dtype=np.complex128)
                if params.photon_overlap_gram_matrix
                else None
            ),
        )
        exact = gaussian_probability_report(
            detected_covariance,
            params.gaussian_sampling_cutoff,
            max_pnr_patterns=params.gaussian_sampling_max_patterns,
        )
        probabilities = exact["pnr_probabilities"]
        support = list(probabilities)
        weights = np.asarray([probabilities[item] for item in support], dtype=float)
        support.append(None)
        weights = np.append(weights, float(exact["pnr_omitted_probability"]))
        weights /= float(np.sum(weights)) + 1e-15
        cached = (exact, support, weights)
        probability_cache[cache_key] = cached
        return cached

    representative_exact: dict[str, object] | None = None
    for shot in range(shots):
        if params.source_sampling_mode == "simultaneous_modes":
            mode_index = int(active_mode_indices[0])
            sampled_modes[list(active_mode_indices)] += 1
        elif params.source_sampling_mode == "random_eigenmode":
            mode_index = int(rng.integers(0, params.num_sources))
            sampled_modes[mode_index] += 1
        else:
            mode_index = int(params.source_mode_index)
            if params.source_sampling_mode == "random_relative_phase":
                rng.uniform(-np.pi, np.pi, params.num_sources)
            sampled_modes[mode_index] += 1
        sampled_mode_sequence[shot] = mode_index

        shot_transfer = transfer
        if addressable_program is not None:
            feedback_phases[shot] = feedback_phase
            shot_transfer = addressable_program.transfer_matrix(feedback_phase)
            branch_unitarity_residual = max(
                branch_unitarity_residual,
                float(
                    np.linalg.norm(
                        shot_transfer.conj().T @ shot_transfer - np.eye(mode_count),
                        ord="fro",
                    )
                ),
            )
            largest_singular = float(np.linalg.svd(shot_transfer, compute_uv=False)[0])
            branch_passivity_residual = max(
                branch_passivity_residual,
                max(0.0, largest_singular - 1.0),
            )
        cache_key = float(np.round(feedback_phase, 12)) if addressable_program else 0.0
        exact, support, weights = distribution_for(cache_key, shot_transfer)
        captured_probability_sequence[shot] = float(exact["pnr_captured_probability"])
        if representative_exact is None:
            representative_exact = exact
        sampled_index = int(rng.choice(len(support), p=weights))
        occupation = support[sampled_index]
        if occupation is None:
            continue
        captured_mask[shot] = True
        occupation_counts[occupation] = occupation_counts.get(occupation, 0) + 1
        port_counts[shot] = occupation
        conditional_means[shot] = np.asarray(
            exact["pnr_conditional_means"],
            dtype=float,
        )

        if addressable_program is not None and params.mesh_feedforward_enabled:
            selected_count = float(occupation[min(params.selected_output_port, mode_count - 1)])
            other_mean = float(
                (sum(occupation) - selected_count) / max(mode_count - 1, 1)
            )
            syndrome = selected_count - other_mean
            feedback_phase = float(
                np.clip(
                    params.mesh_feedforward_gain * syndrome,
                    -params.mesh_phase_limit,
                    params.mesh_phase_limit,
                )
            )

    if representative_exact is None:
        representative_exact, _, _ = distribution_for(0.0, transfer)
    captured_shots = int(np.count_nonzero(captured_mask))
    omitted_shots = shots - captured_shots
    captured_port_counts = port_counts[captured_mask]
    empirical_mean = (
        np.mean(captured_port_counts, axis=0)
        if captured_shots
        else np.zeros(mode_count, dtype=float)
    )
    sample_variance = (
        np.var(captured_port_counts, axis=0, ddof=1)
        if captured_shots > 1
        else np.zeros(mode_count)
    )
    standard_error = np.sqrt(sample_variance / max(captured_shots, 1))
    expected_mean = (
        np.nanmean(conditional_means, axis=0)
        if captured_shots
        else np.zeros(mode_count, dtype=float)
    )
    z_score = np.divide(
        empirical_mean - expected_mean,
        standard_error,
        out=np.zeros_like(empirical_mean),
        where=standard_error > 1e-15,
    )
    sorted_outcomes = sorted(
        occupation_counts.items(),
        key=lambda item: (-item[1], item[0]),
    )
    threshold_probabilities = representative_exact.get("threshold_probabilities", {})
    sorted_threshold = dict(
        sorted(
            threshold_probabilities.items(),
            key=lambda item: (-item[1], item[0]),
        )
    )
    source_mean = float(np.sum(_gaussian_mode_photons(input_covariance)))
    effective_cutoff = int(representative_exact["effective_total_cutoff"])
    return {
        "sampling_mode": params.source_sampling_mode,
        "shots": shots,
        "seed": int(params.sampling_seed),
        "photon_number_model": (
            "exact multimode zero-mean Gaussian PNR probabilities via repeated hafnians "
            f"through total cutoff {effective_cutoff}"
        ),
        "phase_treatment": (
            "the complete covariance propagates through the complex MZI transfer; "
            "PNR and threshold probabilities are evaluated only after detector channels"
        ),
        "occupation_counts": dict(sorted_outcomes),
        "occupation_probabilities": {
            occupation: count / shots for occupation, count in sorted_outcomes
        },
        "occupation_conditional_probabilities": {
            occupation: count / captured_shots
            for occupation, count in sorted_outcomes
        } if captured_shots else {},
        "captured_shots": captured_shots,
        "omitted_outcome_count": omitted_shots,
        "empirical_captured_probability": captured_shots / max(shots, 1),
        "empirical_omitted_probability": omitted_shots / max(shots, 1),
        "exact_pnr_probabilities": representative_exact["pnr_probabilities"],
        "exact_pnr_conditional_probabilities": representative_exact[
            "pnr_conditional_probabilities"
        ],
        "pnr_captured_probability": float(np.mean(captured_probability_sequence)),
        "pnr_omitted_probability": float(
            1.0 - np.mean(captured_probability_sequence)
        ),
        "representative_pnr_captured_probability": representative_exact[
            "pnr_captured_probability"
        ],
        "representative_pnr_omitted_probability": representative_exact[
            "pnr_omitted_probability"
        ],
        "pnr_captured_probability_sequence": captured_probability_sequence,
        "pnr_effective_total_cutoff": effective_cutoff,
        "pnr_requested_total_cutoff": int(params.gaussian_sampling_cutoff),
        "pnr_pattern_count": representative_exact["pnr_pattern_count"],
        "pnr_normalization": representative_exact["pnr_normalization"],
        "pnr_probability_scope": representative_exact["pnr_probability_scope"],
        "pnr_conditional_scope": representative_exact["pnr_conditional_scope"],
        "threshold_probabilities": sorted_threshold,
        "threshold_status": representative_exact["threshold_status"],
        "threshold_exact": representative_exact["threshold_exact"],
        "threshold_probability_scope": representative_exact[
            "threshold_probability_scope"
        ],
        "threshold_probability_sum": representative_exact["threshold_probability_sum"],
        "threshold_captured_lower_bound": representative_exact[
            "threshold_captured_lower_bound"
        ],
        "threshold_unresolved_probability_upper_bound": representative_exact[
            "threshold_unresolved_probability_upper_bound"
        ],
        "threshold_normalization_error": representative_exact[
            "threshold_normalization_error"
        ],
        "gaussian_probability_backend": representative_exact["backend"],
        "port_mean_counts": empirical_mean,
        "expected_port_mean_counts": expected_mean,
        "port_standard_errors": standard_error,
        "port_confidence_95": 1.96 * standard_error,
        "port_clt_z_scores": z_score,
        "sampled_mode_counts": sampled_modes,
        "shot_source_modes": sampled_mode_sequence,
        "active_source_mode_indices": active_mode_indices,
        "active_source_modes_one_based": tuple(index + 1 for index in active_mode_indices),
        "mode_occupation_kind": (
            "simultaneous independent Gaussian supermodes"
            if params.source_sampling_mode == "simultaneous_modes"
            else "Gaussian covariance with representative source-mode record"
        ),
        "shot_occupations": port_counts,
        "shot_captured_mask": captured_mask,
        "shot_occupation_sentinel": "-1 in every port means omitted above effective cutoff",
        "sampling_probability_scope": (
            "absolute PNR law plus an explicit omitted-above-cutoff outcome; captured "
            "occupations are not forced to sum to the requested shot count"
        ),
        "source_mean_photons": source_mean,
        "feedforward_enabled": bool(
            addressable_program is not None and params.mesh_feedforward_enabled
        ),
        "feedforward_gain": float(params.mesh_feedforward_gain),
        "feedback_phase_sequence": feedback_phases,
        "feedback_phase_mean": float(np.mean(feedback_phases)),
        "feedback_phase_std": float(np.std(feedback_phases)),
        "feedback_probability_branches": len(probability_cache),
        "branch_unitarity_residual": branch_unitarity_residual,
        "branch_passivity_residual": branch_passivity_residual,
        "branch_transfer_kind": (
            "lossless unitary"
            if branch_unitarity_residual <= 1e-10
            else "passive physical contraction"
        ),
        "loss_channel": {
            "physical_transfer_loss": "included before covariance detection",
            "detector_efficiency": float(params.detector_efficiency),
            "vacuum_environment_variance": 0.25,
        },
        "distinguishability_channel": {
            "model": (
                "measured spectral/temporal Gram attenuation"
                if params.photon_overlap_gram_matrix
                else "scalar Gaussian inter-mode correlation attenuation"
            ),
            "photon_indistinguishability": float(params.photon_indistinguishability),
            "gram_matrix_supplied": bool(params.photon_overlap_gram_matrix),
            "gram_matrix": params.photon_overlap_gram_matrix,
            "equation": (
                "V_ij -> xi |G_ij|^2 V_ij; V_ii unchanged"
                if params.photon_overlap_gram_matrix
                else "V_xi = xi V + (1-xi) direct_sum_j V_j"
            ),
            "scope": (
                "exact hafnian/torontonian probabilities for the resulting Gaussian "
                "state; supplied Gram amplitudes may come from measured temporal or "
                "frequency-resolved photon modes"
            ),
        },
        "source_randomization_note": (
            "The Gaussian covariance contains every squeezed source mode; source-mode "
            "draws remain as a reproducible visualization record and do not collapse "
            "the state to an effective supermode."
        ),
        "feedforward_ready_record": (
            "per-shot exact cutoff PNR occupations and addressed feedback branches are "
            "retained; torontonian click probabilities describe the first branch"
        ),
    }


def solve_mach_zehnder_qd(params: MachZehnderQDParams) -> MachZehnderQDResult:
    """Solve a QD-array source and the selected two-port or N-rail circuit."""

    source_spec = source_state_spec(params.source_state)
    hybrid_contract = (
        build_reduced_hybrid_qd_source(
            HybridQDSourceParams(
                mean_loading=params.hybrid_qd_mean_loading,
                biexciton_binding_mev=params.hybrid_qd_biexciton_binding_mev,
                linewidth_mev=params.hybrid_qd_linewidth_mev,
                biexciton_linewidth_ratio=params.hybrid_qd_biexciton_linewidth_ratio,
                filter_width_mev=params.hybrid_qd_filter_width_mev,
                filter_offset_mev=params.hybrid_qd_filter_offset_mev,
                background_mean_per_pulse=params.hybrid_qd_background_mean,
                lifetime_ns=params.hybrid_qd_lifetime_ns,
                center_wavelength_nm=params.hybrid_qd_center_wavelength_nm,
            )
        )
        if source_spec.hybrid_qd
        else None
    )
    eigenvalues, source_modes = _source_array_modes(params)
    representative_rng = np.random.default_rng(int(params.sampling_seed))
    representative_mode_index = int(params.source_mode_index)
    active_mode_indices = _active_source_mode_indices(params)
    if params.source_sampling_mode == "simultaneous_modes":
        representative_mode_index = int(active_mode_indices[0])
        source_mode = _simultaneous_source_shape(
            params,
            source_modes,
            active_mode_indices,
        )
    elif params.source_sampling_mode == "random_eigenmode":
        representative_mode_index = int(representative_rng.integers(0, params.num_sources))
        active_mode_indices = (representative_mode_index,)
        source_mode = source_modes[:, representative_mode_index].astype(np.complex128)
    else:
        source_mode = source_modes[:, representative_mode_index].astype(np.complex128)
        if params.source_sampling_mode == "random_relative_phase":
            representative_phases = representative_rng.uniform(-np.pi, np.pi, params.num_sources)
            source_mode = np.abs(source_mode) * np.exp(1j * representative_phases)
        else:
            source_mode *= np.exp(1j * params.source_phase_step * np.arange(params.num_sources))
    source_mode /= np.linalg.norm(source_mode) + 1e-15
    source_squeeze_profile = _source_state_squeeze_profile(
        params,
        source_spec,
        active_mode_indices,
    )
    if source_spec.coherent:
        source_power = float(params.mean_photon_number)
        source_amplitudes = source_mode * np.sqrt(params.mean_photon_number)
    elif source_spec.gaussian:
        source_power = float(np.sum(np.sinh(source_squeeze_profile) ** 2))
        if source_spec.array_squeezed and params.source_sampling_mode != "simultaneous_modes":
            source_amplitudes = source_mode * np.sinh(
                _squeeze_db_to_r(params.amplitude_squeeze_db)
            )
        else:
            source_amplitudes = source_mode * np.sqrt(source_power)
    elif source_spec.single_excitation:
        emitted_mean = (
            hybrid_contract.mean_photons_per_pulse
            if hybrid_contract is not None
            else params.source_emission_probability
            * (1.0 + params.source_multiphoton_fraction)
        )
        source_power = float(emitted_mean)
        source_amplitudes = source_mode * np.sqrt(emitted_mean)
    else:
        source_power = 1.0
        source_amplitudes = source_mode

    circuit_mode_count = _circuit_mode_count(params.circuit_kind, params.num_sources)
    collection = _collection_matrix(
        params.num_sources,
        params.collection_efficiency,
        multimode=circuit_mode_count == params.num_sources,
    )
    inputs = collection @ source_amplitudes
    addressable_program = (
        _addressable_program(params)
        if params.circuit_kind == "addressable_mesh"
        else None
    )
    addressable_physical_program = (
        _addressable_physical_program(params, addressable_program)
        if addressable_program is not None
        else None
    )
    integrated_physical_program = (
        _integrated_directional_physical_program(params)
        if params.circuit_kind == "integrated_directional_coupler"
        else None
    )

    (
        transfer,
        bs1,
        bs2,
        phase_matrix,
        field_coupler_1,
        field_length_1,
        field_coupler_2,
        field_length_2,
    ) = _mzi_network_matrices(
        params,
        addressable_physical_program=addressable_physical_program,
        integrated_physical_program=integrated_physical_program,
    )

    after_bs1 = bs1 @ inputs
    after_phase = phase_matrix @ after_bs1
    raw_outputs = bs2 @ after_phase
    gkp_feedforward_phase = _gkp_feedforward_phase(params, raw_outputs)
    feedforward_matrix = _selected_port_phase_matrix(
        raw_outputs.size,
        params.selected_output_port,
        gkp_feedforward_phase,
    )
    bs2 = feedforward_matrix @ bs2
    transfer = feedforward_matrix @ transfer
    outputs = feedforward_matrix @ raw_outputs

    gaussian_source = source_spec.gaussian
    source_collection_vector = collection @ source_mode
    if gaussian_source and source_power > 1e-15:
        modal_collection = collection @ source_modes
        modal_efficiencies = np.sum(np.abs(modal_collection) ** 2, axis=0)
        modal_photons = np.sinh(source_squeeze_profile) ** 2
        effective_collection = float(
            np.clip(np.dot(modal_photons, modal_efficiencies) / source_power, 0.0, 1.0)
        )
    else:
        effective_collection = float(
            np.clip(np.vdot(source_collection_vector, source_collection_vector).real, 0.0, 1.0)
        )
    input_photon_statistics = _input_photon_number_statistics(
        params,
        source_spec,
        effective_collection,
        hybrid_contract,
    )
    collected_power = effective_collection * source_power
    input_covariance = None
    output_covariance = None
    detected_output_covariance = None
    detector_covariance = None
    if gaussian_source:
        if source_spec.array_squeezed and params.source_sampling_mode != "simultaneous_modes":
            input_covariance = _collected_array_squeezed_covariance(
                collection,
                params,
            )
        else:
            input_covariance = _collected_modal_squeezed_covariance(
                collection,
                source_modes,
                source_squeeze_profile,
                params.squeeze_angle,
            )
            collected_power = float(np.sum(_gaussian_mode_photons(input_covariance)))
        output_covariance = _passive_gaussian_channel(input_covariance, transfer)
        detected_output_covariance = gaussian_detector_channel(
            output_covariance,
            params.detector_efficiency,
            params.photon_indistinguishability,
            gram_matrix=(
                np.asarray(params.photon_overlap_gram_matrix, dtype=np.complex128)
                if params.photon_overlap_gram_matrix
                else None
            ),
        )
        port_probabilities = _gaussian_mode_photons(output_covariance)
        output_power = float(np.sum(port_probabilities))
    else:
        output_power = float(np.vdot(outputs, outputs).real)
        port_probabilities = np.abs(outputs) ** 2
    gbs_tractability = _gbs_tractability_report(
        params,
        port_probabilities,
        output_covariance,
    )
    if source_spec.value == "squeezed_gaussian" or (
        source_spec.array_squeezed
        and params.source_sampling_mode == "simultaneous_modes"
    ):
        ideal_collection = collection / np.sqrt(max(params.collection_efficiency, 1e-15))
        modal_transfer = transfer @ ideal_collection @ source_modes
        gbs_adjacency = (
            modal_transfer
            @ np.diag(np.tanh(np.clip(source_squeeze_profile, 0.0, None)))
            @ modal_transfer.T
        )
    elif source_spec.array_squeezed:
        source_profile = source_squeeze_profile
        gbs_squeeze_profile = np.zeros(outputs.size, dtype=float)
        gbs_squeeze_profile[: min(outputs.size, source_profile.size)] = source_profile[
            : min(outputs.size, source_profile.size)
        ]
        gbs_adjacency = gbs_adjacency_matrix(transfer, gbs_squeeze_profile)
    else:
        gbs_adjacency = None
    if not source_spec.gbs_resource:
        gbs_adjacency = None
    uncollected_power = max(0.0, source_power - collected_power)
    circuit_loss = max(0.0, collected_power - output_power)
    conservation_error = float(abs(collected_power - output_power - circuit_loss))

    phase_scan = np.linspace(-np.pi, np.pi, 241)
    phase_scan_probabilities = np.empty((outputs.size, phase_scan.size), dtype=float)
    for index, phase in enumerate(phase_scan):
        if params.circuit_kind == "addressable_mesh":
            scan_program = _addressable_program(params, phase_scale=phase)
            scan_transfer = _addressable_physical_program(
                params,
                scan_program,
            ).transfer_matrix()
            scan_output = scan_transfer @ inputs
            if gaussian_source:
                scan_covariance = _passive_gaussian_channel(input_covariance, scan_transfer)
                phase_scan_probabilities[:, index] = _gaussian_mode_photons(scan_covariance)
            else:
                phase_scan_probabilities[:, index] = np.abs(scan_output) ** 2
            continue
        if params.circuit_kind == "multimode_identity":
            scan_phase = _multimode_phase_matrix(
                params.num_sources,
                phase,
                params.mesh_phase_profile,
            )
        elif params.circuit_kind == "integrated_directional_coupler":
            if integrated_physical_program is None:
                raise RuntimeError("integrated directional mesh calibration is unavailable")
            scan_phase = integrated_physical_program.interstage_matrix(phase)
        else:
            scan_phase = np.diag([np.exp(1j * phase), 1.0])
        scan_output = bs2 @ scan_phase @ after_bs1
        if gaussian_source:
            scan_transfer = bs2 @ scan_phase @ bs1
            scan_covariance = _passive_gaussian_channel(input_covariance, scan_transfer)
            phase_scan_probabilities[:, index] = _gaussian_mode_photons(scan_covariance)
        else:
            phase_scan_probabilities[:, index] = np.abs(scan_output) ** 2

    selected_scan = phase_scan_probabilities[params.selected_output_port]
    visibility = float(
        (np.max(selected_scan) - np.min(selected_scan))
        / (np.max(selected_scan) + np.min(selected_scan) + 1e-15)
    )

    selected_port = params.selected_output_port
    detector_amplitude = np.sqrt(params.detector_efficiency) * outputs[selected_port]
    pnr_modes = _pnr_herald_modes(params, outputs.size)
    multimode_pnr_conditioning = None
    if (
        gaussian_source
        and detected_output_covariance is not None
        and len(pnr_modes) == len(params.pnr_herald_pattern)
        and len(pnr_modes) > 0
    ):
        target_modes = tuple(mode for mode in range(outputs.size) if mode not in pnr_modes)
        multimode_pnr_conditioning = multimode_pnr_condition(
            detected_output_covariance,
            pnr_modes,
            tuple(int(count) for count in params.pnr_herald_pattern),
            target_modes,
            params.gaussian_sampling_cutoff,
            max_patterns=params.gaussian_sampling_max_patterns,
        )
        pnr_probability = float(multimode_pnr_conditioning["herald_probability"])
    else:
        pnr_probability = _pnr_herald_probability(
            params,
            port_probabilities,
            pnr_modes,
        )
    pnr_weight = _pnr_herald_weight(params, pnr_probability)
    gkp_codeword_herald_relation = _gkp_codeword_herald_relation(
        params,
        selected_port,
        pnr_modes,
        pnr_probability,
        pnr_weight,
        gkp_feedforward_phase,
    )
    if gkp_codeword_herald_relation is not None and multimode_pnr_conditioning is not None:
        gkp_codeword_herald_relation["conditioning_backend"] = (
            multimode_pnr_conditioning["backend"]
        )
        gkp_codeword_herald_relation["conditional_target_modes"] = (
            multimode_pnr_conditioning["target_modes"]
        )
        gkp_codeword_herald_relation["conditional_target_pnr"] = (
            multimode_pnr_conditioning["conditional_probabilities"]
        )
        gkp_codeword_herald_relation["conditional_captured_probability"] = (
            multimode_pnr_conditioning["captured_conditional_probability"]
        )
    gkp_relation = gkp_codeword_herald_relation or {}
    gkp_logical_bit = int(
        gkp_relation.get("codeword_bit", _gkp_codeword_bit(params))
    )
    if gaussian_source:
        detector_covariance = _mode_covariance(
            detected_output_covariance,
            selected_port,
        )
        detector_mean_photons = float(
            _gaussian_mode_photons(detected_output_covariance)[selected_port]
        )
        selected_amplitude = 0.0j
    else:
        detector_mean_photons = float(
            params.detector_efficiency * port_probabilities[selected_port]
        )
        selected_amplitude = detector_amplitude
    if source_spec.single_excitation:
        source_mean = float(input_photon_statistics.get("source_mean_photons", 0.0))
        selected_throughput = (
            float(np.clip(detector_mean_photons / source_mean, 0.0, 1.0))
            if source_mean > 1e-15
            else 0.0
        )
        detector_probabilities = _binomial_thin_distribution(
            input_photon_statistics["source_probabilities"],
            selected_throughput,
        )
        input_photon_statistics["detector_probabilities"] = detector_probabilities
        input_photon_statistics["selected_detector_throughput"] = selected_throughput
        input_photon_statistics["detector_statistics"] = _photon_number_moments(
            detector_probabilities
        )
    gaussian_covariance_derivation = _gaussian_covariance_derivation_report(
        params,
        source_spec,
        source_mode,
        active_mode_indices,
        collection,
        input_covariance,
        transfer,
        output_covariance,
        detector_covariance,
        selected_port,
    )
    density_matrix_formalism = _density_matrix_formalism_report(
        params,
        source_spec,
        selected_amplitude,
        detector_mean_photons,
        detector_covariance,
        pnr_weight,
        gkp_feedforward_phase,
        gkp_logical_bit,
        input_photon_statistics,
    )
    first_coupler_for_hom = bs1
    local_physical_program = (
        integrated_physical_program
        if integrated_physical_program is not None
        else addressable_physical_program
    )
    if local_physical_program is not None and local_physical_program.cells:
        first_coupler_for_hom = local_physical_program.cell_matrix(
            local_physical_program.cells[0]
        )
    anti_classical_diagnostics = anti_classical_mzi_report(
        transfer,
        port_probabilities,
        inputs,
        max_photons=params.anti_classical_max_photons,
        first_coupler_matrix=first_coupler_for_hom,
    )
    addressable_report_data = (
        addressable_mesh_report(addressable_program)
        if addressable_program is not None
        else None
    )
    if addressable_report_data is not None and addressable_physical_program is not None:
        physical_report = addressable_mesh_physical_report(addressable_physical_program)
        addressable_report_data.update(physical_report)
        addressable_report_data["settings"] = physical_report["settings"]
    integrated_report_data = (
        integrated_directional_mesh_report(integrated_physical_program)
        if integrated_physical_program is not None
        else None
    )
    output_sampling_report = _output_sampling_report(
        params,
        source_spec,
        source_modes,
        collection,
        transfer,
        input_photon_statistics,
        addressable_physical_program,
        input_covariance,
    )
    output_sampling_report["representative_mode_index"] = representative_mode_index
    output_sampling_report["active_source_mode_indices"] = active_mode_indices
    output_sampling_report["central_view"] = (
        "first seeded complex source realization; RHS bins summarize the full ensemble"
    )
    if gaussian_source:
        gbs_tractability.update(
            {
                "probability_backend": output_sampling_report.get(
                    "gaussian_probability_backend"
                ),
                "exact_pnr_cutoff": output_sampling_report.get(
                    "pnr_effective_total_cutoff"
                ),
                "exact_pnr_captured_probability": output_sampling_report.get(
                    "pnr_captured_probability"
                ),
                "exact_pnr_omitted_probability": output_sampling_report.get(
                    "pnr_omitted_probability"
                ),
                "torontonian_threshold_status": output_sampling_report.get(
                    "threshold_status"
                ),
                "photon_indistinguishability": float(
                    params.photon_indistinguishability
                ),
                "detector_efficiency": float(params.detector_efficiency),
            }
        )
    if addressable_report_data is not None:
        addressable_report_data["feedforward_enabled"] = bool(
            params.mesh_feedforward_enabled
        )
        addressable_report_data["feedforward_gain"] = float(params.mesh_feedforward_gain)
        addressable_report_data["feedback_phase_mean"] = output_sampling_report[
            "feedback_phase_mean"
        ]
        addressable_report_data["feedback_phase_std"] = output_sampling_report[
            "feedback_phase_std"
        ]
        addressable_report_data["sampled_branch_unitarity_residual"] = (
            output_sampling_report["branch_unitarity_residual"]
        )
        addressable_report_data["sampled_branch_passivity_residual"] = (
            output_sampling_report["branch_passivity_residual"]
        )
        addressable_report_data["sampled_branch_transfer_kind"] = (
            output_sampling_report["branch_transfer_kind"]
        )
    wigner_extent = max(
        params.wigner_extent,
        float(abs(selected_amplitude)) + 2.0,
    )
    if detector_covariance is not None:
        wigner_extent = max(
            wigner_extent,
            5.0 * float(np.sqrt(np.max(np.linalg.eigvalsh(detector_covariance)))),
        )
    alpha_real = np.linspace(-wigner_extent, wigner_extent, params.wigner_n)
    alpha_imag = np.linspace(-wigner_extent, wigner_extent, params.wigner_n)
    if source_spec.gaussian and not source_spec.gkp:
        wigner = gaussian_wigner(detector_covariance, alpha_real, alpha_imag)
    elif source_spec.gkp:
        gkp_wigner = finite_energy_gkp_wigner(
            alpha_real,
            alpha_imag,
            logical_bit=gkp_logical_bit,
            squeeze_db=params.amplitude_squeeze_db,
            phase_offset=gkp_feedforward_phase,
        )
        background_wigner = gaussian_wigner(detector_covariance, alpha_real, alpha_imag)
        wigner = pnr_weight * gkp_wigner + (1.0 - pnr_weight) * background_wigner
    elif source_spec.single_excitation:
        wigner = fock_mixture_wigner(
            input_photon_statistics["detector_probabilities"],
            alpha_real,
            alpha_imag,
        )
    else:
        wigner = output_wigner(
            params.source_state,
            selected_amplitude,
            detector_mean_photons,
            alpha_real,
            alpha_imag,
        )
    dalpha = float(alpha_real[1] - alpha_real[0])
    negativity = float(np.sum(np.clip(-wigner, 0.0, None)) * dalpha**2)
    calibrated_mesh_program = (
        addressable_physical_program
        if addressable_physical_program is not None
        else integrated_physical_program
    )
    if calibrated_mesh_program is not None:
        circuit_field = reconstruct_addressable_mesh_field(
            input_amplitudes=inputs,
            physical_program=calibrated_mesh_program,
            propagation_beta=params.propagation_beta,
            guide_separation=params.guide_separation,
            guide_width=params.guide_width,
            grid_nx=params.field_nx,
            grid_ny=params.field_ny,
        )
        if addressable_report_data is not None:
            field_physics = circuit_field.metadata.get(
                "addressable_mesh_physical_report",
                {},
            )
            addressable_report_data.update(field_physics)
            addressable_report_data["settings"] = circuit_field.metadata.get(
                "addressable_cell_reports",
                addressable_report_data.get("settings", ()),
            )
            mesh_vector = circuit_field.metadata.get("vector_maxwell_report", {})
            mesh_q = circuit_field.metadata.get("begehr_robin_q_report", {})
            addressable_report_data["worst_cell_maxwell_residual"] = float(
                mesh_vector.get("worst_cell_equation_residual", 0.0)
            )
            addressable_report_data["worst_cell_boundary_residual"] = max(
                (
                    float(row.get("boundary_residual", 0.0))
                    for row in addressable_report_data["settings"]
                ),
                default=0.0,
            )
            addressable_report_data["limiting_cell_q"] = float(
                mesh_q.get("q_loaded", math.inf)
            )
            addressable_report_data["limiting_q_cell"] = mesh_q.get(
                "limiting_cell"
            )
        if integrated_report_data is not None:
            field_physics = circuit_field.metadata.get(
                "integrated_directional_mesh_physical_report",
                {},
            )
            integrated_report_data.update(field_physics)
            integrated_report_data["settings"] = circuit_field.metadata.get(
                "integrated_directional_coupler_reports",
                integrated_report_data.get("settings", ()),
            )
            mesh_vector = circuit_field.metadata.get("vector_maxwell_report", {})
            mesh_q = circuit_field.metadata.get("begehr_robin_q_report", {})
            integrated_report_data["worst_cell_maxwell_residual"] = float(
                mesh_vector.get("worst_cell_equation_residual", 0.0)
            )
            integrated_report_data["worst_cell_boundary_residual"] = max(
                (
                    float(row.get("boundary_residual", 0.0))
                    for row in integrated_report_data["settings"]
                ),
                default=0.0,
            )
            integrated_report_data["limiting_cell_q"] = float(
                mesh_q.get("q_loaded", math.inf)
            )
            integrated_report_data["limiting_q_cell"] = mesh_q.get(
                "limiting_cell"
            )
    else:
        field_inputs = np.zeros(2, dtype=np.complex128)
        field_inputs[: min(2, inputs.size)] = inputs[: min(2, inputs.size)]
        circuit_field = reconstruct_integrated_mzi_field(
            input_amplitudes=field_inputs,
            coupler_1_coupling=field_coupler_1,
            coupler_1_length=field_length_1,
            coupler_2_coupling=field_coupler_2,
            coupler_2_length=field_length_2,
            propagation_beta=params.propagation_beta,
            arm_length=params.arm_length,
            arm_length_difference=params.arm_length_difference,
            arm_phase=params.arm_phase,
            propagation_loss=params.propagation_loss,
            guide_separation=params.guide_separation,
            coupling_gap=params.coupling_gap,
            guide_width=params.guide_width,
            grid_nx=params.field_nx,
            grid_ny=params.field_ny,
            n_core=params.waveguide_core_index,
            n_cladding=params.waveguide_cladding_index,
            wavelength=params.waveguide_wavelength,
            fabrication_width_bias=params.fabrication_width_bias,
            fabrication_gap_bias=params.fabrication_gap_bias,
            fabrication_coupling_scale=params.fabrication_coupling_scale,
            thermo_optic_coeff=params.thermo_optic_coeff,
            phase_shifter_temperature_delta=params.phase_shifter_temperature_delta,
            phase_shifter_length=params.phase_shifter_length,
            material_loss_db_per_length=params.material_loss_db_per_length,
            sidewall_loss_db_per_length_per_width=params.sidewall_loss_db_per_length_per_width,
            coupler_insertion_loss_db=params.coupler_insertion_loss_db,
            bend_loss_db=params.bend_loss_db,
            crossing_loss_db=params.crossing_loss_db,
            crossing_count=params.crossing_count,
            begehr_robin_enabled=params.begehr_robin_enabled,
            begehr_robin_loss_coupling=params.begehr_robin_loss_coupling,
            begehr_robin_alpha=params.begehr_robin_alpha,
            begehr_robin_beta=params.begehr_robin_beta,
            begehr_poly_order=params.begehr_poly_order,
            begehr_grid_n=params.begehr_grid_n,
        )

    residual_convergence_study = None
    if params.residual_convergence_enabled:
        if input_covariance is not None:
            one_body_matrix = _one_body_matrix_from_covariance(input_covariance)
        else:
            input_norm = float(np.linalg.norm(inputs))
            normalized_input = (
                inputs / input_norm
                if input_norm > 1e-15
                else np.eye(inputs.size, dtype=np.complex128)[:, 0]
            )
            input_mean = (
                params.mean_photon_number
                if source_spec.coherent
                else 1.0
            )
            one_body_matrix = float(input_mean) * np.outer(
                normalized_input,
                normalized_input.conj(),
            )

        q_report = circuit_field.metadata.get("begehr_robin_q_report") or {}
        vector_report = circuit_field.metadata.get("vector_maxwell_report") or {}
        configuration = {
            "circuit_kind": params.circuit_kind,
            "coupler_1_length": float(params.coupler_1_length),
            "coupler_2_length": float(params.coupler_2_length),
            "coupler_1_coupling": float(params.coupler_1_coupling),
            "coupler_2_coupling": float(params.coupler_2_coupling),
            "bs1_reflectivity": float(params.bs1_reflectivity),
            "bs2_reflectivity": float(params.bs2_reflectivity),
            "coupling_gap": float(params.coupling_gap),
            "guide_width": float(params.guide_width),
            "waveguide_core_index": float(params.waveguide_core_index),
            "material_loss_db_per_length": float(
                params.material_loss_db_per_length
            ),
            "sidewall_loss_db_per_length_per_width": float(
                params.sidewall_loss_db_per_length_per_width
            ),
            "fabrication_coupling_scale": float(params.fabrication_coupling_scale),
            "phase_shifter_temperature_delta": float(
                params.phase_shifter_temperature_delta
            ),
            "begehr_robin_alpha": float(params.begehr_robin_alpha),
            "begehr_robin_beta": float(params.begehr_robin_beta),
            "arm_phase": float(params.arm_phase),
            "arm_length": float(params.arm_length),
            "arm_length_difference": float(params.arm_length_difference),
            "material_index": {
                "core": float(params.waveguide_core_index),
                "cladding": float(params.waveguide_cladding_index),
                "wavelength": float(params.waveguide_wavelength),
            },
            "loss_terms": {
                "propagation": float(params.propagation_loss),
                "material_db_per_length": float(params.material_loss_db_per_length),
                "sidewall_db_per_length_per_width": float(
                    params.sidewall_loss_db_per_length_per_width
                ),
                "coupler_insertion_db": float(params.coupler_insertion_loss_db),
                "bend_db": float(params.bend_loss_db),
                "crossing_db": float(params.crossing_loss_db),
            },
            "robin_boundary_parameters": {
                "alpha": float(params.begehr_robin_alpha),
                "beta": float(params.begehr_robin_beta),
                "poly_order": int(params.begehr_poly_order),
                "loss_coupling": float(params.begehr_robin_loss_coupling),
            },
            "fock_cutoff": int(params.convergence_fock_cutoff_max),
            "source_state": params.source_state,
            "pnr_herald_pattern": tuple(int(value) for value in params.pnr_herald_pattern),
        }
        if params.circuit_kind == "integrated_directional_coupler":
            geometry_bounds = {
                "coupler_1_length": (0.0, 4.0),
                "coupler_2_length": (0.0, 4.0),
                "arm_phase": (-np.pi, np.pi),
                "arm_length_difference": (
                    -1.9 * params.arm_length,
                    1.9 * params.arm_length,
                ),
                "guide_width": (0.05, 0.40),
                "coupling_gap": (
                    0.08,
                    min(0.42, 0.95 * params.guide_separation),
                ),
                "waveguide_core_index": (
                    params.waveguide_cladding_index + 0.005,
                    4.0,
                ),
                "material_loss_db_per_length": (0.0, 5.0),
                "sidewall_loss_db_per_length_per_width": (0.0, 1.0),
                "fabrication_coupling_scale": (0.25, 4.0),
                "phase_shifter_temperature_delta": (-80.0, 120.0),
                "begehr_robin_alpha": (0.05, 4.0),
                "begehr_robin_beta": (0.0, 2.0),
            }
        elif params.circuit_kind == "ideal_matrix":
            geometry_bounds = {
                "bs1_reflectivity": (0.0, 1.0),
                "bs2_reflectivity": (0.0, 1.0),
                "arm_phase": (-np.pi, np.pi),
            }
        elif params.circuit_kind == "addressable_mesh":
            geometry_bounds = {
                "guide_width": (0.05, 0.40),
                "coupling_gap": (
                    0.08,
                    min(0.42, 0.95 * params.guide_separation),
                ),
                "waveguide_core_index": (
                    params.waveguide_cladding_index + 0.005,
                    4.0,
                ),
                "material_loss_db_per_length": (0.0, 5.0),
                "sidewall_loss_db_per_length_per_width": (0.0, 1.0),
                "fabrication_coupling_scale": (0.25, 4.0),
                "phase_shifter_temperature_delta": (-80.0, 120.0),
                "begehr_robin_alpha": (0.05, 4.0),
                "begehr_robin_beta": (0.0, 2.0),
            }
        else:
            geometry_bounds = {"arm_phase": (-np.pi, np.pi)}

        def convergence_transfer_builder(updates: dict[str, float]) -> np.ndarray:
            candidate = replace(params, **updates)
            candidate_transfer = _mzi_network_matrices(
                candidate,
                boundary_enabled=False,
            )[0]
            return feedforward_matrix @ candidate_transfer

        def convergence_accepted_update_builder(
            updates: dict[str, float],
        ) -> dict[str, object]:
            candidate = replace(params, **updates)
            return _closed_loop_physical_snapshot(
                candidate,
                inputs,
                feedforward_matrix,
            )

        target_unitary = (
            np.asarray(params.convergence_target_unitary, dtype=np.complex128)
            if len(params.convergence_target_unitary) > 0
            else None
        )
        target_probabilities = (
            np.asarray(params.convergence_target_probabilities, dtype=float)
            if len(params.convergence_target_probabilities) > 0
            else None
        )
        measured_scattering_matrix = (
            np.asarray(
                params.calibration_measured_scattering_matrix,
                dtype=np.complex128,
            )
            if len(params.calibration_measured_scattering_matrix) > 0
            else None
        )
        residual_convergence_study = run_residual_convergence_study(
            configuration=configuration,
            transfer_matrix=transfer,
            source_state=params.source_state,
            source_amplitudes=inputs,
            one_body_matrix=one_body_matrix,
            mean_photon_number=source_power,
            pnr_pattern=params.pnr_herald_pattern,
            input_covariance=input_covariance,
            input_number_probabilities=(
                np.asarray(
                    input_photon_statistics.get("mzi_input_probabilities", ()),
                    dtype=float,
                )
                if source_spec.single_excitation
                else None
            ),
            maxwell_report=vector_report,
            q_report=q_report,
            anti_classical_diagnostics=anti_classical_diagnostics,
            target_unitary=target_unitary,
            target_probabilities=target_probabilities,
            target_q=(
                params.convergence_target_q
                if params.convergence_target_q > 0.0
                else None
            ),
            fock_cutoffs=range(1, params.convergence_fock_cutoff_max + 1),
            polyrobin_orders=range(1, params.convergence_poly_order_max + 1),
            polyrobin_context=q_report.get("polyrobin_context"),
            weights=params.convergence_weights,
            tolerance=params.convergence_tolerance,
            transfer_builder=convergence_transfer_builder,
            accepted_update_builder=(
                convergence_accepted_update_builder
                if params.circuit_kind
                in {"integrated_directional_coupler", "addressable_mesh"}
                else None
            ),
            geometry_parameter_bounds=geometry_bounds,
            measured_scattering_matrix=measured_scattering_matrix,
            measured_scattering_weight=params.calibration_measured_scattering_weight,
            fit_max_iterations=params.convergence_fit_max_iterations,
        )
        anti_classical_diagnostics["source_weighted_convergence"] = {
            "fock_residual": residual_convergence_study.fock_residual,
            "fock_cutoff_sweep": residual_convergence_study.fock_cutoff_sweep,
            "anti_classical_observables": (
                residual_convergence_study.anti_classical_observables
            ),
            "interpretation": (
                "Source-aware convergence residual; the legacy classical mismatch "
                "and HOM observables remain separate diagnostics."
            ),
        }

    return MachZehnderQDResult(
        params=params,
        source_eigenvalues=eigenvalues,
        source_modes=source_modes,
        source_amplitudes=source_amplitudes,
        collection_matrix=collection,
        input_amplitudes=inputs,
        after_bs1=after_bs1,
        after_phase=after_phase,
        output_amplitudes=outputs,
        transfer_matrix=transfer,
        circuit_field=circuit_field,
        input_covariance=input_covariance,
        output_covariance=output_covariance,
        detected_output_covariance=detected_output_covariance,
        detector_covariance=detector_covariance,
        detector_amplitude=detector_amplitude,
        detector_mean_photons=detector_mean_photons,
        source_power=source_power,
        collected_power=collected_power,
        output_power=output_power,
        uncollected_power=uncollected_power,
        circuit_loss=circuit_loss,
        network_conservation_error=conservation_error,
        input_photon_statistics=input_photon_statistics,
        output_sampling_report=output_sampling_report,
        port_probabilities=port_probabilities,
        phase_scan=phase_scan,
        phase_scan_port_probabilities=phase_scan_probabilities,
        selected_port_visibility=visibility,
        alpha_real=alpha_real,
        alpha_imag=alpha_imag,
        wigner=wigner,
        wigner_min=float(np.min(wigner)),
        wigner_negativity=negativity,
        source_contract=hybrid_contract,
        gkp_feedforward_phase=gkp_feedforward_phase,
        gkp_ideal_comb_spacing=float(np.sqrt(np.pi / 2.0)),
        pnr_herald_probability=pnr_probability,
        pnr_herald_weight=pnr_weight,
        pnr_herald_modes=pnr_modes,
        multimode_pnr_conditioning=multimode_pnr_conditioning,
        gbs_tractability=gbs_tractability,
        gbs_adjacency_matrix=gbs_adjacency,
        density_matrix_formalism=density_matrix_formalism,
        gaussian_covariance_derivation=gaussian_covariance_derivation,
        gkp_codeword_herald_relation=gkp_codeword_herald_relation,
        anti_classical_diagnostics=anti_classical_diagnostics,
        addressable_mesh_report=addressable_report_data,
        integrated_directional_mesh_report=integrated_report_data,
        residual_convergence_study=residual_convergence_study,
        external_validation_status={
            "measured_scattering_matrix_supplied": bool(
                params.calibration_measured_scattering_matrix
            ),
            "local_field_reference_supplied": False,
            "open_boundary_fem_fdtd_reference_supplied": False,
            "loaded_q_reference_supplied": False,
            "quantitatively_validated": False,
            "classification": "reduced effective-mode/proxy model",
            "required_for_promotion": (
                "versioned measured-device or independent open-boundary FEM/FDTD data",
                "geometry, materials, mesh/PML, and mode-matching provenance",
                "declared field, scattering, coupling, and loaded-Q tolerances",
            ),
            "note": (
                "A supplied scattering matrix constrains circuit calibration only; "
                "it does not validate local fields, Maxwell residuals, or Q factors."
            ),
        },
        model_level=str(
            circuit_field.metadata.get("model_level", "reduced_photonic_reference")
        ),
        physical_status=str(
            circuit_field.metadata.get(
                "physical_status",
                "reduced integrated photonic reference",
            )
        ),
    )


def output_wigner(
    source_state: str,
    output_amplitude: complex,
    output_probability: float,
    alpha_real: np.ndarray,
    alpha_imag: np.ndarray,
) -> np.ndarray:
    """Return the selected output-mode Wigner function in the complex-alpha plane."""

    real_grid, imag_grid = np.meshgrid(alpha_real, alpha_imag, indexing="xy")
    alpha = real_grid + 1j * imag_grid
    if source_state == "coherent":
        return (2.0 / np.pi) * np.exp(-2.0 * np.abs(alpha - output_amplitude) ** 2)
    if source_state == "single_excitation":
        probability = float(np.clip(output_probability, 0.0, 1.0))
        radius_squared = np.abs(alpha) ** 2
        vacuum = (2.0 / np.pi) * np.exp(-2.0 * radius_squared)
        one_photon = (2.0 / np.pi) * (4.0 * radius_squared - 1.0) * np.exp(
            -2.0 * radius_squared
        )
        return (1.0 - probability) * vacuum + probability * one_photon
    raise ValueError(f"Unsupported source_state: {source_state}")


def fock_mixture_wigner(
    probabilities: tuple[float, ...] | list[float] | np.ndarray,
    alpha_real: np.ndarray,
    alpha_imag: np.ndarray,
) -> np.ndarray:
    """Return the Wigner function for a diagonal |0>, |1>, |2> mixture."""

    values = np.clip(np.asarray(probabilities, dtype=float), 0.0, None)
    if values.size > 3:
        raise ValueError("the non-ideal single-photon model supports n <= 2")
    values = np.pad(values, (0, 3 - values.size))
    values /= float(np.sum(values)) + 1e-15
    real_grid, imag_grid = np.meshgrid(alpha_real, alpha_imag, indexing="xy")
    radius_squared = real_grid**2 + imag_grid**2
    gaussian = (2.0 / np.pi) * np.exp(-2.0 * radius_squared)
    vacuum = gaussian
    one_photon = (4.0 * radius_squared - 1.0) * gaussian
    two_photon = (1.0 - 8.0 * radius_squared + 8.0 * radius_squared**2) * gaussian
    return values[0] * vacuum + values[1] * one_photon + values[2] * two_photon


def gaussian_wigner(
    covariance: np.ndarray,
    alpha_real: np.ndarray,
    alpha_imag: np.ndarray,
) -> np.ndarray:
    """Return a zero-mean single-mode Gaussian Wigner function."""

    covariance = np.asarray(covariance, dtype=float)
    if covariance.shape != (2, 2):
        raise ValueError("single-mode covariance must have shape (2, 2)")
    determinant = float(np.linalg.det(covariance))
    if determinant <= 0:
        raise ValueError("covariance must be positive definite")
    inverse = np.linalg.inv(covariance)
    real_grid, imag_grid = np.meshgrid(alpha_real, alpha_imag, indexing="xy")
    exponent = (
        inverse[0, 0] * real_grid**2
        + 2.0 * inverse[0, 1] * real_grid * imag_grid
        + inverse[1, 1] * imag_grid**2
    )
    return np.exp(-0.5 * exponent) / (2.0 * np.pi * np.sqrt(determinant))


def finite_energy_gkp_wigner(
    alpha_real: np.ndarray,
    alpha_imag: np.ndarray,
    *,
    logical_bit: int = 0,
    squeeze_db: float = 10.0,
    phase_offset: float = 0.0,
) -> np.ndarray:
    """Approximate a finite-energy square-lattice GKP Wigner function.

    The ideal GKP comb is not normalizable. This finite-energy model keeps the
    square-lattice interference structure but broadens each peak using the input
    amplitude-squeezing level.
    """

    q_grid, p_grid = np.meshgrid(alpha_real, alpha_imag, indexing="xy")
    if phase_offset:
        phase = float(phase_offset)
        q_rot = np.cos(phase) * q_grid + np.sin(phase) * p_grid
        p_rot = -np.sin(phase) * q_grid + np.cos(phase) * p_grid
    else:
        q_rot = q_grid
        p_rot = p_grid
    logical_spacing = float(np.sqrt(np.pi / 2.0))
    squeeze_r = _squeeze_db_to_r(squeeze_db)
    peak_width = logical_spacing * (0.10 + 0.30 * np.exp(-squeeze_r))
    envelope_width = logical_spacing * (3.0 + 1.3 * squeeze_r)
    q_indices = range(-8, 9)
    p_indices = range(-8, 9)
    positive_comb = np.zeros_like(q_grid, dtype=float)
    interference_comb = np.zeros_like(q_grid, dtype=float)
    for q_index in q_indices:
        q_center = (2 * q_index + int(logical_bit) % 2) * logical_spacing
        for p_index in p_indices:
            p_center = p_index * logical_spacing
            envelope = np.exp(
                -0.5 * (q_center**2 + p_center**2) / (envelope_width**2)
            )
            interference = -1.0 if (q_index + p_index + logical_bit) % 2 else 1.0
            peak = np.exp(
                -0.5
                * (
                    ((q_rot - q_center) / peak_width) ** 2
                    + ((p_rot - p_center) / peak_width) ** 2
                )
            )
            positive_comb += envelope * peak
            interference_comb += envelope * interference * peak
    wigner = positive_comb + 1.15 * interference_comb
    if alpha_real.size > 1 and alpha_imag.size > 1:
        area = float(np.sum(wigner) * (alpha_real[1] - alpha_real[0]) * (alpha_imag[1] - alpha_imag[0]))
        if abs(area) > 1e-15:
            wigner = wigner / area
    return wigner


def _collected_squeezed_covariance(
    collection_vector: np.ndarray,
    efficiency: float,
    squeeze_parameter: float,
    squeeze_angle: float,
) -> np.ndarray:
    mode_count = int(np.asarray(collection_vector).size)
    vacuum = 0.25 * np.eye(2 * mode_count)
    norm = float(np.linalg.norm(collection_vector))
    if norm <= 1e-15 or efficiency <= 0:
        return vacuum
    mode = collection_vector / norm
    collection_unitary = _unitary_with_first_column(mode)
    rotation = np.array(
        [
            [np.cos(squeeze_angle), -np.sin(squeeze_angle)],
            [np.sin(squeeze_angle), np.cos(squeeze_angle)],
        ]
    )
    squeezed_block = rotation @ np.diag(
        [
            0.25 * np.exp(-2.0 * squeeze_parameter),
            0.25 * np.exp(2.0 * squeeze_parameter),
        ]
    ) @ rotation.T
    basis_covariance = vacuum.copy()
    basis_covariance[:2, :2] = squeezed_block
    symplectic = _symplectic_from_unitary(collection_unitary)
    collected = symplectic @ basis_covariance @ symplectic.T
    return efficiency * collected + (1.0 - efficiency) * vacuum


def _collected_array_squeezed_covariance(
    collection_matrix: np.ndarray,
    params: MachZehnderQDParams,
) -> np.ndarray:
    squeezes = _source_squeeze_profile(params)
    mode_count = params.num_sources
    source_covariance = 0.25 * np.eye(2 * mode_count)
    rotation = np.array(
        [
            [np.cos(params.squeeze_angle), -np.sin(params.squeeze_angle)],
            [np.sin(params.squeeze_angle), np.cos(params.squeeze_angle)],
        ]
    )
    for mode, squeeze_r in enumerate(squeezes):
        squeezed_block = rotation @ np.diag(
            [
                0.25 * np.exp(-2.0 * squeeze_r),
                0.25 * np.exp(2.0 * squeeze_r),
            ]
        ) @ rotation.T
        source_covariance[2 * mode : 2 * mode + 2, 2 * mode : 2 * mode + 2] = squeezed_block
    return _passive_gaussian_map(source_covariance, collection_matrix)


def _collected_modal_squeezed_covariance(
    collection_matrix: np.ndarray,
    source_modes: np.ndarray,
    squeeze_profile: np.ndarray,
    squeeze_angle: float,
) -> np.ndarray:
    """Collect independently squeezed QD supermodes into the MZI input basis."""

    squeezes = np.asarray(squeeze_profile, dtype=float)
    mode_count = int(squeezes.size)
    modal_covariance = 0.25 * np.eye(2 * mode_count)
    rotation = np.array(
        [
            [np.cos(squeeze_angle), -np.sin(squeeze_angle)],
            [np.sin(squeeze_angle), np.cos(squeeze_angle)],
        ]
    )
    for mode_index, squeeze_r in enumerate(squeezes):
        block = rotation @ np.diag(
            [
                0.25 * np.exp(-2.0 * squeeze_r),
                0.25 * np.exp(2.0 * squeeze_r),
            ]
        ) @ rotation.T
        modal_covariance[
            2 * mode_index : 2 * mode_index + 2,
            2 * mode_index : 2 * mode_index + 2,
        ] = block
    modal_to_input = np.asarray(collection_matrix, dtype=np.complex128) @ np.asarray(
        source_modes,
        dtype=np.complex128,
    )
    return _passive_gaussian_map(modal_covariance, modal_to_input)


def _passive_gaussian_channel(covariance: np.ndarray, transfer: np.ndarray) -> np.ndarray:
    symplectic = _symplectic_from_unitary(transfer)
    noise = 0.25 * (np.eye(symplectic.shape[0]) - symplectic @ symplectic.T)
    noise = 0.5 * (noise + noise.T)
    eigenvalues, eigenvectors = np.linalg.eigh(noise)
    noise = eigenvectors @ np.diag(np.clip(eigenvalues, 0.0, None)) @ eigenvectors.T
    return symplectic @ covariance @ symplectic.T + noise


def _passive_gaussian_map(covariance: np.ndarray, transfer: np.ndarray) -> np.ndarray:
    symplectic = _symplectic_from_linear_map(transfer)
    output_size = symplectic.shape[0]
    noise = 0.25 * (np.eye(output_size) - symplectic @ symplectic.T)
    noise = 0.5 * (noise + noise.T)
    eigenvalues, eigenvectors = np.linalg.eigh(noise)
    noise = eigenvectors @ np.diag(np.clip(eigenvalues, 0.0, None)) @ eigenvectors.T
    return symplectic @ covariance @ symplectic.T + noise


def _symplectic_from_unitary(unitary: np.ndarray) -> np.ndarray:
    unitary = np.asarray(unitary, dtype=np.complex128)
    if unitary.ndim != 2 or unitary.shape[0] != unitary.shape[1]:
        raise ValueError("transfer must be a square unitary-like matrix")
    return _symplectic_from_linear_map(unitary)


def _symplectic_from_linear_map(unitary: np.ndarray) -> np.ndarray:
    unitary = np.asarray(unitary, dtype=np.complex128)
    if unitary.ndim != 2:
        raise ValueError("transfer must be a matrix")
    output_count, input_count = unitary.shape
    symplectic = np.zeros((2 * output_count, 2 * input_count), dtype=float)
    for output in range(output_count):
        for input_mode in range(input_count):
            value = unitary[output, input_mode]
            block = np.array([[value.real, -value.imag], [value.imag, value.real]])
            symplectic[
                2 * output : 2 * output + 2,
                2 * input_mode : 2 * input_mode + 2,
            ] = block
    return symplectic


def _unitary_with_first_column(mode: np.ndarray) -> np.ndarray:
    mode = np.asarray(mode, dtype=np.complex128)
    if mode.ndim != 1:
        raise ValueError("mode must be a vector")
    basis = np.eye(mode.size, dtype=np.complex128)
    seed = np.column_stack((mode, basis))
    q, _ = np.linalg.qr(seed)
    phase = np.vdot(q[:, 0], mode)
    if abs(phase) > 1e-15:
        q[:, 0] *= phase / abs(phase)
    return q


def _source_squeeze_profile(params: MachZehnderQDParams) -> np.ndarray:
    high = _squeeze_db_to_r(params.amplitude_squeeze_db)
    low = _squeeze_db_to_r(params.secondary_squeeze_db)
    split = max(1, int(np.ceil(params.num_sources / 2.0)))
    profile = np.full(params.num_sources, low, dtype=float)
    profile[:split] = high
    return profile


def _squeeze_db_to_r(squeeze_db: float) -> float:
    return float(squeeze_db) * np.log(10.0) / 20.0


def _gkp_feedforward_phase(params: MachZehnderQDParams, outputs: np.ndarray) -> float:
    source_spec = source_state_spec(params.source_state)
    if (
        not params.gkp_feedforward_enabled
        or not params.gkp_ideal_comb_enabled
        or not source_spec.gkp
        or outputs.size == 0
    ):
        return 0.0
    selected = min(max(int(params.selected_output_port), 0), outputs.size - 1)
    detector_amplitude = np.sqrt(params.detector_efficiency) * outputs[selected]
    q_mean = float(detector_amplitude.real)
    spacing = float(np.sqrt(np.pi / 2.0))
    nearest_bin = spacing * round(q_mean / spacing)
    correction = nearest_bin - q_mean
    return float(params.gkp_phase_multiplier) * np.pi * correction / spacing


def _selected_port_phase_matrix(
    mode_count: int,
    selected_port: int,
    phase: float,
) -> np.ndarray:
    matrix = np.eye(mode_count, dtype=np.complex128)
    if mode_count > 0:
        selected = min(max(int(selected_port), 0), mode_count - 1)
        matrix[selected, selected] = np.exp(1j * float(phase))
    return matrix


def _pnr_herald_modes(
    params: MachZehnderQDParams,
    output_count: int,
) -> tuple[int, ...]:
    if not params.gkp_pnr_enabled or not source_state_spec(params.source_state).gkp:
        return ()
    selected = min(max(int(params.selected_output_port), 0), max(output_count - 1, 0))
    candidates = [mode for mode in range(output_count) if mode != selected]
    return tuple(candidates[: len(params.pnr_herald_pattern)])


def _pnr_herald_probability(
    params: MachZehnderQDParams,
    port_probabilities: np.ndarray,
    modes: tuple[int, ...],
) -> float:
    if not params.gkp_pnr_enabled or not source_state_spec(params.source_state).gkp:
        return 0.0
    if len(modes) != len(params.pnr_herald_pattern):
        return 0.0
    probability = 1.0
    for mode, count in zip(modes, params.pnr_herald_pattern):
        mean = float(params.detector_efficiency * port_probabilities[mode])
        probability *= _poisson_probability(mean, int(count))
    return float(np.clip(probability, 0.0, 1.0))


def _pnr_herald_weight(params: MachZehnderQDParams, probability: float) -> float:
    source_spec = source_state_spec(params.source_state)
    if not params.gkp_pnr_enabled or not source_spec.gkp:
        return 1.0 if source_spec.gkp else 0.0
    background = float(params.pnr_background_probability)
    return float(probability / (probability + background + 1e-15))


def _gkp_codeword_bit(params: MachZehnderQDParams) -> int:
    source_spec = source_state_spec(params.source_state)
    herald_total = sum(int(max(0, count)) for count in params.pnr_herald_pattern)
    if params.gkp_pnr_enabled and source_spec.gkp:
        return int((int(params.selected_output_port) + herald_total) % 2)
    return int(params.selected_output_port % 2)


def _gkp_codeword_herald_relation(
    params: MachZehnderQDParams,
    selected_port: int,
    herald_modes: tuple[int, ...],
    herald_probability: float,
    herald_weight: float,
    feedforward_phase: float,
) -> dict[str, object] | None:
    source_spec = source_state_spec(params.source_state)
    if not source_spec.gkp:
        return None
    pattern = tuple(int(max(0, count)) for count in params.pnr_herald_pattern)
    total_count = int(sum(pattern))
    port_bit = int(selected_port % 2)
    herald_parity = int(total_count % 2)
    codeword_bit = int((port_bit + herald_parity) % 2)
    spacing = float(np.sqrt(np.pi / 2.0))
    return {
        "relation": "finite_energy_gkp_codeword_approximation",
        "pattern": pattern,
        "herald_modes": tuple(int(mode) for mode in herald_modes),
        "selected_output_port": int(selected_port),
        "selected_port_bit": port_bit,
        "total_herald_count": total_count,
        "herald_parity": herald_parity,
        "codeword_bit": codeword_bit,
        "formula": "b_code = (k_selected + sum_j n_j) mod 2",
        "q_peak_formula": "q_l = (2*l + b_code) * sqrt(pi/2)",
        "p_peak_formula": "p_l = l * sqrt(pi/2)",
        "logical_spacing": spacing,
        "stabilizer_spacing": 2.0 * spacing,
        "herald_probability": float(herald_probability),
        "gkp_weight": float(herald_weight),
        "feedforward_phase": float(feedforward_phase),
        "approximation_note": (
            "The exact relation inside this reduced simulator is the parity rule above; "
            "the plotted state is a finite-energy broadened GKP codeword approximation."
        ),
    }


def _poisson_probability(mean: float, count: int) -> float:
    mean = max(0.0, float(mean))
    count = max(0, int(count))
    if mean == 0.0:
        return 1.0 if count == 0 else 0.0
    return float(np.exp(-mean + count * np.log(mean) - math.lgamma(count + 1)))


def _gbs_tractability_report(
    params: MachZehnderQDParams,
    port_probabilities: np.ndarray,
    output_covariance: np.ndarray | None,
) -> dict[str, object]:
    port_probabilities = np.asarray(port_probabilities, dtype=float)
    mode_count = int(port_probabilities.size)
    detected_means = params.detector_efficiency * np.clip(port_probabilities, 0.0, None)
    detected_total = float(np.sum(detected_means))
    max_mode_mean = float(np.max(detected_means)) if mode_count else 0.0
    if detected_total > 1e-15:
        collision_risk = float(np.sum(detected_means**2) / detected_total**2)
        participation_modes = float(detected_total**2 / (np.sum(detected_means**2) + 1e-15))
    else:
        collision_risk = 0.0
        participation_modes = 0.0

    photon_cutoff = int(max(1, math.ceil(detected_total + 4.0 * math.sqrt(detected_total + 1.0))))
    per_mode_cutoff = int(max(2, math.ceil(max_mode_mean + 4.0 * math.sqrt(max_mode_mean + 1.0))))
    exact_subspace_dimension = math.comb(mode_count + photon_cutoff, photon_cutoff)
    log10_subspace_dimension = float(np.log10(max(exact_subspace_dimension, 1)))
    log10_tensor_dimension = float(mode_count * np.log10(max(per_mode_cutoff, 1)))
    hafnian_dimension_estimate = int(2 * max(1, math.ceil(detected_total)))
    gaussian_resource = source_state_spec(params.source_state).gbs_resource
    covariance_tracking = bool(output_covariance is not None and gaussian_resource)

    if not gaussian_resource:
        tractability_class = "not_gbs_resource"
        recommendation = "Select a squeezed or heralded GKP source for GBS-style diagnostics."
    elif mode_count <= 8 and photon_cutoff <= 8 and log10_subspace_dimension <= 5.5:
        tractability_class = "comfortable"
        recommendation = "Exact small-cutoff checks and covariance diagnostics should be practical."
    elif mode_count <= 12 and photon_cutoff <= 14 and log10_subspace_dimension <= 8.5:
        tractability_class = "exploratory"
        recommendation = "Use reduced covariance scans; reserve exact Fock checks for sparse cases."
    elif mode_count <= 16 and photon_cutoff <= 24 and log10_subspace_dimension <= 12.0:
        tractability_class = "heavy"
        recommendation = "Full exact sampling is likely costly; use hafnian/cutoff tests selectively."
    else:
        tractability_class = "intractable"
        recommendation = "Reduce modes, squeezing, or target photon cutoff before exact sampling."

    return {
        "resource": "gaussian_boson_sampling" if gaussian_resource else "non_gbs_reference",
        "class": tractability_class,
        "mode_count": mode_count,
        "detected_mean_photons": detected_total,
        "max_mode_mean_photons": max_mode_mean,
        "participation_modes": participation_modes,
        "collision_risk": collision_risk,
        "photon_cutoff": photon_cutoff,
        "per_mode_cutoff": per_mode_cutoff,
        "exact_subspace_dimension": exact_subspace_dimension,
        "log10_exact_subspace_dimension": log10_subspace_dimension,
        "log10_tensor_cutoff_dimension": log10_tensor_dimension,
        "hafnian_dimension_estimate": hafnian_dimension_estimate,
        "covariance_tracking": covariance_tracking,
        "exact_sampling_feasible": tractability_class in {"comfortable", "exploratory"},
        "recommendation": recommendation,
    }


def _gaussian_covariance_derivation_report(
    params: MachZehnderQDParams,
    source_spec: SourceStateSpec,
    source_mode: np.ndarray,
    active_mode_indices: tuple[int, ...],
    collection_matrix: np.ndarray,
    input_covariance: np.ndarray | None,
    transfer: np.ndarray,
    output_covariance: np.ndarray | None,
    detector_covariance: np.ndarray | None,
    selected_port: int,
) -> dict[str, object]:
    mode_count = int(transfer.shape[0])
    detector_shape = tuple(detector_covariance.shape) if detector_covariance is not None else None
    equations = {
        "vacuum": "V_vac = I/(4)",
        "passive_map": "S(U) = [[Re U, -Im U], [Im U, Re U]] in interleaved q,p blocks",
        "loss_channel": "V' = S(U) V S(U)^T + (I - S(U)S(U)^T)/4",
        "detector_loss": "V_eta = L_eta V_out L_eta^T + (I-L_eta L_eta^T)/4",
        "distinguishability": (
            "V_eta,ij -> xi |G_ij|^2 V_eta,ij; V_eta,ii unchanged"
            if params.photon_overlap_gram_matrix
            else "V_xi = xi V_eta + (1-xi) direct_sum_k V_eta,k"
        ),
        "pnr_probability": "P(n)=haf(A_n)/(sqrt(det Q) product_k n_k!), A=X(I-Q^-1)",
        "threshold_probability": "P(c)=Tor(O_c)/sqrt(det Q), O=I-Q^-1",
    }
    if source_spec.coherent:
        return {
            "state": source_spec.value,
            "kind": "coherent_vacuum_covariance_with_displacement",
            "mode_count": mode_count,
            "source_covariance_shape": (2 * params.num_sources, 2 * params.num_sources),
            "input_covariance_shape": (2 * mode_count, 2 * mode_count),
            "output_covariance_shape": (2 * mode_count, 2 * mode_count),
            "detector_covariance_shape": (2, 2),
            "selected_port": int(selected_port),
            "active_source_mode_indices": active_mode_indices,
            "photon_indistinguishability": float(params.photon_indistinguishability),
            "gram_matrix_supplied": bool(params.photon_overlap_gram_matrix),
            "displacement_rule": "d_out = S(U C_eta) d_src; covariance remains vacuum under passive loss",
            "equations": equations,
            "derivation_steps": (
                "Set V_src = I/(4) for every source quadrature.",
                "Track coherent amplitude as displacement d rather than covariance excess noise.",
                "Apply collection, passive transfer, and detector loss; vacuum covariance is invariant.",
            ),
        }
    if source_spec.single_excitation:
        return {
            "state": source_spec.value,
            "kind": "non_gaussian_fock_state_no_covariance_closure",
            "mode_count": mode_count,
            "source_covariance_shape": None,
            "input_covariance_shape": None,
            "output_covariance_shape": None,
            "detector_covariance_shape": None,
            "selected_port": int(selected_port),
            "active_source_mode_indices": active_mode_indices,
            "photon_indistinguishability": float(params.photon_indistinguishability),
            "gram_matrix_supplied": bool(params.photon_overlap_gram_matrix),
            "equations": equations,
            "derivation_steps": (
                "A single Fock excitation is not closed under Gaussian covariance alone.",
                "The simulator propagates amplitudes/probabilities and uses the exact two-level detector density matrix.",
            ),
        }
    if (
        source_spec.value == "squeezed_gaussian"
        and params.source_sampling_mode != "simultaneous_modes"
    ):
        collection_vector = collection_matrix @ source_mode
        effective_collection = float(np.vdot(collection_vector, collection_vector).real)
        norm = float(np.linalg.norm(collection_vector))
        collected_mode = collection_vector / (norm + 1e-15)
        return {
            "state": source_spec.value,
            "kind": "single_collected_supermode_gaussian_covariance",
            "mode_count": mode_count,
            "source_squeeze_profile": (float(params.squeeze_parameter),),
            "active_source_mode_indices": active_mode_indices,
            "squeeze_angle": float(params.squeeze_angle),
            "collection_efficiency": effective_collection,
            "collected_mode": collected_mode,
            "input_covariance_shape": tuple(input_covariance.shape) if input_covariance is not None else None,
            "output_covariance_shape": tuple(output_covariance.shape) if output_covariance is not None else None,
            "detector_covariance_shape": detector_shape,
            "selected_port": int(selected_port),
            "photon_indistinguishability": float(params.photon_indistinguishability),
            "gram_matrix_supplied": bool(params.photon_overlap_gram_matrix),
            "transfer_shape": tuple(transfer.shape),
            "equations": {
                **equations,
                "source_block": "V_sq = R(theta) diag(e^-2r/4, e^2r/4) R(theta)^T",
                "basis_embedding": "V_basis[0:2,0:2]=V_sq; V_in = eta_c S(Q)V_basisS(Q)^T + (1-eta_c)I/4",
                "output": "V_out = S(U) V_in S(U)^T + V_loss",
            },
            "derivation_steps": (
                "Collect the selected source supermode into a normalized optical mode u.",
                "Complete u to a unitary Q and embed one squeezed quadrature block in that basis.",
                "Propagate V_in through the mesh transfer and detector-loss channel.",
            ),
        }
    squeezes = _source_state_squeeze_profile(
        params,
        source_spec,
        active_mode_indices,
    )
    source_blocks = tuple(
        {
            "mode": int(index),
            "r": float(squeeze_r),
            "Vq": float(0.25 * np.exp(-2.0 * squeeze_r)),
            "Vp": float(0.25 * np.exp(2.0 * squeeze_r)),
        }
        for index, squeeze_r in enumerate(squeezes)
    )
    return {
        "state": source_spec.value,
        "kind": (
            "heralded_gkp_background_multimode_gaussian_covariance"
            if source_spec.gkp
            else (
                "selected_multimode_squeezed_supermode_covariance"
                if source_spec.value == "squeezed_gaussian"
                else "array_squeezed_multimode_gaussian_covariance"
            )
        ),
        "mode_count": mode_count,
        "source_squeeze_profile": tuple(float(value) for value in squeezes),
        "active_source_mode_indices": active_mode_indices,
        "source_blocks": source_blocks,
        "squeeze_angle": float(params.squeeze_angle),
        "input_covariance_shape": tuple(input_covariance.shape) if input_covariance is not None else None,
        "output_covariance_shape": tuple(output_covariance.shape) if output_covariance is not None else None,
        "detector_covariance_shape": detector_shape,
        "selected_port": int(selected_port),
        "photon_indistinguishability": float(params.photon_indistinguishability),
        "gram_matrix_supplied": bool(params.photon_overlap_gram_matrix),
        "transfer_shape": tuple(transfer.shape),
        "equations": {
            **equations,
            "source_blocks": "V_src = blockdiag_j R(theta) diag(e^-2r_j/4, e^2r_j/4) R(theta)^T",
            "collection": "V_in = S(C_eta) V_src S(C_eta)^T + (I - S(C_eta)S(C_eta)^T)/4",
            "output": "V_out = S(U) V_in S(U)^T + (I - S(U)S(U)^T)/4",
            "gkp_background": "Heralded GKP uses V_out as the finite-energy Gaussian background covariance.",
        },
        "derivation_steps": (
            "Build one squeezed q,p covariance block per active QD-array supermode.",
            "Rotate the modal covariance into the physical cavity-rail basis.",
            "Apply the collection map C_eta as a lossy passive Gaussian channel.",
            "Apply the mesh transfer U and detector loss to obtain the selected-mode covariance.",
        ),
    }


def _density_matrix_formalism_report(
    params: MachZehnderQDParams,
    source_spec: SourceStateSpec,
    selected_amplitude: complex,
    detector_mean_photons: float,
    detector_covariance: np.ndarray | None,
    pnr_weight: float,
    gkp_feedforward_phase: float,
    gkp_logical_bit: int | None = None,
    input_photon_statistics: dict[str, object] | None = None,
) -> dict[str, object]:
    if source_spec.coherent:
        matrix, cutoff, retained = _coherent_density_matrix(selected_amplitude)
        return {
            "state": source_spec.value,
            "representation": "truncated_fock_density_matrix",
            "basis": f"|0> ... |{cutoff - 1}>",
            "source_operator": "rho_src = |alpha_src><alpha_src|",
            "selected_operator": "rho_k = |beta_k><beta_k| after passive transfer and detector loss",
            "selected_density_matrix": matrix,
            "trace": float(np.trace(matrix).real),
            "purity": float(np.trace(matrix @ matrix).real),
            "von_neumann_entropy": 0.0,
            "mean_photons": float(detector_mean_photons),
            "coherent_amplitude": complex(selected_amplitude),
            "fock_cutoff": cutoff,
            "retained_probability_before_renormalization": retained,
        }
    if source_spec.single_excitation:
        statistics = dict(input_photon_statistics or {})
        probabilities = np.asarray(
            statistics.get(
                "detector_probabilities",
                (1.0 - np.clip(detector_mean_photons, 0.0, 1.0), np.clip(detector_mean_photons, 0.0, 1.0), 0.0),
            ),
            dtype=float,
        )
        probabilities /= float(np.sum(probabilities)) + 1e-15
        matrix = np.diag(probabilities).astype(np.complex128)
        nonzero = probabilities[probabilities > 1e-15]
        entropy = float(-np.sum(nonzero * np.log2(nonzero)))
        return {
            "state": source_spec.value,
            "representation": "nonideal_three_level_fock_density_matrix",
            "basis": "|0>, |1>, |2>",
            "source_operator": "rho_src = sum_(n=0)^2 P_src(n)|n_psi><n_psi|",
            "selected_operator": "rho_k = sum_(n=0)^2 P_k(n)|n><n| after collection, transfer, and detector loss",
            "selected_density_matrix": matrix,
            "trace": float(np.trace(matrix).real),
            "purity": float(np.trace(matrix @ matrix).real),
            "von_neumann_entropy": entropy,
            "vacuum_probability": float(probabilities[0]),
            "single_photon_probability": float(probabilities[1]),
            "multiphoton_probability": float(np.sum(probabilities[2:])),
            "mean_photons": float(np.sum(np.arange(probabilities.size) * probabilities)),
            "input_photon_statistics": statistics,
        }
    if source_spec.gkp:
        background = _gaussian_density_operator_report(detector_covariance)
        base_fock = _squeezed_fock_expansion_report(
            background["effective_squeeze_r"],
            background["squeeze_angle"],
            photon_count_pattern=params.pnr_herald_pattern,
        )
        weight = float(np.clip(pnr_weight, 0.0, 1.0))
        approximate_purity = float(
            np.clip(weight**2 + (1.0 - weight) ** 2 * background["purity"], 0.0, 1.0)
        )
        return {
            "state": source_spec.value,
            "representation": "conditioned_gkp_gaussian_mixture",
            "basis": "continuous-variable GKP lattice plus Gaussian background",
            "source_operator": "rho_src = Pi_PNR rho_squeezed Pi_PNR / Tr(Pi_PNR rho_squeezed)",
            "selected_operator": "rho_k = w_GKP rho_GKP + (1-w_GKP) rho_bg",
            "trace": 1.0,
            "purity": approximate_purity,
            "von_neumann_entropy": None,
            "gkp_weight": weight,
            "background": background,
            "logical_bit": int(_gkp_codeword_bit(params) if gkp_logical_bit is None else gkp_logical_bit),
            "feedforward_phase": float(gkp_feedforward_phase),
            "mean_photons": float(detector_mean_photons),
            "fock_basis_expansion": {
                "kind": "finite_energy_gkp_with_count_conditioned_squeezed_proxy",
                "background_squeezed_proxy": base_fock,
                "count_conditioning": base_fock["photon_count_conditioning"],
            },
        }
    if source_spec.gaussian:
        report = _gaussian_density_operator_report(detector_covariance)
        report["fock_basis_expansion"] = _squeezed_fock_expansion_report(
            report["effective_squeeze_r"],
            report["squeeze_angle"],
            photon_count_pattern=params.pnr_herald_pattern if source_spec.array_squeezed else (),
        )
        report.update(
            {
                "state": source_spec.value,
                "representation": "gaussian_covariance_density_operator",
                "basis": "continuous quadrature density kernel",
                "source_operator": (
                    "rho_src = D(alpha) R(theta) S(r) rho_th S†(r) R†(theta) D†(alpha)"
                ),
                "selected_operator": "rho_k is fully specified by displacement d_k and covariance V_k",
                "mean_photons": float(detector_mean_photons),
            }
        )
        return report
    raise ValueError(f"Unsupported source_state for density formalism: {source_spec.value}")


def _coherent_density_matrix(amplitude: complex) -> tuple[np.ndarray, int, float]:
    mean = float(abs(amplitude) ** 2)
    cutoff = int(max(8, math.ceil(mean + 6.0 * math.sqrt(mean + 1.0))))
    coefficients = np.empty(cutoff, dtype=np.complex128)
    coefficients[0] = np.exp(-0.5 * mean)
    for n in range(1, cutoff):
        coefficients[n] = coefficients[n - 1] * amplitude / np.sqrt(float(n))
    retained = float(np.vdot(coefficients, coefficients).real)
    if retained > 1e-15:
        coefficients = coefficients / np.sqrt(retained)
    matrix = np.outer(coefficients, coefficients.conj())
    return matrix, cutoff, retained


def _gaussian_density_operator_report(covariance: np.ndarray | None) -> dict[str, object]:
    if covariance is None:
        covariance = 0.25 * np.eye(2)
    covariance = np.asarray(covariance, dtype=float)
    covariance = 0.5 * (covariance + covariance.T)
    determinant = max(float(np.linalg.det(covariance)), 1e-30)
    symplectic_eigenvalue = float(np.sqrt(determinant))
    purity = float(np.clip(1.0 / (4.0 * symplectic_eigenvalue), 0.0, 1.0))
    thermal_photons = max(0.0, 2.0 * symplectic_eigenvalue - 0.5)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.clip(eigenvalues, 1e-30, None)
    squeeze_r = float(0.25 * np.log(float(eigenvalues[-1] / eigenvalues[0])))
    squeeze_angle = float(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
    return {
        "representation": "gaussian_covariance_density_operator",
        "covariance": covariance,
        "trace": 1.0,
        "purity": purity,
        "von_neumann_entropy": _bosonic_entropy(thermal_photons),
        "symplectic_eigenvalue": symplectic_eigenvalue,
        "thermal_photons": thermal_photons,
        "effective_squeeze_r": squeeze_r,
        "squeeze_angle": squeeze_angle,
        "quadrature_kernel": (
            "rho(q,q') is the Gaussian kernel determined by V; "
            "equivalently rho = D R S rho_th S† R† D†"
        ),
    }


def _squeezed_fock_expansion_report(
    squeeze_r: float,
    squeeze_angle: float = 0.0,
    *,
    photon_count_pattern: tuple[int, ...] = (),
) -> dict[str, object]:
    squeeze_r = max(0.0, float(squeeze_r))
    cutoff = _fock_cutoff_for_squeezing(squeeze_r)
    coefficients, retained = _squeezed_vacuum_coefficients(
        squeeze_r,
        float(squeeze_angle),
        cutoff,
    )
    probabilities = np.abs(coefficients) ** 2
    subtraction_orders = (1, 2, 3)
    subtracted = {
        order: _photon_subtracted_expansion(coefficients, order)
        for order in subtraction_orders
    }
    total_count = int(sum(max(0, int(count)) for count in photon_count_pattern))
    counted = _photon_subtracted_expansion(coefficients, total_count) if total_count else None
    return {
        "kind": "squeezed_vacuum_fock_basis",
        "basis": f"|0> ... |{cutoff - 1}>",
        "cutoff": cutoff,
        "squeeze_r": squeeze_r,
        "squeeze_angle": float(squeeze_angle),
        "coefficients": coefficients,
        "probabilities": probabilities,
        "retained_probability_before_renormalization": retained,
        "parity": "even",
        "formula": (
            "c_2n = sqrt((2n)!)/(2^n n! sqrt(cosh r)) "
            "[-exp(i theta) tanh(r)]^n; c_odd = 0"
        ),
        "photon_subtracted": subtracted,
        "photon_count_conditioning": {
            "pattern": tuple(int(max(0, count)) for count in photon_count_pattern),
            "total_count": total_count,
            "proxy": counted,
            "interpretation": (
                "PNR counts are represented as an a^N squeezed-state proxy for "
                "the selected reduced mode; full multimode heralding requires a "
                "calibrated Fock backend."
            ),
        },
    }


def _fock_cutoff_for_squeezing(squeeze_r: float) -> int:
    mean = float(np.sinh(max(0.0, squeeze_r)) ** 2)
    cutoff = int(max(12, math.ceil(mean + 8.0 * math.sqrt(mean + 1.0))))
    if cutoff % 2:
        cutoff += 1
    return min(cutoff, 96)


def _squeezed_vacuum_coefficients(
    squeeze_r: float,
    squeeze_angle: float,
    cutoff: int,
) -> tuple[np.ndarray, float]:
    coefficients = np.zeros(int(cutoff), dtype=np.complex128)
    if cutoff <= 0:
        return coefficients, 0.0
    phase = -np.exp(1j * float(squeeze_angle)) * np.tanh(float(squeeze_r))
    coefficients[0] = 1.0 / np.sqrt(np.cosh(float(squeeze_r)))
    for n in range(1, (cutoff + 1) // 2):
        index = 2 * n
        previous = coefficients[index - 2]
        ratio = phase * np.sqrt((2 * n - 1) * (2 * n)) / (2.0 * n)
        coefficients[index] = previous * ratio
    retained = float(np.vdot(coefficients, coefficients).real)
    if retained > 1e-15:
        coefficients = coefficients / np.sqrt(retained)
    return coefficients, retained


def _photon_subtracted_expansion(
    base_coefficients: np.ndarray,
    subtractions: int,
) -> dict[str, object]:
    order = max(0, int(subtractions))
    base = np.asarray(base_coefficients, dtype=np.complex128)
    if order == 0:
        coefficients = base.copy()
        success_weight = float(np.vdot(coefficients, coefficients).real)
    else:
        coefficients = np.zeros_like(base)
        for n in range(0, max(0, base.size - order)):
            ladder_weight = math.sqrt(
                math.factorial(n + order) / max(1, math.factorial(n))
            )
            coefficients[n] = ladder_weight * base[n + order]
        success_weight = float(np.vdot(coefficients, coefficients).real)
        if success_weight > 1e-15:
            coefficients = coefficients / np.sqrt(success_weight)
    probabilities = np.abs(coefficients) ** 2
    parity = "even" if order % 2 == 0 else "odd"
    return {
        "operator": f"a^{order}" if order else "identity",
        "subtractions": order,
        "coefficients": coefficients,
        "probabilities": probabilities,
        "success_weight_before_renormalization": success_weight,
        "trace": float(np.sum(probabilities)),
        "parity": parity,
        "mean_photons": float(np.sum(np.arange(base.size) * probabilities)),
    }


def _binary_entropy(probability: float) -> float:
    p = float(np.clip(probability, 0.0, 1.0))
    values = [p, 1.0 - p]
    return float(-sum(value * np.log(value) for value in values if value > 1e-15))


def _bosonic_entropy(mean_photons: float) -> float:
    n = max(0.0, float(mean_photons))
    if n <= 1e-15:
        return 0.0
    return float((n + 1.0) * np.log(n + 1.0) - n * np.log(n))


def _mode_covariance(covariance: np.ndarray, mode: int) -> np.ndarray:
    start = 2 * mode
    return covariance[start : start + 2, start : start + 2]


def _one_body_matrix_from_covariance(covariance: np.ndarray) -> np.ndarray:
    """Convert interleaved q,p covariance blocks to ``<a_i^dagger a_j>``."""

    covariance = np.asarray(covariance, dtype=float)
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
        raise ValueError("covariance must be square")
    if covariance.shape[0] % 2:
        raise ValueError("covariance dimension must contain q,p pairs")
    mode_count = covariance.shape[0] // 2
    one_body = np.zeros((mode_count, mode_count), dtype=np.complex128)
    for left in range(mode_count):
        q_left, p_left = 2 * left, 2 * left + 1
        for right in range(mode_count):
            q_right, p_right = 2 * right, 2 * right + 1
            one_body[left, right] = (
                covariance[q_left, q_right]
                + covariance[p_left, p_right]
                + 1j
                * (
                    covariance[q_left, p_right]
                    - covariance[p_left, q_right]
                )
                - (0.5 if left == right else 0.0)
            )
    one_body = 0.5 * (one_body + one_body.conj().T)
    eigenvalues, eigenvectors = np.linalg.eigh(one_body)
    return eigenvectors @ np.diag(np.clip(eigenvalues, 0.0, None)) @ eigenvectors.conj().T


def _gaussian_mode_photons(covariance: np.ndarray) -> np.ndarray:
    mode_count = covariance.shape[0] // 2
    return np.array(
        [
            max(0.0, float(np.trace(_mode_covariance(covariance, mode)) - 0.5))
            for mode in range(mode_count)
        ]
    )


def _rotate_covariance(covariance: np.ndarray, angle: float) -> np.ndarray:
    if covariance is None:
        raise ValueError("no detector covariance is available")
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    return rotation @ covariance @ rotation.T


def _multimode_coupler_layer(num_modes: int, *, start_pair: int) -> np.ndarray:
    layer = np.eye(num_modes, dtype=np.complex128)
    splitter = np.array([[1.0, 1j], [1j, 1.0]], dtype=np.complex128) / np.sqrt(2.0)
    for upper in range(start_pair, num_modes - 1, 2):
        layer[upper : upper + 2, upper : upper + 2] = splitter
    return layer


def _multimode_coupler_layer_count(params: MachZehnderQDParams) -> int:
    if params.mesh_coupler_layers > 0:
        return int(params.mesh_coupler_layers)
    if params.num_sources <= 1:
        return 0
    return params.num_sources


def _multimode_coupler_stack(
    num_modes: int,
    *,
    start_layer: int,
    stop_layer: int,
) -> np.ndarray:
    stack = np.eye(num_modes, dtype=np.complex128)
    for layer_index in range(start_layer, stop_layer):
        layer = _multimode_coupler_layer(num_modes, start_pair=layer_index % 2)
        stack = layer @ stack
    return stack


def _multimode_phase_matrix(
    num_modes: int,
    phase: float,
    profile: str = "linear",
) -> np.ndarray:
    if num_modes <= 1:
        return np.eye(num_modes, dtype=np.complex128)
    centered = np.arange(num_modes, dtype=float) - 0.5 * (num_modes - 1)
    normalized = centered / max(float(np.max(np.abs(centered))), 1.0)
    if profile == "alternating":
        pattern = np.where(np.arange(num_modes) % 2 == 0, 1.0, -1.0)
    elif profile == "quadratic":
        pattern = normalized**2
        pattern -= float(np.mean(pattern))
    elif profile == "common":
        pattern = np.ones(num_modes, dtype=float)
    else:
        pattern = normalized
    phases = float(phase) * pattern
    return np.diag(np.exp(1j * phases)).astype(np.complex128)


def _source_array_modes(params: MachZehnderQDParams) -> tuple[np.ndarray, np.ndarray]:
    count = params.num_sources
    center = 0.5 * (count - 1)
    detuning = params.detuning_gradient * (np.arange(count) - center)
    hamiltonian = np.diag(detuning)
    if count > 1 and params.source_coupling > 0:
        coupling = -params.source_coupling * np.ones(count - 1)
        hamiltonian += np.diag(coupling, 1) + np.diag(coupling, -1)
    eigenvalues, eigenvectors = np.linalg.eigh(hamiltonian)
    for mode_index in range(count):
        peak = int(np.argmax(np.abs(eigenvectors[:, mode_index])))
        if eigenvectors[peak, mode_index] < 0:
            eigenvectors[:, mode_index] *= -1.0
    return eigenvalues, eigenvectors


def _active_source_mode_indices(params: MachZehnderQDParams) -> tuple[int, ...]:
    """Return the source supermodes participating in the current realization."""

    if params.source_sampling_mode != "simultaneous_modes":
        return (int(params.source_mode_index),)
    configured = tuple(int(index) for index in params.source_mode_indices)
    return configured or tuple(range(params.num_sources))


def _simultaneous_source_shape(
    params: MachZehnderQDParams,
    source_modes: np.ndarray,
    active_mode_indices: tuple[int, ...],
) -> np.ndarray:
    """Build a normalized equal-power coherent superposition of array modes."""

    indices = np.asarray(active_mode_indices, dtype=int)
    phases = np.exp(1j * params.source_phase_step * np.arange(indices.size))
    modal_coefficients = phases / np.sqrt(max(indices.size, 1))
    shape = source_modes[:, indices].astype(np.complex128) @ modal_coefficients
    return shape / (float(np.linalg.norm(shape)) + 1e-15)


def _source_state_squeeze_profile(
    params: MachZehnderQDParams,
    source_spec: SourceStateSpec,
    active_mode_indices: tuple[int, ...],
) -> np.ndarray:
    """Return squeezing per QD supermode, with inactive selected modes in vacuum."""

    if not source_spec.gaussian:
        return np.zeros(params.num_sources, dtype=float)
    if source_spec.value == "squeezed_gaussian":
        profile = np.zeros(params.num_sources, dtype=float)
        profile[list(active_mode_indices)] = float(params.squeeze_parameter)
        return profile
    base = _source_squeeze_profile(params)
    if params.source_sampling_mode != "simultaneous_modes":
        return base
    profile = np.zeros(params.num_sources, dtype=float)
    profile[list(active_mode_indices)] = base[list(active_mode_indices)]
    return profile


def _collection_matrix(
    num_sources: int,
    efficiency: float,
    *,
    multimode: bool = False,
) -> np.ndarray:
    if multimode:
        return np.sqrt(efficiency) * np.eye(num_sources, dtype=np.complex128)
    if num_sources == 1:
        return np.sqrt(efficiency) * np.array(
            [[1.0 / np.sqrt(2.0)], [1j / np.sqrt(2.0)]],
            dtype=np.complex128,
        )
    indices = np.arange(num_sources)
    row_zero = np.ones(num_sources, dtype=np.complex128) / np.sqrt(num_sources)
    row_one = np.exp(-2j * np.pi * indices / num_sources) / np.sqrt(num_sources)
    return np.sqrt(efficiency) * np.stack((row_zero, row_one), axis=0)

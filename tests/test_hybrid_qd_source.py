import numpy as np
import pytest

from cavity_pr_opt.benchmarks.hybrid_qd_source import (
    HybridQDSourceParams,
    build_reduced_hybrid_qd_source,
)
from cavity_pr_opt.benchmarks.mach_zehnder_qd import (
    MachZehnderQDParams,
    solve_mach_zehnder_qd,
)


def test_reduced_hybrid_source_contract_is_normalized_and_mzi_ready():
    contract = build_reduced_hybrid_qd_source()

    assert contract.mzi_ready is True
    assert sum(contract.source_probabilities) == pytest.approx(1.0)
    assert min(contract.source_probabilities) >= 0.0
    assert contract.emission_probability == pytest.approx(
        1.0 - contract.source_probabilities[0]
    )
    assert contract.mean_photons_per_pulse == pytest.approx(
        contract.source_probabilities[1] + 2.0 * contract.source_probabilities[2]
    )
    assert contract.g2_zero == pytest.approx(
        2.0 * contract.source_probabilities[2] / contract.mean_photons_per_pulse**2
    )
    assert np.trapezoid(
        np.abs(contract.temporal_mode) ** 2, contract.temporal_time_ns
    ) == pytest.approx(1.0)
    assert np.trapezoid(
        np.abs(contract.spectral_mode) ** 2, contract.spectral_detuning_ghz
    ) == pytest.approx(1.0)


def test_filter_and_background_metadata_follow_reduced_model_conventions():
    contract = build_reduced_hybrid_qd_source(
        HybridQDSourceParams(background_mean_per_pulse=0.0)
    )
    metadata = contract.metadata

    assert metadata["exciton_transmission"] == pytest.approx(0.5)
    assert metadata["g2_zero"] == pytest.approx(metadata["g2_dot"])
    assert "not a two-time-correlation" in metadata["g2_status"]
    assert "engineering extension" in metadata["mode_extension_status"]
    assert metadata["provenance"]["upstream_repository"].endswith("qd-photon-sim")


def test_hybrid_contract_drives_mzi_source_statistics():
    result = solve_mach_zehnder_qd(
        MachZehnderQDParams(
            source_state="hybrid_qd_reduced",
            hybrid_qd_mean_loading=0.35,
            hybrid_qd_linewidth_mev=0.15,
            hybrid_qd_lifetime_ns=0.8,
            hybrid_qd_background_mean=0.01,
            residual_convergence_enabled=False,
            sampling_shots=32,
            field_nx=80,
            field_ny=50,
        )
    )

    contract = result.source_contract
    assert contract is not None and contract.mzi_ready
    assert result.source_power == pytest.approx(contract.mean_photons_per_pulse)
    assert result.input_photon_statistics["source_probabilities"] == pytest.approx(
        contract.source_probabilities
    )
    assert result.input_photon_statistics["source_g2_zero"] == pytest.approx(
        contract.g2_zero
    )
    assert result.input_photon_statistics["source_contract_mzi_ready"] is True

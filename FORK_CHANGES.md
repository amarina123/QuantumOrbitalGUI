# Fork Changes

This repository extends a QD-array Mach-Zehnder simulator originally written by
**Jack Dusch** (UNM, QCap project). This file lists what this fork changed and
where to find it. Everything is a classical simulation.

## The problem

In the original simulator, the collection step is a 2 x N matrix, so the light
from N QD cavities is projected onto only two channels and sent through a
two-port interferometer. Light that is not in those two combinations of cavity
modes is not collected, and this gets worse as cavities are added.

Collected light for a single-excitation source with collection eta = 0.9, read
from the status line of each app:

| QD cavities | Original | This fork |
| --- | --- | --- |
| 5 | 0.85445 | 0.9000 |
| 16 | 0.55248 | 0.9000 |

In this fork the collected light equals the set efficiency (0.9) for any N. The
remaining 0.1 is the set collection loss, and the circuit itself has zero loss.

## What changed

All code is in
`cavity_pr_opt_package/cavity_pr_opt/cavity_pr_opt/benchmarks/mach_zehnder_qd.py`
unless noted.

1. **Collection.** `_collection_matrix(..., multimode=True)` returns
   `sqrt(eta) * I_N`, so each cavity keeps its own channel. The original 2 x N
   matrix is still in the same function for the two-output path.
2. **Mesh.** `_multimode_coupler_layer`, `_multimode_coupler_stack` and
   `_multimode_phase_matrix` build layers of adjacent 50/50 couplers
   (`B = (I + iX) / sqrt(2)` on each pair) and multiply them into one transfer
   matrix. The default depth gives `N(N - 1) / 2` couplers, for example 10 for
   5 cavities and 120 for 16. GUI label: `Multimode mesh`; code name:
   `circuit_kind = "multimode_identity"`.
3. **Gaussian covariance path for N modes.** Functions that were written for
   exactly two modes now read the size from their input:
   `_symplectic_from_unitary` (now uses `_symplectic_from_linear_map`),
   `_passive_gaussian_channel`, `_gaussian_mode_photons` and
   `_collected_squeezed_covariance`.
4. **Array of squeezed sources.** `_collected_array_squeezed_covariance` is new.
   It builds an independently squeezed vacuum state in each cavity
   (GUI label `Amplitude-squeezed array`).
5. **Source-state registry.** `SourceStateSpec`, `SOURCE_STATE_SPECS` and
   `source_state_spec` replace a hard-coded list of three names. The registry
   describes six states, and validation, the GUI dropdown and the solver read
   from it.
6. **Interface** (`src/gui/`, `src/visualization/`). The Network view draws one
   line per cavity into the mesh and lists one output port per channel. The
   detector view shows one Wigner plot per output port plus a combined plot.

## Differences to be aware of

- The phase-shifter boxes drawn in the Network view are a schematic. The code
  applies a single phase matrix between two coupler stacks, and at arm phase 0
  it is the identity.
- The `Integrated directional couplers` circuit in this fork also keeps one
  channel per cavity when N >= 2 (`_circuit_mode_count`), so it does not
  reproduce the original's two-channel collection.
- The heralded GKP source is a simulation-level model. Hafnian-based
  probabilities are computed up to a photon cutoff; large-scale Gaussian boson
  sampling is not run.

## Tests

72 tests pass on NumPy 2.3.5 and Python 3.13:

```bash
python -m pytest -q tests/test_mach_zehnder_qd.py tests/test_hybrid_qd_source.py tests/test_unitary_programming.py
```

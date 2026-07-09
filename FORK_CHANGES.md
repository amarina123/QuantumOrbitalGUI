# Fork Changes

This repository is a fork of an earlier QuantumOrbitalGUI project. The original
project provided a PyQt6-based visualization environment for quantum orbitals,
projection observables, and several reduced photonic/field benchmark solvers.

This fork keeps that foundation and adds a new programmable photonic
interferometer simulator centered on the **QD Array / Mach-Zehnder Wigner
Modes** workflow.

## Original Baseline

The original version already included:

- analytic hydrogenic orbital visualization,
- numerical toy wavefunction evolution,
- 2D projection-kernel observables,
- cavity/waveguide photonic response views,
- plane-wave dielectric and potential barrier tests,
- guided-volume mode visualization,
- coupled cavity/waveguide reduced mode visualization,
- polyharmonic Robin boundary experiments,
- Van der Pauw / Hall sheet reduced solver infrastructure.

## Main Additions In This Fork

### Multimode QD/MZI Architecture

The QD-array Mach-Zehnder workflow was expanded from a reduced two-port view
into an N-input/N-output multimode interferometer model.

New behavior:

- one optical channel per QD cavity,
- selectable source supermodes,
- N-output port response,
- multimode Wigner and waveform diagnostics,
- integrated field 2D and intensity surface 3D views that represent N-channel
  mesh behavior.

### Universal MZI Mesh Formula

Automatic multimode mesh mode now follows the triangular universal
interferometer count:

```text
MZI cells = N(N - 1) / 2
phase shifters = 4 x MZI cells = 2N(N - 1)
```

Examples:

```text
N = 4 -> 6 MZIs, 24 phase shifters
N = 5 -> 10 MZIs, 40 phase shifters
N = 8 -> 28 MZIs, 112 phase shifters
```

The network tab draws staggered 50/50 MZI cells. Each active cell shows two
phase shifters before the 50/50 region and two phase shifters after it.

### Adjustable Mesh Depth

The GUI includes a `Mesh layers` control. When set to `0`, the simulator uses
the automatic triangular mesh. Positive values override the automatic depth for
experiments with shallower or deeper staggered meshes.

### New Source States

The source-state menu now includes:

- `Single-excitation array`
- `Coherent array`
- `Squeezed Gaussian array`
- `Amplitude-squeezed array`
- `Heralded GKP array`

The amplitude-squeezed and heralded-GKP modes use a squeezing-in-dB control.
The default paper-style behavior uses:

```text
primary squeeze = 10 dB
secondary squeeze = 8 dB
```

For four QD/source modes, this corresponds to:

```text
[10 dB, 10 dB, 8 dB, 8 dB]
```

### Finite-Energy GKP Diagnostics

This fork adds a `Partial measurement / GKP` diagnostics tab.

It includes:

- finite-energy square-lattice GKP codeword curves,
- logical `|0_L>` and `|1_L>` likelihoods,
- partial q-measurement marginal,
- post-selection probability,
- syndrome/correction estimate,
- ideal infinite-energy comb reference overlay.

The perfect comb is used only as a reference overlay. Probability calculations
use the finite-energy GKP model, because the ideal infinite-energy comb is not
normalizable.

### Wigner And Detector Extensions

The Wigner and waveform detector views were extended so that multimode mesh
outputs are represented across N ports instead of only a two-port detector
state.

The simulator now distinguishes:

- positive Gaussian Wigner functions for coherent/squeezed Gaussian resources,
- Wigner negativity from non-Gaussian single-excitation and heralded-GKP
  models,
- detector efficiency effects,
- selected-port and multimode strip views.

### GBS Direction

The fork adds an architectural path toward Gaussian boson sampling experiments:

```text
QD/source array
-> amplitude-squeezed inputs
-> N x N MZI mesh
-> output covariance / Wigner diagnostics
-> detector and GKP analysis
```

The intended GBS relationship is:

```text
A = U diag(tanh(r_1), tanh(r_2), ..., tanh(r_N)) U^T
```

where `U` is the programmed interferometer unitary and `r_i` are squeezing
parameters. This fork visualizes the mesh and squeezed-state propagation, but
does not yet implement exact Hafnian sampling or full photon-number-resolving
statistics.

## Before / After Summary

| Area | Original Version | This Fork |
| --- | --- | --- |
| QD/MZI routing | Reduced/two-port behavior | N-input/N-output multimode mesh |
| Mesh scaling | No triangular universal mesh count | `N(N - 1)/2` MZI cells |
| Phase shifters | Limited visual model | `4` phase shifters per MZI cell |
| Source states | Coherent/single/squeezed-style diagnostics | Adds amplitude-squeezed and heralded-GKP modes |
| Wigner views | Selected detector-state diagnostics | Multimode strips and GKP decode view |
| GKP support | Not present or conceptual | Finite-energy GKP Wigner and ideal-comb overlay |
| GBS path | Planning/documentation level | Squeezed inputs + mesh unitary diagnostics |
| Tests | Existing benchmark coverage | Added MZI/GKP/mesh formula regression tests |

## Important Files Changed Or Added

Core QD/MZI/GKP files:

```text
cavity_pr_opt_package/cavity_pr_opt/cavity_pr_opt/benchmarks/mach_zehnder_qd.py
src/adapters/mach_zehnder_qd_adapter.py
src/visualization/mach_zehnder_qd_widget.py
src/gui/main_window.py
tests/test_mach_zehnder_qd.py
```

Documentation:

```text
README.md
FORK_CHANGES.md
DEMO_GUIDE.md
docs/mach_zehnder_qd.md
docs/integrated_photonic_gbs_path.md
```

## Limitations

This fork is still a classical simulation and visualization environment.

It does not yet include:

- exact photon-number-resolving herald simulation,
- Hafnian-based GBS output sampling,
- fabricated-device calibration,
- full-vector Maxwell/FDTD propagation through the whole MZI mesh,
- feedforward control or measured modulator transfer functions.

The new GKP source is a finite-energy simulation model designed for diagnostics
and visualization. It is not a claim of experimentally generated GKP states.

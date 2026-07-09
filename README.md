# QuantumOrbitalGUI

QuantumOrbitalGUI is a Python/PyQt6 scientific visualization app for quantum
orbital states, reduced photonic devices, waveguide/cavity benchmarks, and an
interactive QD-array programmable-interferometer simulator.

The current centerpiece is the **QD Array / Mach-Zehnder Wigner Modes** module:
an N-mode coupled QD-cavity source feeding a programmable multimode
Mach-Zehnder interferometer mesh with Wigner, squeezing, finite-energy GKP, and
detector diagnostics.

This is a classical simulation and visualization tool. It is meant for model
building, architecture exploration, and portfolio demonstration; it is not a
physical quantum processor or a full Maxwell/FDTD/GBS sampler.

## Fork Summary: Original Version vs. This Version

This repository is a fork of an earlier QuantumOrbitalGUI project. The original
version focused on orbital visualization and reduced photonic/field benchmark
views. This fork keeps that foundation and adds a substantially expanded
programmable photonic-interferometer workflow.

### Original Baseline

The original app already provided the general PyQt6 visualization framework and
several physics/field modes, including:

- analytic hydrogenic orbital visualization,
- numerical toy evolution,
- 2D projection-kernel observables,
- cavity/waveguide photonic response views,
- plane-wave dielectric and potential barrier tests,
- guided-volume and coupled-cavity/waveguide reduced mode views,
- polyharmonic Robin boundary experiments,
- Van der Pauw / Hall sheet reduced solver infrastructure.

### Added In This Fork

The main new contribution in this fork is the expanded **QD Array /
Mach-Zehnder Wigner Modes** system. Major additions include:

- N-input/N-output multimode mesh behavior instead of collapsing all QD sources
  into two ports.
- A universal triangular MZI mesh count:

  ```text
  MZIs = N(N - 1) / 2
  phase shifters = 2N(N - 1)
  ```

- Network drawing of staggered 50/50 MZI cells with four phase shifters per
  cell.
- Adjustable mesh depth for experiments, while automatic mode follows the
  triangular formula.
- Multimode integrated-field 2D and intensity-surface 3D views that show
  transfer regions across the N-mode mesh.
- Multimode output Wigner strips and waveform-detector views.
- Port-response and source-supermode behavior extended to N outputs.
- Amplitude-squeezed array source model with dB squeezing controls.
- Heralded finite-energy GKP source model with Wigner negativity.
- Partial-measurement / GKP tab with logical `|0_L>` / `|1_L>` likelihoods,
  syndrome/correction estimates, post-selection probability, and ideal comb
  reference overlay.
- Paper-style squeezing preset behavior using `10 dB` and `8 dB` source groups.
- Tests for multimode mesh unitarity/conservation, triangular MZI count,
  amplitude-squeezed covariance, and finite-energy GKP Wigner negativity.

### Before / After At A Glance

| Area | Original Version | This Fork |
| --- | --- | --- |
| QD/MZI routing | Reduced/two-port MZI behavior | N-port multimode mesh |
| Mesh scaling | Not a universal N x N mesh | `N(N - 1)/2` MZI cells |
| Phase shifters | Limited visual/control model | `4` phase shifters per MZI cell |
| Source states | Coherent/single/squeezed-style diagnostics | Adds amplitude-squeezed and heralded GKP modes |
| Wigner views | Selected detector-state diagnostics | Multimode strips plus GKP decode view |
| GKP support | Not present or only conceptual | Finite-energy GKP Wigner and ideal-comb overlay |
| GBS direction | Planning/documentation level | Architecture path with squeezed inputs and mesh unitary diagnostics |
| Tests | Existing benchmark coverage | Added MZI/GKP/mesh formula regression tests |

## Highlights

- Analytic hydrogenic orbital visualization with 3D observables and 2D
  projection views.
- Scalar and vector electromagnetic slab/barrier benchmarks.
- Guided-volume and coupled-cavity/waveguide mode solvers.
- Polyharmonic Robin boundary-design experiments.
- Van der Pauw / Hall sheet reduced solver.
- QD-array source-supermode solver feeding integrated and multimode MZI
  circuits.
- Programmable N x N triangular MZI mesh using the universal count
  `N(N - 1) / 2` MZI cells.
- Per-cell phase-shifter visualization with `4` phase shifters per MZI cell,
  so the automatic mesh reports `2N(N - 1)` phase shifters.
- Integrated field 2D and intensity-surface 3D views for optical propagation.
- Output Wigner, waveform detector, port response, source-supermode, and
  partial-measurement/GKP diagnostics.
- Coherent, single-excitation, squeezed Gaussian, amplitude-squeezed array, and
  heralded finite-energy GKP source models.

## Setup

Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
```

## Run

```bash
python src/main.py
```

## Main GUI Modes

The mode selector includes:

- `Analytic Orbital`
- `Numerical Evolution`
- `Cavity / Waveguide Photonic Response`
- `Polyharmonic Robin Boundary Design`
- `Plane Wave / Dielectric Barrier Test`
- `Plane Wave / Potential Barrier Test`
- `Van der Pauw / Hall Sheet Solver`
- `3D Maxwell E/H/B Dielectric Slab`
- `3D Guided Volume Modes / Fiber`
- `3D Coupled Cavity / Waveguide Modes`
- `QD Array / Mach-Zehnder Wigner Modes`

## QD Array / Mach-Zehnder Wigner Modes

This module models a nearest-neighbor coupled QD-cavity source array and routes
the selected source supermode through one of several optical circuits:

- `Multimode mesh`
- `Integrated directional couplers`
- `Ideal matrix`

The multimode mesh keeps one optical input/output channel per QD cavity. In
automatic mode, it uses the triangular universal-interferometer scaling:

```text
MZI cells = N(N - 1) / 2
phase shifters = 4 x MZI cells = 2N(N - 1)
```

For example:

```text
N = 4 -> 6 MZIs, 24 phase shifters
N = 5 -> 10 MZIs, 40 phase shifters
N = 8 -> 28 MZIs, 112 phase shifters
```

The mesh is drawn as staggered adjacent 50/50 MZI cells. Each active cell shows
two phase shifters before the 50/50 region and two phase shifters after it.
The `Mesh layers` control can override the automatic depth for experiments.

### Source States

The source-state menu supports:

- `Single-excitation array`
- `Coherent array`
- `Squeezed Gaussian array`
- `Amplitude-squeezed array`
- `Heralded GKP array`

The amplitude-squeezed and heralded-GKP modes use squeezing in dB. The default
paper-style preset is:

```text
primary squeeze = 10 dB
secondary squeeze = 8 dB
```

For a four-source case this behaves like:

```text
[10 dB, 10 dB, 8 dB, 8 dB]
```

The squeezing conversion is:

```text
r = squeeze_dB * ln(10) / 20
```

Amplitude squeezing uses the q quadrature by default. The model propagates
Gaussian covariance through the passive optical network. The heralded GKP mode
adds a finite-energy non-Gaussian GKP Wigner model with visible negativity.

### Diagnostics Tabs

The MZI/QD widget includes:

- `Network`: QD array, N x N mesh, MZI/phase-shifter layout, output ports.
- `Integrated field 2D`: complex optical field across the circuit.
- `Intensity surface 3D`: normalized intensity surface with phase coloring.
- `Output Wigner`: selected-port or multimode Wigner diagnostics.
- `Waveform detector`: detector-facing phase-space waveform display.
- `Partial measurement / GKP`: finite-energy square-lattice GKP decode,
  logical `|0_L>` / `|1_L>` likelihoods, correction syndrome, post-selection
  probability, and perfect-comb reference overlay.
- `Port response`: phase-scan fringes and output port probabilities.
- `Source supermodes`: QD-array eigenmode spectrum and selected-mode weights.

## GKP And GBS Direction

The app now contains the pieces needed to explore a photonic path toward
Gaussian boson sampling and GKP-state diagnostics:

```text
QD-cavity array
-> source supermodes
-> amplitude-squeezed inputs
-> N x N MZI mesh
-> output covariance / Wigner state
-> detector and GKP diagnostics
```

For GBS-style work, the intended linear-optics relationship is:

```text
A = U diag(tanh(r_1), tanh(r_2), ..., tanh(r_N)) U^T
```

where `U` is the programmed interferometer unitary and `r_i` are squeezing
parameters. The current app visualizes and propagates the squeezed resources
and mesh response. It does not yet implement an exact Hafnian-based sampler or
explicit photon-number-resolving herald-pattern simulation.

## Important Files

Core app:

```text
src/main.py
src/gui/main_window.py
src/visualization/
src/adapters/
```

QD/MZI/GKP implementation:

```text
cavity_pr_opt_package/cavity_pr_opt/cavity_pr_opt/benchmarks/mach_zehnder_qd.py
src/adapters/mach_zehnder_qd_adapter.py
src/visualization/mach_zehnder_qd_widget.py
tests/test_mach_zehnder_qd.py
```

Shared local package:

```text
shared_wave/
cavity_pr_opt_package/cavity_pr_opt/
```

Documentation:

```text
docs/mach_zehnder_qd.md
docs/integrated_photonic_gbs_path.md
docs/photonics_validation.md
docs/model_taxonomy.md
```

## Tests

Run the main test suite:

```bash
PYTHONPATH=shared_wave:cavity_pr_opt_package/cavity_pr_opt:. pytest -q
```

Run only the QD/MZI/GKP tests:

```bash
PYTHONPATH=shared_wave:cavity_pr_opt_package/cavity_pr_opt:. pytest -q tests/test_mach_zehnder_qd.py
```

Recent QD/MZI tests cover:

- beam-splitter unitarity,
- collected-power conservation,
- Wigner negativity for non-Gaussian states,
- squeezed-Gaussian covariance propagation,
- multimode mesh output dimensions,
- automatic triangular MZI count `N(N - 1) / 2`,
- amplitude-squeezed array covariance,
- finite-energy heralded-GKP Wigner negativity.

## Repository Hygiene

Recommended files for GitHub:

```text
README.md
requirements.txt
requirements-dev.txt
.gitignore
src/
tests/
docs/
shared_wave/
cavity_pr_opt_package/cavity_pr_opt/
```

Do not commit generated or bulky local artifacts:

```text
dist/
build/
__pycache__/
.pytest_cache/
*.zip
*.pyc
.DS_Store
notebooks/        # optional; large in this workspace
reference_papers/ # only include if redistribution is allowed
```

## Current Limitations

- The numerical evolution mode is pedagogical and dimensionless.
- Photonic field views are reduced scalar/coupled-mode reconstructions unless
  explicitly described as vector slab references.
- Guided-volume and coupled-cavity modes use reduced effective-index/scalar
  models, not full-vector open-boundary Maxwell solvers.
- The multimode MZI mesh is a classical linear-optics simulation. It models
  unitary routing, squeezing covariance, Wigner diagnostics, and finite-energy
  GKP visualization, but it is not a physical quantum processor.
- The heralded GKP source is a simulation-level finite-energy Wigner model. It
  does not yet perform exact photon-number-resolving herald sampling.
- The GBS direction is architectural: the app does not yet compute Hafnians,
  threshold/collision sampling distributions, or full PNR detector statistics.
- Loss, fabrication imperfections, phase drift, mode mismatch, and calibrated
  modulator transfer functions are simplified.

## Portfolio Framing

For a maker/research portfolio, the strongest framing is:

> An interactive computational photonics simulator for programmable MZI meshes,
> squeezed-state routing, Wigner diagnostics, and finite-energy GKP-state
> visualization.

Good demo shots:

- the N x N mesh showing `N(N - 1) / 2` MZIs,
- integrated field 2D and intensity surface 3D,
- output Wigner negativity,
- partial-measurement/GKP tab with finite-energy codeword curves and ideal-comb
  overlay,
- source-supermode and port-response tabs responding to phase and squeezing
  changes.

# QuantumOrbitalGUI

QuantumOrbitalGUI is a Python/PyQt6 scientific visualization app for quantum
orbital states, reduced photonic devices, waveguide/cavity benchmarks, and an
interactive QD-array programmable-interferometer simulator.

The current centerpiece is the **QD Array / Mach-Zehnder Wigner Modes** module:
an N-mode coupled QD-cavity source feeding a multimode mesh of 50/50
directional couplers, with Wigner, squeezing, and detector diagnostics.

This is a classical simulation and visualization tool. It is meant for model
building and architecture exploration; it is not a
physical quantum processor or a full Maxwell/FDTD/GBS sampler.

## Credits

The QD-array Mach-Zehnder simulator in this repository was originally written
by **Jack Dusch** (PhD student, University of New Mexico, QCap project), who
approved publishing this fork. This fork was developed by amarina123 as part of
an internship on the same project.

## What This Fork Changes

The original simulator collects light from the QD cavities with a two-row
matrix and sends it through a two-port interferometer, so with N cavities only
two combinations of the cavity modes are collected. This fork keeps one optical
channel per cavity (`C = I_N`, scaled by `sqrt(eta)`) and routes the channels
through a mesh of `N(N - 1) / 2` staggered 50/50 directional couplers.

| Single-excitation source, collection eta = 0.9 | Original (2 outputs) | This fork |
| --- | --- | --- |
| 5 cavities, collected light | 0.854 | 0.900 |
| 16 cavities, collected light | 0.552 | 0.900 |

The original values are read from the original app's status line. In this fork
the collected light equals the set efficiency for any N; the remaining 0.1 is
the set collection loss, not loss in the circuit.

See [FORK_CHANGES.md](FORK_CHANGES.md) for the list of changes and where they
are in the code.

## Highlights

- Analytic hydrogenic orbital visualization with 3D observables and 2D
  projection views.
- Scalar and vector electromagnetic slab/barrier benchmarks.
- Guided-volume and coupled-cavity/waveguide mode solvers.
- Polyharmonic Robin boundary-design experiments.
- Van der Pauw / Hall sheet reduced solver.
- QD-array source-supermode solver feeding integrated and multimode MZI
  circuits.
- Multimode mesh of `N(N - 1) / 2` staggered 50/50 directional couplers, one
  channel per QD cavity.
- Integrated field 2D and intensity-surface 3D views for optical propagation.
- Output Wigner, waveform detector, port response, source-supermode, and
  partial-measurement/GKP diagnostics.
- Six source states: single-excitation, hybrid QD (reduced), coherent, squeezed
  Gaussian, amplitude-squeezed array, and an experimental heralded GKP model.

## Setup

Python 3.10 or newer is recommended (last verified from a fresh clone with
Python 3.13). Create a virtual environment and install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

`requirements-dev.txt` installs everything in `requirements.txt` plus pytest.
To run the app without the tests, install `requirements.txt` instead.

No editable install is needed. The adapters and `tests/conftest.py` add
`cavity_pr_opt_package/cavity_pr_opt` (which contains `shared_wave/` and
`cavity_pr_opt/`) to `sys.path` at run time.

On macOS you can instead double-click
`Setup Mach-Zehnder Interferometer.command` once (it creates `.venv` and
installs `requirements-dev.txt`), then double-click
`Launch Mach-Zehnder Interferometer.command`. If macOS blocks a script,
right-click it and choose Open.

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

The multimode mesh keeps one optical input/output channel per QD cavity. The
collection step is `a_in = sqrt(eta) * I_N * c`, so no cavity modes are merged.
The channels then pass through layers of adjacent 50/50 couplers, alternating
between the pairs (1,2), (3,4), ... and (2,3), (4,5), .... By default the number
of layers equals the number of cavities, which gives:

```text
couplers = N(N - 1) / 2
```

For example: N = 4 -> 6 couplers, N = 5 -> 10, N = 8 -> 28, N = 16 -> 120.

The code splits the layers into two stacks with one phase matrix between them
(`transfer = bs2 @ phase @ bs1`). At arm phase 0 the phase matrix is the
identity, and the phase-shifter boxes drawn in the Network view are a schematic.
The `Mesh layers` control can override the number of layers for experiments.

### Source States

The source-state menu supports:

- `Single-excitation array`
- `Hybrid QD (reduced F-series)`
- `Coherent array`
- `Squeezed Gaussian array`
- `Amplitude-squeezed array` (an independently squeezed state in each cavity)
- `Heralded GKP array` (experimental, see Not Implemented below)

The amplitude-squeezed and heralded-GKP modes use squeezing in dB. The default
default preset is:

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
adds a simulation-level finite-energy GKP Wigner model.

### Diagnostics Tabs

The MZI/QD widget includes:

- `Network`: QD array, N x N mesh, coupler layout, output ports.
- `Integrated field 2D`: complex optical field across the circuit.
- `Intensity surface 3D`: normalized intensity surface with phase coloring.
- `Output Wigner`: selected-port or multimode Wigner diagnostics.
- `Waveform detector`: detector-facing phase-space waveform display.
- `Partial measurement / GKP`: finite-energy square-lattice GKP decode,
  logical `|0_L>` / `|1_L>` likelihoods, correction syndrome, post-selection
  probability, and perfect-comb reference overlay.
- `Port response`: phase-scan fringes and output port probabilities.
- `Source supermodes`: QD-array eigenmode spectrum and selected-mode weights.

## Not Implemented

- Gaussian boson sampling: the app computes exact photon-number-resolving and
  threshold probabilities for the Gaussian output state using The Walrus
  (Hafnian and Torontonian), up to a total-photon cutoff
  (`gaussian_sampling_cutoff`), and uses them for herald conditioning and a shot
  generator. It does not run a full-scale boson-sampling experiment, and it
  makes no claim about computational advantage or hardware validation.
- GKP states: the heralded GKP source is a simulation-level finite-energy model.
  Its probability calculations are checked against analytic Gaussian cases in the
  tests, not against an experiment.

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
cavity_pr_opt_package/cavity_pr_opt/shared_wave/
cavity_pr_opt_package/cavity_pr_opt/cavity_pr_opt/
```

## Tests

Run the tests that do not open a window (72 tests):

```bash
python -m pytest -q tests/test_mach_zehnder_qd.py tests/test_hybrid_qd_source.py tests/test_unitary_programming.py
```

The `tests/test_gui_*` files and the widget tests start a Qt application and
need a working display, or run them headless:

```bash
QT_QPA_PLATFORM=offscreen python -m pytest -q tests/test_gui_*.py tests/test_mach_zehnder_qd_widget.py tests/test_math_panel_rendering.py tests/test_qd_cavity_selection.py
```

Headless runs print `QOpenGLWidget is not supported` warnings; these are
expected without a display.

Recent QD/MZI tests cover:

- beam-splitter unitarity,
- collected-power conservation,
- Wigner negativity for non-Gaussian states,
- squeezed-Gaussian covariance propagation,
- multimode mesh output dimensions,
- automatic coupler count `N(N - 1) / 2`,
- amplitude-squeezed array covariance,
- finite-energy heralded-GKP Wigner negativity.

## Current Limitations

- The numerical evolution mode is pedagogical and dimensionless.
- Photonic field views are reduced scalar/coupled-mode reconstructions unless
  explicitly described as vector slab references.
- Guided-volume and coupled-cavity modes use reduced effective-index/scalar
  models, not full-vector open-boundary Maxwell solvers.
- The multimode coupler mesh is a classical linear-optics simulation. It models
  unitary routing, squeezing covariance, Wigner diagnostics, and finite-energy
  GKP visualization, but it is not a physical quantum processor.
- Hafnian-based probabilities are computed up to a total-photon cutoff;
  large-scale boson sampling is not run (see Not Implemented above).
- Loss, fabrication imperfections, phase drift, mode mismatch, and calibrated
  modulator transfer functions are simplified.
- In this fork the `Integrated directional couplers` circuit also keeps one
  channel per cavity when N >= 2, so it no longer reproduces the original's
  two-row collection.

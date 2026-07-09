# Demo Guide

This guide shows how to demonstrate the new simulator features added in this
fork. The most important mode is:

```text
QD Array / Mach-Zehnder Wigner Modes
```

Run the app with:

```bash
python src/main.py
```

Then select `QD Array / Mach-Zehnder Wigner Modes` from the main mode menu.

## Demo 1: Universal N x N MZI Mesh

Goal: show that the simulator builds a multimode mesh instead of collapsing all
QD cavities into two ports.

Steps:

1. Select mode: `QD Array / Mach-Zehnder Wigner Modes`.
2. Set `Circuit` to `Multimode mesh`.
3. Set `QD cavities` to `4`.
4. Set `Mesh layers` to `0`.
5. Open the `Network` tab.

Expected result:

```text
N = 4
MZIs = 4(4 - 1) / 2 = 6
phase shifters = 2 x 4 x 3 = 24
```

What to point out:

- The network has four input/output rails.
- The mesh is made of staggered 50/50 MZI cells.
- Each MZI cell has two phase shifters before and two phase shifters after the
  50/50 region.

Repeat with:

```text
QD cavities = 5 -> 10 MZIs, 40 phase shifters
QD cavities = 8 -> 28 MZIs, 112 phase shifters
```

## Demo 2: Source Phase Changes Output Routing

Goal: show that the source phase step changes how power moves through the
multimode mesh.

Steps:

1. Keep `Circuit` set to `Multimode mesh`.
2. Set `QD cavities` to `5` or `8`.
3. Open the `Port response` tab.
4. Change `Source phase step`.
5. Watch the output-port bars and phase-scan curves.

Expected result:

- The output distribution changes across the N output ports.
- Some ports gain power while others lose power.
- This demonstrates N-mode interference instead of a fixed two-port result.

## Demo 3: Integrated Field 2D And Intensity Surface 3D

Goal: show the optical field representation of the multimode mesh.

Steps:

1. Set `Circuit` to `Multimode mesh`.
2. Set `QD cavities` to `5` or `8`.
3. Open `Integrated field 2D`.
4. Then open `Intensity surface 3D`.
5. Adjust `Source phase step` or `Arm phase`.

Expected result:

- The 2D field shows multiple channels.
- Transfer regions appear where the mesh contains MZI/50/50 coupling cells.
- The 3D intensity surface changes as the phase controls change.

What to explain:

The field view is a reduced scalar/coupled-mode visualization, not a full
Maxwell simulation. It is meant to make the mesh routing and phase behavior
visible.

## Demo 4: Amplitude-Squeezed Array

Goal: show paper-style amplitude squeezing with dB controls.

Steps:

1. Set `Source state` to `Amplitude-squeezed array`.
2. Set `Squeeze dB` to `10`.
3. Set `QD cavities` to `4`.
4. Open `Output Wigner`.
5. Open `Waveform detector`.
6. Open `Partial measurement / GKP`.

Expected result:

- The Wigner function remains positive because amplitude squeezing is Gaussian.
- The q-quadrature distribution narrows.
- The GKP tab uses the squeezed resource to evaluate grid-bin readiness.

What to explain:

Amplitude squeezing alone does not create Wigner negativity. It prepares a
Gaussian resource that can be routed through the MZI mesh.

## Demo 5: Heralded Finite-Energy GKP Source

Goal: show the non-Gaussian GKP diagnostic behavior.

Steps:

1. Set `Source state` to `Heralded GKP array`.
2. Set `Squeeze dB` to `10`.
3. Set `QD cavities` to `4`.
4. Open `Output Wigner`.
5. Open `Partial measurement / GKP`.

Expected result:

- The Wigner view shows finite-energy GKP structure.
- The Wigner minimum becomes negative.
- The GKP tab shows:
  - logical `|0_L>` / `|1_L>` likelihoods,
  - q-measurement marginal,
  - post-selection probability,
  - correction shift,
  - ideal infinite-energy comb overlay.

What to explain:

The GKP source is a finite-energy simulation model. The perfect comb is shown
only as a reference, because an infinite-energy GKP state is not physically
normalizable.

## Demo 6: Multimode Wigner Strip

Goal: show that Wigner diagnostics extend to all output ports.

Steps:

1. Set `Circuit` to `Multimode mesh`.
2. Set `QD cavities` to `5`.
3. Set `Source state` to `Single-excitation array` or `Heralded GKP array`.
4. Open `Output Wigner`.
5. Change `Wigner output`.

Expected result:

- The Wigner view shows a strip of output-port phase-space tiles.
- The selected port is reflected in the title and detector/GKP readout.
- Non-Gaussian source states can show Wigner negativity.

## Demo 7: Source Supermodes

Goal: show that the QD array has its own coupled-source mode structure before
the optical mesh.

Steps:

1. Open `Source supermodes`.
2. Change `Array mode`.
3. Change `Nearest-neighbor J`.
4. Change `Detuning gradient`.

Expected result:

- The source eigenfrequency spectrum changes.
- The selected source-mode profile changes across QD cavity indices.
- Output port behavior changes because the optical mesh receives a different
  source supermode.

## Suggested 2-Minute Portfolio Demo

Suggested order:

1. Start on `Network`.
   - Show `N = 5`.
   - Point out `10 MZIs` and `40 phase shifters`.
2. Switch to `Integrated field 2D`.
   - Change `Source phase step`.
   - Show transfer across channels.
3. Switch to `Port response`.
   - Show output probabilities changing.
4. Switch source state to `Amplitude-squeezed array`.
   - Show positive squeezed Wigner behavior.
5. Switch source state to `Heralded GKP array`.
   - Show Wigner negativity and the `Partial measurement / GKP` tab.

Short explanation:

> I forked a quantum visualization GUI and extended it into a programmable
> photonic interferometer simulator. The new mode models a coupled QD source
> array feeding an N x N MZI mesh with the universal `N(N - 1)/2` MZI count,
> then visualizes squeezed-state routing, Wigner functions, detector response,
> and finite-energy GKP diagnostics.

## What Not To Claim

Avoid saying:

```text
This is a real quantum computer.
This performs exact experimental GBS sampling.
This generates physical GKP states.
```

Better wording:

```text
This is a classical simulation and visualization tool for programmable
photonic-interferometer architectures, squeezed resources, and finite-energy
GKP diagnostics.
```

## Troubleshooting

If the app opens but the MZI view does not update:

1. Confirm the mode is `QD Array / Mach-Zehnder Wigner Modes`.
2. Press `Recompute Interferometer`.
3. Keep `Circuit` set to `Multimode mesh` for N-output behavior.
4. Use `Mesh layers = 0` for the automatic triangular mesh.

If tests are needed:

```bash
PYTHONPATH=shared_wave:cavity_pr_opt_package/cavity_pr_opt:. pytest -q tests/test_mach_zehnder_qd.py
```

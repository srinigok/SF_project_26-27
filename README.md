# Baryogenesis Through Lepton Capture in Chiral Hypermagnetic Fields of Primordial Black Holes

A general relativistic magnetohydrodynamics (GRMHD) simulation modeling hypermagnetic seed field generation via the Biermann battery, field amplification via an axisymmetric MRI $\alpha\Omega$ dynamo, and the resulting chiral lepton asymmetry around spinning primordial black holes (PBHs).

*Note: This README just documents the codebase and parameters. To change the mass grid, spin range, resolution, visualization theme/colormaps, or runtime extras for a run, edit `Python_files/Params.py` directly.*

---

## Notes on Terminology

**Lepton Capture:** In standard particle cosmology, "lepton capture" usually refers to electroweak leptogenesis. In the context of this model, it refers to the preferential generation and alignment of right-handed electrons coupled to the magnetic helicity of the accretion torus.

---

## How the Pipeline Works

The simulation tests whether relativistic accretion disks around asteroid-mass Kerr PBHs ($10^{20}\text{--}10^{23}\text{ g}$) can amplify hypermagnetic fields well past the QED Schwinger limit ($4.41 \times 10^{13}\text{ G}$, tracked as a diagnostic reference) and drive a baryon-to-photon ratio close to the observed cosmological value ($\beta \approx 6 \times 10^{-10}$).

1. **`Kerr_Metric.py` & `Fishbone_Moncrief.py`**  
   Sets up the Boyer-Lindquist spacetime geometry ($\Delta, \Sigma, A, g_{\mu\nu}$) and initializes a bounded equilibrium relativistic hydrogen-ion torus ($\Gamma = 4/3$) outside the innermost stable circular orbit ($r_{\text{ISCO}}$) to obtain specific enthalpy ($h$), electron density ($n_e$), pressure ($p_e$), and temperature ($T_e$), scaled to the early-universe plasma state via `cosmic_plasma_state()`.
2. **`Biermann_Battery.py`**  
   Runs the 3+1 gravitomagnetic induction equation using electron pressure gradients ($\nabla p_e$) and frame-dragging ($\alpha_g, \vec{\beta}$) to generate the initial seed field from zero magnetic field, displaying overall sweep progress with live finish-clock ETAs, verifying finite fields before writing, and saving each `(M, a*)` result atomically with automatic resume support.
3. **`MRI_amplification.py`**  
   Loads the Biermann seed field and evolves the coupled poloidal flux ($\Psi$) and toroidal field ($T, B_\phi$) under the mean-field $\alpha\Omega$ dynamo—including turbulent magnetic diffusivity ($\eta$), $\alpha$-quenching, parity/CP-violating bias ($\epsilon_{\text{CP}}$), linear warmup with capped linear-gap advance, and flux escape ($\tau_{\text{esc}}$) up to the total-pressure equipartition ceiling ($B_0 = \sqrt{8\pi P_{\text{tot}}}$). Samples the signed magnetic helicity (`H_signed_mean`, `H_std`) across the final 20% saturation window, verifies finite outputs, tracks overall sweep ETA, and saves atomically.
4. **`Photon_decay_chiral.py`**  
   Converts the saturation-window magnetic helicity into chiral lepton yield ($\Delta N_L$) via the $U(1)_Y$ chiral anomaly ($\alpha_Y = 0.01$), scales by the cosmic PBH number density, electroweak sphaleron conversion factor ($28/79$), and entropy dilution factor ($g_{\text{dil}} = 27.3$), prints the Top `top_n` $(M, a^*)$ combinations and dark-matter-viable window ($f_{\text{PBH}} \le 1$), and exports the full grid to `baryogenesis_results.csv`.
5. **`Visualize_results.py`**  
   Reads the saved `.npz` outputs and exports 15 PDF and 300 DPI PNG plots in `"dark"`, `"light"`, or `"both"` themes: $B_{\max}$ time evolution, a 2D $(M, a^*)$ heatmap of $\beta$, mass/spin scaling curves, Schwinger/gain/plasma-$\beta$/timescale/decomposition diagnostics, vertical poloidal cross-sections of temperature, helicity, and MHD structure, an equatorial spiral streamline map, and a 3D torus/field plot (see [Visualizations](#visualizations)).

*Modular Usage:* Because `Kerr_Metric.py` and `Fishbone_Moncrief.py` are pure function libraries and `Biermann_Battery.py` / `MRI_amplification.py` are standalone scripts, you can import the geometry/torus functions or run the MHD solvers independently without running the full baryogenesis post-processing.

---

## Directory Layout

```text
SF_project_26-27/
├── Python_files/
│   ├── Main.py                  # Runs the full pipeline in order (--post-only, --viz-only)
│   ├── Params.py                # Mass/spin arrays, resolution auto-scaling, constants, plots, and extras
│   ├── Paths.py                 # Centralized repository-relative output paths
│   ├── utils.py                 # Atomic .npz saves, PAUSE/STOP checkpointing, timers, and path builders
│   ├── Kerr_Metric.py           # Boyer-Lindquist metric and ISCO functions
│   ├── Fishbone_Moncrief.py     # Torus enthalpy, density, pressure, temperature, and bounded r_in
│   ├── Biermann_Battery.py      # Seed magnetic field solver (resumable, live ETA)
│   ├── MRI_amplification.py     # Alpha-Omega dynamo amplification loop (resumable, live ETA)
│   ├── Photon_decay_chiral.py   # Chiral helicity postprocessing and baryogenesis_results.csv export
│   └── Visualize_results.py     # Generates the 15 dark/light PDF and PNG figures
├── Results/
│   ├── Seed_fields/             # Output .npz files from Biermann_Battery.py
│   └── MRI_dynamo_amps/         # Output .npz files, baryogenesis_results.csv, and Visualizations/
├── .gitignore
└── README.md
```

---

## Setup & Running

### Dependencies
Requires Python 3.8+ with `numpy`, `scipy`, `matplotlib`, `contourpy`, and `tqdm`:
```bash
pip install numpy scipy matplotlib contourpy tqdm
```

### Execution
1. Open `Python_files/Params.py` and set your desired mass array (`M1D`), spin array (`a_star`), `resolution` (iteration counts scale automatically via `find_iterations(resolution)`), `plot_theme`, and any runtime extras (`beep`, `keep_awake`, `top_n`).
2. Run the master script from the repository root:
   ```bash
   python Python_files/Main.py
   ```
   `Main.py` prints a startup summary of your active parameters, keeps Windows awake during long sweeps if `keep_awake = True`, logs per-stage and total elapsed times, and plays a completion chime on Windows if `beep = True`.

   Optional CLI flags for post-processing or re-rendering figures without re-running simulations:
   ```bash
   python Python_files/Main.py --post-only
   python Python_files/Main.py --viz-only
   ```
3. **Pausing, Stopping, and Resuming:** Both solvers write `.npz` files atomically, guard against non-finite (`NaN`/`Inf`) saves, and skip completed `(M, a*)` pairs on restart. Create an empty `PAUSE` (or `PAUSE.txt`) file inside `Python_files/` to pause (pause time is automatically excluded from the live ETA) and delete it to resume, or create a `STOP` (or `STOP.txt`) file / press `Ctrl+C` to exit cleanly at the next checkpoint.
4. Seed fields are written to `Results/Seed_fields/`, and amplified fields, `baryogenesis_results.csv`, and `Visualizations/{dark,light}/{pdf,png}/` plots are written to `Results/MRI_dynamo_amps/`. (Note: make sure any previously generated PDFs are closed in Adobe Acrobat before re-running so Windows does not block Matplotlib from overwriting them).

---

## Licensing

- Source code in this repository is licensed under the MIT License. See `LICENSE`.
- Generated data files (`.npz`, `.csv`) under `Results/` are licensed under Creative Commons Attribution 4.0 International (CC BY 4.0). See `DATA_LICENSE`.
- Zenodo metadata in `.zenodo.json` reflects this code/data license split.

---

## `Params.py` Reference

### Sweep & Runtime Settings
* **`M1D`**: 1D logarithmic array of PBH masses in grams (`np.geomspace(start, stop, num=...)`).
* **`a_star`**: 1D linear array of dimensionless Kerr spin parameters $a^* \in [0.001, 0.999]$ (`np.linspace(start, stop, num=...)`).
* **`resolution`**: Grid points per spatial axis $(r, \theta)$ (e.g., `25` for fast tests, `40` for full-window sweeps, `50` for high-resolution zooms).
* **`find_iterations(resolution)`**: Automatically scales `iterations`, `biermann_iterations`, and `warmup_iterations` from the `resolution = 25` baseline (`10000 / 500 / 4000`)—linearly for `resolution <= 65` and quadratically for `resolution > 65` to respect the polar diffusive CFL limit.
* **`time_step_correction` (default: `0.05`)**: Courant factor multiplying $\Delta r / c$ to keep explicit time-stepping stable.

### Visualization Settings
* **`plot_theme` (default: `"both"`)**: Master theme switch (`"dark"`, `"light"`, or `"both"`). Outputs are saved separately under `Visualizations/dark/` and `Visualizations/light/`.
* **`cmap_main`, `cmap_heat`, `cmap_lines`, `cmap_spin`, `cmap_gain`, `cmap_signed`, `cmap_beta`, `cmap_spirals`**: Individual Matplotlib colormap controls for all 15 figures (`magma`, `inferno`, `plasma`, `viridis`, `cividis`, `RdBu_r`, `PuOr`, `cool`).

### Extras
* **`beep` (default: `True`)**: Plays a short completion chime when `Main.py` finishes (Windows only).
* **`keep_awake` (default: `True`)**: Prevents Windows from sleeping during overnight sweeps while still allowing the display to turn off (Windows only).
* **`top_n` (default: `3`)**: Number of best-fit `(M, a*)` combinations printed to the terminal by `Photon_decay_chiral.py`.

### Physical Constants (CGS)
These constants are used across all modules and should generally be left unchanged:

| Variable | Value | Description |
| :--- | :--- | :--- |
| `n_rel` | `3.0` | Relativistic polytropic index ($\Gamma = 1 + 1/n_{\text{rel}} = 4/3$) |
| `K` | `1.0` | Polytropic equation of state constant |
| `m_p` | `1.67262192e-24` | Proton mass ($\text{g}$) |
| `e` | `4.803e-10` | Elementary charge ($\text{statC}$) |
| `G` | `6.674e-8` | Gravitational constant ($\text{cm}^3\,\text{g}^{-1}\,\text{s}^{-2}$) |
| `c` | `2.9979e10` | Speed of light ($\text{cm}\,\text{s}^{-1}$) |
| `Z` | `1.0` | Ion atomic number (hydrogen plasma) |
| `k_B` | `1.3806e-16` | Boltzmann constant ($\text{erg}\,\text{K}^{-1}$) |
| `alpha_visc` | `0.2` | Shakura-Sunyaev disk viscosity parameter |
| `h_in` | `0.5` | Disk scale height ratio ($H/r$) |
| `schwinger_limit` | `4.41e13` | QED critical magnetic field strength ($\text{G}$, diagnostic reference) |
| `h_bar` | `1.054571817e-27` | Reduced Planck constant ($\text{erg}\cdot\text{s}$) |
| `alpha_em` | `1 / 137.036` | QED fine-structure coupling constant |
| `alpha_Y` | `0.01` | Electroweak $U(1)_Y$ hypercharge coupling constant |
| `C_anomaly` | `1.0` | $U(1)_Y$ chiral anomaly coefficient ($C$) |
| `zeta_3` | `1.202056903159594285` | Apéry's constant $\zeta(3)$ for photon number density $n_\gamma$ |
| `C_sph` | `28 / 79` | Electroweak sphaleron lepton-to-baryon conversion factor |
| `target_Beta` | `6e-10` | Observed cosmological baryon-to-photon ratio ($\beta_{\text{obs}}$) |
| `g_star` | `106.75` | Relativistic degrees of freedom in the early universe |
| `entropy_dilution` | `27.3` | Photon heating / entropy dilution factor ($g_{*s}(T_{\text{op}}) / g_{*s}(T_0)$) |
| `GeV_to_erg` | `1.602176634e-3` | Energy conversion factor ($\text{erg}\,\text{GeV}^{-1}$) |
| `t_op_mult` | `500.0` | Operating epoch ratio ($t_{\text{op}} / t_{\text{form}}$) |
| `eps_CP` | `0.05` | Parametrized parity/CP-violating bias in the dynamo $\alpha$-effect (set `0.0` for null control) |

## Visualizations

The graphs shown are for $M \in [10^{20}, 10^{23}]\text{ g}$ (30 log-spaced points) and $a^* \in [0.001, 0.999]$ (35 linear points) at `resolution = 40` (`iterations = 16250`).

$B_{\max}$ time evolution

![B_max time evolution](visualizations/png/Graph01_B_max_Evolution.png)

2D $(M, a^*)$ heatmap of $\beta$

![2D Beta heatmap](visualizations/png/Graph02_Beta_Heatmap_2D.png)

1D mass-scaling curves by spin

![Beta mass-scaling curves](visualizations/png/Graph03_Beta_Scaling_Mass.png)

Spin dependence of $\beta$ across PBH masses

![Beta vs spin slices](visualizations/png/Graph04_Beta_vs_Spin_Slices.png)

Super-Schwinger field margin heatmap ($|\mathbf{B}|_{\max}/B_S$)

![Schwinger margin heatmap](visualizations/png/Graph05_Schwinger_Margin_Heatmap.png)

MRI dynamo amplification gain over seed field

![Dynamo amplification gain](visualizations/png/Graph06_Dynamo_Amplification_Gain.png)

Toroidal-to-poloidal field energy ratio

![Toroidal to poloidal ratio](visualizations/png/Graph07_Toroidal_Poloidal_Ratio.png)

Plasma $\beta$ and equipartition saturation diagnostic

![Plasma beta saturation](visualizations/png/Graph08_Plasma_Beta_Saturation.png)

Dynamo convergence rate and physical timescale hierarchy

![Convergence and timescales](visualizations/png/Graph09_Convergence_Timescales.png)

Physical decomposition of $\beta$ factors vs. PBH mass

![Chiral yield decomposition](visualizations/png/Graph10_Chiral_Yield_Decomposition.png)

Vertical poloidal cross-sections of temperature and magnetic helicity

![Vertical cross-section Rz](visualizations/png/Graph11_Vertical_Cross_Section_Rz.png)

Spatial MHD cross-section (total field, signed toroidal polarity, local plasma $\beta$)

![Poloidal field components Rz](visualizations/png/Graph12_Poloidal_Field_Components_Rz.png)

An equatorial spiral streamline map

![Horizontal cross-section xy](visualizations/png/Graph13_Horizontal_Cross_Section_xy.png)

A 3D torus/field plot

![3D torus and field](visualizations/png/Graph14_3D_Torus_and_Field.png)

Multi-spin helicity cross-section comparison

![Multi-spin helicity comparison](visualizations/png/Graph15_Multi_Spin_Helicity_Comparison.png)

## References

Full bibliography for the model background and methods is listed in `REFERENCES.md`.
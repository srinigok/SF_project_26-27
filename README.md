# Baryogenesis Through Lepton Capture in Chiral Hypermagnetic Fields of Primordial Black Holes

A general relativistic magnetohydrodynamics (GRMHD) simulation modeling hypermagnetic seed field generation via the Biermann battery, field amplification via an axisymmetric MRI $\alpha\Omega$ dynamo, and the resulting chiral lepton asymmetry around spinning primordial black holes (PBHs).

*Note: This README just documents the codebase and parameters. To change the mass grid, spin range, or iteration count for a run, edit `Python_files/Params.py` directly.*

---

## Notes on Terminology

1. **Lepton Capture:** In standard particle cosmology, "lepton capture" usually refers to electroweak leptogenesis. In the context of this model, it refers to the preferential generation and alignment of right-handed electrons coupled to the magnetic helicity of the accretion torus.
2. **Background & References:** Additional notes on the theoretical framework (Fishbone-Moncrief accretion tori, Khanna's 3+1 GRMHD split, and the Manuel & Torres-Rincon chiral anomaly conservation law) can be found here:
   `https://docs.google.com/document/d/1WtwlJ7f1bspiywPO06NeXhl5b8xPLOsz1xsn07eIFVA/edit`

---

## How the Pipeline Works

The simulation tests whether relativistic accretion disks around subatomic Kerr PBHs can amplify magnetic fields past the QED Schwinger limit ($4.41 \times 10^{13}\text{ G}$) and drive a baryon-to-photon ratio close to the observed cosmological value ($\beta \approx 6 \times 10^{-10}$).

1. **`Kerr_Metric.py` & `Fishbone_Moncrief.py`**  
   Sets up the Boyer-Lindquist spacetime geometry ($\Delta, \Sigma, A, g_{\mu\nu}$) and initializes an equilibrium relativistic hydrogen-ion torus ($\Gamma = 4/3$) outside the innermost stable circular orbit ($r_{\text{ISCO}}$) to obtain specific enthalpy ($h$), electron density ($n_e$), pressure ($p_e$), and temperature ($T_e$).
2. **`Biermann_Battery.py`**  
   Runs the 3+1 gravitomagnetic induction equation using electron pressure gradients ($\nabla p_e$) and frame-dragging ($\alpha_g, \vec{\beta}$) to generate the initial toroidal seed field from zero magnetic field.
3. **`MRI_amplification.py`**  
   Loads the Biermann seed field and evolves the coupled poloidal flux ($\Psi$) and toroidal field ($T, B_\phi$) under the mean-field $\alpha\Omega$ dynamo, including turbulent magnetic diffusivity ($\eta$), $\alpha$-quenching, and flux escape ($\tau_{\text{esc}}$) up to the equipartition ceiling ($B_0 = \sqrt{8\pi p_e}$).
4. **`Photon_decay_chiral.py`**  
   Integrates the magnetic helicity density ($2 A_{\hat{\phi}} B_\phi$) across the 2D poloidal plane using the chiral anomaly conservation law ($\mathcal{I} = n_5 + \frac{C\alpha}{\pi}\mathcal{H} = 0$), scales by the Carr-Hawking cosmic PBH number density and electroweak sphaleron conversion factor ($28/79$), and prints the $(M, a^*)$ combination closest to $\beta = 6 \times 10^{-10}$.
5. **`Visualize_results.py`
   Reads the saved `.npz` outputs and exports 6 PDF plots: $B_{\max}$ time evolution, a 2D $(M, a^*)$ heatmap of $\beta$, 1D scaling curves by spin, vertical poloidal cross-sections of temperature and magnetic helicity, an equatorial spiral streamline map, and a 3D torus/field plot (see [visualizations](#visualizations))

---

## Directory Layout

```text
SF_project_26-27/
├── Python_files/
│   ├── Main.py                  # Runs the full pipeline in order
│   ├── Params.py                # Mass/spin arrays, grid resolution, and CGS constants
│   ├── Kerr_Metric.py           # Boyer-Lindquist metric and ISCO functions
│   ├── Fishbone_Moncrief.py     # Torus enthalpy, density, pressure, and temperature
│   ├── Biermann_Battery.py      # Seed magnetic field solver
│   ├── MRI_amplification.py     # Alpha-Omega dynamo amplification loop
│   ├── Photon_decay_chiral.py   # Chiral helicity integration and Beta calculation
│   └── Visualize_results.py     # Generates the 6 PDF figures
├── Results/
│   ├── Seed_fields/             # Output .npz files from Biermann_Battery.py
│   └── MRI_dynamo_amps/         # Output .npz files and PDF plots from MRI_amplification.py
├── .gitignore
└── README.md
```

---

## Setup & Running

### Dependencies
Requires Python 3.8+ with `numpy`, `scipy`, `matplotlib`, `tqdm`, and `numba`:
```bash
pip install numpy scipy matplotlib tqdm numba
```

### Execution
1. Open `Python_files/Params.py` and set your desired mass array (`M1D`), spin array (`a_star`), `iterations`, and `resolution`.
2. Run the master script from the repository root:
   ```bash
   python Python_files/Main.py
   ```
3. Seed fields are written to `Results/Seed_fields/`, and amplified fields + PDF plots are written to `Results/MRI_dynamo_amps/`. (Note: make sure any previously generated PDFs are closed in Adobe Acrobat before re-running so Windows does not block Matplotlib from overwriting them).

---

## Licensing

- Source code in this repository is licensed under the MIT License. See `LICENSE`.
- Generated data files (`.npz`) under `Results/` are licensed under Creative Commons Attribution 4.0 International (CC BY 4.0). See `DATA_LICENSE`.
- Zenodo metadata in `.zenodo.json` reflects this code/data license split.

---

## `Params.py` Reference

### Sweep & Runtime Settings
* **`M1D`**: 1D logarithmic array of PBH masses in grams (`np.geomspace(start, stop, num=...)`).
* **`a_star`**: 1D linear array of dimensionless Kerr spin parameters $a^* \in [0.001, 0.999]$ (`np.linspace(start, stop, num=...)`).
* **`x1D`**: 1D dimensionless radial reference array.
* **`iterations` (default: `25000`)**: Number of explicit Euler time steps. Values between `15000` and `50000` capture the full exponential dynamo climb and equipartition saturation plateau; dropping below `15000` will cut off the run before saturation.
* **`resolution` (default: `25`)**: Grid points per spatial axis $(r, \theta)$. Because the CFL timestep scales with grid spacing ($\Delta t \propto \Delta r$), keeping `resolution` around `20`–`30` is recommended for local runs.
* **`time_step_correction` (default: `0.05`)**: Courant factor multiplying $\Delta r / c$ to keep explicit time-stepping stable.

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
| `schwinger_limit` | `4.41e13` | QED critical magnetic field strength ($\text{G}$) |
| `h_bar` | `1.054571817e-27` | Reduced Planck constant ($\text{erg}\cdot\text{s}$) |
| `h_bar_c` | `3.16152677e-17` | $\hbar c$ conversion factor ($\text{erg}\cdot\text{cm}$) |
| `m_e_erg` | `8.18710565e-7` | Electron rest mass energy $m_e c^2$ ($\text{erg}$) |
| `alpha_em` | `1.0 / 137.036` | Fine-structure coupling constant ($\alpha$) |
| `C_anomaly` | `1.0` | $U(1)$ chiral anomaly coefficient ($C$) |
| `G_F_erg` | `1.43585e-49` | Fermi coupling constant ($\text{erg}\cdot\text{cm}^3$) |
| `zeta_3` | `1.202056903` | Apéry's constant $\zeta(3)$ for photon number density $n_\gamma$ |
| `C_sph` | `28 / 79` | Electroweak sphaleron lepton-to-baryon conversion factor |

## Visualizations

$B_{\max}$ time evolution

![alt text](visualizations/Graph1_B_max_evolution_pages/Graph1_B_max_evolution-1.png)

2D $(M, a^*)$ heatmap of $\beta$

![alt text](visualizations/Graph2_Beta_Heatmap_2D_pages/Graph2_Beta_Heatmap_2D-1.png)

1D scaling curves by spin

![alt text](visualizations/Graph3_Beta_Scaling_Curves_pages/Graph3_Beta_Scaling_Curves-1.png)

![alt text](visualizations/Graph3_Beta_Surface_3D_pages/Graph3_Beta_Surface_3D-1.png)

Vertical poloidal cross-sections of temperature and magnetic helicity

![alt text](visualizations/Graph4_Vertical_Cross_Section_Rz_pages/Graph4_Vertical_Cross_Section_Rz-1.png)

An equatorial spiral streamline map

![alt text](visualizations/Graph5_Horizontal_Cross_Section_xy_pages/Graph5_Horizontal_Cross_Section_xy-1.png)

A 3D torus/field plot

![alt text](visualizations/Graph6_3D_Torus_and_Field_pages/Graph6_3D_Torus_and_Field-1.png)

## References

Full bibliography for the model background and methods is listed in `REFERENCES.md`.

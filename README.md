\# A Simulation Modeling Baryogenesis Through Lepton Capture in the Chiral Hypermagnetic Fields of Primordial Black Holes



A general relativistic magnetohydrodynamics (GRMHD) simulation modeling the creation and amplification of hypermagnetic seed fields through the Biermann battery and MRI $\\alpha\\Omega$ (alpha-Omega) dynamo, respectively, as well as photon decay ($\\gamma \\longrightarrow e^+e^-$) and chiral asymmetry produced in the relativistic plasma around spinning primordial black holes (PBHs).



> \*\*Important Note:\*\* This `README.md` is an overview of the codebase and parameter definitions—it does not control the simulation itself. To modify runtime settings, mass ranges, or spin grids, edit \*\*`Python\_files/Params.py`\*\*.



\---



\## Clarification of Terms



1\. \*\*Lepton Capture:\*\* Colloquially in physics, lepton capture indicates electroweak leptogenesis, while in this simulation it indicates the literal capture of right-handed electrons aligned to the chirality of the magnetic field.

2\. \*\*Additional Context \& References:\*\* For clarification on physics terms such as baryon asymmetry/baryogenesis, leptogenesis, primordial black holes, and chiral magnetic fields, as well as general context for this simulation subject, please refer to the following document:  

&#x20;  `\[will paste document link/website link here later - includes links to scientific papers, general science sites like CERN baryon asymmetry, and defined terms]`



\---



\## Physics Pipeline \& Repository Structure



This project investigates whether relativistic accretion disks (modeled as Fishbone-Moncrief tori) around Kerr primordial black holes can generate strong hypermagnetic fields and produce the observed cosmological baryon-to-photon ratio ($\\beta \\approx 6 \\times 10^{-10}$) via chiral anomaly and sphaleron transitions.



\### Simulation Stages

1\. \*\*Spacetime \& Disk Initialization (`Kerr\_Metric.py`, `Fishbone\_Moncrief.py`)\*\*: Computes Boyer-Lindquist metric components ($\\Delta, \\Sigma, A, g\_{\\mu\\nu}$), innermost stable circular orbit ($r\_{\\text{ISCO}}$), specific enthalpy ($h$), electron number density ($n\_e$), pressure ($p\_e$), and temperature ($T\_e$) for a relativistic hydrogen-ion plasma ($\\Gamma = 4/3$).

2\. \*\*Biermann Battery Seed Generation (`Biermann\_Battery.py`)\*\*: Evolves the induction equation driven by relativistic electron pressure gradients ($\\nabla p\_e$) and gravitomagnetic frame-dragging ($\\alpha\_g, \\vec{\\beta}$) to generate initial seed hypermagnetic fields.

3\. \*\*MRI $\\alpha\\Omega$ Dynamo Amplification (`MRI\_amplification.py`)\*\*: Amplifies the poloidal ($\\Psi$) and toroidal ($T, B\_\\phi$) magnetic field components over time while accounting for magnetic quenching, buoyancy escape ($\\tau\_{\\text{esc}}$), and equipartition limits ($B\_0 = \\sqrt{8\\pi p\_e}$).

4\. \*\*Chiral Postprocessing (`Photon\_decay\_chiral.py`)\*\*: Integrates magnetic helicity ($2 A\_{\\hat{\\phi}} B\_\\phi$) across the 2D axisymmetric volume to calculate chiral lepton generation ($\\Delta N\_L$), sphaleron conversion ($C\_{\\text{sph}} = 28/79$), and the resulting baryon-to-photon ratio ($\\beta$), identifying the closest $(M, a^\*)$ match to cosmological observations.

5\. \*\*Visualization (`Visualize\_results.py`)\*\*: Generates 6 diagnostic PDF figures covering field evolution, 2D/1D $\\beta$ parameter scans, vertical poloidal cross-sections, equatorial spiral streamlines, and 3D torus/jet field topologies.



\### Folder Layout

```text

SF\_project\_26-27/

├── Python\_files/

│   ├── Main.py                   # Master execution script running the full 4-stage pipeline

│   ├── Params.py                 # Physical constants, PBH mass/spin grids, and runtime settings

│   ├── Kerr\_Metric.py            # Kerr black hole metric functions and ISCO calculations

│   ├── Fishbone\_Moncrief.py      # Relativistic accretion torus thermodynamics \& density profiles

│   ├── Biermann\_Battery.py       # Gravitomagnetic Biermann battery seed field solver

│   ├── MRI\_amplification.py      # Relativistic alpha-Omega dynamo amplification solver

│   ├── Photon\_decay\_chiral.py    # Magnetic helicity integration \& baryon asymmetry calculation

│   ├── Visualize\_results.py      # Generates 6 diagnostic PDF plots from simulation outputs

│   └── Equipartition\_Ceiling.py  # Standalone test script for checking equipartition field ceilings

├── Results/                      # Local output directory for .npz datasets and PDFs (gitignored)

├── .gitignore

└── README.md

```



\---



\## Requirements \& Usage



\### Prerequisites

\* \*\*Python\*\*: 3.8+

\* \*\*Dependencies\*\*:

&#x20; ```bash

&#x20; pip install numpy scipy matplotlib tqdm numba

&#x20; ```



\### Running the Simulation

1\. \*\*Configure Parameters\*\*: Open `Python\_files/Params.py` to adjust the mass range (`M1D`), spin range (`a\_star`), `iterations`, and `resolution`.

2\. \*\*Execute Master Script\*\*:

&#x20;  ```bash

&#x20;  cd Python\_files

&#x20;  python Main.py

&#x20;  ```

&#x20;  This sequentially runs the Biermann battery, MRI dynamo amplification, chiral postprocessing, and visualization scripts.

3\. \*\*Inspect Outputs\*\*:

&#x20;  \* Seed field `.npz` files are saved to `Results/Seed\_fields/`.

&#x20;  \* Amplified field `.npz` files and all 6 generated PDF graphs (`Graph1\_B\_max\_evolution.pdf` through `Graph6\_3D\_Torus\_and\_Field.pdf`) are saved inside `Results/MRI\_dynamo\_amps/`.

&#x20;  \* \*(Note: Because `.npz` outputs can exceed 100–250 MB per run, `Results/` and `\*.npz` are excluded via `.gitignore`.)\*



\---



\## Reference Guide: `Params.py`



\### 1. Main Parameters — Mass, Spin, and Radius

These are the arrays of the primordial black hole mass, spin, and radius (the latter two of which are dimensionless). The `num=#` argument at the end of each dataset indicates the number of divisions, or slices, the array is divided into. Higher counts yield more testable mass and spin combinations at the cost of longer runtimes:

\* \*\*`M1D`\*\*: Masses of PBHs in grams (1D array, logarithmic interval where `num` sets the number of mass slices between endpoints).

\* \*\*`a\_star`\*\*: Dimensionless angular momentum / spin parameter of PBHs (1D array, linear interval where `num` sets the number of spin slices between endpoints).

\* \*\*`x1D`\*\*: Dimensionless radii of PBHs (1D array, logarithmic interval, e.g., `np.geomspace(1 + 0.001, 10.0, num=500)`).



\*(Note: In the current `Params.py` configuration, `M1D` is set to `np.geomspace(1e3, 1e5, num=20)` and `a\_star` to `np.linspace(0.500, 0.999, num=10)`, though broader ranges such as `1e4`–`1e11` g and `0.001`–`0.999` can be configured depending on the target mass regime.)\*



\### 2. Secondary Parameters — Iterations and Resolution

These parameters directly govern simulation runtime and numerical convergence:



\* \*\*`iterations` (default: `25000`)\*\*  

&#x20; Describes the maximum number of time steps the simulation will run. It can be altered between `15000` and around `50000` before time steps become redundant as magnetic field growth stagnates. Lowering this below `15000` is not recommended, as it will likely stunt field growth and fail to capture the maximum potential magnetic field strength. If mass and spin arrays cannot be reduced, lowering `iterations` (within safe bounds) is the primary recommended way to speed up runtime.

\* \*\*`resolution` (default: `25`)\*\*  

&#x20; Defines the number of spatial grid points in each dimension, controlling the clarity and accuracy of the model. Because it heavily impacts runtime and memory usage, it is recommended to leave `resolution` at \*\*`20–30` for local simulations\*\* and only raise it to \*\*`50` or higher on supercomputers\*\*.



\### 3. Global Constants \& Grid Definitions

These constants are imported into functions across the codebase. \*\*Changing these values is not recommended\*\*, as doing so can drastically affect physical accuracy:



| Variable | Value / Expression | Description |

| :--- | :--- | :--- |

| `M3D, x3D, a\_star\_3D` | `np.meshgrid(M1D, x1D, a\_star, indexing='ij')` | 3D meshgrid combining PBH masses (`M1D`), radii (`x1D`), and dimensionless spins (`a\_star`). |

| `a\_phys\_3D` | `a\_star\_3D \* M3D` | Angular momentum in units of mass (product of mass and dimensionless spin). |

| `n\_rel` | `3.0` | Polytropic index of the assumed pure hydrogen-ion plasma, relating enthalpy to electron density and pressure gradients ($\\Gamma = 4/3$, indicating a high-energy relativistic plasma). |

| `K` | `1.0` | Polytropic constant of proportionality in the polytropic equation of state, relating to the inflow potential of matter. |

| `m\_p` | `1.67262192e-24` | Mass of a proton in grams, used to convert enthalpy density to electron number density in a pure hydrogen-ion plasma. |

| `Gamma` | `4/3` | Polytropic equation of state factor for a relativistic plasma. |

| `theta` | `np.pi / 2` | Equatorial polar angle in radians (Boyer-Lindquist coordinates). |

| `e` | `4.803e-10` | Elementary charge in statcoulombs (CGS). |

| `G` | `6.674e-8` | Gravitational constant ($\\text{cm}^3\\,\\text{g}^{-1}\\,\\text{s}^{-2}$). |

| `c` | `2.9979e10` | Speed of light ($\\text{cm}\\,\\text{s}^{-1}$). |

| `Z` | `1.0` | Ion charge number (`1.0` for a pure hydrogen-ion plasma). |

| `k\_B` | `1.3806e-16` | Boltzmann's constant ($\\text{erg}\\,\\text{K}^{-1}$). |

| `alpha\_visc` | `0.2` | Viscosity parameter of the standard accretion disk. |

| `h\_in` | `0.5` | Characteristic scale height ratio of the accretion disk. |

| `schwinger\_limit` | `4.41e13` | Schwinger limit in Gauss—the maximum magnetic field strength before quantum electrodynamic (QED) nonlinear effects become significant. |

| `h\_bar` | `1.054571817e-27` | Reduced Planck's constant ($\\text{erg}\\cdot\\text{s}$). |

| `m\_e\_erg` | `8.18710565e-7` | Electron rest mass energy ($\\text{erg}$). |

| `alpha\_em` | `1.0 / 137.036` | Fine-structure constant (dimensionless strength of electromagnetic interaction). |

| `C\_anomaly` | `1.0` | $U(1)$ chiral anomaly coefficient characterizing the strength of the chiral anomaly in quantum field theory. |




import numpy as np
#--------------------------------------------------------------------------------------------------------------------------------------------------------------
""" 
These are the arrays of the primordial black hole mass, spin, and radius, the latter two of which are dimensionless. The num=# at the end of each dataset
indicates the amount of divisions, or slices, the array is divided into. Higher number counts will lead to higher resolution, more reliable data, and better-
looking and more accurate graphs, but will also increase the runtime significantly. At the current settings, the masses are divided into 1e6, 1e8, and 1e10 
due to the logarithmic scaling, the angular momentums are divided into 
"""

M1D = np.geomspace(1e4, 1e11, num=15) # masses of PBHs - 1D array - logarithmic interval

a_star = np.linspace(0.001, 0.999, num=7) # angular momentum of PBH - 1D array - linear interval

x1D = np.geomspace(1 + 0.001, 10.0, num=500) # radii of PBHs - 1D array - logarithmic interval

#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
""" 
These next parameters affect the runtime of the model as well- 
higher iterations and resolution will result in clearer and more accurate graphs and data, 
at the cost of a higher runtime. 
"""
iterations = 30000 # maximum number of iterations to run the model for.

resolution = 25 # number of grid points in each dimension.

time_step_correction = 0.05 # the step correction for the time loops, to avoid exceeding python's integer limit.

#--------------------------------------------------------------------------------------------------------------------------------------------------------------
# these are constants used throughout the model, as well as their definitions.

M3D, x3D, a_star_3D = np.meshgrid(M1D, x1D, a_star, indexing='ij') # 3D array combining M1D, x1D, and a_star, the masses of the PBHs, the radii of the PBHs, and the angular momenta of the PBHs, respectively.
a_phys_3D = a_star_3D * M3D   # the angular momentum in units of mass is defined as the product of mass and the dimensionless angular momentum.

n_rel = 3.0                   # The polytropic index of the assumed pure hydrogen-ion plasma, which can be used to relate the enthalpy to the electron density and pressure gradients. Results in a polytropic equation of state factor Gamma to equal 4/3, indicating a high-energy relativistic plasma.
K = 1.0                       # the polytropic constant, which is a constant of proportionality in the polytropic equation of state, relating to the inflow potential of matter.
m_p = 1.67262192e-24          # the mass of a proton in grams, which is used to convert the general density of the enthalpy to the electron density in the assumed pure hydrogen-ion plasma.
Gamma = 4/3                   # the polytropic equation of state factor, which is used to relate the enthalpy to the electron density and pressure gradients in the assumed pure hydrogen-ion plasma. 
theta = np.pi/2               # polar angle in radians (boyer-lindquist coordinates).
e = 4.803e-10                 # elementary charge in statcoulombs.
G = 6.674e-8                  # gravitational constant.
c = 2.9979e10                 # speed of light.
Z = 1.0                       # the ion charge number. Since hydrogen-ion plasma is being used, this is 1.
k_B = 1.3806e-16              # Boltzmann's constant
alpha_visc = 0.2              # viscosity parameter of the standard disc.
h_in = 0.5                    # height of the disc.
schwinger_limit = 4.41e13     # the Schwinger limit, which is the maximum magnetic field strength that can be generated before quantum electrodynamics effects become significant.
h_bar = 1.054571817e-27       # reduced Planck's constant in erg*s.
m_e_erg = 8.18710565e-7       # electron rest mass energy in erg.
alpha_em = 1.0/137.036        # fine structure constant, which is a dimensionless physical constant characterizing the strength of the electromagnetic interaction between elementary charged particles.
C_anomaly = 1.0               # (U(1)) the anomaly coefficient, which is a dimensionless constant that characterizes the strength of the chiral anomaly in quantum field theory.       
G_F_erg = 1.43585e-49         # Fermi coupling constant in erg*cm^3.
zeta_3 = 1.202056903159594285 # Riemann zeta function evaluated at 3, known as Apéry's constant, used for a normalization factor when integrating the planck distribution over all photons.
C_sph = 28/79                 # Sphaleron conversion factor - to account for sphaleron transitions in the early universe. Can be replaced with a differential system for higher accuracy, however this is a fairly accurate approximation for the time being.

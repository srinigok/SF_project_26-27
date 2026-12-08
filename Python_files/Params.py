import numpy as np
#--------------------------------------------------------------------------------------------------------------------------------------------------------------

# These are the arrays of the primordial black hole mass, spin, and radius, the latter two of which are dimensionless. The num=# at the end of each dataset
# indicates the amount of divisions, or slices, the array is divided into. Higher number counts will lead to more testable masses and spin combinations,
# but will also increase the runtime.

# For the M1D array, the num value is the number of masses that the array will hold between the two values, in a logarithmic interval.

# For the a_star array, the num value indicates the number of masses between the two values, in a linear interval.


M1D = np.geomspace(1e3, 1e11, num=30) # masses of PBHs in grams - 1D array - logarithmic interval

a_star = np.linspace(0.001, 0.999, num=20) # angular momentum of PBH - 1D array - linear interval



#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

# These next parameters affect the runtime of the model more drastically- 
# higher iterations and resolution will result in clearer and more accurate graphs and data, 
# at the cost of a higher runtime.

#                                        - ITERATIONS -
# The iteration count describes the number of time steps the computer will simulate. It can be 
# altered between 15000 and around 50000 before the time steps begin to become redundant, as the 
# magnetic field growth will stagnate. At the lower end, however,    be aware that the full evolution 
# and maximum  potential magnetic field strength might not be calculated. This is the main parameter,
# if mass and spin parameters cannot be changed, that is recommended to change in order to speed up
# the simulation. Lowering this number below 15000 is not recommended, because it will likely 
# stunt the growth of the field and not provide accurate results.

#                                         - RESOLUTION -
# The resolution is the parameter that defines the clarity and accuracy of the model. It highly 
# influences the runtime of the model, so it is recommended to leave it at 20-30 for local simulations 
# and only raise it to 50 or higher for supercomputers.


iterations = 30000 # maximum number of iterations to run the model for.

resolution = 25 # number of grid points in each dimension.

#--------------------------------------------------------------------------------------------------------------------------------------------------------------
# these are constants used throughout the model, as well as their definitions.

n_rel = 3.0                   # The polytropic index of the assumed pure hydrogen-ion plasma, which can be used to relate the enthalpy to the electron density and pressure gradients. Results in a polytropic equation of state factor Gamma to equal 4/3, indicating a high-energy relativistic plasma.
K = 1.0                       # the polytropic constant, which is a constant of proportionality in the polytropic equation of state, relating to the inflow potential of matter.
m_p = 1.67262192e-24          # the mass of a proton in grams, which is used to convert the general density of the enthalpy to the electron density in the assumed pure hydrogen-ion plasma.
e = 4.803e-10                 # elementary charge in statcoulombs.
G = 6.674e-8                  # gravitational constant.
c = 2.9979e10                 # speed of light.
Z = 1.0                       # the ion charge number. Since hydrogen-ion plasma is being used, this is 1.
k_B = 1.3806e-16              # Boltzmann's constant
alpha_visc = 0.2              # viscosity parameter of the standard disc.
h_in = 0.5                    # height of the disc.
schwinger_limit = 4.41e13     # the Schwinger limit, which is the maximum magnetic field strength that can be generated before quantum electrodynamics effects become significant.
h_bar = 1.054571817e-27       # reduced Planck's constant in erg*s.
alpha_em = 1.0/137.036        # fine structure constant, which is a dimensionless physical constant characterizing the strength of the electromagnetic interaction between elementary charged particles.
C_anomaly = 1.0               # (U(1)) the anomaly coefficient, which is a dimensionless constant that characterizes the strength of the chiral anomaly in quantum field theory.
zeta_3 = 1.202056903159594285 # Riemann zeta function evaluated at 3, known as Apéry's constant, used for a normalization factor when integrating the planck distribution over all photons.
C_sph = 28/79                 # Sphaleron conversion factor - to account for sphaleron transitions in the early universe. Can be replaced with a differential system for higher accuracy, however this is a fairly accurate approximation for the time being.
time_step_correction = 0.05   # the step correction for the time loops, to avoid exceeding python's integer limit.
target_Beta = 6e-10           # the target baryon to photon ratio observed today.
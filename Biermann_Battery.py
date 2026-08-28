# list of terms to define:
# alpha_g = 
# beta = 
# nu = velocity of plasma fluid
# gamma = lorentz factor (relativistic speed factor)
# e = elementary charge of the electron
# m_i = mass of the ions (proton mass for hydrogen ion plasam)
# n = number density of the plasma
# E = electric field
# j = electrical current density
# rho = sigma (kerr metric)
# sigma = A (kerr metric)

#--------------------------------------------------------------------------------------------------------------------------------------------------------------
# Imports
import numpy as np
# kerr metric in boyer-lindquist geometry
from Params import M1D, a_star, x1D
from Kerr_metric import (
calculate_Z_1,
calculate_Z_2,
calculate_r_isco, 
calculate_x_0,
calculate_r,
calculate_delta,
calculate_sigma,
calculate_A
)
from Fishbone_Moncrief import (
    h_density,
    T_r,
    e_n,
    e_p,
    grad_e_n,
    grad_e_p,
    e_T,
    grad_e_T
    )

#-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Arrays, constants, and Conversions
# ALL UNITS ARE CGS
# 3D array combining M1D, x1D, and a_star, the masses of the PBHs, the radii of the PBHs, and the angular momenta of the PBHs, respectively.
M3D, x3D, a_star_3D = np.meshgrid(M1D, x1D, a_star, indexing='ij')
a_phys_3D = a_star_3D * M3D # the angular momentum in units of mass is defined as the product of mass and the dimensionless angular momentum.
l = 3.9 # the specific angular momentum of the accreting matter, measuring the amount of matter that falls into the accretion disc vs that which does not.
n_rel = 3.0 # The polytropic index of the assumed pure hydrogen-ion plasma, which can be used to relate the enthalpy to the electron density and pressure gradients. 
            # Results in a polytropic equation of state factor Gamma to equal 4/3, indicating a high-energy relativistic plasma.
K = 1.0 # the polytropic constant, which is a constant of proportionality in the polytropic equation of state, relating to the inflow potential of matter.
m_p = 1.67262192e-24 # the mass of a proton in grams, which is used to convert the general density of the enthalpy to the electron density in the assumed pure hydrogen-ion plasma.
Gamma = 4/3 # the polytropic equation of state factor, which is used to relate the enthalpy to the electron density and pressure gradients in the assumed pure hydrogen-ion plasma. 
theta = np.pi/2 # angle in radians (boyer-lindquist coordinates)
e = 4.803e-10

#----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Running functions
Z_1 = calculate_Z_1(a_star_3D)
Z_2 = calculate_Z_2(a_star_3D, Z_1)
r_isco = calculate_r_isco(M3D, Z_1, Z_2)
x_0 = calculate_x_0(M3D, r_isco)
r = calculate_r(x3D, M3D)
delta = calculate_delta(r, M3D, a_phys_3D)
sigma = calculate_sigma(r, M3D, a_phys_3D, theta)
A = calculate_A(r, M3D, a_phys_3D, theta, delta)

#--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# MATH
# Biermann Battery:

# Time stepping definitions
t = 0.0
dt = 1e-5
t_max = 1.0

# Where results will be stored:
chiral_CP_violation_data = []

# Current mass- all future functions will be run for this mass, and it will loop back to run the next mass in the series until the range of test masses is complete.
for i, M_C in enumerate(M1D):
   for j, a_star_C in enumerate(a_star):

      a_phys_C = a_star_C*M_C

# Physical spatial coordinates: r - radial coordinate; theta - polar coordinate; phi = azimuthal coordinate
r_physc = np.linspace(2.0 * M_C, 10.0 * M_C, 50)
theta_physc = np.linspace(0.1, np.pi - 0.1, 50)
phi_physc = np.linspace(0, 2*np.pi, 50)

# Combining into a 3D grid
r3D_phys, theta3D_phys, phi3D_phys = np.meshgrid(r_physc, theta_physc, phi_physc, indexing="ij")

# Calculating alpha_g and beta_phi
def calculate_alpha_g(sigma, A, delta):
   alpha_g = (sigma/A)*np.sqrt(delta)
   return alpha_g
def calculate_beta_phi(a_phys_3D, M3D, r, A):
   beta_phi = (-1*((2*a_phys_3D*M3D*r)/A**2))
   return beta_phi

# Rerunning the Kerr Metric and Fishhbone Moncrief equations for the physical 
delta = calculate_delta(r3D_phys, M_C, a_phys_C)
sigma = calculate_sigma(r3D_phys, M_C, a_phys_C, theta3D_phys)
A = calculate_A(r, M3D, a_phys_3D, theta, delta)
# Time loop
c_t = 0.0
while c_t < t_max:



   c_t = dt + c_t
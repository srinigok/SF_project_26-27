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
calculate_A,
calculate_x_1,
calculate_x_2,
calculate_x_3,
calculate_f,


)

#-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Arrays, constants, and Conversions
# ALL UNITS ARE CGS
# 3D array combining M1D, x1D, and a_star, the masses of the PBHs, the radii of the PBHs, and the angular momenta of the PBHs, respectively.
M3D, x3D, a_star_3D = np.meshgrid(M1D, x1D, a_star, indexing='ij')
a_phys_3D = a_star_3D * M3D # the angular momentum in units of mass is defined as the product of mass and the dimensionless angular momentum.
l = 3.9 # the specific angular momentum of the accreting matter, measuring the amount of matter that falls into the accretion disc vs that which does not.
n_rel = 3.0 # The polytropic index of the assumed pure hydrogen-ion plasma, which can be used to relate the enthalpy to the electron density and pressure gradients. 
m_p = 1.67262192e-24 # the mass of a proton in grams, which is used to convert the general density of the enthalpy to the electron density in the assumed pure hydrogen-ion plasma.
Gamma = 5/3 # the polytropic equation of state factor, which is used to relate the enthalpy to the electron density and pressure gradients in the assumed pure hydrogen-ion plasma. 
theta = np.pi/2 # angle in radians (boyer-lindquist coordinates)
k_B = 1.3806e-16 # Boltzmann's constant
K = 1e-3 # the polytropic constant, which is a constant of proportionality in the polytropic equation of state, relating to the inflow potential of matter. Set high to facilitate the temperature of the accretion disc.
c = 2.9979e10 # speed of light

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
x_1 = calculate_x_1(a_star_3D)
x_2 = calculate_x_2(a_star_3D)
x_3 = calculate_x_3(a_star_3D)
x3D_out = np.where(x3D > x_0, x3D, np.nan) 
f = calculate_f(M3D, x3D_out, x_1, x_2, x_3, x_0, a_star_3D)

#--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# MATH
def calculate_ln_h(r_isco, a_phys_3D, M3D, r, theta, delta, sigma, A,  l):
    first_term_sqrt = ((1 + 4*l**2*sigma**2*delta)/((A*np.sin(theta))**2))
    first_term_sqrt_safe = np.where(first_term_sqrt>0, first_term_sqrt, 0)
    first_term_denominator = (sigma*delta)/A
    first_term_denominator_safe = np.where(first_term_denominator>0, first_term_denominator, 1)
    first_term = (1/2)*np.log(
            (1 + np.sqrt(first_term_sqrt_safe))/
            first_term_denominator_safe
        )
    
    second_term_sqrt = (1 +
                              (4*l**2*sigma**2*delta)/
                              ((A*np.sin(theta))**2)
                              )
    second_term_sqrt_safe = np.where(second_term_sqrt>=0, second_term_sqrt, 0)
    second_term = (1/2)*np.sqrt(second_term_sqrt_safe)
    
    third_term = ((2*a_phys_3D*M3D*r*l)/(A))
    fourth_term = (1/2)*np.log((1 + np.sqrt(1 + 4*l**2*r_isco**2*((r_isco**2 - 2*M3D*r_isco + a_phys_3D**2)/((r_isco**3 + r_isco*a_phys_3D**2+2*M3D*a_phys_3D**2)**2))))/
                              (r_isco*(r_isco**2 - 2*M3D*r_isco + a_phys_3D**2)))
    fifth_term = (1/2)*np.sqrt(1 + (4*l**2*r_isco**2*(r_isco**2 - 2*M3D*r_isco + a_phys_3D**2))/
                            ((r_isco**3 + r_isco*a_phys_3D**2 + 2*M3D*a_phys_3D**2)**2))
    sixth_term = l*((2*a_phys_3D*M3D)/(r_isco**3 + r_isco*a_phys_3D**2 + 2*M3D*a_phys_3D**2))

    ln_h = (first_term - second_term - third_term - fourth_term + fifth_term + sixth_term)
    return ln_h
def calculate_T_r(x3D):
    T_r = 30.0 - ((x3D - 1.0)/9.0)*25.0
    return T_r
def calculate_h(ln_h):
    h = np.exp(ln_h)
    return h
def calculate_h_density(h, n_rel, K):
    h_density = np.where(h > 1.0, ((h - 1.0)/((1 + n_rel)*K))**n_rel, 0.0)
    return h_density
def calculate_e_n(h_density, m_p):
    e_n = h_density/m_p
    return e_n
def calculate_e_p(h, h_density, T_r, c):
    e_p = ((h-1.0)*h_density*c**2)/(4.0*(1.0 + T_r))
    return e_p
def calculate_e_T(e_n_safe, e_p, k_B):
    e_T = e_p/(e_n_safe*k_B)
    return e_T
#------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Running the functions/where to import from (edited out to avoid additional calculations):

# Enthalpy and gradient calculations.

# logarithmic and specific enthalpy.
ln_h = calculate_ln_h(r_isco, a_phys_3D, M3D, r, theta, delta, sigma, A, l)
h = calculate_h(ln_h)

# Density of the enthalpy gas.
h_density = calculate_h_density(h, n_rel, K)

# Temperature ratio- used to calculate the electron pressure.
T_r = calculate_T_r(x3D) 

# electron number density.
e_n = calculate_e_n(h_density, m_p)
e_n_safe = np.where(e_n > 0.0, e_n, 1.0) # to avoid division by zero in the calculation of e_T

# electron pressure.
e_p = calculate_e_p(h, h_density, T_r, c)
e_T = calculate_e_T(e_n_safe, e_p, k_B)

# results = {
#     "ln_h": ln_h,
#     "h": h,
#     "h_density": h_density,
#     "T_r": T_r,
#     "e_n": e_n,
#     "e_p": e_p,
#     "e_T": e_T,
# }
# print(results)
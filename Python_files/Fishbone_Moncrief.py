# Imports
import numpy as np
# kerr metric in boyer-lindquist geometry
from Params import(
    M3D,
    x3D,
    a_star_3D,
    a_phys_3D,
    theta,
)
from Kerr_Metric import (
    calculate_Z_1,
    calculate_Z_2,
    calculate_r_isco, 
    calculate_x_0,
    calculate_r,
    calculate_delta,
    calculate_sigma,
    calculate_A,
)

#----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Running functions/defining variables
Z_1 = calculate_Z_1(a_star_3D)
Z_2 = calculate_Z_2(a_star_3D, Z_1)
r_isco = calculate_r_isco(M3D, Z_1, Z_2)
x_0 = calculate_x_0(M3D, r_isco)
r = calculate_r(x3D, M3D)
delta = calculate_delta(r, M3D, a_phys_3D)
sigma = calculate_sigma(r, M3D, a_phys_3D, theta)
A = calculate_A(r, M3D, a_phys_3D, theta, delta)
x3D_out = np.where(x3D > x_0, x3D, np.nan)


#--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# MATH
def calculate_l(r, a_phys_3D, M3D):
    l = np.sqrt(M3D/r**3) * ((r**4 + r**2*a_phys_3D**2 - 2*M3D*r*a_phys_3D**2 - a_phys_3D*np.sqrt(M3D*r)*(r**2 - a_phys_3D**2))
    /(r**2 - 3*M3D*r + 2*a_phys_3D*np.sqrt(M3D*r)))
    return l
def calculate_ln_h(r_in, a_phys_3D, M3D, r_code, theta, delta, sigma, A,  l):
    first_term_sqrt = (1 + (4*l**2*sigma**2*delta)/((A*np.sin(theta))**2))
    first_term_sqrt_safe = np.where(first_term_sqrt > 0, first_term_sqrt, 0)
    first_term_denominator = (sigma*delta)/A
    first_term_denominator_safe = np.where(first_term_denominator > 0, first_term_denominator, 1)
    first_term = (1/2)*np.log(
            (1 + np.sqrt(first_term_sqrt_safe))/
            first_term_denominator_safe
        )
    
    second_term_sqrt = (1 +
                              (4*l**2*sigma**2*delta)/
                              ((A*np.sin(theta))**2)
                              )
    second_term_sqrt_safe = np.where(second_term_sqrt >= 0, second_term_sqrt, 0)
    second_term = (1/2)*np.sqrt(second_term_sqrt_safe)
    
    third_term = ((2*a_phys_3D*M3D*r_code*l)/(A))
    fourth_term = (1/2)*np.log((1 + np.sqrt(1 + 4*l**2*r_in**2*((r_in**2 - 2*M3D*r_in + a_phys_3D**2)/((r_in**3 + r_in*a_phys_3D**2+2*M3D*a_phys_3D**2)**2))))/
                              (r_in*(r_in**2 - 2*M3D*r_in + a_phys_3D**2)/(r_in**3 + r_in*a_phys_3D**2 + 2*M3D*a_phys_3D**2)))
    fifth_term = (1/2)*np.sqrt(1 + (4*l**2*r_in**2*(r_in**2 - 2*M3D*r_in + a_phys_3D**2))/
                            ((r_in**3 + r_in*a_phys_3D**2 + 2*M3D*a_phys_3D**2)**2))
    sixth_term = l*((2*a_phys_3D*M3D)/(r_in**3 + r_in*a_phys_3D**2 + 2*M3D*a_phys_3D**2))

    ln_h = (first_term - second_term - third_term - fourth_term + fifth_term + sixth_term)
    ln_h = np.where(r_code > r_in, ln_h, 0.0)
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
"""
Where to import/copy paste from.
Enthalpy and gradient calculations.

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
"""
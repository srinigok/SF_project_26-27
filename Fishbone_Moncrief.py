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
            # Results in a polytropic equation of state factor Gamma to equal 4/3, indicating a high-energy relativistic plasma.
K = 1.0 # the polytropic constant, which is a constant of proportionality in the polytropic equation of state, relating to the inflow potential of matter.
m_p = 1.67262192e-24 # the mass of a proton in grams, which is used to convert the general density of the enthalpy to the electron density in the assumed pure hydrogen-ion plasma.
Gamma = 4/3 # the polytropic equation of state factor, which is used to relate the enthalpy to the electron density and pressure gradients in the assumed pure hydrogen-ion plasma. 
theta = np.pi/2 # angle in radians (boyer-lindquist coordinates)
k_B = 1.3806e-16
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
    first_term = (1/2)*np.log(
            (1 + np.sqrt((1 + 4*l**2*sigma**2*delta)/((A*np.sin(theta))**2)))/
            ((sigma*delta)/A)
        )
    second_term = (1/2)*np.sqrt(1 +
                              (4*l**2*sigma**2*delta)/
                              ((A*np.sin(theta))**2)
                              )
    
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
#------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Running the functions/where to import from:

# Enthalpy calculation- used to solve for the electron density and pressure gradients.
ln_h = calculate_ln_h(r_isco, a_phys_3D, M3D, r, theta, delta, sigma, A, l)


#--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Assuming pure hydrogen-ion plasma, the enthalpy is related to the electron density and pressure gradients by the following equations:

# Creating the real specific enthalpy by exponentiating the natural log of h.
h = np.exp(ln_h) 

# The density of the enthalpy, which is used to calculate specific electron density and pressure gradients.
h_density = np.where(h > 1, (h - 1)/((1 + n_rel)*K), 0.0) 

# The varying temperature ratios of the plasma, which ranges from 5 to 30 keV from the inside to the outside of the accretion disc, respectively.
T_r = calculate_T_r(x3D) 

# The electron number density and pressure gradients, which are calculated from the enthalpy density and proton mass/temperature ratios of the plasma, respectively.
e_n = h_density/m_p
e_p = (K * (h_density**Gamma))/(1+T_r)

# The gradients of the electron number and pressure gradients, which are needed to calculate both the seed magnetic field and the electron temperature gradients.
grad_e_n = np.gradient(e_n)
grad_e_p = np.gradient(e_p)

# Electron temperature, found by dividing the electron pressure by the electron number density and the Boltzmann constant (which equals 1 when using natural units).
e_T = np.where(e_n > 0.0, e_p/(e_n*k_B), 0.0)

# The gradient of the electron temperature, which is needed to calculate the seed magnetic field.
grad_e_T = np.gradient(e_T)




# This was basically a test file to find the equipartition ceiling, its not really needed for the rest of the code.

import numpy as np
from Params import (
    G, 
    c, 
    resolution,
    n_rel, 
    K, 
    schwinger_limit,
    m_p
)
from Kerr_Metric import (
    calculate_Z_1, 
    calculate_Z_2, 
    calculate_r_isco, 
    calculate_delta, 
    calculate_sigma, 
    calculate_A
)
from Fishbone_Moncrief import (
    calculate_ln_h, 
    calculate_h, 
    calculate_h_density, 
    calculate_T_r, 
    calculate_e_p,
    calculate_l
)

M_C_grams = 1e7
a_star_C = 0.999

M_C_cm = M_C_grams * (G/c**2)
l_code = calculate_l(r_code, a_phys_3D, M_C_cm)

Z_1 = calculate_Z_1(a_star_C)
Z_2 = calculate_Z_2(a_star_C, Z_1)
r_isco_code = calculate_r_isco(1.0, Z_1, Z_2) 

r_code = np.linspace(1.001*r_isco_code, 10.0, resolution)
theta_physc = np.linspace(0.1, np.pi - 0.1, resolution)
phi_physc = np.linspace(0, 2*np.pi, resolution)

r3D_code, theta3D_phys, phi3D_phys = np.meshgrid(r_code, theta_physc, phi_physc, indexing="ij")

delta = calculate_delta(r3D_code, 1.0, a_star_C)
sigma = calculate_sigma(r3D_code, 1.0, a_star_C, theta3D_phys)
A = calculate_A(r3D_code, 1.0, a_star_C, theta3D_phys, delta)

ln_h = calculate_ln_h(r_isco_code, a_star_C, 1.0, r3D_code, theta3D_phys, delta, sigma, A, l_code)
h = calculate_h(ln_h)
h_density = calculate_h_density(h, n_rel, K)
x3D_code = np.sqrt(r3D_code)
T_r = calculate_T_r(x3D_code)


e_p_base = calculate_e_p(h, h_density, T_r, c)
p_max_base = np.max(e_p_base)

mass_scaling_factor = (1e11 / M_C_grams)**2  # Scaled relative to the 1e11g baseline
pressure_scaling_factor = mass_scaling_factor**(4/3)

p_max= p_max_base * pressure_scaling_factor

B_eq = np.sqrt(8 * np.pi * p_max)

print(f"B_eq: {B_eq:e}")

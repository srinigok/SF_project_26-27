#--------------------------------------------------------------------------------------------------------------------------------------------------------------
# Imports
import numpy as np
# kerr metric in boyer-lindquist geometry
from Params import M1D, a_star, x1D
theta = np.pi/2 # angle in radians (boyer-lindquist coordinates)


#-------------------------------------------------------------------------------------------------------------------------------------------------------
# Arrays, constants, and conversions
# 3D array combining M1D, x1D, and a_star, the masses of the PBHs, the radii of the PBHs, and the angular momenta of the PBHs, respectively.
M3D, x3D, a_star_3D = np.meshgrid(M1D, x1D, a_star, indexing='ij')
a_phys_3D = a_star_3D * M3D # the angular momentum in units of mass is defined as the product of mass and the dimensionless angular momentum.

#-------------------------------------------------------------------------------------------------------------------------------------------------------
# MATH

def calculate_Z_1(a_star_3D):
    Z_1 = 1 + (1 - (a_star_3D**2))**(1/3) * ((1 + a_star_3D)**(1/3) + (1 - a_star_3D)**(1/3))
    return Z_1
def calculate_Z_2(a_star_3D, Z_1):
    Z_2 = np.sqrt((3*a_star_3D**2) + Z_1**2)
    return Z_2
def calculate_r_isco(M3D, Z_1, Z_2):
    r_isco = M3D * (3 + Z_2 - np.sqrt((3 - Z_1)*(3 + Z_1 + 2*Z_2)))
    return r_isco
def calculate_x_0(M3D, r_isco):
    x_0 = np.sqrt(r_isco/M3D)
    return x_0
def calculate_r(x3D, M3D):
    r = x3D**2*(M3D)
    return r
def calculate_delta(r, M3D, a_phys_3D):
    delta = r**2 - 2*M3D*r + a_phys_3D**2
    return delta
def calculate_sigma(r, M3D, a_phys_3D, theta):
    sigma = r**2 + a_phys_3D**2*np.cos(theta)**2
    return sigma
def calculate_A(r, M3D, a_phys_3D, theta, delta):
    A = ((r**2 + a_phys_3D**2)**2 - a_phys_3D**2*delta*np.sin(theta)**2)
    return A
def calculate_g_tt(M3D, r, sigma):
    g_tt = -1*(1-(2*M3D*r)/(sigma))
    return g_tt
def calculate_g_rr(sigma, delta):
    g_rr = sigma/delta
    return g_rr
def calculate_g_thetatheta(sigma):
    g_thetatheta = sigma
    return g_thetatheta
def calculate_g_phiphi(r, a_phys_3D, M3D, theta, sigma):
    g_phiphi = (r**2 + a_phys_3D**2 + (2*M3D*r*a_phys_3D**2*(np.sin(theta)**2))/(sigma))*np.sin(theta)**2
    return g_phiphi
def calculate_g_ttheta(M3D, r, a_phys_3D, theta, sigma):
    g_ttheta = -1*((2*M3D*r*a_phys_3D*np.sin(theta)**2)/(sigma))
    return g_ttheta
def calculate_g_tphi(M3D, a_phys_3D, r, theta, sigma):
    g_tphi = (2*M3D*a_phys_3D*r*np.sin(theta)**2)/(sigma)
    return g_tphi

#--------------------------------------------------------------------------------------------------------------------------------------------------------------
# Running the functions/where to import from (edited out to save calculation time and variabe definitions):

# The innermost stable circular orbit (ISCO)- used to calculate the innermost limit of the accretion disk.
# Z_1 = calculate_Z_1(a_star_3D)
# Z_2 = calculate_Z_2(a_star_3D, Z_1)
# r_isco = calculate_r_isco(M3D, Z_1, Z_2)

# Dimensionless radius of the ISCO- used to calculate the innermost limit of the accretion disk in dimensionless units
# x_0 = calculate_x_0(M3D, r_isco)

# The physical radius of the black hole - used to calculate the geometry of the spacetime around the black hole in the Kerr metric.
# r = calculate_r(x3D, M3D)

# The Kerr metric functions- used to determine the geometry of the spacetime around the black hole.
# delta = calculate_delta(r, M3D, a_phys_3D)
# sigma = calculate_sigma(r, M3D, a_phys_3D, theta)
# A = calculate_A(r, M3D, a_phys_3D, theta, delta)

# The gravitational components of the Kerr metric:

# Time dilation component (time-time)
# g_tt = calculate_g_tt(M3D, r3D, sigma)

# Radial Curvature (radius-radius)
# g_rr = calculate_g_rr(sigma, delta)

# Polar curvature (space-space (vertical-vertical))
# g_thetatheta = calculate_g_theta_theta(sigma)

# Rotational curvature (space-space (rotational-rotational))
# g_phiphi = calculate_g_phi_phi(r3D, a_phys_3D, M3D, theta, sigma)

# Frame dragging component (time-space (vertical))
# g_ttheta = calculate_g_t_theta(M3D, r3D, a_phys_3D, theta, sigma)

# Frame dragging component (time-space (rotational))
# g_tphi = calculate_g_tphi(M3D, a_phys_3D, r, theta, sigma)
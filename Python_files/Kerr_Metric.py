#--------------------------------------------------------------------------------------------------------------------------------------------------------------
# Imports
import numpy as np
from numba import njit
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
 
def calculate_g_tphi(M3D, a_phys_3D, r, theta, sigma):
    g_tphi = -1*(2*M3D*a_phys_3D*r*np.sin(theta)**2)/(sigma)
    return g_tphi

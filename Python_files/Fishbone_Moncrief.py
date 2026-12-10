"""Fishbone-Moncrief torus helper equations."""

import numpy as np
from scipy.optimize import brentq




def calculate_l(r, a_phys_3D, M3D):
    l = np.sqrt(M3D/r**3)*((r**4 + r**2*a_phys_3D**2 - 2*M3D*r*a_phys_3D**2 - a_phys_3D*np.sqrt(M3D*r)*(r**2 - a_phys_3D**2))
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
    return np.maximum(T_r, 1.0)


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

def calculate_bounded_r_in(a):
    r_ph = 2.0*(1 + np.cos(2/3*np.arccos(-a)))

    def lim_inf(r_in):

        # _in terms

        l_in = calculate_l(r_in, a, 1.0)
        denom = r_in**3 + r_in*a**2 + 2.0*a**2
        d_in = r_in**2 - 2.0*r_in + a**2
        radical = np.sqrt(1.0+4.0*1.02*(l_in**2)*(r_in**2)*d_in/(denom**2))

        return 0.5*(np.log(2.0) - 1.0 + 4.0*a*np.sqrt(1.02)*l_in/denom - np.log((1.0+radical)/(r_in*d_in/denom)) + radical)
    
    bounded_r_in = brentq(lim_inf, r_ph + 0.05, 10.0)
    return bounded_r_in + 0.5
   
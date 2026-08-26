import numpy as np
from Params import a_star
from Kerr_metric import sigma, r, theta, delta, A, M2D


a = M2D*a_star # the angular momentum in units of mass is defined as the product of mass and the dimensionless angular momentum.

l = 3.8

r_in = 6.0 * M2D

def calculate_ln_h(a_star, M2D, r, theta, delta, sigma, a, l):
    ln_h = (
    1/2*np.log((1 + np.sqrt((1 + 4*l**2*sigma**2*delta)/((A*np.sin(theta))**2)))/(sigma*delta/A))
    - (1/2 * np.sqrt(1 + (4*l**2*sigma**2*delta)/(A*np.sin(theta))**2))
    - (2*a*M2D*r*l)/(A)
    - 1/2 * np.log(
      (1 + np.sqrt(1 + 4*l**2*r_in**2*(r_in**2 - 2*M2D*r_in + a**2)/(r_in**3 + r_in*a**2+2*M2D*a**2)**2))/
      ((r_in*(r_in**2 - 2*M2D*r_in + a**2))/(r_in**3 + r_in*a**2 + 2*M2D*a**2))
    )
    + 1/2*np.sqrt(1+(4*l**2*r_in**2*(r_in**2 - 2*M2D*r_in + a**2))/(r_in**3 + r_in*a**2 + 2*M2D*a**2)**2)
    + l*((2*a*M2D)/(r_in**3 + r_in*a**2 + 2*M2D*a**2))
    )
    return ln_h
ln_h = calculate_ln_h(a_star, M2D, r, theta, delta, sigma, a, l)
print(ln_h)

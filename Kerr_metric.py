import numpy as np
# kerr metric in boyer-lindquist geometry
from Params import M1D, a_star
theta = np.pi/2 # angle in radians (boyer-lindquist coordinates)


# quantities used by r_isco, the innermost stable circular orbit, which is the smallest radius at which a particle can orbit a black hole without falling in. It is a function of the dimensionless angular momentum and is used to calculate the radius of the innermost stable circular orbit.
def calculate_Z_1(a_star):
    Z_1 = 1 + (1 - (a_star**2))**(1/3) * ((1 + a_star)**(1/3) + (1 - a_star)**(1/3))
    return Z_1
Z_1 = calculate_Z_1(a_star)
print(Z_1)

def calculate_Z_2(a_star, Z_1):
    Z_2 = np.sqrt((3*a_star**2) + Z_1**2)
    return Z_2
Z_2 = calculate_Z_2(a_star, Z_1)
print(Z_2)

# Innermost Stable Circular Orbit (ISCO) radius

def calculate_r_isco(M1D, Z_1, Z_2):
    r_isco = M1D * (3 + Z_2 - np.sqrt((3 - Z_1)*(3 + Z_1 + 2*Z_2)))
    return r_isco
r_isco = calculate_r_isco(M1D, Z_1, Z_2)
print(r_isco)

def calculate_x_0(M1D, r_isco):
    x_0 = np.sqrt(r_isco/M1D)
    return x_0
x_0 = calculate_x_0(M1D, r_isco)
print(x_0)

# 2D array of the radii of the PBHs
x2D = np.geomspace(x_0 + 0.001, 10.0, num=500)

# 2D array combining M1D and x2D
M2D = np.broadcast_to(M1D, x2D.shape)

# x

def calculate_r(x2D, M2D):
    r = x2D**2*(M2D)
    return r
r = calculate_r(x2D, M2D)
print(r)

# Kerr metric

def calculate_delta(r, M1D, a_star):
    delta = r**2 - 2*M1D*r + a_star**2
    return delta
delta = calculate_delta(r, M1D, a_star)
print(delta)

# sigma

def calculate_sigma(r, M1D, a_star, theta):
    sigma = r**2 + a_star**2*np.cos(theta)**2
    return sigma
sigma = calculate_sigma(r, M1D, a_star, theta)
print(sigma)

# A

def calculate_A(r, M1D, a_star, theta, delta):
    A = ((r**2 + a_star**2)**2 - a_star**2*delta*np.sin(theta)**2)
    return A
A = calculate_A(r, M1D, a_star, theta, delta)
print(A)

# figure 3

def calculate_A_x(x2D, a_star):
    A_x = 1 + (a_star**2/x2D**4) + (2*a_star**2/x2D**6)
    return A_x
A_x = calculate_A_x(x2D, a_star)
print(A_x)

# figure 4

def calculate_B_x(x2D, a_star):
    B_x = 1 + (a_star/x2D**3)
    return B_x
B_x = calculate_B_x(x2D, a_star)
print(B_x)

# figure 5

def calculate_C_x(x2D, a_star):
    C_x = 1 - (3/x2D**2) + (2*a_star/x2D**3)
    return C_x
C_x = calculate_C_x(x2D, a_star)
print(C_x)

# figure 6

def calculate_D_x(x2D, a_star):
    D_x = 1 - (2/x2D**2) + (a_star**2/x2D**4)
    return D_x
D_x = calculate_D_x(x2D, a_star)
print(D_x)

# figure 7

def calculate_E_x(x2D, a_star):
    E_x = 1 + (4*a_star**2/x2D**4) - (4*a_star**2/x2D**6) + (3*a_star**4/x2D**8)
    return E_x
E_x = calculate_E_x(x2D, a_star)
print(E_x)

# figure 8

def calculate_F_x(x2D, a_star):
    F_x = 1 - (2*a_star/x2D**3) + (a_star**2/x2D**4)
    return F_x
F_x = calculate_F_x(x2D, a_star)
print(F_x)

# figure 9

def calculate_G_x(x2D, a_star):
    G_x = 1 - (2/x2D**2) + (a_star/x2D**3)
    return G_x
G_x = calculate_G_x(x2D, a_star)
print(G_x)

# figure 10

def calculate_x_1(a_star):
    x_1 = 2 * np.cos((1/3)*np.arccos(a_star) - (np.pi/3))
    return x_1
x_1 = calculate_x_1(a_star)
print(x_1)

def calculate_x_2(a_star):
    x_2 = 2 * np.cos((1/3)*np.arccos(a_star) + (np.pi/3))
    return x_2
x_2 = calculate_x_2(a_star)
print(x_2)

def calculate_x_3(a_star):
    x_3 = -2 * np.cos((1/3)*np.arccos(a_star))
    return x_3
x_3 = calculate_x_3(a_star)
print(x_3)

#figure 11

def calculate_f(M2D, x2D, x_1, x_2, x_3, x_0, a_star):
  
  # first term outside brackets

  out = (3/(2*M2D)) * (1/(x2D**2*(x2D**3-3*x2D+2*a_star)))

  # half of the inside of the brackets (including the phis)

  in_half = (x2D - x_0 - (3/2)*a_star*(np.log(x2D/x_0)))

  # Psi_1

  Psi_1 = ((3*(x_1 - a_star)**2)/(x_1*(x_1 - x_2)*(x_1 - x_3)))

  # Psi_2

  Psi_2 = ((3*(x_2 - a_star)**2)/(x_2*(x_2 - x_1)*(x_2 - x_3)))

  # Psi_3

  Psi_3 = (3*(x_3-a_star)**2)/(x_3*(x_3 - x_1)*(x_3 - x_2))

  f = out * (in_half 
              - Psi_1*np.log((x2D-x_1)/(x_0-x_1))
              - Psi_2*np.log((x2D-x_2)/(x_0-x_2)) 
              - Psi_3*np.log((x2D-x_3)/(x_0-x_3)))
  return f
f = calculate_f(M2D, x2D, x_1, x_2, x_3, x_0, a_star)
print(f)
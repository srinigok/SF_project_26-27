import numpy as np
# kerr metric in boyer-lindquist geometry
r = 10.0 # radius of PBH
M_array = np.array([5.0, 10.0, 15.0]) # masses of PBHs
a_star = 0.5 # angular momentum of PBH
θ = np.pi/2 # angle in radians (boyer-lindquist coordinates)

# delta

def calculate_delta(r, M_array, a_star):
    delta = r**2 - 2*M_array*r + a_star**2
    return delta
delta = calculate_delta(r, M_array, a_star)
print(delta)

# sigma

def calculate_sigma(r, M_array, a_star, θ):
    sigma = r**2 + a_star**2*np.cos(θ)**2
    return sigma
sigma = calculate_sigma(r, M_array, a_star, θ)
print(sigma)

# A

def calculate_A(r, M_array, a_star, θ, delta):
    A = ((r**2 + a_star**2)**2 - a_star**2*delta*np.sin(θ)**2)
    return A
A = calculate_A(r, M_array, a_star, θ, delta)
print(A)
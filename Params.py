import numpy as np

# these are the default global parameters to test the model- if you want to test your own parameters, modify these or override in main.

M1D = np.array([5.0, 10.0, 15.0]) # masses of PBHs

a_star = 0.5 # angular momentum of PBH

n_radius = 500 # number of radii slices of accretion disc

x_max = 10.0 # maximum radius of the accretion disc

x_offset = 0.001 # offset to avoid division by zero


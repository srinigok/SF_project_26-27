import numpy as np

# these are the default global parameters to test the model- if you want to test your own parameters, modify these.

M1D = np.linspace(5.0, 15.0, num=3) # masses of PBHs - 1D array

a_star = np.linspace(0.001, 0.999, num=50) # angular momentum of PBH - 1D array

x1D = np.geomspace(1 + 0.001, 10.0, num=500) # radii of PBHs - 1D array
import numpy as np
import glob
import os
from Params import (
    M1D,
    a_star,
    iterations,    
    resolution,
    h_bar,   
    alpha_em,    
    C_anomaly,
    G,
    c,
    k_B,
    zeta_3,
    C_sph
)



overall_path = "C:/SF/SF_project_26-27/Results/MRI_dynamo_amps"
folder_name = f"Amp_{M1D[0] :.1e}_{M1D[-1] :.1e}_{len(M1D)}_{a_star[0] :.2f}_{a_star[-1] :.2f}_{len(a_star)}_{iterations}_{resolution}"
file_dir = os.path.join(overall_path, folder_name)
file_format = os.path.join(file_dir, "*.npz")
file_name = glob.glob(file_format)

target_Beta = 6e-10
min_difference = float('inf')
best_M = None
best_a_star = None
best_Beta = None

for file in file_name:
    data = np.load(file)

    # Extracting data from the B_field file to allow for postprocessing calculations.
    B_max_history = data['B_max_history']
    B_field = data['B_field']
    B_phi = B_field[2][:, :, 0]
    M_C_grams = data['M_C_grams']
    M_C_cm = M_C_grams*(G/c**2)
    a_star_C = data['a_star_C']
    e_p = data['e_p']
    e_T = data['e_T'][:, :, 0]
    e_n = data['e_n']
    e_n_2d = e_n[:, :, 0]
    r_physc = data['r_physc']
    theta_physc = data['theta_physc']
    Psi_phys = data['Psi_phys'][:, :, 0]
    omega_tilde = data['omega_tilde'][:, :, 0]
    sigma_phys = data['sigma_phys'][:, :, 0]
    dt_phys = data['dt_phys']


    # 2D axisymmetric volume weights
    dr = r_physc[1] - r_physc[0]
    dtheta = theta_physc[1] - theta_physc[0]
    d_V_2d = 2*np.pi*sigma_phys*np.sin(theta_physc)*dr*dtheta

    # Physical Azimuthal Vector Potential
    A_phihat = (Psi_phys*M_C_cm)/(omega_tilde + 10**(-30)) 

    # Integrating total chiral leptons using conservation law L == n_5 + (C_anomaly*alpha/pi)*helicity constant = 0 (with total volume V cancelled out) sum and convert to CGS.
    dN_L = (C_anomaly*alpha_em)/(np.pi*h_bar*c) * np.abs(np.sum(2*A_phihat*B_phi*d_V_2d))

    # Scalar photon density n_gamma and cosmic PBH density n_PBH
    T_mean = np.mean(e_T[e_n_2d > np.min(e_n_2d) * 1.01])
    n_gamma = (2*zeta_3)/(np.pi**2) * ((k_B*T_mean/(h_bar*c)))**3
    t_form = 10**(-23) * (M_C_grams/10**(15))
    Beta_PBH = 10**(-5)/M_C_grams
    n_PBH = Beta_PBH*((3*c**2)/(32*np.pi*G*t_form**2*M_C_grams))

    # Final Baryon-to-Photon Ratio!
    Beta = C_sph*(dN_L * n_PBH)/(n_gamma)

    diff = abs(Beta - target_Beta)
    if diff < min_difference and Beta > 0:
        min_difference = diff
        best_M = float(M_C_grams)
        best_a_star = float(a_star_C)
        best_Beta = float(Beta)
print(f"The closest mass and spin combintation out of the tested masses and spins to the current asymmetry ratio is {best_M :.5e} grams with a spin value of {best_a_star}. It had a Beta value of {best_Beta :.5e}." )
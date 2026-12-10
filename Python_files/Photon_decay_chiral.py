import numpy as np
import glob
import os
from Paths import MRI_DYNAMO_DIR
from Params import (
    M1D,
    a_star,
    iterations,    
    resolution,
    h_bar,      
    C_anomaly,
    G,
    c,
    C_sph,
    alpha_Y,
    entropy_dilution,
    cosmic_plasma_state,
    eps_CP,
    
)

overall_path = str(MRI_DYNAMO_DIR)
folder_name = f"Amp_{M1D[0] :.1e}_{M1D[-1] :.1e}_{len(M1D)}_{a_star[0] :.2f}_{a_star[-1] :.2f}_{len(a_star)}_{iterations}_{resolution}"
file_dir = os.path.join(overall_path, folder_name)
file_format = os.path.join(file_dir, "*.npz")
file_name = glob.glob(file_format)

if not file_name:
    raise FileNotFoundError(
        f"No MRI output files were found in '{file_dir}'. Run MRI_amplification.py first."
    )

target_Beta = 6e-10
min_difference = float('inf')
best_M = None
best_a_star = None
best_Beta = None
best_req_fPBH = None
best_req_eps_fPBH = None

for file in file_name:
    data = np.load(file)

    # Extracting data from the B_field file to allow for postprocessing calculations.
    B_field = data['B_field']
    B_phi = B_field[2]
    M_C_grams = data['M_C_grams']
    M_C_cm = M_C_grams*(G/c**2)
    a_star_C = data['a_star_C']
    e_T = data['e_T']
    e_n = data['e_n']
    r_physc = data['r_physc']
    theta_physc = data['theta_physc']
    Psi_phys = data['Psi_phys']
    omega_tilde = data['omega_tilde']
    sigma_phys = data['sigma_phys']
    H_signed_mean = float(data["H_signed_mean"])
    H_std = float(data["H_std"])


    # 2D axisymmetric volume weights
    dr = r_physc[1] - r_physc[0]
    dtheta = theta_physc[1] - theta_physc[0]

    # Integrating total chiral leptons using conservation law L == n_5 + (C_anomaly*alpha/pi)*helicity constant = 0 (with total volume V cancelled out) sum and convert from Gaussian CGS to Heaviside Lorentz.
    dN_L = ((C_anomaly*alpha_Y)/(4.0*np.pi**2*h_bar*c))*abs(H_signed_mean)
    dN_L_std = ((C_anomaly*alpha_Y)/(4.0*np.pi**2*h_bar*c))*H_std

    cosmo = cosmic_plasma_state(M_C_grams)

    # Scalar photon density n_gamma and cosmic PBH density n_PBH
    n_PBH = cosmo["n_PBH_op"]
    n_gamma = cosmo["n_gamma_op"]

    # Final Baryon-to-Photon Ratio!
    Beta = (C_sph*(dN_L*n_PBH)/n_gamma)/entropy_dilution
    Beta_std = (C_sph*(dN_L_std*n_PBH)/n_gamma)/entropy_dilution

   

    diff = abs(Beta - target_Beta)
    if diff < min_difference and Beta > 0:
        min_difference = diff
        best_M = float(M_C_grams)
        best_a_star = float(a_star_C)
        best_Beta = float(Beta)
        best_req_fPBH = target_Beta / max(Beta, 1e-300)
        best_req_eps_fPBH = eps_CP*best_req_fPBH


print(f"""The closest mass and spin combintation out of the tested masses and spins to the current asymmetry ratio is {best_M :.5e} grams with a spin value of {best_a_star}. 
It had a Beta value of {best_Beta :.5e}.
The required dark-matter fraction of PBHs needed to match today's observation of baryon asymmetry (6e-10) is {best_req_fPBH}.
A parameter-independent constraint on eps_CP and fPBH(the CP violation parameter) is {best_req_eps_fPBH}.
""" )
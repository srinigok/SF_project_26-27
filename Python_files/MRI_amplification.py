
"""
list of terms to define: (delete when done)
alpha_g = gravitomagnetic redshift (moving away)
beta = gravitomagnetic potential
nu = velocity of plasma fluid
gamma = lorentz factor (relativistic speed factor)
e = elementary charge of the electron
m_i = mass of the ions (proton mass for hydrogen ion plasam)
n = number density of the plasma
E = electric field
j = electrical current density
the variables for the kerr metric are different in Khanna's paper, so the equivalent erxpressions are detailed here.
rho (Khanna's paper)^2 = sigma (kerr metric)
sigma (Khanna's paper)^2 = A (kerr metric)
therefore rho = sqrt(sigma) and sigma = sqrt(A)
for cross products: (A ⨯ e_phihat) · B = A_theta * B_r - A_r * B_theta
"""

#--------------------------------------------------------------------------------------------------------------------------------------------------------------
# Imports
import numpy as np
from tqdm import tqdm
from Params import M1D, a_star, x1D
from Kerr_Metric import (
calculate_Z_1,
calculate_Z_2,
calculate_r_isco, 
calculate_delta,
calculate_sigma,
calculate_A,
calculate_g_tt,
calculate_g_rr,
calculate_g_thetatheta,
calculate_g_phiphi,
calculate_g_ttheta,
calculate_g_tphi
)
from Fishbone_Moncrief import (
calculate_ln_h,
calculate_h,
calculate_h_density,
calculate_T_r,
calculate_e_p,
)
from Biermann_Battery import (
B_field,
r3D_phys, 
theta3D_phys, 
calculate_alpha_g,
calculate_beta_phi,
calculate_gamma,
calculate_v_phi,
calculate_Omega as calculate_Omega_Biermann
)

#-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Arrays, constants, and Conversions
# ALL UNITS ARE CGS
# 3D array combining M1D, x1D, and a_star, the masses of the PBHs, the radii of the PBHs, and the angular momenta of the PBHs, respectively.
M3D, x3D, a_star_3D = np.meshgrid(M1D, x1D, a_star, indexing='ij')
a_phys_3D = a_star_3D * M3D   # the angular momentum in units of mass is defined as the product of mass and the dimensionless angular momentum.
l = 3.9                       # the specific angular momentum of the accreting matter, measuring the amount of matter that falls into the accretion disc vs that which does not.
n_rel = 3.0                   # The polytropic index of the assumed pure hydrogen-ion plasma, which can be used to relate the enthalpy to the electron density and pressure gradients. Results in a polytropic equation of state factor Gamma to equal 4/3, indicating a high-energy relativistic plasma.                     
K = 1.0                       # the polytropic constant, which is a constant of proportionality in the polytropic equation of state, relating to the inflow potential of matter.
m_p = 1.67262192e-24          # the mass of a proton in grams, which is used to convert the general density of the enthalpy to the electron density in the assumed pure hydrogen-ion plasma.
Gamma = 4/3                   # the polytropic equation of state factor, which is used to relate the enthalpy to the electron density and pressure gradients in the assumed pure hydrogen-ion plasma. 
theta = np.pi/2               # polar angle in radians (boyer-lindquist coordinates).
e = 4.803e-10                 # elementary charge in statcoulombs.
G = 6.674e-8                  # gravitational constant.
c = 2.9979e10                 # speed of light.
Z = 1.0                       # the ion charge number. Since hydrogen-ion plasma is being used, this is 1.
k_B = 1.3806e-16              # Boltzmann's constant.                        
alpha_visc = 0.2              # viscosity parameter of the standard disc.
h_in = 0.5                    # height of the disc.
# to define in time loop:
    # H = h_in*M_C_cm - height in cm of the disc.
    # for r3D_phys<=r_isco:
        #E_tilde = E_tilde
        # l_tilde = l_tilde
    #    
#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Data imports


#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# MATH
def calculate_e_rhat(delta, sigma):
    e_rhat = np.sqrt(delta)/np.sqrt(sigma)
    return e_rhat
def calculate_e_thetahat(sigma):
    e_thetahat = 1/np.sqrt(sigma)
    return e_thetahat
def calculate_e_phihat(omega_tilde):
    e_phihat = 1/omega_tilde
    return e_phihat
def calculate_omega_tilde(A, sigma, theta3D):
    omega_tilde = (np.sqrt(A)/np.sqrt(sigma))*np.sin(theta3D)
    return omega_tilde
def calculate_E_tilde(r3D_phys, M3D, a_phys_3D):
    top = (r3D_phys)**(1.5) - 2*M3D*np.sqrt(r3D_phys) + a_phys_3D*np.sqrt(M3D)
    bottom = r3D_phys**(0.75) * np.sqrt(r3D_phys**(1.5) - 3*M3D*np.sqrt(r3D_phys) + 2*a_phys_3D*np.sqrt(M3D))
    E_tilde = top/bottom
    return E_tilde
def calculate_l(r3D_phys, M3D, a_phys_3D):
    top = np.sqrt(M3D)*(r3D_phys**2 - 2*a_phys_3D*np.sqrt(M3D)*np.sqrt(r3D_phys) + a_phys_3D**2)
    bottom = r3D_phys**(0.75) * np.sqrt(r3D_phys**(1.5) - 3*M3D*np.sqrt(r3D_phys) + 2*a_phys_3D*np.sqrt(M3D))
    l = (top)/(bottom)
    return l
def calculate_Omega(r3D_phys, M3D, l_tilde, a_phys_3D, E_tilde):
    Omega = ((r3D_phys-2*M3D)*l_tilde+2*a_phys_3D*M3D*E_tilde)/((r3D_phys**3 + a_phys_3D**2*r3D_phys + 3*M3D*a_phys_3D**2)*E_tilde - 2*a_phys_3D*M3D*l_tilde)
    return Omega
def calculate_eta(alpha_visc, H, Omega, omega, alpha_g, omega_tilde, R):
    eta = alpha_visc*H**2*((Omega - omega)/(alpha_g))*((omega_tilde)/(R))
    return eta
def calculate_B_0(e_p):
    B_0 = np.sqrt(8*np.pi*e_p)
    return B_0
def calculate_g_alphag_B_B0(alpha_g, B_field, B_0):
    g_alpha_B_B0 = 1/(1+((alpha_g*np.linalg.norm(B_field, axis=0))/B_0)**2)
    return g_alpha_B_B0
def calculate_alpha(alpha_visc, H, Omega, omega, alpha_g):
    alpha = 3*alpha_visc*H*((Omega - omega)/(alpha_g))
    return alpha
def calculate_T(alpha_g, B_phi, omega_tilde):
    T = alpha_g*omega_tilde*B_phi
    return T
def calculate_dr_dtau_part(r3D_phys, E_tilde, a_phys_3D, M3D, l_tilde, delta):
    dr_dtau_part = (np.sqrt(
    E_tilde**2*(r3D_phys**3 + a_phys_3D**2*r3D_phys + 2*M3D*a_phys_3D**2)
    - 4*a_phys_3D*M3D*E_tilde*l_tilde
    - (r3D_phys - 2*M3D)*l_tilde**2
    - r3D_phys*delta
    ))/(np.sqrt(r3D_phys**3))
    return dr_dtau_part
def calculate_dt_dtau_part(r3D_phys, a_phys_3D, M3D, E_tilde, l_tilde, delta):
    dt_dtau_part = ((r3D_phys**3 + a_phys_3D**2*r3D_phys + 2*M3D*a_phys_3D**2)
    * E_tilde - 2*a_phys_3D*M3D*l_tilde)/(r3D_phys*delta)
    return dt_dtau_part
def calculate_u_accr(delta, A, dr_dtau_part, dt_dtau_part):
    u_accr = (np.sqrt(A)/delta)*(dr_dtau_part/dt_dtau_part)
    return u_accr
def calculate_v_p(u_accr, e_rhat, e_thetahat, theta3D_phys, H):
    z = r3D_phys*np.cos(theta3D_phys)
    v_p = -1*u_accr*(np.sin(theta3D_phys)*e_rhat + np.cos(theta3D_phys)*e_thetahat)*np.exp(-1*(z/H)**2)
    return v_p
def calculate_omega(beta_phi):
    omega = -1*beta_phi
    return omega
def calculate_tau_esc(Omega):
    tau_esc = (2*np.pi)/Omega
    return tau_esc
def calculate_f_alphag_B_B0(alpha_g, B_field, B_0, B_phi):
    B_magnitude = np.linalg.norm(B_field, axis=0)
    ratio = (alpha_g*B_magnitude/B_0)
    escape = -1*np.sign(B_phi) * (ratio**2 - 1)
    f_alphag_B_B0 = np.where(ratio>1, escape, 0)
    return f_alphag_B_B0

for i, M_C_grams in enumerate(M1D):
   M_C_cm = M_C_grams * (G/c**2)
   for j, a_star_C in enumerate(a_star):

      # Loading file from Biermann_Battery.py
      seed_directory = 'C:/Users/srini/OneDrive/SF_project_26-27/Results/Seed fields/Test_1e13_1e14_1e15'
      seed_name = f'Seed_mag_field_M{M_C_grams}_a_star{a_star_C:.3f}.npz'
      seed_path = seed_directory +  seed_name
      B_field = np.load(seed_path)['B_field']


      a_C_cm = a_star_C*M_C_cm
      H = h_in*M_C_cm
      l_phys = l*M_C_cm

      # r_isco- needed for the definition of the radial grid.
      Z_1 = calculate_Z_1(a_star_C)
      Z_2 = calculate_Z_2(a_star_C, Z_1)
      r_isco = calculate_r_isco(M_C_cm, Z_1, Z_2)     

      # Physical spatial coordinates: r - radial coordinate; theta - polar coordinate; phi = azimuthal coordinate
      r_physc = np.linspace(1.001*r_isco, 10.0*M_C_cm, 25)
      theta_physc = np.linspace(0.1, np.pi - 0.1, 25)
      phi_physc = np.linspace(0, 2*np.pi, 25)
            
      # Code spatial coords to keep things relative to one another and normalized.
      r_code = r_physc / M_C_cm

      # Combining into a 3D grid
      r3D_code, theta3D_phys, phi3D_phys = np.meshgrid(r_code, theta_physc, phi_physc, indexing="ij")
      r3D_phys, theta3D_phys, phi3D_phys = np.meshgrid(r_physc, theta_physc, phi_physc, indexing="ij")

      # Constants
      R = r3D_phys*(np.sin(theta3D_phys))
      B_phi = B_field[2]
      
      # Rerunning the Kerr Metric and Fishhbone-Moncrief equations for the physical coordinates and properties of the PBH and the surrounding environment.
      delta = calculate_delta(r3D_phys, M_C_cm, a_C_cm)
      sigma = calculate_sigma(r3D_phys, M_C_cm, a_C_cm, theta3D_phys)
      A = calculate_A(r3D_phys, M_C_cm, a_C_cm, theta3D_phys, delta)
      g_tt = calculate_g_tt(M_C_cm, r3D_phys, sigma)
      g_rr = calculate_g_rr(sigma, delta)
      g_thetatheta = calculate_g_thetatheta(sigma)
      g_phiphi = calculate_g_phiphi(r3D_phys, a_C_cm, M_C_cm, theta3D_phys, sigma)
      g_ttheta = calculate_g_ttheta(M_C_cm, r3D_phys, a_C_cm, theta3D_phys, sigma)
      g_tphi = calculate_g_tphi(M_C_cm, a_C_cm, r3D_phys, theta3D_phys, sigma)
      
      ln_h = calculate_ln_h(r_isco, a_C_cm, M_C_cm, r3D_phys, theta3D_phys, delta, sigma, A, l_phys )
      h = calculate_h(ln_h)
      h_density = calculate_h_density(h, n_rel, K)
      x3D_phys = np.sqrt(r3D_phys / M_C_cm)
      T_r = calculate_T_r(x3D_phys)
      e_p = calculate_e_p(h, h_density, T_r, c)

      # Running the Biermann battery functions
      beta_phi = calculate_beta_phi(a_C_cm, M_C_cm, r3D_phys, A)
      alpha_g = calculate_alpha_g(sigma, A, delta)
      omega = calculate_omega(beta_phi)
      Omega_Biermann = calculate_Omega_Biermann(g_tphi, l_phys, g_tt, g_phiphi)
      v_phi = calculate_v_phi(Omega_Biermann, beta_phi, alpha_g, g_phiphi)
      v_phi = np.clip(v_phi, -0.999, 0.999)
      gamma = calculate_gamma(v_phi)

      # Finding the maximum values of the electron number density and pressure, and normalizing them to 1 for the purpose of calculating the gradients and reducing the risk of errors due to overflow.
      p_max = np.max(e_p)
      e_p_code = e_p/p_max
      
      # Running the amplification functions
      e_rhat = calculate_e_rhat(delta, sigma)
      e_thetahat = calculate_e_thetahat(sigma)
      omega_tilde = calculate_omega_tilde(A, sigma, theta3D_phys)

      # E_tilde and l_tilde definitions
      
      # Raw E_tilde and l
      E_tilde_raw = calculate_E_tilde(r3D_phys, M_C_cm, a_C_cm)
      l_raw = calculate_l(r3D_phys, M_C_cm, a_C_cm)

      # E_tilde and l at the ISCO
      E_tilde_at_isco = calculate_E_tilde(r_isco, M_C_cm, a_C_cm)
      l_at_isco = calculate_l(r_isco, M_C_cm, a_C_cm)

      # Freezing the values at the isco, because values inside the isco are not considered because the particles get drawn completely in.
      E_tilde = np.where(r3D_phys <= r_isco, E_tilde_at_isco, E_tilde_raw)
      l = np.where(r3D_phys <= r_isco, l_at_isco, l_raw)
      l_tilde = 0.99*l
        
      # More amplification functions

      
      Omega = calculate_Omega(r3D_phys, M_C_cm, l_tilde, a_C_cm, E_tilde)
      eta = calculate_eta(alpha_visc, H, Omega, omega, alpha_g, omega_tilde, R)
      B_0 = calculate_B_0(e_p)
      g_alphag_B_B0 = calculate_g_alphag_B_B0(alpha_g, B_field, B_0)
      alpha = calculate_alpha(alpha_visc, H, Omega, omega, alpha_g)
      T = calculate_T(alpha_g, B_phi, omega_tilde)
      T_0 = np.copy(T, order = 'K', subok = False)
      dr_dtau_part = calculate_dr_dtau_part(r3D_phys, E_tilde, a_C_cm, M_C_cm, l_tilde, delta)
      dt_dtau_part = calculate_dt_dtau_part(r3D_phys, a_C_cm, M_C_cm, E_tilde, l_tilde, delta)
      u_accr = calculate_u_accr(delta, A, dr_dtau_part, dt_dtau_part)
      v_p = calculate_v_p(u_accr, e_rhat, e_thetahat, theta3D_phys, H)
      tau_esc = calculate_tau_esc(Omega)
      f_alphag_B_B0 = calculate_f_alphag_B_B0(alpha_g, B_field, B_0, B_phi)
      dr_code = r_code[1] - r_code[0]
      dr_phys = r_physc[1] - r_physc[0]
      dt = 0.1*(dr_phys/c)

      Psi = np.zeros_like(r3D_phys)

      # History of the maximum mag field strength for B_field
      B_max_history = []
      B_field_history = [np.copy(B_field)]

      # Defining the max amount of repeat times
      max_iterations = 2500

      # Time loop for the actual mechanism- uses above variables to calculate mag field for each step. tqdm added for progress bar.
      for iterations in tqdm(range(max_iterations), desc=f"M={float(M_C_grams):.1e}g, a*={a_star_C: .2f}", leave = False, ncols=100, mininterval=0.5):

          # Defining gradients
          dPsi_dr, dPsi_dtheta = np.gradient(Psi, r_code, axis=0), np.gradient(Psi, theta_physc, axis=1)
          grad_Psi_r, grad_Psi_theta = dPsi_dr*e_rhat, dPsi_dtheta*e_thetahat
          domega_dr, domega_dtheta = np.gradient(omega, r_code, axis=0), np.gradient(omega, theta_physc, axis=1)
          grad_omega_r, grad_omega_theta = domega_dr*e_rhat, domega_dtheta*e_thetahat
          dT_dr, dT_dtheta = np.gradient(T, r_code, axis=0), np.gradient(T, theta_physc, axis=1)
          grad_T_r, grad_T_theta = dT_dr*e_rhat, dT_dtheta*e_thetahat
          dOmega_dr, dOmega_dtheta = np.gradient(Omega, r_code, axis=0), np.gradient(Omega, theta_physc, axis=1)
          grad_Omega_r, grad_Omega_theta = dOmega_dr*e_rhat, dOmega_dtheta*e_thetahat

          
          # Poloidal field generation
          
          # First left
          first_leftP = alpha_g*(v_p*grad_Psi_r)

          # Second left
          second_on_left_divergence_r = (alpha_g/omega_tilde**2)*grad_Psi_r
          second_on_left_divergence_theta = (alpha_g/omega_tilde**2)*grad_Psi_theta
          divergence_term = np.gradient(second_on_left_divergence_r, r_code, axis=0) + np.gradient(second_on_left_divergence_theta, theta_physc, axis=1)
          second_leftP = (eta/gamma)*omega_tilde**2*divergence_term

          # Third left
          third_leftP = (eta*omega_tilde)/gamma*(v_phi
                                                *((grad_omega_r*grad_Psi_r) + (grad_omega_theta*grad_Psi_theta)) 
                                                + alpha*g_alphag_B_B0*(grad_Psi_theta*grad_omega_r 
                                                - grad_Psi_r*grad_omega_theta))

          # First right
          first_rightP = alpha*g_alphag_B_B0*T

          # Second right 
          second_rightP = ((eta*omega_tilde)/gamma)*((T/alpha_g)*
                                                    ((0*grad_omega_r)+(v_p*grad_omega_theta))
                                                    + ((eta*omega_tilde)/gamma)*((grad_T_theta*grad_omega_r) - (grad_T_r*grad_omega_theta))/(alpha_g*omega_tilde))


          # Final field and prep for next loop
          poloidal_field = first_rightP - second_rightP - first_leftP + second_leftP + third_leftP
          Psi = Psi + (poloidal_field*dt)


          # Toroidal field generation

          # B_p
          B_p_r = (1/omega_tilde) * grad_Psi_theta
          B_p_theta = -1 * (1/omega_tilde)*grad_Psi_r

          # Terms

          # First term left
          first_leftT_divergence_r = (T*v_p)/omega_tilde**2 - eta/(gamma*omega_tilde**2) * grad_T_r
          first_leftT_divergence_theta = (T*0)/omega_tilde**2 - eta/(gamma*omega_tilde**2) * grad_T_theta
          first_leftT_divergence = np.gradient(first_leftT_divergence_r, r_code, axis=0) + np.gradient(first_leftT_divergence_theta, theta_physc, axis=1)
          first_leftT = alpha_g*omega_tilde**2*first_leftT_divergence


          # First term right
          B_p_dot_grad_Omega = (B_p_r*grad_Omega_r) + (B_p_theta*grad_Omega_theta)
          first_rightT = alpha_g*omega_tilde**2*(B_p_dot_grad_Omega)

          # Second term right
          second_rightT_divergence_r = (alpha_g*alpha*g_alphag_B_B0)/omega_tilde**2 * grad_Psi_r
          second_rightT_divergence_theta = (alpha_g*alpha*g_alphag_B_B0)/omega_tilde**2 * grad_Psi_theta
          second_rightT_divergence = np.gradient(second_rightT_divergence_r, r_code, axis=0) + np.gradient(second_rightT_divergence_theta, theta_physc, axis=1)
          second_rightT = alpha_g*omega_tilde**2*second_rightT_divergence

          # Third term right
          third_rightT = (T_0/tau_esc) * f_alphag_B_B0

          # Final field and prep for next loop
          toroidal_field = first_rightT - second_rightT + third_rightT - first_leftT
          T = T + (toroidal_field * dt)

          # B_phi evolution from the definition of T- 1e-30 is there to avoid division by 0
          B_phi = T/(alpha_g*omega_tilde + 1e-30)

          # B field array
          B_field = np.array([B_p_r, B_p_theta, B_phi])

          # Magnitude of the B field
          B_magnitude = np.linalg.norm(B_field, axis=0)

          # Max field strength
          B_max_history.append(np.max(B_magnitude))

          # Recording the full grid
          # B_field_history.append(np.copy(B_field))

          iterations += 1
      name = f'MRI_dynamo_amp_M{M_C_grams}_a_star{a_star_C: .3f}.npz'
      np.savez(name,
             B_max_history = np.array(B_max_history),
             r_physc = r_physc,
             theta_physc = theta_physc,
             M_C_grams = M_C_grams,
             a_star_C = a_star_C
             )
print("Finally the amp is done")
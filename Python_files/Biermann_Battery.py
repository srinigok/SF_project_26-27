"""
list of terms to define:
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
"""
#--------------------------------------------------------------------------------------------------------------------------------------------------------------
# Imports
import os
import numpy as np
from tqdm import tqdm
from Params import (
      M1D,
      a_star, 
      iterations,    
      resolution,
      n_rel,
      K,
      m_p,
      e,
      G,
      c,
      Z,
      k_B,
      time_step_correction
)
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
      calculate_l,
      calculate_ln_h,
      calculate_h,
      calculate_h_density,
      calculate_T_r,
      calculate_e_n,
      calculate_e_p,
      calculate_e_T,
)

#----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# MATH
# Calculation blocks for alpha_g, beta_phi, Omega, v_phi, and gamma (scalar and vector quantities)
def calculate_alpha_g(sigma, A, delta):
         alpha_g = ((np.sqrt(sigma))/np.sqrt(A))*np.sqrt(delta)
         return alpha_g
def calculate_beta_phi(a_C_cm, M_C_cm, r3D_phys, A):
         beta_phi = ((-1*((2*a_C_cm*M_C_cm*r3D_phys))/A))
         return beta_phi
def calculate_Omega(g_tphi, l, g_tt, g_phiphi):
         Omega = -1*(g_tphi + l*g_tt)/(g_phiphi + l*g_tphi)
         return Omega
def calculate_v_phi(Omega, beta_phi, alpha_g, g_phiphi):
         v_phi = ((Omega + beta_phi)*np.sqrt(g_phiphi))/(alpha_g)
         return v_phi
def calculate_gamma(v_phi):
         gamma = 1.0 / (np.sqrt(1 - v_phi**2))
         return gamma
def calculate_curl(vector_field, r_physc, theta_physc, phi_physc, r3D_phys, theta3D_phys):
         V_r = vector_field[0]
         V_theta = vector_field[1]
         V_phi = vector_field[2]

         grad_V_phi_sin = np.gradient(V_phi*np.sin(theta3D_phys), r_physc, theta_physc, phi_physc)
         grad_V_r = np.gradient(V_r, r_physc, theta_physc, phi_physc)
         grad_V_theta = np.gradient(V_theta, r_physc, theta_physc, phi_physc)
         grad_V_phi = np.gradient(V_phi, r_physc, theta_physc, phi_physc)
         grad_r_V_phi = np.gradient(r3D_phys*V_phi, r_physc, theta_physc, phi_physc)
         grad_r_V_theta = np.gradient(r3D_phys*V_theta, r_physc, theta_physc, phi_physc)
         
         curl_r = (1/(r3D_phys*np.sin(theta3D_phys)))*((grad_V_phi_sin[1]) - (grad_V_theta[2]))
         curl_theta = (1/r3D_phys)*((1/np.sin(theta3D_phys))*grad_V_r[2] - grad_r_V_phi[0])
         curl_phi = (1/r3D_phys)*((grad_r_V_theta[0]) - grad_V_r[1])

         curl_vector = np.array([curl_r, curl_theta, curl_phi])
   
         return curl_vector

#--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Biermann Battery:

# Current mass- all future functions will be run for this mass, and it will loop back to run the next mass in the series until the range of test masses is complete.
if __name__ == "__main__":
      for i, M_C_grams in enumerate(M1D):
            M_C_cm = M_C_grams * (G/c**2)
            for j, a_star_C in enumerate(a_star):

                  a_C_cm = a_star_C*M_C_cm


                  

                  # r_isco- needed for the definition of the radial grid.
                  Z_1 = calculate_Z_1(a_star_C)
                  Z_2 = calculate_Z_2(a_star_C, Z_1)
                  r_isco = calculate_r_isco(M_C_cm, Z_1, Z_2)   
                  r_isco_code = r_isco/M_C_cm  
                  r_in_code = np.maximum(r_isco_code, 3.01)

                  # Physical spatial coordinates: r - radial coordinate; theta - polar coordinate; phi = azimuthal coordinate
                  r_physc = np.linspace(1.001*r_isco, 10.0*M_C_cm, resolution)
                  theta_physc = np.linspace(0.1, np.pi - 0.1, resolution)
                  phi_physc = np.linspace(0, 2*np.pi, resolution)
                  
                  r_code = r_physc / M_C_cm

                  # Combining into a 3D grid
                  r3D_code, theta3D_phys, phi3D_phys = np.meshgrid(r_code, theta_physc, phi_physc, indexing="ij")
                  r3D_phys, theta3D_phys, phi3D_phys = np.meshgrid(r_physc, theta_physc, phi_physc, indexing="ij")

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

                  delta_code = calculate_delta(r3D_code, 1.0, a_star_C)
                  sigma_code = calculate_sigma(r3D_code, 1.0, a_star_C, theta3D_phys)
                  A_code = calculate_A(r3D_code, 1.0, a_star_C, theta3D_phys, delta_code)

                  l_code = np.sqrt(1.05)*calculate_l(r_in_code, a_star_C, 1.0)
                  l_phys = l_code*M_C_cm
            
                  ln_h = calculate_ln_h(r_in_code, a_star_C, 1.0, r3D_code, theta3D_phys, delta_code, sigma_code, A_code, l_code )
                  h = calculate_h(ln_h)
                  h_density = calculate_h_density(h, n_rel, K)
                  x3D_code = np.sqrt(r3D_code)
                  T_r = calculate_T_r(x3D_code)

                  mass_scaling_factor = (1e11/M_C_grams)**2
                  pressure_scaling_factor = mass_scaling_factor**(4/3)

                  e_n = calculate_e_n(h_density, m_p) * mass_scaling_factor
                  n_floor = np.max(e_n)*1e-6
                  e_n_safe = np.where(e_n > n_floor, e_n, n_floor)

                  e_p = calculate_e_p(h, h_density, T_r, c)*pressure_scaling_factor
                  p_floor = np.max(e_p)*1e-6
                  e_p_safe = np.where(e_p > p_floor, e_p, p_floor)
                  e_T = calculate_e_T(e_n_safe, e_p_safe, k_B)

                  # Finding the maximum values of the electron number density and pressure, and normalizing them to 1 for the purpose of calculating the gradients and reducing the risk of errors due to overflow.
                  n_max = np.max(e_n_safe)
                  e_n_code = e_n_safe/n_max
                  p_max = np.max(e_p_safe)
                  e_p_code = e_p_safe/p_max

                  # Taking the raw gradients in Cartesian coordinates of the electron number density, pressure, and temperature.
                  cart_grad_e_n_code = np.gradient(e_n_code, r_code, theta_physc, phi_physc)
                  cart_grad_e_p_code = np.gradient(e_p_code, r_code, theta_physc, phi_physc)
                  cart_grad_e_T = np.gradient(e_T, r_code, theta_physc, phi_physc)
                                          
                  # Transforming the raw Cartesian gradients into Boyer-Lindquist ones.
                  grad_e_n = np.array([ 
                        cart_grad_e_n_code[0],
                        cart_grad_e_n_code[1] / r3D_code,
                        cart_grad_e_n_code[2] / (r3D_code*np.sin(theta3D_phys))
                  ])
                  grad_e_n[2] = 0.0
                  grad_e_p = np.array([ 
                        cart_grad_e_p_code[0],
                        cart_grad_e_p_code[1] / r3D_code,
                        cart_grad_e_p_code[2] / (r3D_code*np.sin(theta3D_phys))
                  ])
                  grad_e_p[2] = 0.0
                  grad_e_T = np.array([ 
                        cart_grad_e_T[0],
                        cart_grad_e_T[1] / r3D_code,
                        cart_grad_e_T[2] / (r3D_code*np.sin(theta3D_phys))
                  ])

                  biermann_scale = (c*p_max)/(n_max*M_C_cm)

                  # Running the various functions before the time loop:
                  alpha_g = calculate_alpha_g(sigma, A, delta)
                  beta_phi = calculate_beta_phi(a_C_cm, M_C_cm, r3D_phys, A)
                  Omega = calculate_Omega(g_tphi, l_phys, g_tt, g_phiphi)
                  v_phi = calculate_v_phi(Omega, beta_phi, alpha_g, g_phiphi)
                  v_phi = np.clip(v_phi, -0.999, 0.999)
                  gamma = calculate_gamma(v_phi)

                  # Defining the various vector fields

                  # beta vector (gravitomagnetic potential):
                  beta_vec = np.zeros((3, resolution, resolution, resolution))

                  # v vector (Eularian 3-velocity):
                  v_vec = np.zeros((3, resolution, resolution, resolution))

                  # hypermagnetic field B:
                  B_field = np.zeros((3, resolution, resolution, resolution))

                  # The azimuthal angle is the only one that is affected for both the gravitomagnetic potential and the Eularian 3-velocity
                  beta_vec[2] = beta_phi * np.sqrt(g_phiphi)*c
                  v_vec [2] = v_phi * c

                  # Time stepping definitions
                  dr_code = r_code[1] - r_code[0]
                  dr_phys = r_physc[1] - r_physc[0]
                  dt = time_step_correction*(dr_phys/c)

                  clip_limit = 1e37*(1e7/M_C_grams)**2

                  # line 3_in2 calculations- it is a static value so it doesn't need to be in the time loop.
                  line_3_in2 = -1.0 * (grad_e_p/(e_n_code*gamma))
                  line_3_in2 = np.clip(line_3_in2, -1e15, 1e15)
                  


                  # Time loop for the actual mechanism- uses above variables to calculate mag field for each step. tqdm added for progress bar.
                  for i in tqdm(range(iterations), desc=f"M={float(M_C_grams):.1e}g, a*={a_star_C: .2f}", leave = False, ncols=100, mininterval=0.5):
                        # Calculating the curl of the mag field, used in all 3 lines.
                        curl_B = calculate_curl(B_field, r_physc, theta_physc, phi_physc, r3D_phys, theta3D_phys)

                        # functions derived inside the time loop because they depend on the B field
                        j_vec = (c)/(4*np.pi) * curl_B
                        v_cross_B = np.cross(v_vec, B_field, axisa=0, axisb=0, axisc=0)

                        E_vec = -1.0*(v_cross_B)/c
                        v_dot_j = np.sum(v_vec * j_vec, axis=0)

                        kappa = 1.0 + (Z*v_dot_j)/((Z + 1.0)*e*e_n_safe*gamma)

                        line_1_inside = ((alpha_g*v_vec)/(kappa) - beta_vec)
                        line_1_cross = np.cross(line_1_inside, B_field, axisa=0, axisb=0, axisc=0)
                        line_1 = calculate_curl(line_1_cross, r_physc, theta_physc, phi_physc, r3D_phys, theta3D_phys)

                        # Line 2 is skipped, the conducivity of the plasma is so high that eta = 0, canceling out the second line.

                        line_3_out = (alpha_g)/((Z+1)*e*kappa)
                        j_cross_B = np.cross(j_vec, B_field, axisa=0, axisb=0, axisc=0)
                        line_3_in1 = (j_cross_B/(e_n_safe*gamma))
                        line_3_in1 = np.clip(line_3_in1, -1e15, 1e15)
                        line_3_complete = line_3_out*(line_3_in1 + (line_3_in2*biermann_scale))
                        line_3 = calculate_curl(line_3_complete, r_physc, theta_physc, phi_physc, r3D_phys, theta3D_phys)

                        dB_dt_total = np.clip(line_1 - line_3, -clip_limit, clip_limit)
                        B_field += (dB_dt_total*dt)

                  # Saving the results to a .npz file for later use and data storage.
                  overall_path = "C:/SF/SF_project_26-27/Results/Seed_fields"
                  folder_name = f"Test_{M1D[0]}_{M1D[-1]}_{iterations}_{resolution}"
                  new_folder_full = os.path.join(overall_path, folder_name)
                  os.makedirs(new_folder_full, exist_ok=True)
                  full_path = os.path.join(new_folder_full, f"Seed_mag_field_M{float(M_C_grams):.1e}_a{a_star_C:.2f}_{iterations}_{resolution}.npz")
                  np.savez(full_path,
                        B_field = B_field,
                        r_physc = r_physc,
                        theta_physc = theta_physc,
                        phi_physc = phi_physc,
                        e_n_safe = e_n_safe)
print("seeds done, nice")


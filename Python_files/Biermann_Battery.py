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
calculate_e_n,
calculate_e_p,
calculate_e_T
)

#-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Arrays, constants, and Conversions
# ALL UNITS ARE CGS
# 3D array combining M1D, x1D, and a_star, the masses of the PBHs, the radii of the PBHs, and the angular momenta of the PBHs, respectively.
M3D, x3D, a_star_3D = np.meshgrid(M1D, x1D, a_star, indexing='ij')
a_phys_3D = a_star_3D * M3D # the angular momentum in units of mass is defined as the product of mass and the dimensionless angular momentum.
l = 3.9 # the specific angular momentum of the accreting matter, measuring the amount of matter that falls into the accretion disc vs that which does not.
n_rel = 3.0 # The polytropic index of the assumed pure hydrogen-ion plasma, which can be used to relate the enthalpy to the electron density and pressure gradients. 
            # Results in a polytropic equation of state factor Gamma to equal 4/3, indicating a high-energy relativistic plasma.
K = 1.0 # the polytropic constant, which is a constant of proportionality in the polytropic equation of state, relating to the inflow potential of matter.
m_p = 1.67262192e-24 # the mass of a proton in grams, which is used to convert the general density of the enthalpy to the electron density in the assumed pure hydrogen-ion plasma.
Gamma = 4/3 # the polytropic equation of state factor, which is used to relate the enthalpy to the electron density and pressure gradients in the assumed pure hydrogen-ion plasma. 
theta = np.pi/2 # polar angle in radians (boyer-lindquist coordinates)
e = 4.803e-10 # elementary charge in statcoulombs
G = 6.674e-8 # gravitational constant
c = 2.9979e10 # speed of light
Z = 1.0 # the ion charge number. Since hydrogen-ion plasma is being used, this is 1.
k_B = 1.3806e-16 # Boltzmann's constant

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
         curl_phi = (1/r3D_phys)*((grad_r_V_theta[0]) - grad_r_V_phi[1])

         curl_vector = np.array([curl_r, curl_theta, curl_phi])
   
         return curl_vector

#--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Biermann Battery:


# Current mass- all future functions will be run for this mass, and it will loop back to run the next mass in the series until the range of test masses is complete.
# ALL UNITS AFTER THIS ARE IN CGS- FOR PLASMA PHYSICS
for i, M_C_grams in enumerate(M1D):
   M_C_cm = M_C_grams * (G/c**2)
   for j, a_star_C in enumerate(a_star):

      a_C_cm = a_star_C*M_C_cm

      l_phys = l*M_C_cm

      # r_isco- needed for the definition of the radial grid.
      Z_1 = calculate_Z_1(a_star_C)
      Z_2 = calculate_Z_2(a_star_C, Z_1)
      r_isco = calculate_r_isco(M_C_cm, Z_1, Z_2)     

      # Physical spatial coordinates: r - radial coordinate; theta - polar coordinate; phi = azimuthal coordinate
      r_physc = np.linspace(1.001*r_isco, 10.0*M_C_cm, 25)
      theta_physc = np.linspace(0.1, np.pi - 0.1, 25)
      phi_physc = np.linspace(0, 2*np.pi, 25)
      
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

      ln_h = calculate_ln_h(r_isco, a_C_cm, M_C_cm, r3D_phys, theta3D_phys, delta, sigma, A, l_phys )
      h = calculate_h(ln_h)
      h_density = calculate_h_density(h, n_rel, K)
      x3D_phys = np.sqrt(r3D_phys / M_C_cm)
      T_r = calculate_T_r(x3D_phys)
      e_n = calculate_e_n(h_density, m_p)
      n_floor = np.max(e_n)*1e-6
      e_n_safe = np.where(e_n > n_floor, e_n, n_floor)
      e_p = calculate_e_p(h, h_density, T_r, c)
      e_T = calculate_e_T(e_n_safe, e_p, k_B)

      # Finding the maximum values of the electron number density and pressure, and normalizing them to 1 for the purpose of calculating the gradients and reducing the risk of errors due to overflow.
      n_max = np.max(e_n_safe)
      e_n_code = e_n_safe/n_max
      p_max = np.max(e_p)
      e_p_code = e_p/p_max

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
      grad_e_p = np.array([ 
            cart_grad_e_p_code[0],
            cart_grad_e_p_code[1] / r3D_code,
            cart_grad_e_p_code[2] / (r3D_code*np.sin(theta3D_phys))
      ])
      grad_e_T = np.array([ 
            cart_grad_e_T[0],
            cart_grad_e_T[1] / r3D_code,
            cart_grad_e_T[2] / (r3D_code*np.sin(theta3D_phys))
      ])

      biermann_scale = (p_max)/(n_max*M_C_cm)

      # Running the various functions before the time loop:
      alpha_g = calculate_alpha_g(sigma, A, delta)
      beta_phi = calculate_beta_phi(a_C_cm, M_C_cm, r3D_phys, A)
      Omega = calculate_Omega(g_tphi, l_phys, g_tt, g_phiphi)
      v_phi = calculate_v_phi(Omega, beta_phi, alpha_g, g_phiphi)
      v_phi = np.clip(v_phi, -0.999, 0.999)
      gamma = calculate_gamma(v_phi)

      # Defining the various vector fields

      # beta vector (gravitomagnetic potential):
      beta_vec = np.zeros((3, 25, 25, 25))

      # v vector (Eularian 3-velocity):
      v_vec = np.zeros((3, 25, 25, 25))

      # hypermagnetic field B:
      B_field = np.zeros((3, 25, 25, 25))

      # The azimuthal angle is the only one that is affected for both the gravitomagnetic potential and the Eularian 3-velocity
      beta_vec[2] = beta_phi
      v_vec [2] = v_phi * c

      # Time stepping definitions
      dr_code = r_code[1] - r_code[0]
      dr_phys = r_physc[1] - r_physc[0]
      dt = 0.1*(dr_phys/c)

      # Defining the max amount of repeat times
      max_iterations = 2500

      # Time loop for the actual mechanism- uses above variables to calculate mag field for each step. tqdm added for progress bar.
      for iterations in tqdm(range(max_iterations), desc=f"M={float(M_C_grams):.1e}g, a*={a_star_C: .2f}", leave = False, ncols=100, mininterval=0.5):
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
         line_3_in2 = -1.0 * (grad_e_p/(e_n_code*gamma))
         line_3_in1 = np.clip(line_3_in1, -1e15, 1e15)
         line_3_in2 = np.clip(line_3_in2, -1e15, 1e15)
         line_3_complete = line_3_out*(line_3_in1 + (line_3_in2*biermann_scale))
         line_3 = calculate_curl(line_3_complete, r_physc, theta_physc, phi_physc, r3D_phys, theta3D_phys)

         dB_dt_total = np.clip(line_1 - line_3, -1e15, 1e15)
         B_field = B_field + (dB_dt_total*dt)

      # Saving the results to a .npz file for later use and data storage.
      np.savez('Seed_mag_field.npz',
         B_field = B_field,
         r_physc = r_physc,
         theta_physc = theta_physc,
         phi_physc = phi_physc,
         e_n_safe = e_n_safe)


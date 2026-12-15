#--------------------------------------------------------------------------------------------------------------------------------------------------------------
# Imports
import os
import sys
import time
import numpy as np
from tqdm import tqdm
from Params import (
      M1D,
      a_star, 
      biermann_iterations,    
      resolution,
      n_rel,
      K,
      e,
      G,
      c,
      Z,
      time_step_correction,
      cosmic_plasma_state
)
from Kerr_Metric import (
      calculate_Z_1,
      calculate_Z_2,
      calculate_r_isco, 
      calculate_delta,
      calculate_sigma,
      calculate_A,
      calculate_g_tt,
      calculate_g_phiphi,
      calculate_g_tphi
)
from Fishbone_Moncrief import (
      calculate_l,
      calculate_ln_h,
      calculate_h,
      calculate_h_density,
      calculate_T_r,
      calculate_bounded_r_in,
)
from utils import (
    wait_if_paused,
    save_npz_atomic,
    get_seed_dir,
    seed_path,
    fmt_elapsed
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

def calculate_curl(vector_field, dr_phys, dtheta_phys, h1, h2, h3):
         V_r = vector_field[0]
         V_theta = vector_field[1]
         V_phi = vector_field[2]

         grad_h3_V_phi = np.gradient(h3*V_phi, dr_phys, dtheta_phys)
         grad_h2_V_theta = np.gradient(h2*V_theta, dr_phys, dtheta_phys)
         grad_h1_V_r = np.gradient(h1*V_r, dr_phys, dtheta_phys)

         curl_r = grad_h3_V_phi[1] / (h2*h3)
         curl_theta = -grad_h3_V_phi[0] / (h1*h3)
         curl_phi = (grad_h2_V_theta[0] - grad_h1_V_r[1]) / (h1*h2)

         return np.array([curl_r, curl_theta, curl_phi])

#--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# Biermann Battery:

# Current mass- all future functions will be run for this mass, and it will loop back to run the next mass in the series until the range of test masses is complete.
if __name__ == "__main__":

      os.makedirs(get_seed_dir(), exist_ok=True)
      todo = [
            (M, a)
            for M in M1D
            for a in a_star
            if not os.path.exists(seed_path(M, a))
      ]

      skipped = len(M1D) * len(a_star) - len(todo)
      if skipped:
            print(f"Resuming Biermann sweep: {skipped} already done, {len(todo)} remaining.")
      if not todo:
            print("All Biermann seed files already exist. Skipping sweep.")
            sys.exit(0)

      t_start = time.perf_counter()
      paused_total = 0.0

      with tqdm(
            todo,
            desc="Biermann Sweep",
            dynamic_ncols=True,
            ascii=True,
            position=0,
            bar_format="{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed} / {postfix}]",
      ) as overall:
            
            overall.set_postfix_str("estimating...")

            for done, (M_C_grams, a_star_C) in enumerate(overall, start=1):
                  M_C_cm = M_C_grams * (G / c**2)
                  out_path = seed_path(M_C_grams, a_star_C)

                  a_C_cm = a_star_C*M_C_cm

                  # r_isco- needed for the definition of the radial grid.
                  Z_1 = calculate_Z_1(a_star_C)
                  Z_2 = calculate_Z_2(a_star_C, Z_1)
                  r_isco = calculate_r_isco(M_C_cm, Z_1, Z_2)
                  r_in_code = calculate_bounded_r_in(a_star_C)

                  # Physical spatial coordinates: r - radial coordinate; theta - polar coordinate; phi = azimuthal coordinate
                  r_physc = np.linspace(1.001*r_isco, 25.0*M_C_cm, resolution)
                  theta_physc = np.linspace(0.1, np.pi - 0.1, resolution)
                  r_code = r_physc / M_C_cm

                  # Combining into a 2D axisymmetric grid
                  r3D_code, theta3D_phys = np.meshgrid(r_code, theta_physc, indexing="ij")
                  r3D_phys, theta3D_phys = np.meshgrid(r_physc, theta_physc, indexing="ij")

                  # Rerunning the Kerr Metric and Fishbone-Moncrief equations for the physical coordinates and properties of the PBH and the surrounding environment.
                  delta = calculate_delta(r3D_phys, M_C_cm, a_C_cm)
                  sigma = calculate_sigma(r3D_phys, M_C_cm, a_C_cm, theta3D_phys)
                  A = calculate_A(r3D_phys, M_C_cm, a_C_cm, theta3D_phys, delta)
                  g_tt = calculate_g_tt(M_C_cm, r3D_phys, sigma)
                  g_phiphi = calculate_g_phiphi(r3D_phys, a_C_cm, M_C_cm, theta3D_phys, sigma)
                  g_tphi = calculate_g_tphi(M_C_cm, a_C_cm, r3D_phys, theta3D_phys, sigma)
                  h1 = np.sqrt(sigma/delta)
                  h2 = np.sqrt(sigma)
                  h3 = np.sqrt(A/sigma)*np.sin(theta3D_phys)

                  delta_code = calculate_delta(r3D_code, 1.0, a_star_C)
                  sigma_code = calculate_sigma(r3D_code, 1.0, a_star_C, theta3D_phys)
                  A_code = calculate_A(r3D_code, 1.0, a_star_C, theta3D_phys, delta_code)

                  l_code = np.sqrt(1.02)*calculate_l(r_in_code, a_star_C, 1.0)
                  l_phys = l_code*M_C_cm
            
                  ln_h = calculate_ln_h(r_in_code, a_star_C, 1.0, r3D_code, theta3D_phys, delta_code, sigma_code, A_code, l_code )
                  h = calculate_h(ln_h)
                  h_density = calculate_h_density(h, n_rel, K)
                  x3D_code = np.sqrt(r3D_code)
                  T_r = calculate_T_r(x3D_code)

                  alpha_g = calculate_alpha_g(sigma, A, delta)
                  beta_phi = calculate_beta_phi(a_C_cm, M_C_cm, r3D_phys, A)
                  Omega = calculate_Omega(g_tphi, l_phys, g_tt, g_phiphi)
                  v_phi = calculate_v_phi(Omega, beta_phi, alpha_g, g_phiphi)
                  v_phi = np.clip(v_phi, -0.999, 0.999)
                  gamma = calculate_gamma(v_phi)



                  cosmo = cosmic_plasma_state(M_C_grams)
                  rho_shape = h_density/max(float(np.max(h_density)), 1e-30)
                  p_raw = ((h - 1.0)*h_density)/(4.0*(1.0 + T_r))
                  p_shape = p_raw/max(float(np.max(p_raw)), 1e-30)
            
                  e_n_safe = cosmo["n_e_op"]*(1.0 + rho_shape)
                  e_p_safe = cosmo["P_e_op"]*(1.0 + p_shape)

                  n_max = float(np.max(e_n_safe))
                  p_max = float(np.max(e_p_safe))
                  biermann_scale = p_max/n_max

                  # Finding the maximum values of the electron number density and pressure, and normalizing them to 1 for the purpose of calculating the gradients and reducing the risk of errors due to overflow.
             
                  e_n_code = e_n_safe/n_max

                  e_p_code = e_p_safe/p_max

                  # Taking the raw gradients in Cartesian coordinates of the electron pressure.
                  cart_grad_e_p_code = np.gradient(alpha_g*e_p_code, r_physc, theta_physc)
                                          
                  # Transforming the raw Cartesian gradients into Boyer-Lindquist ones.
                  grad_e_p = np.array([ 
                        cart_grad_e_p_code[0] / h1,
                        cart_grad_e_p_code[1] / h2,
                        np.zeros_like(h1)
                  ])

                  # Running the various functions before the time loop:

                  # Defining the various vector fields

                  # beta vector (gravitomagnetic potential):
                  beta_vec = np.zeros((3, resolution, resolution))

                  # v vector:
                  v_vec = np.zeros((3, resolution, resolution))

                  # hypermagnetic field B:
                  B_field = np.zeros((3, resolution, resolution))

                  # The azimuthal angle:
                  beta_vec[2] = beta_phi*np.sqrt(g_phiphi)*c
                  v_vec[2] = v_phi*c

                  # Time stepping definitions
                  dr_phys = r_physc[1] - r_physc[0]
                  dtheta_phys = theta_physc[1] - theta_physc[0]
                  dt = time_step_correction*(dr_phys/c)

                  clip_limit = 10.0*np.sqrt(8.0*np.pi*cosmo["P_tot_op"]) / dt

                  # line 3_in2 calculations- it is a static value so it doesn't need to be in the time loop.
                  line_3_in2 = -1.0*(grad_e_p/(e_n_code*gamma))
      
                  


                  # Time loop for the actual mechanism- uses above variables to calculate mag field for each step. tqdm added for progress bar.
                  for step in tqdm(
                  range(biermann_iterations),
                        desc=f"M={float(M_C_grams):.2e}g a*={a_star_C:.3f}",
                        leave=False,
                        position=1,
                        dynamic_ncols=True,
                        mininterval=0.5,
                        ascii=True,
                  ):
                        if step % 200 == 0:
                              paused_total += wait_if_paused()
                        
                        # Calculating the curl of the mag field, used in all 3 lines.
                        curl_B = calculate_curl(B_field, dr_phys, dtheta_phys, h1, h2, h3)

                        # functions derived inside the time loop because they depend on the B field
                        j_vec = (c)/(4*np.pi)*curl_B

                        v_dot_j = np.sum(v_vec*j_vec, axis=0)

                        kappa = 1.0 + (Z*v_dot_j)/((Z + 1.0)*e*e_n_safe*gamma*(c**2))

                        line_1_inside = ((alpha_g*v_vec)/(kappa) - beta_vec)
                        line_1_cross = np.cross(line_1_inside, B_field, axisa=0, axisb=0, axisc=0)
                        line_1 = calculate_curl(line_1_cross, dr_phys, dtheta_phys, h1, h2, h3)

                        # Line 2 is skipped, the conducivity of the plasma is so high that eta = 0, canceling out the second line.
                        
                        j_cross_B = np.cross(j_vec, B_field, axisa=0, axisb=0, axisc=0)
                        E_hall = (alpha_g / (e*kappa*e_n_safe*gamma))*j_cross_B
                        E_bier = (c / (e*kappa))*line_3_in2*biermann_scale
                        line_3 = calculate_curl(E_hall + E_bier, dr_phys, dtheta_phys, h1, h2, h3)

                        dB_dt_total = np.clip(line_1 - line_3, -clip_limit, clip_limit)
                        B_field += (dB_dt_total*dt)

                        # Boundary conditions
                        B_field[:, :, 0] = 0.0
                        B_field[:, :, -1] = 0.0
                        B_field[:, 0, :] = B_field[:, 1, :]
                        B_field[:, -1, :] = B_field[:, -2, :]

                  if not np.all(np.isfinite(B_field)):
                        raise FloatingPointError(f"Non-finite B_field at M={M_C_grams:.2e} g, a*={a_star_C:.3f}")
                  
                  save_npz_atomic(out_path, 
                                 B_field = B_field, 
                                 r_physc = r_physc, 
                                 theta_physc = theta_physc, 
                                 e_n_safe = e_n_safe)
                  elapsed = time.perf_counter() - t_start - paused_total
                  est_total = (elapsed / done) * len(todo)
                  est_left = est_total - elapsed
                  eta_clock = time.strftime("%I:%M %p", time.localtime(time.time() + est_left))

                  overall.set_postfix_str(
                        f"~{fmt_elapsed(est_total)} total | ~{fmt_elapsed(est_left)} left | ETA {eta_clock}",
                        refresh=False,
                  )


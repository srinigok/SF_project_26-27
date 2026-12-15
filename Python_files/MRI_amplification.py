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
    iterations,    
    resolution,
    n_rel,
    K,
    G,
    c,
    h_in,
    alpha_visc,
    time_step_correction,
    k_B,
    cosmic_plasma_state,
    eps_CP,
    t_op_mult,
    warmup_iterations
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
    calculate_ln_h,
    calculate_h,
    calculate_h_density,
    calculate_T_r,
    calculate_e_T,
    calculate_l,
    calculate_bounded_r_in
)

from Biermann_Battery import (
    calculate_alpha_g,
    calculate_beta_phi,
    calculate_gamma,
    calculate_v_phi,
    calculate_Omega as calculate_Omega_Biermann
)
from utils import (
    wait_if_paused, 
    save_npz_atomic, 
    get_amp_dir, 
    seed_path, 
    amp_path,
    fmt_elapsed
)

#-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# MATH
 
def calculate_e_rhat(delta, sigma):
    e_rhat = np.sqrt(delta)/np.sqrt(sigma)
    return e_rhat

def calculate_e_thetahat(sigma):
    e_thetahat = 1/np.sqrt(sigma)
    return e_thetahat

def calculate_omega_tilde(A, sigma, theta3D):
    omega_tilde = (np.sqrt(A)/np.sqrt(sigma))*np.sin(theta3D)
    return omega_tilde

def calculate_E_tilde(r3D_phys, M3D, a_phys_3D):
    top = (r3D_phys)**(1.5) - 2*M3D*np.sqrt(r3D_phys) + a_phys_3D*np.sqrt(M3D)
    bottom = r3D_phys**(0.75)*np.sqrt(r3D_phys**(1.5) - 3*M3D*np.sqrt(r3D_phys) + 2*a_phys_3D*np.sqrt(M3D))
    E_tilde = top/bottom
    return E_tilde

def calculate_l_circ(r3D_phys, M3D, a_phys_3D):
    top = np.sqrt(M3D)*(r3D_phys**2 - 2*a_phys_3D*np.sqrt(M3D)*np.sqrt(r3D_phys) + a_phys_3D**2)
    bottom = r3D_phys**(0.75)*np.sqrt(r3D_phys**(1.5) - 3*M3D*np.sqrt(r3D_phys) + 2*a_phys_3D*np.sqrt(M3D))
    l = (top)/(bottom)
    return l

def calculate_Omega(r3D_phys, M3D, l_tilde, a_phys_3D, E_tilde):
    Omega = ((r3D_phys-2*M3D)*l_tilde + 2*a_phys_3D*M3D*E_tilde)/((r3D_phys**3 + a_phys_3D**2*r3D_phys + 2*M3D*a_phys_3D**2)*E_tilde - 2*a_phys_3D*M3D*l_tilde)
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
    inside_sqrt = (
    E_tilde**2*(r3D_phys**3 + a_phys_3D**2*r3D_phys + 2*M3D*a_phys_3D**2)
    - 4*a_phys_3D*M3D*E_tilde*l_tilde
    - (r3D_phys - 2*M3D)*l_tilde**2
    - r3D_phys*delta
    )
    inside_sqrt_safe = np.maximum(inside_sqrt, 0)
    dr_dtau_part = np.sqrt(inside_sqrt_safe)/(np.sqrt(r3D_phys**3))
    return dr_dtau_part

def calculate_dt_dtau_part(r3D_phys, a_phys_3D, M3D, E_tilde, l_tilde, delta):
    dt_dtau_part = ((r3D_phys**3 + a_phys_3D**2*r3D_phys + 2*M3D*a_phys_3D**2)
   *E_tilde - 2*a_phys_3D*M3D*l_tilde)/(r3D_phys*delta)
    return dt_dtau_part

def calculate_u_accr(delta, A, dr_dtau_part, dt_dtau_part):
    u_accr = (np.sqrt(A)/delta)*(dr_dtau_part/dt_dtau_part)
    return u_accr

def calculate_omega(beta_phi):
    omega = -1*beta_phi
    return omega

def calculate_tau_esc(Omega):
    tau_esc = (2*np.pi)/Omega
    return tau_esc

def calculate_f_alphag_B_B0(alpha_g, B_field, B_0, B_phi):
    B_magnitude = np.linalg.norm(B_field, axis=0)
    ratio = (alpha_g*B_magnitude/B_0)
    escape = -1*np.sign(B_phi)*(ratio**2 - 1)
    f_alphag_B_B0 = np.where(ratio>1, escape, 0)
    return f_alphag_B_B0

if __name__ == "__main__":

    os.makedirs(get_amp_dir(), exist_ok=True)

    todo = [
        (M, a)
        for M in M1D
        for a in a_star
        if not os.path.exists(amp_path(M, a))
    ]
    skipped = len(M1D)*len(a_star) - len(todo)
    if skipped:
        print(f"Resuming Dynamo calculations: {skipped} already done, {len(todo)} remaining.")
    if not todo:
        print("All amplification .npz files exist, skipping.")
        sys.exit(0)
    t_start = time.perf_counter()
    paused_total = 0.0
    with tqdm(
        todo,
        desc = "Dynamo calculations",
        dynamic_ncols = True,
        ascii = True,
        position = 0,
        bar_format = "{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed} / {postfix}]"

    )as overall:
        overall.set_postfix_str("estimating...")
        for done, (M_C_grams, a_star_C) in enumerate(overall, start=1):
            M_C_cm = M_C_grams * (G / c**2)                                
            out_path = amp_path(M_C_grams, a_star_C)                        
            B_field_CGS = np.load(seed_path(M_C_grams, a_star_C))["B_field"]  
            B_field = B_field_CGS * M_C_cm

            # Defining the properties for the PBH in CGS units.
            a_C_cm = a_star_C*M_C_cm
            

            # r_isco definition.
            Z_1 = calculate_Z_1(a_star_C)
            Z_2 = calculate_Z_2(a_star_C, Z_1)
            r_isco = calculate_r_isco(M_C_cm, Z_1, Z_2) 
            r_isco_code = r_isco/M_C_cm
            r_in_code = calculate_bounded_r_in(a_star_C)
            l_code = np.sqrt(1.02)*calculate_l(r_in_code, a_star_C, 1.0)
            l_phys = l_code*M_C_cm    

            # Physical spatial coordinates: r - radial coordinate; theta - polar coordinate; phi = azimuthal coordinate
            r_physc = np.linspace(1.001*r_isco, 25.0*M_C_cm, resolution)
            theta_physc = np.linspace(0.1, np.pi - 0.1, resolution)
            
                    
            # Code spatial coords to keep things relative to one another, normalized, and prevent floating-point overflow/underflow.
            r_code = r_physc / M_C_cm

            # Combining into a 2D axisymmetric grid
            r3D_code, theta3D_phys = np.meshgrid(r_code, theta_physc, indexing="ij")
            r3D_phys, theta3D_phys = np.meshgrid(r_physc, theta_physc, indexing="ij")

            # Constants

            B_phi = B_field[2]
            
            # Rerunning the Kerr Metric and Fishbone-Moncrief equations for the physical coordinates and properties of the PBH and the surrounding environment.
            delta = calculate_delta(r3D_phys, M_C_cm, a_C_cm)
            sigma = calculate_sigma(r3D_phys, M_C_cm, a_C_cm, theta3D_phys)
            A = calculate_A(r3D_phys, M_C_cm, a_C_cm, theta3D_phys, delta)
            g_tt = calculate_g_tt(M_C_cm, r3D_phys, sigma)
            g_phiphi = calculate_g_phiphi(r3D_phys, a_C_cm, M_C_cm, theta3D_phys, sigma)
            g_tphi = calculate_g_tphi(M_C_cm, a_C_cm, r3D_phys, theta3D_phys, sigma)

            # G = c = M = 1 units of functions, to keep things normalized.
            delta_code = calculate_delta(r3D_code, 1, a_star_C)
            sigma_code = calculate_sigma(r3D_code, 1, a_star_C, theta3D_phys)
            A_code = calculate_A(r3D_code, 1, a_star_C, theta3D_phys, delta_code)
            sqrt_h_code = np.sqrt((A_code*sigma_code)/delta_code)*np.sin(theta3D_phys)
            H_code = h_in*r3D_code

            ln_h = calculate_ln_h(r_in_code, a_star_C, 1.0, r3D_code, theta3D_phys, delta_code, sigma_code, A_code, l_code)
            h = calculate_h(ln_h)
            h_density = calculate_h_density(h, n_rel, K)
            x3D_phys = np.sqrt(r3D_phys / M_C_cm)
            T_r = calculate_T_r(x3D_phys)


            cosmo = cosmic_plasma_state(M_C_grams)
            rho_shape = h_density/max(float(np.max(h_density)), 1e-30)
            p_raw = ((h - 1.0)*h_density)/(4.0*(1.0 + T_r))
            p_shape = p_raw/max(float(np.max(p_raw)), 1e-30)
            
            e_n = cosmo["n_e_op"]*(1.0 + rho_shape)
            e_p = cosmo["P_e_op"]*(1.0 + p_shape)
            e_T = calculate_e_T(e_n, e_p, k_B)


            # Running the Biermann battery functions
            beta_phi = calculate_beta_phi(a_C_cm, M_C_cm, r3D_phys, A)
            alpha_g = calculate_alpha_g(sigma, A, delta)
            Omega_Biermann = calculate_Omega_Biermann(g_tphi, l_phys, g_tt, g_phiphi)
            v_phi = calculate_v_phi(Omega_Biermann, beta_phi, alpha_g, g_phiphi)
            v_phi = np.clip(v_phi, -0.999, 0.999)
            gamma = calculate_gamma(v_phi)

            alpha_g = calculate_alpha_g(sigma_code, A_code, delta_code)
            beta_phi_code = calculate_beta_phi(a_star_C, 1.0, r3D_code, A_code)
            omega_code = calculate_omega(beta_phi_code)
            omega = omega_code

            
            # Running the amplification functions
            e_rhat = calculate_e_rhat(delta_code, sigma_code)
            e_thetahat = calculate_e_thetahat(sigma_code)
            omega_tilde = calculate_omega_tilde(A_code, sigma_code, theta3D_phys)

            # E_tilde and l_tilde definitions
            
            # Raw E_tilde and l
            E_tilde_raw = calculate_E_tilde(r3D_code, 1, a_star_C)
            l_raw = calculate_l_circ(r3D_code, 1, a_star_C)



            # E_tilde and l at the ISCO
            E_tilde_at_isco = calculate_E_tilde(r_isco_code, 1, a_star_C)
            l_at_isco = calculate_l_circ(r_isco_code, 1, a_star_C)

            # Freezing the values at the isco, because values inside the isco are not considered because the particles get drawn completely in.
            E_tilde = np.where(r3D_code <= r_isco_code, E_tilde_at_isco, E_tilde_raw)
            l_circ = np.where(r3D_code <= r_isco_code, l_at_isco, l_raw)
            l_tilde = 0.99*l_circ
                
            # More amplification functions      
            Omega = calculate_Omega(r3D_code, 1, l_tilde, a_star_C, E_tilde)

            R_code = r3D_code*(np.sin(theta3D_phys))
            eta = calculate_eta(alpha_visc, H_code, Omega, omega, alpha_g, omega_tilde, R_code)
            
            B_0_CGS = calculate_B_0(cosmo["P_tot_op"]*(1.0 + p_shape))
            B_0 = B_0_CGS*M_C_cm
            
            alpha = calculate_alpha(alpha_visc, H_code, Omega, omega, alpha_g)*(np.cos(theta3D_phys) + eps_CP)
            T = calculate_T(alpha_g, B_phi, omega_tilde)
            T_0 = alpha_g*omega_tilde*B_0
            dr_dtau_part = calculate_dr_dtau_part(r3D_code, E_tilde, a_star_C, 1, l_tilde, delta_code)
            dt_dtau_part = calculate_dt_dtau_part(r3D_code, a_star_C, 1, E_tilde, l_tilde, delta_code)
            u_accr = calculate_u_accr(delta_code, A_code, dr_dtau_part, dt_dtau_part)
            z_code = r3D_code*np.cos(theta3D_phys)
            v_p_r = -1*u_accr*(np.sin(theta3D_phys))*np.exp(-1*(z_code/H_code)**2)
            v_p_theta = -1*u_accr*(np.cos(theta3D_phys))*np.exp(-1*(z_code/H_code)**2)
            
            tau_esc = calculate_tau_esc(Omega)
            
            dr_code = r_code[1] - r_code[0]
            dtheta_code = theta_physc[1] - theta_physc[0]
            dt_code = min(time_step_correction*dr_code, 0.2*dr_code**2/max(float(np.max(np.abs(eta))), 1e-30), 0.2*dtheta_code**2/max(float(np.max(np.abs(eta)/(r3D_code**2))), 1e-30))

            Psi = np.zeros_like(r3D_phys)

            domega_dr, domega_dtheta = np.gradient(omega, dr_code, axis=0), np.gradient(omega, dtheta_code, axis=1)
            grad_omega_r, grad_omega_theta = domega_dr*e_rhat, domega_dtheta*e_thetahat

            dOmega_dr, dOmega_dtheta = np.gradient(Omega, dr_code, axis=0), np.gradient(Omega, dtheta_code, axis=1)
            grad_Omega_r, grad_Omega_theta = dOmega_dr*e_rhat, dOmega_dtheta*e_thetahat
            

            def step_dynamo(Psi, T, B_field):
                
                B_phi = B_field[2]

                # Defining saturation and quenching factors
                g_alphag_B_B0 = calculate_g_alphag_B_B0(alpha_g, B_field, B_0)
                f_alphag_B_B0 = calculate_f_alphag_B_B0(alpha_g, B_field, B_0, B_phi)

                eta_dynamic = eta*np.maximum(g_alphag_B_B0, 0.05)


                # Defining gradients
                dPsi_dr, dPsi_dtheta = np.gradient(Psi, dr_code, axis=0), np.gradient(Psi, dtheta_code, axis=1)
                grad_Psi_r, grad_Psi_theta = dPsi_dr*e_rhat, dPsi_dtheta*e_thetahat

                dT_dr, dT_dtheta = np.gradient(T, dr_code, axis=0), np.gradient(T, dtheta_code, axis=1)
                grad_T_r, grad_T_theta = dT_dr*e_rhat, dT_dtheta*e_thetahat
               

                
                # Poloidal field generation
                
                # First left
                first_leftP = alpha_g*(v_p_r*grad_Psi_r + v_p_theta*grad_Psi_theta)

                # Second left
                second_on_left_divergence_r = (alpha_g/omega_tilde**2)*grad_Psi_r*sqrt_h_code*e_rhat
                second_on_left_divergence_theta = (alpha_g/omega_tilde**2)*grad_Psi_theta*sqrt_h_code*e_thetahat
                divergence_term = (np.gradient(second_on_left_divergence_r, dr_code, axis=0))/(sqrt_h_code) + np.gradient(second_on_left_divergence_theta, dtheta_code, axis=1)/(sqrt_h_code)
                second_leftP = (eta_dynamic/gamma)*omega_tilde**2*divergence_term

                # Third left
                third_leftP = (eta_dynamic*omega_tilde)/gamma*(v_phi
                                                        *((grad_omega_r*grad_Psi_r) + (grad_omega_theta*grad_Psi_theta)) 
                                                        + alpha*g_alphag_B_B0*(grad_Psi_theta*grad_omega_r 
                                                        - grad_Psi_r*grad_omega_theta))

                # First right
                first_rightP = alpha*g_alphag_B_B0*T

                # Second right 
                second_rightP = ((eta_dynamic*omega_tilde)/gamma)*((T/alpha_g)*
                                                            ((v_p_r*grad_omega_theta) - (v_p_theta*grad_omega_r))
                                                            + ((eta_dynamic*omega_tilde)/gamma)*((grad_T_theta*grad_omega_r) - (grad_T_r*grad_omega_theta))/(alpha_g*omega_tilde))


                # Final field and prep for next loop
                poloidal_field = first_rightP - second_rightP - first_leftP + second_leftP + third_leftP
                Psi = Psi + (poloidal_field*dt_code)


                # Toroidal field generation

                # B_p
                B_p_r = (1/omega_tilde)*grad_Psi_theta
                B_p_theta = -1*(1/omega_tilde)*grad_Psi_r

                # Terms

                # First term left
                first_leftT_divergence_r = ((T*v_p_r)/omega_tilde**2 - eta_dynamic/(gamma*omega_tilde**2)*grad_T_r)*sqrt_h_code*e_rhat
                first_leftT_divergence_theta = ((T*v_p_theta)/omega_tilde**2 - eta_dynamic/(gamma*omega_tilde**2)*grad_T_theta)*sqrt_h_code*e_thetahat
                first_leftT_divergence = np.gradient(first_leftT_divergence_r, dr_code, axis=0)/(sqrt_h_code) + np.gradient(first_leftT_divergence_theta, dtheta_code, axis=1)/(sqrt_h_code)
                first_leftT = alpha_g*omega_tilde**2*first_leftT_divergence


                # First term right
                B_p_dot_grad_Omega = (B_p_r*grad_Omega_r) + (B_p_theta*grad_Omega_theta)
                first_rightT = alpha_g*omega_tilde**2*(B_p_dot_grad_Omega)

                # Second term right
                second_rightT_divergence_r = (alpha_g*alpha*g_alphag_B_B0)/omega_tilde**2*grad_Psi_r* sqrt_h_code*e_rhat
                second_rightT_divergence_theta = (alpha_g*alpha*g_alphag_B_B0)/omega_tilde**2*grad_Psi_theta* sqrt_h_code*e_thetahat
                second_rightT_divergence = np.gradient(second_rightT_divergence_r, dr_code, axis=0)/(sqrt_h_code) + np.gradient(second_rightT_divergence_theta, dtheta_code, axis=1)/(sqrt_h_code)
                second_rightT = alpha_g*omega_tilde**2*second_rightT_divergence

                # Third term right
                third_rightT_raw = (T_0/tau_esc)*f_alphag_B_B0
                damping_factor = np.abs(T)/dt_code
                third_rightT = np.clip(third_rightT_raw, -1*damping_factor, damping_factor)

                # Final field and prep for next loop
                toroidal_field = first_rightT - second_rightT + third_rightT - first_leftT
                T = T + (toroidal_field*dt_code)

                # Boundary conditions

                # Zeroing the two polar edges
                Psi[:, 0] = 0.0
                Psi[:, -1] = 0.0
                T[:, 0] = 0.0
                T[:, -1] = 0.0

                # Copying the nearest interior ring onto the inner and outer radial edges
                Psi[0, :] = Psi[1, :]
                Psi[-1, :] = Psi[-2, :]
                T[0, :] = T[1, :]
                T[-1, :] = T[-2, :]

                # Recomputing B_p_r and B_p_theta from updated Psi
                grad_Psi_r_new = np.gradient(Psi, dr_code, axis=0)*e_rhat
                grad_Psi_theta_new = np.gradient(Psi, dtheta_code, axis=1)*e_thetahat

                B_p_r = (1.0 / omega_tilde)*grad_Psi_theta_new
                B_p_theta = -1.0*(1.0 / omega_tilde)*grad_Psi_r_new

                # B_phi evolution from the definition of T- 1e-30 is there to avoid division by 0
                B_phi = T/(alpha_g*omega_tilde + 1e-30)

                # B field array

                B_field = np.array([B_p_r, B_p_theta, B_phi])

                return Psi, T, B_field

            # linear warmup
            w_t = []
            w_b = []

            for step in range(warmup_iterations):
                if step % 200 == 0:
                    paused_total += wait_if_paused()

                Psi, T, B_field = step_dynamo(Psi, T, B_field)

                if step % 50 == 0:
                    # adding warmup timesteps to list
                    w_t.append(step*dt_code)
                    # adding peak magnetic field strength in Gauss
                    w_b.append(float(np.max(np.linalg.norm(B_field, axis=0)) / M_C_cm))

            w_t = np.array(w_t)
            w_b = np.array(w_b)
            half = len(w_t)//2

            gamma_dyn, _ = np.polyfit(w_t[half:], np.log(np.maximum(w_b[half:], 1e-300)), 1)
            B_after_warmup = float(w_b[-1])


            # Capped linear-gap advance

            t_op_code = (t_op_mult*1e-23*(M_C_grams/1e15))/(M_C_cm/c)
            t_gap = max(t_op_code - (warmup_iterations + iterations)*dt_code, 0.0)
            if gamma_dyn > 0.0 and t_gap > 0.0:
                B_eq = np.sqrt(8.0*np.pi*cosmo["P_tot_op"])
                raw_scale = float(np.exp(min(gamma_dyn*t_gap, 500.0)))
                max_scale = (0.05*B_eq)/max(B_after_warmup, 1e-300)
                scale_factor = min(raw_scale, max_scale)
                Psi, T, B_field = Psi*scale_factor, T*scale_factor, B_field*scale_factor


            
            # History of the maximum mag field strength for B_field
            B_max_history = []

            dV_phys_loop = 2.0*np.pi*sqrt_h_code*(M_C_cm**2)*(r_physc[1] - r_physc[0])*dtheta_code
            sat_start = int(0.8*iterations)
            H_samples = []


            # Time loop for the actual mechanism- uses above variables to calculate mag field for each step. tqdm added for progress bar.
            for step in tqdm(                  
                        range(iterations),
                        desc=f"M={float(M_C_grams):.2e}g a*={a_star_C:.3f}",
                        leave=False,
                        position = 1,
                        dynamic_ncols=True,
                        mininterval=0.5,
                        ascii=True,):
                
                if step % 200 == 0:
                    paused_total += wait_if_paused()

                Psi, T, B_field = step_dynamo(Psi, T, B_field)


                # Magnitude of the B field
                B_magnitude = np.linalg.norm(B_field, axis=0)

                # Max field strength
                B_max_history.append(np.max(B_magnitude))

                if step >= sat_start and step % 20 == 0:
                    H_samples.append(float(np.sum(2.0*(Psi / (omega_tilde + 1e-30))*(B_field[2] / M_C_cm)*dV_phys_loop)))
            

                # Recording the full grid

                # B_field_history.append(np.copy(B_field)) (commented out because it takes too much RAM for my laptop)

            H_signed_mean = float(np.mean(H_samples))
            H_std = float(np.std(H_samples))
                



            # Converting back to CGS and saving.
            B_field_final_CGS = B_field/M_C_cm
            B_max_history_CGS = np.array(B_max_history)/M_C_cm

            
            if not np.all(np.isfinite(B_field)):
                raise FloatingPointError(f"Non-finite B_field at M={M_C_grams:.2e} g, a*={a_star_C:.3f}")
            
            save_npz_atomic(out_path,
                    B_max_history = B_max_history_CGS,
                    B_field = B_field_final_CGS,
                    M_C_grams = M_C_grams,
                    a_star_C = a_star_C,
                    e_p = e_p,
                    e_T = e_T,
                    e_n = e_n,
                    r_physc = r_physc,
                    theta_physc = theta_physc,
                    Psi_phys = Psi/M_C_cm,
                    omega_tilde = omega_tilde,
                    sigma_phys = sigma,
                    dt_phys = dt_code*(M_C_cm/c),
                    delta_phys = delta,
                    A_phys = A,
                    H_signed_mean = H_signed_mean,
                    H_std = H_std
            )
            elapsed = time.perf_counter() - t_start - paused_total               
            est_total = (elapsed / done) * len(todo)                       
            est_left = est_total - elapsed                                  
            eta_clock = time.strftime("%I:%M %p", time.localtime(time.time() + est_left))

            overall.set_postfix_str(
                f"~{fmt_elapsed(est_total)} total | ~{fmt_elapsed(est_left)} left | ETA {eta_clock}",
                refresh=False,
            )                                                                                                

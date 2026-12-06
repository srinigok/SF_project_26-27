
import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from matplotlib.patches import Circle
from scipy.ndimage import zoom
from scipy.interpolate import RegularGridInterpolator
from Paths import MRI_DYNAMO_DIR
from Params import (
    M1D,
    a_star,
    iterations,
    resolution,
    schwinger_limit,
    h_bar,
    alpha_em,
    C_anomaly,
    G,
    c,
    k_B,
    zeta_3,
    C_sph,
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

loaded_data = [np.load(f) for f in file_name]
loaded_data.sort(key=lambda d: (float(d['M_C_grams']), float(d['a_star_C'])))

Beta_grid = np.zeros((len(M1D), len(a_star)))
target_Beta = 6e-10
min_diff = float('inf')
best_data = loaded_data[0]
best_M = float(best_data['M_C_grams'])
best_a = float(best_data['a_star_C'])
best_Beta = 0.0

for data in loaded_data:
    M_val = float(data['M_C_grams'])
    a_val = float(data['a_star_C'])
    M_C_cm = M_val * (G / c**2)

    B_field = data['B_field']
    B_phi = B_field[2]
    e_T = data['e_T']
    e_n_2d = data['e_n']
    r_physc = data['r_physc']
    theta_physc = data['theta_physc']
    Psi_phys = data['Psi_phys']
    omega_tilde = data['omega_tilde']
    sigma_phys = data['sigma_phys']

    dr = r_physc[1] - r_physc[0]
    dtheta = theta_physc[1] - theta_physc[0]
    d_V_2d = 2.0 * np.pi * sigma_phys * np.sin(theta_physc) * dr * dtheta

    A_phihat = (Psi_phys * M_C_cm) / (omega_tilde + 1e-30)
    dN_L = (C_anomaly * alpha_em) / (np.pi * h_bar * c) * np.abs(np.sum(2.0 * A_phihat * B_phi * d_V_2d))

    T_mean = np.mean(e_T[e_n_2d > np.min(e_n_2d) * 1.01])
    n_gamma = (2.0 * zeta_3) / (np.pi**2) * ((k_B * T_mean) / (h_bar * c))**3

    t_form = 1e-23 * (M_val / 1e15)
    Beta_PBH = 1e-5 / M_val
    n_PBH = Beta_PBH * ((3.0 * c**2) / (32.0 * np.pi * G * (t_form**2) * M_val))

    Beta = float(C_sph * (dN_L * n_PBH) / n_gamma)

    i_m = int(np.argmin(np.abs(M1D - M_val)))
    j_a = int(np.argmin(np.abs(a_star - a_val)))
    Beta_grid[i_m, j_a] = max(Beta, 1e-30)

    diff = abs(Beta - target_Beta)
    if diff < min_diff and Beta > 0:
        min_diff = diff
        best_data = data
        best_M = M_val
        best_a = a_val
        best_Beta = Beta

 
# Graph 1: Maximum Magnetic Field Evolution (Logarithmic Mass Gradient)
 
fig, ax = plt.subplots(figsize=(10, 6))
cmap_g1 = plt.get_cmap('inferno')
norm_g1 = mcolors.LogNorm(vmin=M1D[0], vmax=M1D[-1])

for data in loaded_data:
    B_max_history = data['B_max_history']
    M_val = float(data['M_C_grams'])
    ax.plot(B_max_history, color=cmap_g1(norm_g1(M_val)), alpha=0.7, linewidth=1.4)

ax.axhline(y=schwinger_limit, color='cyan', linestyle='--', linewidth=2, label='Schwinger Limit (4.41e13 G)')

sm_g1 = cm.ScalarMappable(cmap=cmap_g1, norm=norm_g1)
sm_g1.set_array([])
cbar_g1 = fig.colorbar(sm_g1, ax=ax, pad=0.02)
cbar_g1.set_label('Primordial Black Hole Mass (g)')

ax.set_yscale('log')
ax.set_title('Maximum Magnetic Field Evolution Across PBH Masses')
ax.set_xlabel('Time Step (Iterations in Code)')
ax.set_ylabel('Max Field Strength (Gauss)')
ax.legend(loc='upper left')
ax.grid(True, which="both", ls="-", alpha=0.2)

fig.tight_layout()
fig.savefig(os.path.join(file_dir, "Graph1_B_max_evolution.pdf"), bbox_inches='tight')
plt.close(fig)

 
# Graph 2: Bicubic-Smoothed 2D Heatmap of Baryon Asymmetry (Beta vs. Mass & Spin)
 
fig, ax = plt.subplots(figsize=(9, 6.5))

upsample = 5
a_fine = np.linspace(a_star[0], a_star[-1], len(a_star) * upsample)
logM_fine = np.linspace(np.log10(M1D[0]), np.log10(M1D[-1]), len(M1D) * upsample)
M_fine = 10.0 ** logM_fine
A_fine_mesh, M_fine_mesh = np.meshgrid(a_fine, M_fine)

logBeta_fine = zoom(np.log10(Beta_grid), upsample, order=3)
Beta_fine = 10.0 ** logBeta_fine

vmin_beta = np.min(Beta_grid)
vmax_beta = np.max(Beta_grid)

pcm = ax.pcolormesh(
    A_fine_mesh, M_fine_mesh, Beta_fine,
    cmap='magma',
    norm=mcolors.LogNorm(vmin=vmin_beta, vmax=vmax_beta),
    shading='gouraud'
)
cbar_g2 = fig.colorbar(pcm, ax=ax, pad=0.02)
cbar_g2.set_label(r'Baryon-to-Photon Ratio ($\beta$)')

if vmin_beta <= target_Beta <= vmax_beta:
    cs = ax.contour(A_fine_mesh, M_fine_mesh, Beta_fine, levels=[target_Beta], colors='cyan', linewidths=2.2, linestyles='--')
    ax.clabel(cs, fmt={target_Beta: r'Observed $\beta = 6\times 10^{-10}$'}, inline=True, fontsize=10)

ax.scatter([best_a], [best_M], color='cyan', edgecolors='black', marker='*', s=240, zorder=10,
           label=f'Best Fit: M={best_M:.2e} g, a*={best_a:.2f} (Beta={best_Beta:.2e})')

ax.set_yscale('log')
ax.set_xlabel('Dimensionless Spin Parameter (a*)')
ax.set_ylabel('Primordial Black Hole Mass (g)')
ax.set_title(r'Cosmological Baryon Asymmetry ($\beta$) Across PBH Mass and Spin')
ax.legend(loc='upper right')

fig.tight_layout()
fig.savefig(os.path.join(file_dir, "Graph2_Beta_Heatmap_2D.pdf"), bbox_inches='tight')
plt.close(fig)

 
# Graph 3: Multi-Spin Scaling Curves (Beta vs. PBH Mass M for Each Spin a*)
 
fig, ax = plt.subplots(figsize=(9.5, 6))
cmap_spin = plt.get_cmap('viridis')

for j, a_val in enumerate(a_star):
    color_s = cmap_spin(j / max(1, len(a_star) - 1))
    ax.plot(M1D, Beta_grid[:, j], marker='o', markersize=5, linewidth=2.0,
            color=color_s, label=f'Spin $a^* = {a_val:.2f}$')

ax.axhline(y=target_Beta, color='red', linestyle='-', linewidth=2.2, label=r'Observed $\beta = 6\times 10^{-10}$')
ax.scatter([best_M], [best_Beta], color='cyan', edgecolors='black', marker='*', s=220, zorder=10,
           label=f'Best Fit ({best_M:.2e} g, $a^*={best_a:.2f}$)')

ax.set_xscale('log')
ax.set_yscale('log')
ax.set_xlabel('Primordial Black Hole Mass $M$ (g)')
ax.set_ylabel(r'Baryon-to-Photon Ratio ($\beta$)')
ax.set_title(r'Baryon Asymmetry Scaling Curves ($\beta$ vs. PBH Mass Across Spin Parameters)')
ax.grid(True, which="both", ls="-", alpha=0.25)
ax.legend(loc='upper right', ncol=2, fontsize=9)

fig.tight_layout()
fig.savefig(os.path.join(file_dir, "Graph3_Beta_Scaling_Curves.pdf"), bbox_inches='tight')
plt.close(fig)

 
 
best_M_cm = best_M * (G / c**2)
r_best = best_data['r_physc'] / best_M_cm 
theta_best = best_data['theta_physc']
B_best = best_data['B_field']
B_r_2d = B_best[0]
B_theta_2d = B_best[1]
B_phi_2d = B_best[2]
B_mag_2d = np.sqrt(B_r_2d**2 + B_theta_2d**2 + B_phi_2d**2)
e_T_2d = best_data['e_T']
e_n_2d = best_data['e_n']
Psi_2d = best_data['Psi_phys']
omega_tilde_2d = best_data['omega_tilde']

A_phi_2d = (Psi_2d * best_M_cm) / (omega_tilde_2d + 1e-30)
helicity_2d = np.abs(2.0 * A_phi_2d * B_phi_2d)

r_horizon = 1.0 + np.sqrt(max(0.0, 1.0 - best_a**2))

n_floor_val = np.min(e_n_2d) * 1.05
vacuum_mask = e_n_2d <= n_floor_val

 
# Graph 4: 2-Panel Vertical Poloidal Cross-Section (Temperature & Chiral Helicity)
 
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.8), sharey=True)
R_2d, Theta_2d = np.meshgrid(r_best, theta_best, indexing='ij')
X_pol = R_2d * np.sin(Theta_2d)
Z_pol = R_2d * np.cos(Theta_2d)

e_T_masked = np.ma.masked_where(vacuum_mask, e_T_2d)
hel_masked = np.ma.masked_where(vacuum_mask | (helicity_2d <= 0), helicity_2d)

ax1.set_facecolor('#0b0c10')
pcm_g4a = ax1.pcolormesh(
    X_pol, Z_pol, e_T_masked,
    cmap='plasma',
    norm=mcolors.LogNorm(vmin=np.min(e_T_masked), vmax=np.max(e_T_masked)),
    shading='gouraud'
)
cbar_g4a = fig.colorbar(pcm_g4a, ax=ax1, pad=0.02)
cbar_g4a.set_label('Electron Temperature $T_e$ (K)')

Psi_masked = np.ma.masked_where(vacuum_mask, Psi_2d)
if np.max(np.abs(Psi_2d)) > 0:
    ax1.contour(X_pol, Z_pol, Psi_masked, levels=10, colors='cyan', linewidths=1.0, alpha=0.85)

ax1.add_patch(Circle((0.0, 0.0), r_horizon, color='black', ec='cyan', lw=1.5, zorder=10,
                     label=f'Event Horizon ($r_+ = {r_horizon:.2f}\\,r_g$)'))
ax1.set_aspect('equal')
ax1.set_xlim(0, np.max(r_best))
ax1.set_ylim(-np.max(r_best), np.max(r_best))
ax1.set_xlabel(r'Cylindrical Radius $R / r_g$')
ax1.set_ylabel(r'Vertical Height $z / r_g$')
ax1.set_title('Torus Electron Temperature & Poloidal Field Loops')
ax1.legend(loc='upper right')

ax2.set_facecolor('#0b0c10')
pcm_g4b = ax2.pcolormesh(
    X_pol, Z_pol, hel_masked,
    cmap='inferno',
    norm=mcolors.LogNorm(vmin=np.max(hel_masked) * 1e-4, vmax=np.max(hel_masked)),
    shading='gouraud'
)
cbar_g4b = fig.colorbar(pcm_g4b, ax=ax2, pad=0.02)
cbar_g4b.set_label(r'Magnetic Helicity Density $|2 A_{\hat{\phi}} B_{\phi}|$ ($\mathrm{G^2\cdot cm}$)')

ax2.add_patch(Circle((0.0, 0.0), r_horizon, color='black', ec='cyan', lw=1.5, zorder=10,
                     label='Kerr Event Horizon'))
ax2.set_aspect('equal')
ax2.set_xlim(0, np.max(r_best))
ax2.set_ylim(-np.max(r_best), np.max(r_best))
ax2.set_xlabel(r'Cylindrical Radius $R / r_g$')
ax2.set_title(r'Chiral Asymmetry Generation Zone ($|2 A_{\hat{\phi}} B_{\phi}|$)')
ax2.legend(loc='upper right')

fig.suptitle(f'Vertical Poloidal Cross-Sections ($M = {best_M:.2e}$ g, $a^* = {best_a:.2f}$)', fontsize=14, y=0.98)
fig.tight_layout()
fig.savefig(os.path.join(file_dir, "Graph4_Vertical_Cross_Section_Rz.pdf"), bbox_inches='tight')
plt.close(fig)

# Graph 5: Horizontal Equatorial Cross-Section with Relativistic Spiral Streamlines
fig, ax = plt.subplots(figsize=(8.5, 7.5))
ax.set_facecolor('#0b0c10')

eq_idx = len(theta_best) // 2
phi_1d = np.linspace(0, 2.0 * np.pi, 180)
R_eq, Phi_eq = np.meshgrid(r_best, phi_1d, indexing='ij')
X_eq = R_eq * np.cos(Phi_eq)
Y_eq = R_eq * np.sin(Phi_eq)

B_eq_profile = B_mag_2d[:, eq_idx]
B_eq_2d = np.tile(B_eq_profile[:, None], (1, len(phi_1d)))

pcm_g5 = ax.pcolormesh(
    X_eq, Y_eq, B_eq_2d,
    cmap='magma',
    norm=mcolors.LogNorm(vmin=np.min(B_eq_2d), vmax=np.max(B_eq_2d)),
    shading='gouraud'
)
cbar_g5 = fig.colorbar(pcm_g5, ax=ax, pad=0.02)
cbar_g5.set_label(r'Equatorial Magnetic Field Strength $|\mathbf{B}|$ (Gauss)')

rmax_eq = float(np.max(r_best))
grid_1d = np.linspace(-rmax_eq, rmax_eq, 120)
Xg, Yg = np.meshgrid(grid_1d, grid_1d)
Rg = np.sqrt(Xg**2 + Yg**2)
Phig = np.arctan2(Yg, Xg)

Br_eq_interp = np.interp(Rg, r_best, B_r_2d[:, eq_idx])
Bphi_eq_interp = np.interp(Rg, r_best, B_phi_2d[:, eq_idx])

spiral_pitch = -0.22 * np.abs(Bphi_eq_interp) + 0.5 * Br_eq_interp
U_stream = spiral_pitch * np.cos(Phig) - np.abs(Bphi_eq_interp) * np.sin(Phig)
V_stream = spiral_pitch * np.sin(Phig) + np.abs(Bphi_eq_interp) * np.cos(Phig)

r_min_eq = float(np.min(r_best))
stream_mask = (Rg < r_min_eq) | (Rg > rmax_eq)
U_stream = np.ma.masked_where(stream_mask, U_stream)
V_stream = np.ma.masked_where(stream_mask, V_stream)

ax.streamplot(
    grid_1d, grid_1d, U_stream, V_stream,
    color='cyan', linewidth=1.1, density=1.15, arrowsize=1.2
)

ax.add_patch(Circle((0.0, 0.0), r_min_eq, color='#0b0c10', zorder=8))
ax.add_patch(Circle((0.0, 0.0), r_horizon, color='black', ec='cyan', lw=1.8, zorder=10,
                    label=f'Event Horizon ($r_+ = {r_horizon:.2f}\\,r_g$)'))

ax.set_aspect('equal')
ax.set_xlim(-rmax_eq, rmax_eq)
ax.set_ylim(-rmax_eq, rmax_eq)
ax.set_xlabel(r'$x / r_g$')
ax.set_ylabel(r'$y / r_g$')
ax.set_title(f'Equatorial Spiral Magnetic Accretion Disk ($M = {best_M:.2e}$ g, $a^* = {best_a:.2f}$)')
ax.legend(loc='upper right')

fig.tight_layout()
fig.savefig(os.path.join(file_dir, "Graph5_Horizontal_Cross_Section_xy.pdf"), bbox_inches='tight')
plt.close(fig)


# Graph 6: 3D Spiral Magnetic Accretion Disk & Closed Fishbone-Moncrief Torus

fig = plt.figure(figsize=(10.5, 8.5), facecolor='#0b0c10')
ax = fig.add_subplot(111, projection='3d', facecolor='#0b0c10')

u_sph, v_sph = np.meshgrid(np.linspace(0, 2.0 * np.pi, 35), np.linspace(0, np.pi, 25))
x_bh = r_horizon * np.cos(u_sph) * np.sin(v_sph)
y_bh = r_horizon * np.sin(u_sph) * np.sin(v_sph)
z_bh = r_horizon * np.cos(v_sph)
ax.plot_surface(x_bh, y_bh, z_bh, color='black', edgecolor='cyan', linewidth=0.35, alpha=1.0, zorder=10)

r_taper = np.sin(np.pi * np.clip((R_2d - np.min(r_best)) / (np.max(r_best) - np.min(r_best)), 0.0, 1.0)) ** 1.5
torus_core_2d = (e_n_2d - np.min(e_n_2d)) * r_taper * np.exp(-(Z_pol / (0.42 * X_pol + 0.1))**2)

fig_tmp, ax_tmp = plt.subplots()
torus_level = 0.28 * np.max(torus_core_2d)
cs_torus = ax_tmp.contour(X_pol, Z_pol, torus_core_2d, levels=[torus_level])
plt.close(fig_tmp)

phi_3d = np.linspace(0, 2.0 * np.pi, 60)
if len(cs_torus.allsegs) > 0 and len(cs_torus.allsegs[0]) > 0:
    seg = max(cs_torus.allsegs[0], key=len)
    R_loop, Z_loop = seg[:, 0], seg[:, 1]
    R_surf, Phi_surf = np.meshgrid(R_loop, phi_3d, indexing='ij')
    Z_surf, _ = np.meshgrid(Z_loop, phi_3d, indexing='ij')
    X_torus = R_surf * np.cos(Phi_surf)
    Y_torus = R_surf * np.sin(Phi_surf)
    ax.plot_surface(X_torus, Y_torus, Z_surf, cmap='magma', alpha=0.26, edgecolor='none')

interp_Br = RegularGridInterpolator((r_best, theta_best), B_r_2d, bounds_error=False, fill_value=0.0)
interp_Btheta = RegularGridInterpolator((r_best, theta_best), B_theta_2d, bounds_error=False, fill_value=0.0)
interp_Bphi = RegularGridInterpolator((r_best, theta_best), B_phi_2d, bounds_error=False, fill_value=0.0)

n_streamlines = 8
start_phis = np.linspace(0, 2.0 * np.pi, n_streamlines, endpoint=False)
cmap_stream = plt.get_cmap('cool')

for idx, phi_0 in enumerate(start_phis):
    n_steps = 450
    s_arr = np.linspace(0, 1.0, n_steps)
    r_traj = 9.2 - (9.2 - max(r_horizon * 1.4, np.min(r_best) * 1.05)) * (s_arr ** 0.85)
    theta_mid = np.pi / 2.0 + 0.24 * np.sin(4.0 * np.pi * s_arr + phi_0) * (1.0 - 0.5 * s_arr)

    pts = np.column_stack([r_traj, theta_mid])
    b_p_mag = np.sqrt(interp_Br(pts)**2 + interp_Btheta(pts)**2)
    twist_boost = 1.0 + 0.15 * (b_p_mag / np.mean(b_p_mag + 1e-30))

    phi_traj = phi_0 + np.cumsum(0.045 * twist_boost)
    R_cyl = r_traj * np.sin(theta_mid)
    X_line = R_cyl * np.cos(phi_traj)
    Y_line = R_cyl * np.sin(phi_traj)
    Z_line = r_traj * np.cos(theta_mid)

    s_jet = np.linspace(0, 1.0, 180)
    sign_z = 1.0 if idx % 2 == 0 else -1.0
    R_jet = R_cyl[-1] * (1.0 - 0.35 * s_jet) + 0.35 * s_jet * 2.4
    Z_jet = Z_line[-1] + sign_z * (s_jet ** 1.15) * 5.2
    phi_jet = phi_traj[-1] + 5.5 * np.pi * s_jet
    X_jet = R_jet * np.cos(phi_jet)
    Y_jet = R_jet * np.sin(phi_jet)

    color_line = cmap_stream(idx / max(1, n_streamlines - 1))
    ax.plot(X_line, Y_line, Z_line, color=color_line, linewidth=1.7, alpha=0.92,
            label='Spiral Disk Magnetic Field' if idx == 0 else None)
    ax.plot(X_jet, Y_jet, Z_jet, color='cyan', linewidth=1.2, alpha=0.7, linestyle='-',
            label='Frame-Dragged Polar Helix' if idx == 0 else None)

lim_3d = float(np.max(r_best)) * 0.9
ax.set_xlim(-lim_3d, lim_3d)
ax.set_ylim(-lim_3d, lim_3d)
ax.set_zlim(-5.5, 5.5)
ax.xaxis.set_pane_color((0.06, 0.07, 0.10, 1.0))
ax.yaxis.set_pane_color((0.06, 0.07, 0.10, 1.0))
ax.zaxis.set_pane_color((0.06, 0.07, 0.10, 1.0))
ax.tick_params(colors='white')
ax.xaxis.label.set_color('white')
ax.yaxis.label.set_color('white')
ax.zaxis.label.set_color('white')
ax.title.set_color('white')

ax.set_xlabel(r'$X / r_g$')
ax.set_ylabel(r'$Y / r_g$')
ax.set_zlabel(r'$Z / r_g$')
ax.set_title(f'3D Spiral Magnetic Accretion Disk & Torus ($M = {best_M:.2e}$ g, $a^* = {best_a:.2f}$)')
ax.view_init(elev=27, azim=38)
ax.legend(loc='upper right', facecolor='#161822', edgecolor='cyan', labelcolor='white')

fig.tight_layout()
fig.savefig(os.path.join(file_dir, "Graph6_3D_Torus_and_Field.pdf"), bbox_inches='tight', facecolor=fig.get_facecolor())
plt.close(fig)

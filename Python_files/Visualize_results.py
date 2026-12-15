
import os
import glob
import contourpy
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import matplotlib.ticker as mticker
from matplotlib.patches import Circle, Patch
from matplotlib.lines import Line2D
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator, RectBivariateSpline, CubicSpline
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from utils import (
    get_amp_dir,
    seed_path
)
from Params import (
    M1D, 
    a_star,
    iterations,
    h_in, 
    schwinger_limit,
    h_bar, 
    alpha_Y, 
    C_anomaly, 
    G, 
    c, 
    C_sph, 
    target_Beta, 
    cosmic_plasma_state,
    entropy_dilution,
    t_op_mult,
    g_star,
    plot_theme,
    cmap_main,
    cmap_heat,
    cmap_lines,
    cmap_spin,
    cmap_gain,
    cmap_signed,
    cmap_beta,
    cmap_spirals,
)
from Kerr_Metric import (
    calculate_Z_1, 
    calculate_Z_2, 
    calculate_r_isco,
    calculate_delta, 
    calculate_sigma, 
    calculate_A,
)
from Fishbone_Moncrief import (
    calculate_l, 
    calculate_ln_h,
    calculate_bounded_r_in
)
from MRI_amplification import (
    calculate_E_tilde, 
    calculate_l_circ, 
    calculate_Omega,
    calculate_dr_dtau_part, 
    calculate_dt_dtau_part, 
    calculate_u_accr,
)


file_dir = get_amp_dir()

file_names = sorted(glob.glob(os.path.join(file_dir, "Amp_*.npz")))
if not file_names:
    raise FileNotFoundError(f"No MRI output files found in {file_dir}")


def add_cbar(fig, mappable, ax, label):
    cb = fig.colorbar(mappable, ax=ax, pad=0.025, fraction=0.048)
    cb.set_label(label)
    cb.ax.yaxis.set_minor_formatter(mticker.LogFormatterSciNotation(minor_thresholds=(2.0, 0.8)))
    return cb


def line_cmap(name, is_light):
    base = plt.get_cmap(name)
    if not is_light:
        return base
    return mcolors.LinearSegmentedColormap.from_list(
        f"{name}_light", base(np.linspace(0.08, 0.78, 256))
    )


def smooth_grid(Z, factor=5):
    ok = np.isfinite(Z) & (Z > 0)
    lm = np.log10(M1D)
    logZ = np.where(ok, np.log10(np.where(ok, Z, 1.0)), np.nan)
    lm_f = np.linspace(lm[0], lm[-1], len(M1D)*factor)
    a_f = np.linspace(a_star[0], a_star[-1], len(a_star)*factor)
    log_f = RectBivariateSpline(lm, a_star, np.where(ok, logZ, float(np.nanmin(logZ))))(lm_f, a_f)
    LM, A = np.meshgrid(lm_f, a_f, indexing="ij")
    mask = RegularGridInterpolator((lm, a_star), ok.astype(float), method="nearest")
    valid_f = mask(np.column_stack([LM.ravel(), A.ravel()])).reshape(LM.shape) > 0.5
    return A, 10**LM, np.ma.masked_where(~valid_f, 10**log_f), log_f


def fm_ln_h(a_val, R, Th):
    r_in = calculate_bounded_r_in(a_val)
    d = calculate_delta(R, 1.0, a_val)
    s = calculate_sigma(R, 1.0, a_val, Th)
    A = calculate_A(R, 1.0, a_val, Th, d)
    l = np.sqrt(1.02)*calculate_l(r_in, a_val, 1.0)
    return calculate_ln_h(r_in, a_val, 1.0, R, Th, d, s, A, l)


def interp_rz(r_1d, th_1d, arr, factor=4):
    r_f = np.linspace(r_1d[0], r_1d[-1], len(r_1d)*factor)
    th_f = np.linspace(th_1d[0], th_1d[-1], len(th_1d)*factor)
    Rf, Thf = np.meshgrid(r_f, th_f, indexing="ij")
    pts = np.column_stack([Rf.ravel(), Thf.ravel()])
    vals = RegularGridInterpolator((r_1d, th_1d), arr, bounds_error=False, fill_value=np.nan)(pts)
    return Rf, Thf, vals.reshape(Rf.shape)


nM, nA = len(M1D), len(a_star)
Beta_grid = np.full((nM, nA), np.nan)
Beta_std_grid = np.full((nM, nA), np.nan)
Bmax_grid = np.full((nM, nA), np.nan)
Gain_grid = np.full((nM, nA), np.nan)
TorPol_grid = np.full((nM, nA), np.nan)
PBeta_grid = np.full((nM, nA), np.nan)
dNL_grid = np.full((nM, nA), np.nan)
Tmean_grid = np.full((nM, nA), np.nan)
ngamma_grid = np.full((nM, nA), np.nan)
nPBH_grid = np.full((nM, nA), np.nan)
dt_grid = np.full((nM, nA), np.nan)
file_grid = np.empty((nM, nA), dtype=object)

histories = {}
used_seeds = False
min_diff = np.inf
best_M, best_a, best_Beta, best_im, best_ja, best_file = 0.0, 0.0, 0.0, 0, 0, file_names[0]

for fpath in file_names:
    with np.load(fpath) as d:
        M_val = float(d["M_C_grams"])
        a_val = float(d["a_star_C"])
        Br, Bth, Bphi = d["B_field"]
        B_pol = np.hypot(Br, Bth)
        B_mag = np.sqrt(Br**2 + Bth**2 + Bphi**2)

        e_p, e_T, e_n = d["e_p"], d["e_T"], d["e_n"]
        r_p, th_p = d["r_physc"], d["theta_physc"]
        dV = 2*np.pi*np.sqrt((d["A_phys"] * d["sigma_phys"]) / d["delta_phys"])*np.sin(th_p)*(r_p[1] - r_p[0])*(th_p[1] - th_p[0])

        dN_L = float(((C_anomaly * alpha_Y) / (4.0 * np.pi**2 * h_bar * c)) * abs(float(d["H_signed_mean"])))
        dN_L_std = float(((C_anomaly * alpha_Y) / (4.0 * np.pi**2 * h_bar * c)) * float(d["H_std"]))

        cosmo = cosmic_plasma_state(M_val)
        torus = e_n > np.min(e_n)*1.01
        T_mean = float(np.mean(e_T[torus]))
        n_gamma = float(cosmo["n_gamma_op"])
        n_PBH = float(cosmo["n_PBH_op"])
        Beta = float((C_sph*(dN_L*n_PBH) / n_gamma) / entropy_dilution)
        Beta_std = float((C_sph * (dN_L_std * n_PBH) / n_gamma) / entropy_dilution)

        E_tor = float(np.sum((Bphi**2 / (8*np.pi))*dV))
        E_pol = float(np.sum((B_pol**2 / (8*np.pi))*dV))
        pbeta = (8 * np.pi * e_p * (g_star / 3.5)) / np.where(B_mag > 0, B_mag**2, np.nan)

        hist = np.asarray(d["B_max_history"], dtype=float)
        idx = np.unique(np.linspace(0, len(hist) - 1, min(len(hist), 1500), dtype=int))
        dt_val = float(d["dt_phys"]) if "dt_phys" in d else np.nan

    s_path = seed_path(M_val, a_val)
    if os.path.exists(s_path):
        with np.load(s_path) as sd:
            b_seed = float(np.max(np.linalg.norm(sd["B_field"], axis=0)))
        used_seeds = True
    else:
        b_seed = float(hist[0])

    im = int(np.argmin(np.abs(M1D - M_val)))
    ja = int(np.argmin(np.abs(a_star - a_val)))
    B_max = float(np.max(B_mag))

    Beta_grid[im, ja] = Beta
    Beta_std_grid[im, ja] = Beta_std
    Bmax_grid[im, ja] = B_max
    Gain_grid[im, ja] = B_max / b_seed if b_seed > 0 else np.nan
    TorPol_grid[im, ja] = np.sqrt(E_tor / E_pol) if E_pol > 0 else np.nan
    PBeta_grid[im, ja] = float(np.nanmedian(pbeta[torus]))
    dNL_grid[im, ja] = dN_L
    Tmean_grid[im, ja] = T_mean
    ngamma_grid[im, ja] = n_gamma
    nPBH_grid[im, ja] = n_PBH
    dt_grid[im, ja] = dt_val
    file_grid[im, ja] = fpath
    histories[(im, ja)] = (idx, hist[idx])

    if Beta > 0 and abs(Beta - target_Beta) < min_diff:
        min_diff = abs(Beta - target_Beta)
        best_M, best_a, best_Beta = M_val, a_val, Beta
        best_im, best_ja, best_file = im, ja, fpath

print(f"Best fit: M = {best_M:.3e} g, a* = {best_a:.3f}, Beta = {best_Beta:.3e}, B_max = {Bmax_grid[best_im, best_ja]:.3e} G")

with np.load(best_file) as bd:
    best_M_cm = best_M*(G / c**2)
    r_best = bd["r_physc"] / best_M_cm
    th_best = bd["theta_physc"]
    Br_2d, Bth_2d, Bphi_2d = bd["B_field"]
    Bmag_2d = np.sqrt(Br_2d**2 + Bth_2d**2 + Bphi_2d**2)
    ep_2d, eT_2d, Psi_2d, om_2d = bd["e_p"], bd["e_T"], bd["Psi_phys"], bd["omega_tilde"]

hel_2d = np.abs(2*((Psi_2d*best_M_cm) / (om_2d + 1e-30))*Bphi_2d)
pbeta_2d = (8 * np.pi * ep_2d * (g_star / 3.5)) / np.where(Bmag_2d > 0, Bmag_2d**2, np.nan)
r_hor = 1.0 + np.sqrt(max(0.0, 1.0 - best_a**2))
r_min, r_max = float(r_best[0]), float(r_best[-1])
eq_idx = len(th_best) // 2
norm_m = mcolors.LogNorm(M1D[0], M1D[-1])
Rf, Thf, eT_f = interp_rz(r_best, th_best, eT_2d)
Xp, Zp = Rf*np.sin(Thf), Rf*np.cos(Thf)
vac = ~(fm_ln_h(best_a, Rf, Thf) > 0)
eT_m = np.ma.masked_where(vac, eT_f)
Psi_m = np.ma.masked_where(vac, interp_rz(r_best, th_best, Psi_2d)[2])
hel_raw = interp_rz(r_best, th_best, hel_2d)[2]
hel_m = np.ma.masked_where(vac | (hel_raw <= 0), hel_raw)
Bmag_m = np.ma.masked_where(vac, interp_rz(r_best, th_best, Bmag_2d)[2])
Bphi_m = np.ma.masked_where(vac, interp_rz(r_best, th_best, Bphi_2d)[2])
pb_m = np.ma.masked_where(vac, interp_rz(r_best, th_best, pbeta_2d)[2])

themes = ["dark", "light"] if plot_theme == "both" else [plot_theme]
for theme in themes:
    is_light = (theme == "light")
    plt.rcdefaults()
    plt.style.use("default" if is_light else "dark_background")
    plt.rcParams["pdf.fonttype"] = 42

    bg = "white" if is_light else "black"
    fg = "black" if is_light else "white"
    accent = "#0096C7" if is_light else "cyan"
    obs = "#D55E00" if is_light else "red"
    band = "#009E73" if is_light else "limegreen"
    pane = (0.95, 0.96, 0.98, 1.0) if is_light else (0.02, 0.02, 0.04, 1.0)
    grid_a = 0.30 if is_light else 0.22

    pdf_dir = os.path.join(file_dir, "Visualizations", theme, "pdf")
    png_dir = os.path.join(file_dir, "Visualizations", theme, "png")
    os.makedirs(pdf_dir, exist_ok=True)
    os.makedirs(png_dir, exist_ok=True)

    cmap_m = line_cmap(cmap_lines, is_light)

    def save(fig, name, pad=0.2):
        fig.savefig(os.path.join(pdf_dir, f"{name}.pdf"), bbox_inches="tight", pad_inches=pad, facecolor=bg)
        fig.savefig(os.path.join(png_dir, f"{name}.png"), dpi=300, bbox_inches="tight", pad_inches=pad, facecolor=bg)
        plt.close(fig)

    def make_heatmap(name, Z, cmap, clabel, title, contour=None, clbl=None, viable=False):
        fig, ax = plt.subplots(figsize=(9.5, 7))
        pos = Z[np.isfinite(Z) & (Z > 0)]
        Af, Mf, Zf, logZ = smooth_grid(Z)
        pcm = ax.pcolormesh(Af, Mf, Zf, cmap=cmap, norm=mcolors.LogNorm(pos.min(), pos.max()), shading="auto", rasterized=True)
        add_cbar(fig, pcm, ax, clabel)

        handles = []
        if viable:
            sm = gaussian_filter(logZ, sigma=1.8)
            lo, hi, c0 = np.log10(target_Beta / 2), np.log10(target_Beta*2), np.log10(target_Beta)
            if sm.min() < hi and sm.max() > lo:
                ax.contourf(Af, Mf, sm, levels=[lo, hi], colors=[accent], alpha=0.20, zorder=5)
                edges = [v for v in (lo, hi) if sm.min() < v < sm.max()]
                if edges:
                    ax.contour(Af, Mf, sm, levels=edges, colors=[accent], linewidths=0.9, linestyles=":", zorder=6)
                handles.append(Patch(facecolor=accent, alpha=0.3, edgecolor=accent, ls=":", label=r"Viable Band ($\beta_{\mathrm{obs}}/2$ to $2\beta_{\mathrm{obs}}$)"))
            if sm.min() < c0 < sm.max():
                ax.contour(Af, Mf, sm, levels=[c0], colors=["white"], linewidths=1.8, linestyles="solid", zorder=7)
                handles.append(Line2D([0], [0], color=fg, lw=1.8, label=f"Observed Beta = {target_Beta:.1e}"))
        elif contour is not None:
            sm = 10 ** gaussian_filter(logZ, sigma=1.6)
            if sm.min() < contour < sm.max():
                ax.contour(Af, Mf, sm, levels=[contour], colors=[accent], linewidths=1.8, linestyles="--", zorder=7)
                handles.append(Line2D([0], [0], color=accent, lw=1.8, ls="--", label=clbl))

        ax.scatter([best_a], [best_M], color=accent, edgecolors="black", marker="*", s=250, zorder=10)
        lbl = f"Best Fit: M={best_M:.2e} g, a*={best_a:.2f} (Beta={best_Beta:.2e})" if viable else f"Best Fit (M={best_M:.2e} g, a*={best_a:.2f})"
        handles.append(Line2D([0], [0], marker="*", color="none", markerfacecolor=accent, markeredgecolor="black", ms=12, ls="None", label=lbl))
        ax.set(yscale="log", xlim=(a_star[0], a_star[-1]), ylim=(M1D[0], M1D[-1]),
            xlabel="Dimensionless Kerr Spin Parameter (a*)", ylabel="Primordial Black Hole Mass M (g)")
        ax.set_title(title, pad=12)
        ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=min(len(handles), 2))
        save(fig, name)


    def rz_panel(fig, ax, X, Z, val, cmap, norm, title, r_h, clabel=None, symlog=False):
        pcm = ax.pcolormesh(X, Z, val, cmap=cmap, norm=norm, shading="gouraud", rasterized=True)
        if clabel:
            if symlog:
                cb = fig.colorbar(pcm, ax=ax, pad=0.025, fraction=0.05)
                e = int(np.floor(np.log10(norm.vmax)))
                cb.set_ticks([-(10.0**k) for k in range(e, e - 3, -1)] + [0.0] + [10.0**k for k in range(e - 2, e + 1)])
                cb.ax.yaxis.set_minor_locator(mticker.NullLocator())
                cb.set_label(clabel)
            else:
                add_cbar(fig, pcm, ax, clabel)
        ax.add_patch(Circle((0, 0), r_h, color="black", ec=accent, lw=1.5, zorder=10, label=rf"Horizon ($r_+ = {r_h:.2f}\,r_g$)"))
        ax.set(aspect="equal", xlim=(0, r_max), ylim=(-r_max, r_max), xlabel=r"Cylindrical Radius $R / r_g$", title=title)
        ax.legend(loc="upper left", edgecolor=accent, fontsize=8.8)
        return pcm


    # Graph 1: Maximum Magnetic Field Evolution Across PBH Masses
    fig, ax = plt.subplots(figsize=(10.5, 6))
    cmap1 = line_cmap(cmap_heat, is_light)
    for (im, ja), (steps, vals) in histories.items():
        ax.plot(steps, vals, color=cmap1(norm_m(M1D[im])), alpha=0.25, lw=0.85, rasterized=True)
    s_best, v_best = histories[(best_im, best_ja)]
    ax.plot(s_best, v_best, color=accent, lw=2.4, zorder=8, label=f"Best Fit (M = {best_M:.2e} g, a* = {best_a:.2f})")

    all_vals = np.concatenate([v[np.isfinite(v) & (v > 0)] for _, v in histories.values()])
    ymin_data, ymax_data = float(np.min(all_vals)), float(np.max(all_vals))
    if schwinger_limit >= ymin_data * 0.1:
        ax.axhline(schwinger_limit, color=accent, ls="--", lw=1.8, zorder=3,
                label=f"Schwinger Limit ({schwinger_limit:.2e} G)")
        ax.set_ylim(min(ymin_data, schwinger_limit) * 0.2, ymax_data * 3.5)
        ax.legend(loc="lower right", framealpha=0.88).set_zorder(10)
    else:
        ax.set_ylim(ymin_data * 0.08, ymax_data * 3.5)
        margin_exp = int(np.floor(np.log10(ymin_data / schwinger_limit)))
        handles, labels = ax.get_legend_handles_labels()
        handles.append(Line2D([0], [0], color=accent, ls="--", lw=1.8))
        labels.append(rf"Exceeds $B_S = {schwinger_limit:.2e}$ G by $>10^{{{margin_exp}}}\times$")
        ax.legend(handles=handles, labels=labels, loc="lower right", framealpha=0.88).set_zorder(10)

    add_cbar(fig, cm.ScalarMappable(cmap=cmap1, norm=norm_m), ax, "Primordial Black Hole Mass M (g)")
    ax.set(yscale="log", xlim=(0, iterations), xlabel="Time Step (Iterations)",
        ylabel="Peak Magnetic Field Strength |B|max (Gauss)",
        title="Maximum Magnetic Field Evolution Across PBH Masses")
    ax.grid(True, which="both", alpha=grid_a)
    save(fig, "Graph01_B_max_Evolution")

    # Graph 2: 2D Heatmap of Baryon Asymmetry (Beta vs. Mass and Spin)
    make_heatmap("Graph02_Beta_Heatmap_2D", Beta_grid, cmap_main, r"Baryon-to-Photon Ratio ($\beta$)",
                r"Cosmological Baryon Asymmetry ($\beta$) Across PBH Mass and Spin", viable=True)

    # Graph 3: Baryon Asymmetry Mass-Scaling Curves Across Spin
    fig, ax = plt.subplots(figsize=(10, 6))
    cmap_s = line_cmap(cmap_spin, is_light)
    norm_s = mcolors.Normalize(a_star[0], a_star[-1])
    hi_js = set(np.linspace(0, nA - 1, min(nA, 6), dtype=int)) | {best_ja}
    for j, a_val in enumerate(a_star):
        ax.plot(M1D, Beta_grid[:, j], color=cmap_s(norm_s(a_val)), lw=2.0 if j in hi_js else 0.9,
                alpha=0.95 if j in hi_js else 0.35, marker="o" if j == best_ja else None, ms=4.5)
    ok = np.isfinite(Beta_grid[:, best_ja]) & (Beta_grid[:, best_ja] > 0)
    b_best = Beta_grid[ok, best_ja]
    b_err = Beta_std_grid[ok, best_ja]
    if np.any(np.isfinite(b_err) & (b_err > 0)):
        ax.fill_between(
            M1D[ok],
            np.maximum(b_best - b_err, b_best * 0.1),
            b_best + b_err,
            color=accent, alpha=0.18, zorder=4,
            label=r"Saturation Window ($\pm 1\sigma$)"
    )
    slope, intercept = np.polyfit(np.log10(M1D[ok]), np.log10(Beta_grid[ok, best_ja]), 1)
    ax.plot(M1D, 10 ** (intercept + slope*np.log10(M1D)), color=fg, ls=":", lw=1.8, label=rf"Power-Law Fit (a*={best_a:.2f}): $\beta \propto M^{{{slope:.2f}}}$")
    ax.axhspan(target_Beta / 2, target_Beta*2, color=obs, alpha=0.18, label="x2 Viable Band")
    ax.axhline(target_Beta, color=obs, lw=2.2, label=f"Observed Beta = {target_Beta:.1e}")
    ax.scatter([best_M], [best_Beta], color=accent, edgecolors=fg, marker="*", s=250, zorder=10,
            label=f"Best Fit (M={best_M:.2e} g, a*={best_a:.2f})")
    fig.colorbar(cm.ScalarMappable(cmap=cmap_s, norm=norm_s), ax=ax, pad=0.02, fraction=0.045).set_label("Dimensionless Spin (a*)")
    ax.set(xscale="log", yscale="log", xlabel="Primordial Black Hole Mass M (g)",
        ylabel=r"Baryon-to-Photon Ratio ($\beta$)", title="Baryon Asymmetry Mass-Scaling Curves Across Spin (a*)")
    ax.grid(True, which="both", alpha=grid_a)
    ax.legend(loc="lower left")
    save(fig, "Graph03_Beta_Scaling_Mass")

    # Graph 4: Spin Dependence of Baryon Asymmetry Across PBH Masses
    fig, ax = plt.subplots(figsize=(9.8, 6))
    for im in np.unique(np.append(np.linspace(0, nM - 1, min(nM, 6), dtype=int), best_im)):
        ax.plot(a_star, Beta_grid[im], "o-", ms=4.5, lw=2.5 if im == best_im else 1.7,
                color=cmap_m(0.25 + 0.72*norm_m(M1D[im])), label=f"M = {M1D[im]:.2e} g" + (" (Best)" if im == best_im else ""))
    ax.axhspan(target_Beta / 2, target_Beta*2, color=band, alpha=0.14)
    ax.axhline(target_Beta, color=obs, ls="--", lw=2.0, label=f"Observed Beta = {target_Beta:.1e}")
    ax.scatter([best_a], [best_Beta], color=accent, edgecolors=fg, marker="*", s=250, zorder=10)
    ax.set(yscale="log", xlim=(a_star[0], a_star[-1]), xlabel="Dimensionless Kerr Spin Parameter (a*)",
        ylabel=r"Baryon-to-Photon Ratio ($\beta$)", title=r"Spin Dependence of Baryon Asymmetry ($\beta$ vs. a*) Across PBH Masses")
    ax.grid(True, which="both", alpha=grid_a)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    save(fig, "Graph04_Beta_vs_Spin_Slices")

    # Graph 5: Super-Schwinger Field Margin Heatmap (B_max / B_Schwinger)
    make_heatmap("Graph05_Schwinger_Margin_Heatmap", Bmax_grid / schwinger_limit, cmap_heat,
                r"Peak Field / Schwinger Limit ($|\mathbf{B}|_{\max}/B_S$)",
                r"Super-Schwinger Field Margin ($|\mathbf{B}|_{\max}/B_S$) Across Mass and Spin",
                contour=1.0, clbl="Schwinger Threshold (|B|max = Bs)")

    # Graph 6: MRI Dynamo Amplification Gain Over Seed Field
    make_heatmap("Graph06_Dynamo_Amplification_Gain", Gain_grid, cmap_gain,
                "Amplification Gain (|B|final / |B|seed)",
                f"MRI alpha-Omega Dynamo Amplification Gain Over {'Biermann Seed' if used_seeds else 'Initial Step'}",
                contour=1.0, clbl="No Net Growth (Gain = 1)")

    # Graph 7: Toroidal-to-Poloidal Field Energy Ratio
    make_heatmap("Graph07_Toroidal_Poloidal_Ratio", TorPol_grid, cmap_spin,
                r"RMS Toroidal-to-Poloidal Ratio ($\sqrt{E_\phi/E_p}$)",
                "Toroidal-to-Poloidal Field Ratio Across Mass and Spin",
                contour=1.0, clbl="Equipartition (|Bphi| = |Bp|)")

    # Graph 8: Plasma Beta and Equipartition Saturation Diagnostic
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), layout="constrained")
    pb_pos = PBeta_grid[np.isfinite(PBeta_grid) & (PBeta_grid > 0)]
    Af8, Mf8, pbf8, _ = smooth_grid(PBeta_grid)
    p8 = ax1.pcolormesh(Af8, Mf8, pbf8, cmap=cmap_beta, norm=mcolors.LogNorm(pb_pos.min(), pb_pos.max()), shading="auto", rasterized=True)
    add_cbar(fig, p8, ax1, r"Median Torus Plasma $\beta_{\mathrm{plasma}} = 8\pi P_{\mathrm{tot}}/B^2$")
    if pb_pos.min() < 1.0 < pb_pos.max():
        ax1.contour(Af8, Mf8, pbf8, levels=[1.0], colors=fg, linewidths=1.5, linestyles="--")
    ax1.scatter([best_a], [best_M], color=accent, edgecolors="black", marker="*", s=220, zorder=10, label="Best Fit")
    ax1.set(yscale="log", xlabel="Dimensionless Spin Parameter (a*)", ylabel="PBH Mass M (g)",
            title=r"Median Torus Plasma $\beta_{\mathrm{plasma}}$ Across (M, a*)")
    ax1.legend(loc="upper left")

    ax2.plot(r_best, Bmag_2d[:, eq_idx], color="#0077B6" if is_light else "deepskyblue", lw=2.3, label="Total Field |B|")
    ax2.plot(r_best, np.abs(Bphi_2d[:, eq_idx]), color="orange", lw=1.8, ls="--", label=r"Toroidal $|B_\phi|$")
    ax2.plot(r_best, np.hypot(Br_2d[:, eq_idx], Bth_2d[:, eq_idx]), color=band, lw=1.8, ls=":", label=r"Poloidal $|B_p|$")
    ax2.plot(r_best, np.sqrt(8*np.pi*ep_2d[:, eq_idx]*(g_star/3.5)), color=fg, lw=2.0, ls="-.", label=r"Equipartition $B_0 = \sqrt{8\pi P_{\mathrm{tot}}}$")
    ax2.axhline(schwinger_limit, color=accent, lw=1.8, ls="--", label="Schwinger Limit Bs")
    ax2.set(yscale="log", xlim=(r_min, r_max), xlabel=r"Equatorial Radius $r / r_g$", ylabel="Magnetic Field Strength (Gauss)",
            title=f"Equatorial Field vs. Equipartition (M = {best_M:.2e} g, a* = {best_a:.2f})")
    ax2.grid(True, which="both", alpha=grid_a)
    ax2.legend(loc="best")
    save(fig, "Graph08_Plasma_Beta_Saturation")

    # Graph 9: Dynamo Convergence Rate and Physical Timescale Hierarchy
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), layout="constrained")
    for im in np.unique(np.append(np.linspace(0, nM - 1, min(nM, 5), dtype=int), best_im)):
        steps, vals = histories[(im, best_ja)]
        rate = gaussian_filter(np.abs(np.gradient(np.log10(vals), steps.astype(float)))*1000.0, sigma=4.0)
        ax1.plot(steps, rate, color=cmap_m(0.25 + 0.72*norm_m(M1D[im])), lw=2.4 if im == best_im else 1.5, label=f"M = {M1D[im]:.2e} g")
    ax1.set(yscale="log", xlabel="Time Step (Iterations)", ylabel=r"Growth Rate $|\Delta\log_{10} B_{\max}|$ per $10^3$ Steps",
            title=f"Dynamo Saturation & Convergence Rate (a* = {best_a:.2f})")
    ax1.grid(True, which="both", alpha=grid_a)
    ax1.legend(loc="upper right")

    t_form = 1e-23 * (M1D / 1e15)
    ax2.plot(M1D, (5120*np.pi*G**2*M1D**3) / (h_bar*c**4), color=obs, lw=2.3, label=r"Hawking Evaporation $t_{\mathrm{evap}}$")
    ax2.plot(M1D, t_op_mult * t_form, color=band, lw=2.1, ls="-.", label=r"Dynamo Operating Epoch $t_{\mathrm{op}}$")
    ax2.plot(M1D, dt_grid[:, best_ja]*iterations, "o-", color="deepskyblue", lw=2.3, ms=4, label=f"Simulated Saturation Window (N = {iterations})")
    ax2.plot(M1D, t_form, color="orange", lw=2.0, ls="--", label=r"PBH Formation Time $t_{\mathrm{form}}$")
    ax2.axvline(best_M, color=accent, lw=1.6, ls=":", label=f"Best-Fit M = {best_M:.2e} g")
    ax2.set(xscale="log", yscale="log", xlabel="Primordial Black Hole Mass M (g)", ylabel="Physical Timescale (seconds)",
            title="Physical Timescale Hierarchy: Amplification vs. Evaporation")
    ax2.grid(True, which="both", alpha=grid_a)
    ax2.legend(loc="center right")
    save(fig, "Graph09_Convergence_Timescales")

    # Graph 10: Physical Decomposition of Beta Factors vs. PBH Mass
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9), sharex=True, layout="constrained")
    decomp = [
        (dNL_grid[:, best_ja], r"Chiral Lepton Yield $\Delta N_L$ per PBH", "deepskyblue", r"Chiral Anomaly Output ($\Delta N_L$)"),
        (nPBH_grid[:, best_ja], r"PBH Number Density $n_{\mathrm{PBH}}$ ($\mathrm{cm^{-3}}$)", "violet", r"Cosmic PBH Abundance ($n_{\mathrm{PBH}}$)"),
        (ngamma_grid[:, best_ja], r"Photon Number Density $n_\gamma$ ($\mathrm{cm^{-3}}$)", "orange", r"Background Photon Bath ($n_\gamma$)"),
        (Tmean_grid[:, best_ja], r"Mean Torus Electron Temp. $\bar{T}_e$ (K)", "tomato", r"Characteristic Torus Temperature ($\bar{T}_e$)"),
    ]
    for ax_p, (y, ylab, col, ttl) in zip(axes.ravel(), decomp):
        ax_p.plot(M1D, y, "o-", color=col, lw=2.2, ms=4.5)
        ax_p.axvline(best_M, color=accent, ls="--", lw=1.5, label=f"Best-Fit M = {best_M:.2e} g")
        ax_p.set(xscale="log", yscale="log", ylabel=ylab, title=ttl)
        ax_p.yaxis.set_minor_formatter(mticker.LogFormatterSciNotation(minor_thresholds=(2.0, 0.8)))
        ax_p.grid(True, which="both", alpha=grid_a)
        ax_p.legend(loc="best", fontsize=9)
    for ax_b in axes[1]:
        ax_b.set_xlabel("Primordial Black Hole Mass M (g)")
    fig.suptitle(rf"Physical Decomposition of $\beta = C_{{\mathrm{{sph}}}}\Delta N_L n_{{\mathrm{{PBH}}}} / (n_\gamma g_{{\mathrm{{dil}}}})$ (a* = {best_a:.2f})")
    save(fig, "Graph10_Chiral_Yield_Decomposition")

    # Graph 11: Vertical Poloidal Cross-Sections (Temperature and Chiral Helicity)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 7.2), sharey=True, layout="constrained")
    rz_panel(fig, ax1, Xp, Zp, eT_m, cmap_lines, mcolors.LogNorm(eT_m.min(), eT_m.max()),
            r"Electron Temperature & Poloidal Flux ($\Psi$) Loops", r_hor, r"Electron Temperature $T_e$ (K)")
    ax1.contour(Xp, Zp, Psi_m, levels=10, colors=accent, linewidths=1.0, alpha=0.85)
    ax1.set_ylabel(r"Vertical Height $z / r_g$")
    h_max = float(hel_m.max())
    rz_panel(fig, ax2, Xp, Zp, hel_m, cmap_heat, mcolors.LogNorm(max(float(hel_m.min()), h_max*1e-4), h_max),
            r"Chiral Asymmetry Generation Zone ($|2 A_{\hat{\phi}}\,B_\phi|$)", r_hor,
            r"Magnetic Helicity Density $|2 A_{\hat{\phi}}\,B_\phi|$ ($\mathrm{G^2\cdot cm}$)")
    fig.suptitle(f"Vertical Poloidal Cross-Sections (M = {best_M:.2e} g, a* = {best_a:.2f})")
    save(fig, "Graph11_Vertical_Cross_Section_Rz")

    # Graph 12: Spatial MHD Cross-Section (Total Field, Signed Toroidal Polarity, Local Plasma Beta)
    fig, axes12 = plt.subplots(1, 3, figsize=(18.5, 6.8), sharey=True, layout="constrained")
    rz_panel(fig, axes12[0], Xp, Zp, Bmag_m, cmap_main, mcolors.LogNorm(Bmag_m.min(), Bmag_m.max()),
            r"Total Field Strength $|\mathbf{B}|$", r_hor, "|B| (Gauss)")
    bmax = float(np.max(np.abs(Bphi_m)))
    rz_panel(fig, axes12[1], Xp, Zp, Bphi_m, cmap_signed,
            mcolors.SymLogNorm(10.0 ** (int(np.floor(np.log10(bmax))) - 2), linscale=0.65, vmin=-bmax, vmax=bmax),
            r"Toroidal Polarity Structure ($B_\phi$)", r_hor, r"Signed Toroidal Field $B_\phi$ (Gauss)", symlog=True)
    rz_panel(fig, axes12[2], Xp, Zp, pb_m, cmap_beta, mcolors.LogNorm(pb_m.min(), pb_m.max()),
            r"Local Magnetization ($\beta_{\mathrm{plasma}}$)", r_hor, r"Plasma $\beta_{\mathrm{plasma}} = 8\pi P_{\mathrm{tot}}/B^2$")
    axes12[0].set_ylabel(r"Vertical Height $z / r_g$")
    fig.suptitle(f"Spatial MHD Structure of Optimal PBH Torus (M = {best_M:.2e} g, a* = {best_a:.2f})")
    save(fig, "Graph12_Poloidal_Field_Components_Rz")

    # Graph 13: Axisymmetric Equatorial Cross-Section with Simulated Field Lines
    fig, ax = plt.subplots(figsize=(9.2, 8.4))
    phi_1d = np.linspace(0, 2*np.pi, 180)
    r_eq = np.linspace(r_min, r_max, len(r_best)*8)
    R_eq, Phi_eq = np.meshgrid(r_eq, phi_1d, indexing="ij")

    eq_band = np.abs(th_best - np.pi / 2) <= 0.25
    Bmag_1d = np.sqrt(np.mean(Bmag_2d[:, eq_band]**2, axis=1))
    Bmag_smooth = 10 ** CubicSpline(r_best, np.log10(np.maximum(Bmag_1d, 1e-30)))(r_eq)
    B_eq = np.tile(Bmag_smooth[:, None], (1, len(phi_1d)))

    p13 = ax.pcolormesh(R_eq*np.cos(Phi_eq), R_eq*np.sin(Phi_eq), B_eq, cmap=cmap_main,
                        norm=mcolors.LogNorm(B_eq.min(), B_eq.max()), shading="gouraud", rasterized=True)
    add_cbar(fig, p13, ax, "Equatorial RMS Magnetic Field Strength |B| (Gauss)")


    g1d = np.linspace(-r_max, r_max, 240)
    Xg, Yg = np.meshgrid(g1d, g1d)
    Rg, Phig = np.hypot(Xg, Yg), np.arctan2(Yg, Xg)
    r_clip = np.clip(Rg, r_min, r_max)

    Br_1d = gaussian_filter1d(np.mean(Br_2d[:, eq_band], axis=1), sigma=0.8)
    Bphi_1d = gaussian_filter1d(np.mean(Bphi_2d[:, eq_band], axis=1), sigma=0.8)
    Br_i = CubicSpline(r_best, Br_1d)(r_clip)
    Bphi_i = CubicSpline(r_best, Bphi_1d)(r_clip)

    Bn = np.hypot(Br_i, Bphi_i)
    in_disc = (Rg >= r_min) & (Rg <= r_max)
    b_scale = float(np.percentile(Bn[in_disc], 25))

    bad = (~in_disc) | (Bn < 0.08 * b_scale)
    denom = np.hypot(Bn, 0.20 * b_scale)
    Ux = np.ma.masked_where(bad, (Br_i*np.cos(Phig) - Bphi_i*np.sin(Phig)) / denom)
    Uy = np.ma.masked_where(bad, (Br_i*np.sin(Phig) + Bphi_i*np.cos(Phig)) / denom)

    ax.streamplot(g1d, g1d, Ux, Uy, color=accent, linewidth=1.1, density=1.0,
                arrowsize=1.15, minlength=0.35, broken_streamlines=False)
    ax.add_patch(Circle((0, 0), r_min, color=bg, zorder=8))
    ax.add_patch(Circle((0, 0), r_hor, color="black", ec=accent, lw=1.8, zorder=10))
    ax.set(aspect="equal", xlim=(-r_max*1.06, r_max*1.06), ylim=(-r_max*1.06, r_max*1.06), xlabel=r"$x / r_g$", ylabel=r"$y / r_g$")
    ax.set_title(f"Axisymmetric Equatorial Projection (M = {best_M:.2e} g, a* = {best_a:.2f})", pad=44)
    ax.legend(handles=[
        Patch(facecolor="black", edgecolor=accent, lw=1.8, label=rf"Event Horizon ($r_+ = {r_hor:.2f}\,r_g$)"),
        Line2D([0], [0], color=accent, lw=1.4, label=r"Simulated Field Lines $(B_r, B_\phi)$"),
    ], loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=2, edgecolor=accent)
    save(fig, "Graph13_Horizontal_Cross_Section_xy")

    # Graph 14: 3D Fishbone-Moncrief Torus and Relativistic Flux-Frozen Accretion Spirals
    fig = plt.figure(figsize=(11.5, 9), facecolor=bg)
    ax = fig.add_subplot(111, projection="3d", facecolor=bg)

    u_s, v_s = np.meshgrid(np.linspace(0, 2*np.pi, 36), np.linspace(0, np.pi, 24))
    ax.plot_surface(r_hor*np.cos(u_s)*np.sin(v_s), r_hor*np.sin(u_s)*np.sin(v_s), r_hor*np.cos(v_s),
                    color="black", edgecolor=accent, lw=0.45, zorder=12)
    r_ergo = 1.0 + np.sqrt(np.maximum(0.0, 1.0 - (best_a*np.cos(v_s)) ** 2))
    ax.plot_wireframe(r_ergo*np.cos(u_s)*np.sin(v_s), r_ergo*np.sin(u_s)*np.sin(v_s), r_ergo*np.cos(v_s),
                    rstride=4, cstride=4, color=accent, lw=0.35, alpha=0.20)

    Rd, Phid = np.meshgrid(np.linspace(r_min, r_max, 36), np.linspace(0, 2*np.pi, 64), indexing="ij")
    Beq_n = mcolors.LogNorm(Bmag_2d[:, eq_idx].min(), Bmag_2d[:, eq_idx].max())(
        np.tile(np.interp(Rd[:, 0], r_best, Bmag_2d[:, eq_idx])[:, None], (1, Phid.shape[1]))
    )
    ax.plot_surface(Rd*np.cos(Phid), Rd*np.sin(Phid), np.zeros_like(Rd),
                    facecolors=plt.get_cmap(cmap_main)(Beq_n), alpha=0.26, edgecolor="none", shade=False, rasterized=True)

    Z1_b = calculate_Z_1(best_a)
    r_isco_b = float(calculate_r_isco(1.0, Z1_b, calculate_Z_2(best_a, Z1_b)))
    r_torus_max = max(r_max * 1.15, 28.0)
    Rg, Thg = np.meshgrid(np.linspace(calculate_bounded_r_in(best_a), r_torus_max, 140), np.linspace(0.1, np.pi - 0.1, 140), indexing="ij")
    lnh_3d = fm_ln_h(best_a, Rg, Thg)
    lnh_3d[-1, :] = -1e-4
    seg = max(contourpy.contour_generator(x=Rg*np.sin(Thg), y=Rg*np.cos(Thg), z=lnh_3d).lines(0.0), key=len)
    seg = np.vstack([seg[::4], seg[0]])
    Rs, Phis = np.meshgrid(seg[:, 0], np.linspace(0, 2*np.pi, 64), indexing="ij")
    Zs, _ = np.meshgrid(seg[:, 1], np.linspace(0, 2*np.pi, 64), indexing="ij")
    ax.plot_surface(Rs*np.cos(Phis), Rs*np.sin(Phis), Zs, cmap=cmap_main, alpha=0.28, edgecolor="none", rasterized=True)

    R2, T2 = np.meshgrid(r_best, th_best, indexing="ij")
    d2 = calculate_delta(R2, 1.0, best_a)
    A2 = calculate_A(R2, 1.0, best_a, T2, d2)
    E_t = np.where(R2 <= r_isco_b, calculate_E_tilde(r_isco_b, 1.0, best_a), calculate_E_tilde(R2, 1.0, best_a))
    l_t = 0.99*np.where(R2 <= r_isco_b, calculate_l_circ(r_isco_b, 1.0, best_a), calculate_l_circ(R2, 1.0, best_a))
    Om = calculate_Omega(R2, 1.0, l_t, best_a, E_t)
    u_acc = calculate_u_accr(d2, A2, calculate_dr_dtau_part(R2, E_t, best_a, 1.0, l_t, d2), calculate_dt_dtau_part(R2, best_a, 1.0, E_t, l_t, d2))
    decay = np.exp(-((R2*np.cos(T2)) / (h_in*R2)) ** 2)
    sp_vr = RectBivariateSpline(r_best, th_best, -u_acc*np.sin(T2)*decay)
    sp_vt = RectBivariateSpline(r_best, th_best, -u_acc*np.cos(T2)*decay)
    sp_Om = RectBivariateSpline(r_best, th_best, Om)

    cmap_fl = line_cmap(cmap_spirals, is_light)
    for k, dth in enumerate([0.0, 0.18, 0.35]):
        def rhs(_, y):
            return [float(sp_vr.ev(y[0], y[1])), float(sp_vt.ev(y[0], y[1])) / y[0], float(sp_Om.ev(y[0], y[1]))]
        def stop(_, y):
            return y[0] - (r_min + 0.04)
        stop.terminal, stop.direction = True, -1
        sol = solve_ivp(rhs, (0, 600), [r_max*0.85, np.pi / 2 - dth, 0.0], events=stop, max_step=1.0)
        R_tr, Z_tr, phi_tr = sol.y[0]*np.sin(sol.y[1]), sol.y[0]*np.cos(sol.y[1]), sol.y[2]
        n_az = 5 if dth == 0.0 else 4
        for sgn in ([1.0] if dth == 0.0 else [1.0, -1.0]):
            for m, ph0 in enumerate(np.linspace(0, 2*np.pi, n_az, endpoint=False) + 0.28*k):
                col = cmap_fl(0.15 + 0.85*((k + 0.5*m / n_az) / 3))
                xl, yl, zl = R_tr*np.cos(phi_tr + ph0), R_tr*np.sin(phi_tr + ph0), sgn*Z_tr
                ax.plot(xl, yl, zl, color=col, lw=3.2, alpha=0.07)
                ax.plot(xl, yl, zl, color=col, lw=1.25, alpha=0.90)

    lim3 = max(r_max, float(np.max(seg[:, 0]))) * 1.05
    zlim3 = max(float(np.max(np.abs(seg[:, 1]))) * 1.25, lim3 * 0.45)
    ax.set(xlim=(-lim3, lim3), ylim=(-lim3, lim3), zlim=(-zlim3, zlim3))
    ax.set_box_aspect((1, 1, zlim3 / lim3))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color(pane)
    ax.set_xlabel(r"$X / r_g$", labelpad=10)
    ax.set_ylabel(r"$Y / r_g$", labelpad=10)
    ax.set_zlabel(r"$Z / r_g$", labelpad=10)
    fig.subplots_adjust(left=0.06, right=0.88, bottom=0.06, top=0.88)
    fig.suptitle(f"3D Kerr PBH Torus & Relativistic Accretion Spirals (M = {best_M:.2e} g, a* = {best_a:.2f})", y=0.95)
    ax.view_init(elev=26, azim=36)
    ax.legend(handles=[
        Patch(facecolor="black", edgecolor=accent, lw=1.2, label=rf"Event Horizon ($r_+ = {r_hor:.2f}\,r_g$) & Ergosphere"),
        Patch(facecolor="mediumvioletred", alpha=0.45, edgecolor="orange", label="Fishbone-Moncrief Torus & Equatorial |B|"),
        Line2D([0], [0], color=accent, lw=1.6, label=r"Flux-Frozen Accretion Spirals ($v_p, \Omega$)"),
    ], loc="upper left", bbox_to_anchor=(0.01, 0.96), edgecolor=accent)
    save(fig, "Graph14_3D_Torus_and_Field", pad=0.45)

    # Graph 15: Multi-Spin Helicity Cross-Section Comparison
    comp_js = list(dict.fromkeys([0, best_ja, nA - 1]))
    fig, axes15 = plt.subplots(1, len(comp_js), figsize=(5.2*len(comp_js) + 1.2, 7), sharey=True, layout="constrained")
    panels = []
    for ja in comp_js:
        with np.load(file_grid[best_im, ja]) as ds:
            a_c = float(ds["a_star_C"])
            r_c = ds["r_physc"] / best_M_cm
            th_c = ds["theta_physc"]
            hel_c = np.abs(2*((ds["Psi_phys"]*best_M_cm) / (ds["omega_tilde"] + 1e-30))*ds["B_field"][2])
        Rfc, Tfc, h_fc = interp_rz(r_c, th_c, hel_c)
        hm = np.ma.masked_where((~(fm_ln_h(a_c, Rfc, Tfc) > 0)) | (~np.isfinite(h_fc)) | (h_fc <= 0), h_fc)
        panels.append((a_c, Rfc*np.sin(Tfc), Rfc*np.cos(Tfc), hm, float(Beta_grid[best_im, ja])))

    gh_max = max(float(p[3].max()) for p in panels)
    norm15 = mcolors.LogNorm(gh_max*1e-4, gh_max)
    for ax_c, (a_c, Xc, Zc, hm, b_c) in zip(axes15, panels):
        r_hc = 1.0 + np.sqrt(max(0.0, 1.0 - a_c**2))
        ttl = f"a* = {a_c:.2f}" + (" (Best Fit)" if abs(a_c - best_a) < 1e-6 else "") + f"\nBeta = {b_c:.2e}"
        pcm15 = rz_panel(fig, ax_c, Xc, Zc, hm, cmap_heat, norm15, ttl, r_hc)
    axes15[0].set_ylabel(r"Vertical Height $z / r_g$")
    fig.suptitle(f"Effect of Kerr Frame Dragging on Chiral Helicity (M = {best_M:.2e} g)")
    add_cbar(fig, pcm15, axes15.ravel().tolist(), r"Magnetic Helicity Density $|2 A_{\hat{\phi}}\,B_\phi|$ ($\mathrm{G^2\cdot cm}$)")
    save(fig, "Graph15_Multi_Spin_Helicity_Comparison")


    print(f"Saved all 15 {theme} figures to {os.path.join(file_dir, 'Visualizations', theme)}")
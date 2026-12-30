import csv
import glob
import os
import numpy as np
import matplotlib.pyplot as plt

from Paths import MRI_DYNAMO_DIR, RESULTS_DIR
from Params import (
    G,
    c,
    h_bar,
    g_star,
    GeV_to_erg,
    alpha_Y,
    C_anomaly,
    C_sph,
    entropy_dilution,
    target_Beta,
    schwinger_limit,
    cosmic_plasma_state,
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
    calculate_g_tphi,
)
from Fishbone_Moncrief import (
    calculate_l,
    calculate_ln_h,
    calculate_bounded_r_in,
)
from MRI_amplification import calculate_E_tilde

amp_root = str(MRI_DYNAMO_DIR)
out_dir = os.path.join(str(RESULTS_DIR), "Verification")
os.makedirs(out_dir, exist_ok=True)

res40_dir = os.path.join(amp_root, "Amp_1.0e+20_1.0e+23_30_0.00_1.00_35_16250_40")


def read_results_csv(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append({
                "Mass_g": float(row["Mass_g"]),
                "Spin_a_star": float(row["Spin_a_star"]),
                "Beta": float(row["Beta"]),
                "Beta_std": float(row["Beta_std"]),
                "Percent_Error": float(row["Percent_Error"]),
                "Req_f_PBH": float(row["Req_f_PBH"]),
                "dN_L": float(row["dN_L"]),
                "H_signed_mean": float(row["H_signed_mean"]),
                "H_std": float(row["H_std"]),
            })
    return rows


def power_law_fit(x, y):
    x = np.array(x, dtype=float)
    y = np.array(y, dtype=float)
    good = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    log_x = np.log10(x[good])
    log_y = np.log10(y[good])
    slope, intercept = np.polyfit(log_x, log_y, 1)
    y_pred = slope*log_x + intercept
    r2 = 1.0 - np.sum((log_y - y_pred)**2) / np.sum((log_y - np.mean(log_y))**2)
    return float(slope), float(r2)


#------------------------------------------------------------------------------
# 1. Kerr metric checks

print("\n--- 1. Kerr metric checks ---")
for a in [0.0, 0.5, 0.998, 0.999999]:
    Z_1 = calculate_Z_1(a)
    Z_2 = calculate_Z_2(a, Z_1)
    r_isco = calculate_r_isco(1.0, Z_1, Z_2)
    r_plus = 1.0 + np.sqrt(1.0 - a**2)
    eta_rad = 1.0 - calculate_E_tilde(r_isco, 1.0, a)
    print(f"a*={a:.6f}: r+={r_plus:.6f}, r_ISCO={r_isco:.6f}, eta_rad={eta_rad:.6f}")

    if a == 0.0:
        assert abs(r_plus - 2.0) < 1e-12
        assert abs(r_isco - 6.0) < 1e-12
        assert abs(eta_rad - (1.0 - np.sqrt(8.0 / 9.0))) < 1e-12
    if a == 0.999999:
        assert abs(r_plus - 1.0) < 2e-3
        assert abs(r_isco - 1.0) < 2e-2
        assert abs(eta_rad - (1.0 - 1.0 / np.sqrt(3.0))) < 1e-2

# Schwarzschild check at a*=0, r=10, theta=pi/3
r_t, th_t = 10.0, np.pi / 3.0
d_t = calculate_delta(r_t, 1.0, 0.0)
s_t = calculate_sigma(r_t, 1.0, 0.0, th_t)
assert abs(calculate_g_tphi(1.0, 0.0, r_t, th_t, s_t)) < 1e-12
assert abs(calculate_g_tt(1.0, r_t, s_t) + (1.0 - 2.0 / r_t)) < 1e-12
assert abs(calculate_g_rr(s_t, d_t) - 1.0 / (1.0 - 2.0 / r_t)) < 1e-12
print("Schwarzschild metric limit passed.")

spins_plot = np.linspace(0.0, 0.9999, 200)
Z1_p = calculate_Z_1(spins_plot)
Z2_p = calculate_Z_2(spins_plot, Z1_p)
risco_p = calculate_r_isco(1.0, Z1_p, Z2_p)
rplus_p = 1.0 + np.sqrt(1.0 - spins_plot**2)
eta_p = 1.0 - calculate_E_tilde(risco_p, 1.0, spins_plot)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")
ax1.plot(spins_plot, risco_p, lw=2, label=r"$r_{\mathrm{ISCO}}/r_g$")
ax1.plot(spins_plot, rplus_p, lw=2, ls="--", label=r"$r_+/r_g$")
ax1.set(xlabel="Spin a*", ylabel="Radius (r_g)", title="Kerr Horizon and ISCO")
ax1.grid(alpha=0.3)
ax1.legend()

ax2.plot(spins_plot, eta_p, color="orange", lw=2, label=r"$1 - \tilde{E}_{\mathrm{ISCO}}$")
ax2.axhline(1.0 - 1.0 / np.sqrt(3.0), color="gray", ls=":", label="Extremal limit (0.4226)")
ax2.set(xlabel="Spin a*", ylabel="Binding Efficiency", title="Novikov-Thorne Efficiency")
ax2.grid(alpha=0.3)
ax2.legend()
fig.savefig(os.path.join(out_dir, "kerr_benchmark.png"), dpi=300)
plt.close(fig)


#------------------------------------------------------------------------------
# 2. Fishbone-Moncrief torus check

print("\n--- 2. Torus equilibrium check ---")
test_spins = np.linspace(0.001, 0.999, 35)
th_grid = np.linspace(0.1, np.pi - 0.1, 101)  # odd so index 50 is exactly pi/2
eq_idx = len(th_grid) // 2
worst_asym = 0.0

for a in test_spins:
    r_ph = 2.0*(1.0 + np.cos((2.0 / 3.0)*np.arccos(-a)))
    r_in = calculate_bounded_r_in(a)
    assert r_in > r_ph

    r_grid = np.linspace(0.8*r_in, 25.0, 101)
    R, Th = np.meshgrid(r_grid, th_grid, indexing="ij")
    delta = calculate_delta(R, 1.0, a)
    sigma = calculate_sigma(R, 1.0, a, Th)
    A = calculate_A(R, 1.0, a, Th, delta)
    l_val = np.sqrt(1.02)*calculate_l(r_in, a, 1.0)
    ln_h = calculate_ln_h(r_in, a, 1.0, R, Th, delta, sigma, A, l_val)

    assert np.all(ln_h[R <= r_in] == 0.0)
    asym = float(np.max(np.abs(ln_h - ln_h[:, ::-1])))
    worst_asym = max(worst_asym, asym)
    assert asym < 1e-13
    peak_th = np.unravel_index(int(np.argmax(ln_h)), ln_h.shape)[1]
    assert peak_th == eq_idx

print(f"All 35 spins passed (max north-south diff = {worst_asym:.2e}).")

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True, layout="constrained")
for ax, a in zip(axes, [0.001, 0.95]):
    r_in = calculate_bounded_r_in(a)
    r_grid = np.linspace(0.8*r_in, 25.0, 141)
    R, Th = np.meshgrid(r_grid, th_grid, indexing="ij")
    delta = calculate_delta(R, 1.0, a)
    sigma = calculate_sigma(R, 1.0, a, Th)
    A = calculate_A(R, 1.0, a, Th, delta)
    l_val = np.sqrt(1.02)*calculate_l(r_in, a, 1.0)
    ln_h = calculate_ln_h(r_in, a, 1.0, R, Th, delta, sigma, A, l_val)
    cs = ax.contourf(R*np.sin(Th), R*np.cos(Th), np.where(ln_h > 0, ln_h, np.nan), levels=15, cmap="magma")
    ax.contour(R*np.sin(Th), R*np.cos(Th), ln_h, levels=[0.0], colors="cyan", linewidths=1.2)
    ax.set(aspect="equal", xlim=(0, 25), ylim=(-14, 14), xlabel="R / r_g", title=f"a* = {a} (r_in = {r_in:.2f} r_g)")
    fig.colorbar(cs, ax=ax, label="ln(h)")
axes[0].set_ylabel("z / r_g")
fig.savefig(os.path.join(out_dir, "torus_equilibrium.png"), dpi=300)
plt.close(fig)


#------------------------------------------------------------------------------
# 3. Resolution convergence (25 -> 40 -> 50)

print("\n--- 3. Resolution convergence ---")
conv_runs = [
    ("res25", "Amp_1.0e+20_1.0e+23_30_0.00_1.00_20_10000_25"),
    ("res40", "Amp_1.0e+20_1.0e+23_30_0.00_1.00_35_16250_40"),
    ("res50_wide", "Amp_1.0e+21_5.0e+21_15_0.00_1.00_25_20417_50"),
    ("res50_zoom", "Amp_2.0e+21_3.5e+21_20_0.00_1.00_25_20417_50"),
]

conv_rows = []
overlap_medians = {}

for name, folder in conv_runs:
    csv_file = os.path.join(amp_root, folder, "baryogenesis_results.csv")
    if not os.path.exists(csv_file):
        print(f"Skipping {name}, missing {csv_file}")
        continue

    rows = [r for r in read_results_csv(csv_file) if r["Beta"] > 0]
    best = min(rows, key=lambda r: abs(r["Beta"] - target_Beta))
    viable = [r["Mass_g"] for r in rows if r["Req_f_PBH"] <= 1.0]
    m_min = min(viable) if viable else np.nan

    overlap = [r for r in rows if 2.0e21 <= r["Mass_g"] <= 3.5e21]
    med_beta = float(np.median([r["Beta"] for r in overlap])) if overlap else np.nan
    med_rel_std = float(np.median([r["Beta_std"] / r["Beta"] for r in overlap])) if overlap else np.nan
    overlap_medians[name] = med_beta

    print(
        f"{name}: best M={best['Mass_g']:.2e}, a*={best['Spin_a_star']:.3f}, "
        f"Beta={best['Beta']:.3e} ({best['Percent_Error']:+.2f}%), "
        f"min viable M={m_min:.2e}, overlap med(Beta)={med_beta:.3e}, rel_std={med_rel_std:.3f}"
    )
    conv_rows.append({
        "Run": name,
        "Best_M_g": best["Mass_g"],
        "Best_a": best["Spin_a_star"],
        "Best_Beta": best["Beta"],
        "Percent_Error": best["Percent_Error"],
        "Min_Viable_M_g": m_min,
        "Overlap_Median_Beta": med_beta,
        "Overlap_Median_RelStd": med_rel_std,
    })

if "res25" in overlap_medians and "res40" in overlap_medians:
    pct = 100.0*(overlap_medians["res40"] - overlap_medians["res25"]) / overlap_medians["res25"]
    print(f"Overlap median Beta change 25 -> 40: {pct:+.2f}%")
if "res40" in overlap_medians and "res50_zoom" in overlap_medians:
    pct = 100.0*(overlap_medians["res50_zoom"] - overlap_medians["res40"]) / overlap_medians["res40"]
    print(f"Overlap median Beta change 40 -> 50: {pct:+.2f}%")

if conv_rows:
    conv_csv = os.path.join(out_dir, "convergence_table.csv")
    with open(conv_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(conv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(conv_rows)


#------------------------------------------------------------------------------
# 4. Scaling laws on res = 40

print("\n--- 4. Scaling laws (res = 40) ---")
res40_csv = os.path.join(res40_dir, "baryogenesis_results.csv")
if os.path.exists(res40_csv):
    rows40 = read_results_csv(res40_csv)

    # grab B_max from each npz so we can fit it too
    bmax_lookup = {}
    for fp in glob.glob(os.path.join(res40_dir, "Amp_*.npz")):
        with np.load(fp) as d:
            key = (f"{float(d['M_C_grams']):.6e}", f"{float(d['a_star_C']):.6f}")
            bmax_lookup[key] = float(np.max(np.linalg.norm(d["B_field"], axis=0)))

    for r in rows40:
        r["B_max"] = bmax_lookup.get((f"{r['Mass_g']:.6e}", f"{r['Spin_a_star']:.6f}"), np.nan)

    best_slice = [r for r in rows40 if abs(r["Spin_a_star"] - 0.05970588) < 1e-4]

    for col, expected in [("B_max", -1.0), ("dN_L", 2.0), ("Beta", 1.0), ("Req_f_PBH", -1.0)]:
        s_all, r2_all = power_law_fit([r["Mass_g"] for r in rows40], [r[col] for r in rows40])
        s_one, r2_one = power_law_fit([r["Mass_g"] for r in best_slice], [r[col] for r in best_slice])
        print(
            f"{col} (theory {expected:+.1f}): "
            f"all grid = {s_all:+.4f} (R^2={r2_all:.5f}) | "
            f"a*=0.06 slice = {s_one:+.4f} (R^2={r2_one:.5f})"
        )

    masses = sorted(set(r["Mass_g"] for r in rows40))
    spreads = []
    for m in masses:
        vals = [r["Beta"] for r in rows40 if r["Mass_g"] == m and r["Beta"] > 0]
        if vals:
            spreads.append(max(vals) / min(vals))
    print(f"Median spin spread max(Beta)/min(Beta): {np.median(spreads):.2f}x")


#------------------------------------------------------------------------------
# 5. Grid health audit + div(B) = 0 check

print("\n--- 5. Grid health and div(B) check ---")
npz_files = sorted(glob.glob(os.path.join(res40_dir, "Amp_*.npz")))
if npz_files:
    bad_files = 0
    drifts = []
    tail_ranges = []
    rel_stds = []
    b_over_b0 = []
    seen_masses = set()

    for fp in npz_files:
        with np.load(fp) as d:
            B = d["B_field"]
            Psi = d["Psi_phys"]
            hist = np.array(d["B_max_history"], dtype=float)
            H_mean = float(d["H_signed_mean"])
            H_std = float(d["H_std"])
            e_p = d["e_p"]
            e_n = d["e_n"]
            seen_masses.add(float(d["M_C_grams"]))

            if not (np.all(np.isfinite(B)) and np.all(np.isfinite(Psi))
                    and np.all(np.isfinite(hist)) and np.isfinite(H_mean)):
                bad_files += 1

            tail = hist[int(0.8*len(hist)):]
            if len(tail) > 1 and tail[0] > 0 and tail[-1] > 0:
                drifts.append(abs(np.log10(tail[-1] / tail[0])))
                tail_ranges.append(float(np.log10(np.max(tail) / np.min(tail))))
            if H_mean != 0:
                rel_stds.append(abs(H_std / H_mean))

            B_mag = np.linalg.norm(B, axis=0)
            B_0 = np.sqrt(8.0*np.pi*e_p*(g_star / 3.5))
            torus = e_n > np.min(e_n)*1.01
            b_over_b0.append(float(np.max(B_mag[torus] / B_0[torus])))

    print(f"Checked {len(npz_files)} files, non-finite count = {bad_files}")
    print(f"Final 20% drift (log10): median={np.median(drifts):.4f}, 95th={np.percentile(drifts, 95):.4f}")
    print(f"Final 20% range (log10): median={np.median(tail_ranges):.4f}, 95th={np.percentile(tail_ranges, 95):.4f}")
    print(f"|H_std / H_signed_mean|: median={np.median(rel_stds):.4f}, 95th={np.percentile(rel_stds, 95):.4f}")
    print(f"Torus max(|B|/B_0): median={np.median(b_over_b0):.3f}, max={np.max(b_over_b0):.3f}")

    # check T_op > 160 GeV and t_form < t_op < t_evap
    min_T_op = np.inf
    times_ok = True
    for M in sorted(seen_masses):
        t_form = 1e-23*(M / 1e15)
        t_op = 500.0*t_form
        t_evap = (5120.0*np.pi*G**2*M**3) / (h_bar*c**4)
        rho_form = 3.0 / (32.0*np.pi*G*t_form**2)
        kT_form = ((30.0*rho_form*c**2*(h_bar*c)**3) / (np.pi**2*g_star))**0.25
        T_op_GeV = (kT_form / np.sqrt(500.0)) / GeV_to_erg
        min_T_op = min(min_T_op, T_op_GeV)
        if not (t_form < t_op < t_evap):
            times_ok = False
    print(f"Min T_op = {min_T_op:.1f} GeV (>160: {min_T_op > 160.0}), t_form < t_op < t_evap: {times_ok}")

    # solenoidal check on best fit file
    best_npz = os.path.join(res40_dir, "Amp_M2.2e+21_a0.06_16250_40.npz")
    if os.path.exists(best_npz):
        with np.load(best_npz) as d:
            Br, Bth, _ = d["B_field"]
            r = d["r_physc"]
            th = d["theta_physc"]
            A = d["A_phys"]
            sig = d["sigma_phys"]
            del_ = d["delta_phys"]

        dr = r[1] - r[0]
        dth = th[1] - th[0]
        Th = np.broadcast_to(th[None, :], A.shape)
        sqrt_h = np.sqrt((A*sig) / del_)*np.sin(Th)
        e_r = np.sqrt(del_ / sig)
        e_th = 1.0 / np.sqrt(sig)

        div_B = (
            np.gradient(sqrt_h*e_r*Br, dr, axis=0)
            + np.gradient(sqrt_h*e_th*Bth, dth, axis=1)
        ) / sqrt_h
        rel_div = np.abs(div_B[2:-2, 2:-2]) / (np.hypot(Br, Bth)[2:-2, 2:-2] / dr + 1e-30)
        print(f"Interior |div(B)| / (|B_p|/dr): median={np.median(rel_div):.3e}, max={np.max(rel_div):.3e}")


#------------------------------------------------------------------------------
# 6. Hand-check numbers for best-fit point + standalone Graph 8 right panel

print("\n--- 6. Best-fit hand check ---")
M_best = float(np.geomspace(1e20, 1e23, 30)[13])
a_best = float(np.linspace(0.001, 0.999, 35)[2])
r_g = G*M_best / c**2
r_plus = (1.0 + np.sqrt(1.0 - a_best**2))*r_g
Z1 = calculate_Z_1(a_best)
r_isco = calculate_r_isco(r_g, Z1, calculate_Z_2(a_best, Z1))

t_form = 1e-23*(M_best / 1e15)
t_op = 500.0*t_form
rho_form = 3.0 / (32.0*np.pi*G*t_form**2)
kT_form = ((30.0*rho_form*c**2*(h_bar*c)**3) / (np.pi**2*g_star))**0.25
T_op_GeV = (kT_form / np.sqrt(500.0)) / GeV_to_erg

cosmo = cosmic_plasma_state(M_best)
P_tot = cosmo["P_tot_op"]
B_0_val = np.sqrt(8.0*np.pi*P_tot)
n_gamma = cosmo["n_gamma_op"]
n_PBH = cosmo["n_PBH_op"]

best_npz = os.path.join(res40_dir, "Amp_M2.2e+21_a0.06_16250_40.npz")
if os.path.exists(best_npz):
    with np.load(best_npz) as d:
        H_signed = float(d["H_signed_mean"])
        r_best = d["r_physc"] / r_g
        th_best = d["theta_physc"]
        Br, Bth, Bphi = d["B_field"]
        ep_2d = d["e_p"]

    dN_L = ((C_anomaly*alpha_Y) / (4.0*np.pi**2*h_bar*c))*abs(H_signed)
    Beta = (C_sph*dN_L*n_PBH / n_gamma) / entropy_dilution
    req_f = target_Beta / Beta

    for label, val in [
        ("M (g)", M_best), ("a*", a_best), ("r_g (cm)", r_g), ("r_+ (cm)", r_plus),
        ("r_ISCO (cm)", r_isco), ("t_form (s)", t_form), ("t_op (s)", t_op),
        ("T_op (GeV)", T_op_GeV), ("P_tot_op (erg/cm^3)", P_tot), ("B_0 (G)", B_0_val),
        ("n_gamma_op (cm^-3)", n_gamma), ("n_PBH_op (cm^-3)", n_PBH),
        ("H_signed_mean", H_signed), ("dN_L", dN_L), ("Beta", Beta), ("Req_f_PBH", req_f),
    ]:
        print(f"  {label}: {val:.6e}")

    # standalone equipartition plot for poster
    eq = len(th_best) // 2
    Bmag = np.sqrt(Br**2 + Bth**2 + Bphi**2)
    fig, ax = plt.subplots(figsize=(6.8, 5.2), layout="constrained")
    ax.plot(r_best, Bmag[:, eq], color="#0072B2", lw=2.3, label="Total Field |B|")
    ax.plot(r_best, np.abs(Bphi[:, eq]), color="#E69F00", lw=1.8, ls="--", label=r"Toroidal $|B_\phi|$")
    ax.plot(r_best, np.hypot(Br[:, eq], Bth[:, eq]), color="#009E73", lw=1.8, ls=":", label=r"Poloidal $|B_p|$")
    ax.plot(r_best, np.sqrt(8.0*np.pi*ep_2d[:, eq]*(g_star / 3.5)),
            color="black", lw=2.0, ls="-.", label=r"Equipartition $B_0 = \sqrt{8\pi P_{\mathrm{tot}}}$")
    ax.axhline(schwinger_limit, color="#D55E00", lw=1.6, ls="--", label=r"Schwinger Limit $B_S$")
    ax.set(yscale="log", xlim=(r_best[0], r_best[-1]),
           xlabel=r"Equatorial Radius $r / r_g$", ylabel="Magnetic Field Strength (Gauss)",
           title=f"Equatorial Field vs. Equipartition (M = {M_best:.2e} g, a* = {a_best:.2f})")
    ax.grid(True, which="both", alpha=0.28)
    ax.legend(loc="best", fontsize=9)
    fig.savefig(os.path.join(out_dir, "Poster_Equipartition_Panel.png"), dpi=300)
    plt.close(fig)


#------------------------------------------------------------------------------
# 7. Control sweeps (prints whichever folders exist)

print("\n--- 7. Control sweeps ---")

# eps_CP null and linearity (10x10, res 25)
base10 = "Amp_1.0e+20_1.0e+23_10_0.00_1.00_10_10000_25"
eps_folders = [
    (0.0, f"{base10}_eps0"),
    (0.01, f"{base10}_eps0.01"),
    (0.05, base10),
    (0.10, f"{base10}_eps0.1"),
]
eps_meds = {}
for eps, folder in eps_folders:
    p = os.path.join(amp_root, folder, "baryogenesis_results.csv")
    if os.path.exists(p):
        rows = read_results_csv(p)
        eps_meds[eps] = float(np.median([r["Beta"] for r in rows]))
        viable = [r["Mass_g"] for r in rows if r["Req_f_PBH"] <= 1.0]
        m_min = min(viable) if viable else np.nan
        print(f"eps_CP={eps}: med(Beta)={eps_meds[eps]:.3e}, min viable M={m_min:.2e}")

if 0.0 in eps_meds and 0.05 in eps_meds and eps_meds[0.05] > 0:
    print(f"Null ratio (eps=0 / eps=0.05): {eps_meds[0.0] / eps_meds[0.05]:.3e}")
if 0.01 in eps_meds and 0.05 in eps_meds and 0.10 in eps_meds:
    q, r2 = power_law_fit([0.01, 0.05, 0.10], [eps_meds[0.01], eps_meds[0.05], eps_meds[0.10]])
    print(f"eps_CP linearity slope q = {q:.4f} (R^2 = {r2:.6f})")

# parity sign flip (+0.05 vs -0.05)
pos_dir = os.path.join(amp_root, "Amp_2.2e+21_2.2e+21_1_0.06_0.06_1_16250_40")
neg_dir = os.path.join(amp_root, "Amp_2.2e+21_2.2e+21_1_0.06_0.06_1_16250_40_eps-0.05")
pos_csv = os.path.join(pos_dir, "baryogenesis_results.csv")
neg_csv = os.path.join(neg_dir, "baryogenesis_results.csv")
if os.path.exists(pos_csv) and os.path.exists(neg_csv):
    hp = read_results_csv(pos_csv)[0]["H_signed_mean"]
    hn = read_results_csv(neg_csv)[0]["H_signed_mean"]
    rel = abs(abs(hn) - abs(hp)) / max(abs(hp), 1e-300)
    print(f"Parity flip: H(+0.05)={hp:+.4e}, H(-0.05)={hn:+.4e}, opposite={hp*hn < 0}, rel_diff={rel:.3e}")

# timestep check (dt vs dt/2)
dt2_dir = os.path.join(amp_root, "Amp_2.2e+21_2.2e+21_1_0.06_0.06_1_32500_40")
fp_a = os.path.join(pos_dir, "Amp_M2.2e+21_a0.06_16250_40.npz")
fp_b = os.path.join(dt2_dir, "Amp_M2.2e+21_a0.06_32500_40.npz")
if os.path.exists(fp_a) and os.path.exists(fp_b):
    with np.load(fp_a) as da, np.load(fp_b) as db:
        dt_ratio = float(da["dt_phys"]) / float(db["dt_phys"])
        ba = float(np.max(np.linalg.norm(da["B_field"], axis=0)))
        bb = float(np.max(np.linalg.norm(db["B_field"], axis=0)))
        ha = float(da["H_signed_mean"])
        hb = float(db["H_signed_mean"])
    beta_a = read_results_csv(pos_csv)[0]["Beta"]
    beta_b = read_results_csv(os.path.join(dt2_dir, "baryogenesis_results.csv"))[0]["Beta"]
    print(
        f"dt/2 check: dt_A/dt_B={dt_ratio:.3f}, "
        f"dB_max={100*(bb-ba)/ba:+.2f}%, dH={100*(hb-ha)/ha:+.2f}%, dBeta={100*(beta_b-beta_a)/beta_a:+.2f}%"
    )

# optional sensitivity sweeps (t_op and alpha_visc)
for folder in [
    "Amp_5x5_top100", "Amp_5x5_top500", "Amp_5x5_top2000",
    "Amp_5x5_alpha0.1", "Amp_5x5_alpha0.2", "Amp_5x5_alpha0.3",
]:
    p = os.path.join(amp_root, folder, "baryogenesis_results.csv")
    if os.path.exists(p):
        rows = read_results_csv(p)
        med = float(np.median([r["Beta"] for r in rows]))
        viable = [r["Mass_g"] for r in rows if r["Req_f_PBH"] <= 1.0]
        m_min = min(viable) if viable else np.nan
        print(f"{folder}: med(Beta)={med:.3e}, min viable M={m_min:.2e}")
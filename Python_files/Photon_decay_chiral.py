import csv
import glob
import os
import numpy as np
from Params import (
    h_bar,
    C_anomaly,
    c,
    C_sph,
    alpha_Y,
    entropy_dilution,
    cosmic_plasma_state,
    eps_CP,
    target_Beta,
    top_n
)
from utils import (
    get_amp_dir
)

# finding .npz files

file_dir = get_amp_dir()
file_names = sorted(glob.glob(os.path.join(file_dir, "Amp_*.npz")))

if not file_names:
    raise FileNotFoundError(f"No MRI output files found in {file_dir}.")

results = []

for file in file_names:
    with np.load(file) as data:
        M_C_grams = float(data["M_C_grams"])
        a_star_C = float(data["a_star_C"])
        H_signed_mean = float(data["H_signed_mean"])
        H_std = float(data["H_std"])

    # Convert Gaussian CGS helicity to Heaviside-Lorentz chiral lepton yield
    dN_L = ((C_anomaly * alpha_Y) / (4.0 * np.pi**2 * h_bar * c)) * abs(H_signed_mean)
    dN_L_std = ((C_anomaly * alpha_Y) / (4.0 * np.pi**2 * h_bar * c)) * H_std

    cosmo = cosmic_plasma_state(M_C_grams)
    n_PBH = float(cosmo["n_PBH_op"])
    n_gamma = float(cosmo["n_gamma_op"])

    Beta = float((C_sph * (dN_L * n_PBH) / n_gamma) / entropy_dilution)
    Beta_std = float((C_sph * (dN_L_std * n_PBH) / n_gamma) / entropy_dilution)

    diff = abs(Beta - target_Beta) if Beta > 0 else float("inf")
    pct_err = 100.0 * (Beta - target_Beta) / target_Beta
    req_fPBH = (target_Beta / Beta) if Beta > 0 else float("inf")
    req_eps_fPBH = (eps_CP * req_fPBH) if Beta > 0 else float("inf")

    results.append({
        "diff": diff,
        "M_g": M_C_grams,
        "a_star": a_star_C,
        "Beta": Beta,
        "Beta_std": Beta_std,
        "pct_err": pct_err,
        "req_fPBH": req_fPBH,
        "req_eps_fPBH": req_eps_fPBH,
        "dN_L": float(dN_L),
        "H_signed_mean": H_signed_mean,
        "H_std": H_std,
    })

# Rank every combination by closeness to target_Beta
ranked = sorted(results, key=lambda r: r["diff"])
for rank, row in enumerate(ranked, start=1):
    row["rank"] = rank

# Export full grid sorted cleanly by Mass then Spin
csv_rows = sorted(results, key=lambda r: (r["M_g"], r["a_star"]))
csv_path = os.path.join(file_dir, "baryogenesis_results.csv")
fieldnames = [
    "Mass_g",
    "Spin_a_star",
    "Beta",
    "Beta_std",
    "Percent_Error",
    "Req_f_PBH",
    "Req_eps_CP_f_PBH",
    "dN_L",
    "H_signed_mean",
    "H_std",
    "Rank_Closest_to_Target",
    "DM_viable"
]

with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(fieldnames)
    for r in csv_rows:
        writer.writerow([
            f"{r['M_g']:.6e}",
            f"{r['a_star']:.6f}",
            f"{r['Beta']:.6e}",
            f"{r['Beta_std']:.6e}",
            f"{r['pct_err']:+.4f}",
            f"{r['req_fPBH']:.6e}",
            f"{r['req_eps_fPBH']:.6e}",
            f"{r['dN_L']:.6e}",
            f"{r['H_signed_mean']:.6e}",
            f"{r['H_std']:.6e}",
            r["rank"],
            r["req_fPBH"] <= 1.0,
        ])

# Print Top N closest combinations to terminal
valid_ranked = [r for r in ranked if r["Beta"] > 0]
print(f"\nTop {min(top_n, len(valid_ranked))} (M, a*) combinations closest to target Beta = {target_Beta:.1e}:\n")
print(f"{'Rank':<5} {'Mass M (g)':<13} {'Spin a*':<9} {'Beta +/- Std':<24} {'Err (%)':<10} {'Req f_PBH':<11} {'eps_CP*f_PBH'}")
print("-" * 88)
for r in valid_ranked[:top_n]:
    beta_str = f"{r['Beta']:.3e} +/- {r['Beta_std']:.2e}"
    print(
        f"{r['rank']:<5} {r['M_g']:<13.4e} {r['a_star']:<9.4f} {beta_str:<24} "
        f"{r['pct_err']:+8.2f}%  {r['req_fPBH']:<11.4f} {r['req_eps_fPBH']:.4e}"
    )

if valid_ranked:
    best = valid_ranked[0]
    print(
        f"\nBest fit: M = {best['M_g']:.5e} g, a* = {best['a_star']:.4f}, "
        f"Beta = {best['Beta']:.5e} +/- {best['Beta_std']:.2e} "
        f"(f_PBH = {best['req_fPBH']:.4f}, eps_CP*f_PBH = {best['req_eps_fPBH']:.4e})"
    )

dm_viable = [r for r in valid_ranked if r["req_fPBH"] <= 1.0]
if dm_viable:
    min_m_row = min(dm_viable, key=lambda r: r["M_g"])
    min_f_row = min(dm_viable, key=lambda r: r["req_fPBH"])
    print(
        f"Dark-matter viable (f_PBH <= 1): {len(dm_viable)}/{len(valid_ranked)} combos -- "
        f"Min viable mass = {min_m_row['M_g']:.3e} g (a* = {min_m_row['a_star']:.2f}) -- "
        f"Lowest required f_PBH = {min_f_row['req_fPBH']:.4f} at M = {min_f_row['M_g']:.3e} g"
    )
else:
    print("Dark-matter viable (f_PBH <= 1): None in this grid (all points require f_PBH > 1).")

print(f"Saved full asymmetry table ({len(csv_rows)} rows) to:\n  {csv_path}\n")
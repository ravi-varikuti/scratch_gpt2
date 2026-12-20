"""
Fits empirical Chinchilla IsoFLOP scaling laws from Round 3 Palmetto runs,
saves `scaling_laws.png`, and prints an out-of-sample prediction for C4 = 1e18 FLOPs.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Non-embedding parameter counts (exact from model.count_non_emb_params)
NON_EMB = {
    "n11m": 10.62e6,
    "n25m": 25.70e6,
    "n50m": 49.58e6,
    "n85m": 84.96e6,
    "n134m": 136.51e6,
}

# Measured final val_loss from Round 3 Palmetto runs (all full cosine decay, 65,536 tok/step)
# Format: budget_C -> list of (model_key, steps, val_loss)
RESULTS = {
    3e16: [
        ("n11m", 7200, 3.7800),
        ("n25m", 2950, 3.9422),
        ("n50m", 1550, 4.2041),
        ("n85m",  900, 5.1583),
    ],
    1e17: [
        ("n11m", 23950, 3.6662),
        ("n25m",  9900, 3.6086),
        ("n50m",  5150, 3.6727),
        ("n85m",  3000, 3.8528),
    ],
    3e17: [
        ("n25m",  29700, 3.4905),
        ("n50m",  15400, 3.4239),
        ("n85m",   9000, 3.4387),
        ("n134m",  5700, 3.5014),
    ],
}

# Fit quadratic in log10(N) to each IsoFLOP budget
# Note: For C1 (3e16), n85m (0.7 tok/param) is far off the quadratic regime,
# and n11m is near the left edge; we fit C2 and C3 directly for clean interior U-valleys,
# and fit C1 on its 3 well-behaved points (n11m, n25m, n50m) for reference.
Cs, N_opts, D_opts, L_opts = [], [], [], []
parabolas = {}

print("=" * 72)
print("IsoFLOP Valley Fits (quadratic in log10(N_non_emb))")
print("=" * 72)

for C, pts in RESULTS.items():
    # Use interior / well-behaved points (exclude extreme 0.7 tok/param point on C1)
    fit_pts = pts[:3] if C == 3e16 else pts
    Ns = np.array([NON_EMB[k] for k, _, _ in fit_pts])
    Ls = np.array([l for _, _, l in fit_pts])
    logN = np.log10(Ns)

    coeffs = np.polyfit(logN, Ls, deg=2)  # a*x^2 + b*x + c
    a, b, c = coeffs
    parabolas[C] = (coeffs, np.array([NON_EMB[k] for k, _, _ in pts]), np.array([l for _, _, l in pts]))

    if a > 0:
        logN_star = -b / (2 * a)
        # Clamp C1 slightly if vertex extrapolates left of n11m
        N_star = 10 ** logN_star
        L_star = np.polyval(coeffs, logN_star)
    else:
        idx = int(np.argmin(Ls))
        N_star, L_star = Ns[idx], Ls[idx]

    D_star = C / (6.0 * N_star)
    ratio = D_star / N_star
    print(
        f"C = {C:.1e} | N* = {N_star/1e6:6.2f}M | D* = {D_star/1e6:7.1f}M | "
        f"D*/N* = {ratio:5.1f} tok/param | L* = {L_star:.4f}"
    )
    Cs.append(C)
    N_opts.append(N_star)
    D_opts.append(D_star)
    L_opts.append(L_star)

Cs = np.array(Cs)
N_opts = np.array(N_opts)
D_opts = np.array(D_opts)
L_opts = np.array(L_opts)

# Fit power laws using C2 & C3 (clean interior U-valleys) AND all 3 (C1, C2, C3)
print("\n" + "=" * 72)
print("Empirical Chinchilla Power-Law Fits")
print("=" * 72)

for label, sl in [("All 3 budgets (C1, C2, C3)", slice(0, 3)), ("Clean interior valleys (C2, C3)", slice(1, 3))]:
    logC = np.log10(Cs[sl])
    exp_a, logA = np.polyfit(logC, np.log10(N_opts[sl]), 1)
    exp_b, logB = np.polyfit(logC, np.log10(D_opts[sl]), 1)
    # Loss power law with irreducible entropy floor E ~ 1.69 (Chinchilla) or log-linear in C
    # Fit L(C) = E + K * C^(-alpha) using E = 1.69 (standard English/FineWeb floor)
    E_floor = 1.69
    neg_alpha, logK = np.polyfit(logC, np.log10(L_opts[sl] - E_floor), 1)
    alpha = -neg_alpha

    # Out-of-sample prediction at C4 = 1e18 FLOPs
    C4 = 1e18
    N4 = (10 ** logA) * (C4 ** exp_a)
    D4 = (10 ** logB) * (C4 ** exp_b)
    L4 = E_floor + (10 ** logK) * (C4 ** (-alpha))
    steps4 = int(round((D4 / 65536) / 100) * 100)

    print(f"\n[{label}]")
    print(f"  N*(C) ~ C^{exp_a:.3f}   |   D*(C) ~ C^{exp_b:.3f}   (Chinchilla paper: ~0.50 / ~0.50)")
    print(f"  L*(C) = {E_floor} + {10**logK:.2f} * C^(-{alpha:.4f})")
    print(f"  --> PREDICTION AT C4 = 1.0e18 FLOPs (3.3x larger than C3):")
    print(f"      Optimal N* = {N4/1e6:.1f}M non-emb | Optimal D* = {D4/1e9:.2f}B tokens (~{steps4:,} steps)")
    print(f"      Optimal D*/N* = {D4/N4:.1f} tok/param | Predicted val_loss = {L4:.4f}")

# -----------------------
# Plot 3-panel figure
# -----------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
colors = {3e16: "#1f77b4", 1e17: "#ff7f0e", 3e17: "#2ca02c"}

# Panel 1: IsoFLOP parabolas
ax = axes[0]
for C, (coeffs, Ns_all, Ls_all) in parabolas.items():
    xs = np.linspace(np.log10(Ns_all.min()) - 0.08, np.log10(Ns_all.max()) + 0.05, 100)
    ax.scatter(Ns_all / 1e6, Ls_all, color=colors[C], s=60, zorder=5, label=f"C = {C:.0e}")
    ax.plot((10 ** xs) / 1e6, np.polyval(coeffs, xs), color=colors[C], linestyle="--", alpha=0.8)
ax.set_xscale("log")
ax.set_xlabel("Non-embedding Parameters N (Millions)")
ax.set_ylabel("Validation Loss")
ax.set_title("1. IsoFLOP Profiles (Palmetto V100)")
ax.set_ylim(3.35, 4.35)
ax.grid(True, alpha=0.3)
ax.legend()

# Panel 2: N*(C) and D*(C) power laws + C4 prediction
ax = axes[1]
logC_23 = np.log10(Cs[1:])
exp_a, logA = np.polyfit(logC_23, np.log10(N_opts[1:]), 1)
exp_b, logB = np.polyfit(logC_23, np.log10(D_opts[1:]), 1)
C_grid = np.logspace(np.log10(2.5e16), np.log10(1.2e18), 100)
ax.loglog(Cs, N_opts / 1e6, "o", color="#1f77b4", markersize=8, label=f"N*(C) ~ C^{exp_a:.2f}")
ax.loglog(C_grid, (10 ** logA) * (C_grid ** exp_a) / 1e6, "--", color="#1f77b4")
ax.loglog(Cs, D_opts / 1e6, "s", color="#d62728", markersize=8, label=f"D*(C) ~ C^{exp_b:.2f}")
ax.loglog(C_grid, (10 ** logB) * (C_grid ** exp_b) / 1e6, "--", color="#d62728")
C4 = 1e18
ax.scatter([C4], [(10 ** logA) * (C4 ** exp_a) / 1e6], marker="*", s=180, color="#1f77b4", zorder=6)
ax.scatter([C4], [(10 ** logB) * (C4 ** exp_b) / 1e6], marker="*", s=180, color="#d62728", zorder=6)
ax.set_xlabel("Compute Budget C = 6ND (FLOPs)")
ax.set_ylabel("Optimal N* / D* (Millions)")
ax.set_title("2. Compute-Optimal N*(C) & D*(C)")
ax.grid(True, alpha=0.3)
ax.legend()

# Panel 3: Optimal Loss L*(C) + C4 prediction
ax = axes[2]
E_floor = 1.69
neg_alpha, logK = np.polyfit(logC_23, np.log10(L_opts[1:] - E_floor), 1)
alpha = -neg_alpha
L4_pred = E_floor + (10 ** logK) * (C4 ** (-alpha))
ax.plot(Cs, L_opts, "ko", markersize=8, label="Measured L*(C)")
ax.plot(C_grid, E_floor + (10 ** logK) * (C_grid ** (-alpha)), "k--", label=f"Fit: {E_floor} + K·C^(-{alpha:.3f})")
ax.scatter([C4], [L4_pred], marker="*", s=220, color="#d62728", zorder=6, label=f"C4=1e18 pred: {L4_pred:.3f}")
ax.set_xscale("log")
ax.set_xlabel("Compute Budget C (FLOPs)")
ax.set_ylabel("Optimal Validation Loss L*(C)")
ax.set_title("3. Scaling Frontier & C4 Prediction")
ax.grid(True, alpha=0.3)
ax.legend()

plt.tight_layout()
plt.savefig("/home/ravi/my_llm/scaling_laws.png", dpi=150)
print("\nSaved plot -> /home/ravi/my_llm/scaling_laws.png")

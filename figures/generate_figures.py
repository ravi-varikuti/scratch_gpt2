"""
Generate cohesive, publication-grade figures for all 5 empirical rounds + systems benchmarks.
Palette: modern Okabe-Ito / DeepMind-inspired (crisp cobalt, vermilion, emerald, navy, slate).

Outputs (saved in figures/):
  - fig1_ablations_r1.png       : Round 1 optimization & GPT-2 -> Mini-Llama ladder
  - fig2_mup_transfer.png       : Round 2 SP vs. muP zero-shot LR transfer (d256 -> d1024)
  - fig3_chinchilla_scaling.png : Round 3 IsoFLOP valleys + verified C4=1e18 prediction (0.05% error)
  - fig4_batch_and_gqa_wsd.png  : Round 4 Critical Batch Size cliff + Round 5 GQA & WSD comparison
"""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

OUT = Path(__file__).resolve().parent

# Cohesive modern scientific palette (colorblind-safe, crisp on light & dark GitHub themes)
NAVY      = "#0F172A"   # primary ink
SLATE     = "#475569"   # secondary text / axes
GRID      = "#E2E8F0"   # subtle gridlines
COBALT    = "#2563EB"   # primary accent (modern arch / medium scale / A100)
SKY       = "#0284C7"   # secondary blue
VERMILION = "#EA580C"   # warm highlight (optimization / prediction / SP shift)
EMERALD   = "#059669"   # winner / verified / optimal zone
VIOLET    = "#7C3AED"   # large scale (C3 / d1024)
MUTED     = "#94A3B8"   # baseline / neutral

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": NAVY,
    "text.color": NAVY,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "axes.axisbelow": True,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 220,
    "savefig.facecolor": "white",
})


# =============================================================================
# Figure 1: Round 1 Optimization & GPT-2 -> Mini-Llama Ablation Ladder
# =============================================================================
def make_fig1():
    baseline = 3.7009
    items = [
        ("Mini-Llama + LR 1e-3 (b6)",  3.4880, "winner"),
        ("LR 2e-3 (GPT-2)",            3.5391, "optim"),
        ("LR 1e-3 (GPT-2)",            3.5628, "optim"),
        ("Mini-Llama @ 3e-4 (b5)",     3.5814, "arch"),
        ("LR 6e-4 (GPT-2)",            3.6028, "optim"),
        ("+ RoPE only (b2)",           3.6108, "arch"),
        ("AdamW beta2=0.999 (a3)",     3.6372, "optim"),
        ("+ QK-Norm only (b4)",        3.6438, "arch"),
        ("+ SwiGLU iso-param (b3)",    3.6780, "arch"),
        ("No residual init (a4)",      3.7008, "neutral"),
        ("+ RMSNorm only (b1)",        3.7029, "arch"),
        ("No warmup (a3)",             3.7056, "optim"),
        ("Weight decay = 0 (a2)",      3.7099, "optim"),
    ]
    items = list(reversed(items))
    labels = [x[0] for x in items]
    deltas = [x[1] - baseline for x in items]
    losses = [x[1] for x in items]
    cmap = {"winner": EMERALD, "arch": COBALT, "optim": VERMILION, "neutral": MUTED}
    colors = [cmap[x[2]] for x in items]

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    y = np.arange(len(labels))
    bars = ax.barh(y, deltas, height=0.64, color=colors, edgecolor="none", zorder=3)
    ax.axvline(0.0, color=NAVY, lw=1.0, zorder=4)
    ax.grid(axis="x", linestyle="-", alpha=0.8)

    for idx, (d, loss) in enumerate(zip(deltas, losses)):
        if d <= 0:
            ax.text(d - 0.004, idx, f"{d:+.3f}  ({loss:.3f})", va="center", ha="right",
                    fontsize=8.2, fontweight="bold" if idx == len(labels) - 1 else "normal", color=NAVY)
        else:
            ax.text(d + 0.003, idx, f"{d:+.3f}  ({loss:.3f})", va="center", ha="left", fontsize=8.2, color=SLATE)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlim(-0.275, 0.065)
    ax.set_xlabel(r"Validation Loss Change $\Delta$ vs. Vanilla GPT-2 Baseline (3.7009, lower is better)")
    ax.set_title("Round 1: Optimization & Architecture Ablations (51M params, 1B tokens)", pad=12, loc="left")

    # Legend
    handles = [
        mpl.patches.Patch(color=EMERALD, label="Combined Winner (-0.213 nats)"),
        mpl.patches.Patch(color=COBALT, label="Architecture (GPT-2 -> Llama)"),
        mpl.patches.Patch(color=VERMILION, label="Optimization & Stability"),
    ]
    ax.legend(handles=handles, frameon=False, loc="lower left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_ablations_r1.png")
    plt.close(fig)


# =============================================================================
# Figure 2: Round 2 SP vs. muP Zero-Shot LR Transfer
# =============================================================================
def make_fig2():
    lrs = np.array([5e-4, 1e-3, 2e-3, 4e-3])
    sp = {
        "d256 (1x)":  [4.4542, 4.2541, 4.1737, 4.1516],
        "d512 (2x)":  [4.1189, 3.9993, 3.9795, 4.0310],
        "d1024 (4x)": [3.8288, 3.8045, 3.8332, 3.8751],
    }
    mup = {
        "d256 (m=1)":  [4.8219, 4.5128, 4.2956, 4.1886],
        "d512 (m=2)":  [4.6782, 4.3344, 4.1075, 4.0110],
        "d1024 (m=4)": [4.5214, 4.1277, 3.9139, 3.8393],
    }
    w_colors = [SKY, COBALT, VIOLET]
    markers = ["o", "s", "^"]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.2), sharey=True)

    # Panel A: SP
    ax = axes[0]
    for (label, vals), col, mk in zip(sp.items(), w_colors, markers):
        vals = np.array(vals)
        ax.plot(lrs, vals, f"-{mk}", color=col, lw=2.0, ms=6.5, label=label)
        bi = int(np.argmin(vals))
        ax.plot(lrs[bi], vals[bi], "*", color=VERMILION, ms=13, mec="white", mew=0.8, zorder=6)
    ax.annotate("Optimal LR shifts\nleft by 1 / width", xy=(1e-3, 3.79), xytext=(1.6e-3, 3.69),
                arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.4),
                fontsize=8.5, fontweight="bold", color=VERMILION, ha="center")
    ax.set_xscale("log")
    ax.set_xticks(lrs)
    ax.set_xticklabels(["5e-4", "1e-3", "2e-3", "4e-3"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(3.64, 4.92)
    ax.set_xlabel("Base Learning Rate")
    ax.set_ylabel("Validation Loss @ 2,750 steps")
    ax.set_title("a. Standard Parameterization (SP): LR Drifts Left", loc="left")
    ax.grid(True, alpha=0.8)
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)

    # Panel B: muP
    ax = axes[1]
    ax.axvspan(3.4e-3, 4.6e-3, color=EMERALD, alpha=0.12, zorder=0)
    for (label, vals), col, mk in zip(mup.items(), w_colors, markers):
        vals = np.array(vals)
        ax.plot(lrs, vals, f"-{mk}", color=col, lw=2.0, ms=6.5, label=label)
        bi = int(np.argmin(vals))
        ax.plot(lrs[bi], vals[bi], "*", color=EMERALD, ms=13, mec="white", mew=0.8, zorder=6)
    ax.text(3.75e-3, 3.70, "Aligned at\n4e-3 across 4x width", fontsize=8.5, fontweight="bold",
            color=EMERALD, ha="right", va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(lrs)
    ax.set_xticklabels(["5e-4", "1e-3", "2e-3", "4e-3"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Base Learning Rate")
    ax.set_title(r"b. $\mu$P: Zero-Shot LR Alignment Across Widths", loc="left")
    ax.grid(True, alpha=0.8)
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(OUT / "fig2_mup_transfer.png")
    plt.close(fig)


# =============================================================================
# Figure 3: Round 3 Chinchilla IsoFLOPs + Verified C4=1e18 Out-of-Sample Check
# =============================================================================
def make_fig3():
    non_emb = {"n11m": 10.62e6, "n25m": 25.70e6, "n50m": 49.58e6, "n85m": 84.96e6, "n134m": 136.51e6}
    runs = {
        3e16: [("n11m", 3.7800), ("n25m", 3.9422), ("n50m", 4.2041), ("n85m", 5.1583)],
        1e17: [("n11m", 3.6662), ("n25m", 3.6086), ("n50m", 3.6727), ("n85m", 3.8528)],
        3e17: [("n25m", 3.4905), ("n50m", 3.4239), ("n85m", 3.4387), ("n134m", 3.5014)],
    }
    # Verified out-of-sample runs at C4 = 1e18
    c4_measured = [("n85m", 3.2681), ("n134m", 3.2727)]

    C_arr = np.array([3e16, 1e17, 3e17])
    c_colors = [SKY, COBALT, VIOLET]
    c_labels = [r"$3\times10^{16}$", r"$10^{17}$", r"$3\times10^{17}$"]
    markers = ["o", "s", "^"]
    C4 = 1e18
    E_floor = 1.69

    fig = plt.figure(figsize=(11.2, 4.6))
    ax1 = fig.add_axes([0.07, 0.14, 0.37, 0.76])
    ax2 = fig.add_axes([0.52, 0.57, 0.45, 0.33])
    ax3 = fig.add_axes([0.52, 0.14, 0.45, 0.33])

    opts = []
    for i, (C, col, lbl, mk) in enumerate(zip(C_arr, c_colors, c_labels, markers)):
        pts = runs[C]
        fit_pts = pts[:3] if i == 0 else pts
        Ns = np.array([non_emb[k] / 1e6 for k, _ in fit_pts])
        Ls = np.array([l for _, l in fit_pts])
        poly = np.poly1d(np.polyfit(np.log10(Ns), Ls, 2))
        x0 = -poly[1] / (2 * poly[2])
        n0, l0 = 10 ** x0, float(poly(x0))
        d0 = C / (6.0 * n0 * 1e6) / 1e6
        opts.append((n0, d0, l0))

        xg = np.geomspace(min(Ns.min(), n0) * 0.92, Ns.max() * 1.06, 150)
        ax1.plot(xg, poly(np.log10(xg)), "-", color=col, lw=1.8)
        ax1.plot(Ns, Ls, mk, color=col, ms=6.5, mec="white", mew=0.7, label=f"C = {lbl}", zorder=4)
        ax1.plot(n0, l0, "D", ms=6.2, mfc="white", mec=col, mew=1.5, zorder=5)
        dy = -15 if i < 2 else 11
        ax1.annotate(f"{n0:.1f}M", (n0, l0), xytext=(0, dy), textcoords="offset points",
                     ha="center", fontsize=8.2, fontweight="bold", color=col)

    # Also plot the two verified C4=1e18 runs on Panel 1!
    c4_ns = [non_emb[k] / 1e6 for k, _ in c4_measured]
    c4_ls = [l for _, l in c4_measured]
    ax1.plot(c4_ns, c4_ls, "*", color=EMERALD, ms=11, mec="white", mew=0.6,
             label=r"C = $10^{18}$ (verified)", zorder=6)
    ax1.annotate("3.2681", (c4_ns[0], c4_ls[0]), xytext=(-4, -14), textcoords="offset points",
                 ha="center", fontsize=8.0, fontweight="bold", color=EMERALD)
    ax1.annotate("3.2727", (c4_ns[1], c4_ls[1]), xytext=(0, -14), textcoords="offset points",
                 ha="center", fontsize=8.0, fontweight="bold", color=EMERALD)

    ax1.set_xscale("log")
    ax1.set_xlim(6.5, 175)
    ax1.set_ylim(3.16, 4.30)
    ax1.set_xticks([10, 20, 40, 80, 150])
    ax1.set_xticklabels(["10", "20", "40", "80", "150"])
    ax1.xaxis.set_minor_locator(NullLocator())
    ax1.set_xlabel("Non-embedding Parameters N (Millions)")
    ax1.set_ylabel("Validation Loss (nats/token)")
    ax1.set_title("a. IsoFLOP Profiles (C1–C3 + Verified C4)", loc="left")
    ax1.grid(True, alpha=0.8)
    ax1.legend(frameon=False, loc="upper left", fontsize=8.2)

    N_opt, D_opt, L_opt = np.array(opts).T

    # Panel B: N*(C) & D*(C)
    for ax in (ax2, ax3):
        ax.set_xscale("log")
        ax.set_xlim(2.3e16, 1.35e18)
        ax.axvspan(3e17, C4, color="#F1F5F9", zorder=0)
        ax.set_xticks([3e16, 1e17, 3e17, C4])
        ax.set_xticklabels([r"$3\times10^{16}$", r"$10^{17}$", r"$3\times10^{17}$", r"$10^{18}$"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.grid(True, alpha=0.8)

    pN, kN = np.polyfit(np.log10(C_arr), np.log10(N_opt), 1)
    pD, kD = np.polyfit(np.log10(C_arr), np.log10(D_opt), 1)
    cg_fit = np.geomspace(C_arr[0], C_arr[-1], 80)
    cg_ext = np.geomspace(C_arr[-1], C4, 80)

    ax2.plot(cg_fit, (10 ** kD) * (cg_fit ** pD), "-", color=COBALT, lw=2.0)
    ax2.plot(cg_ext, (10 ** kD) * (cg_ext ** pD), "--", color=COBALT, lw=1.8)
    ax2.plot(C_arr, D_opt, "s", color=COBALT, ms=6, mec="white", mew=0.6)
    ax2.plot(cg_fit, (10 ** kN) * (cg_fit ** pN), "-", color=VERMILION, lw=2.0)
    ax2.plot(cg_ext, (10 ** kN) * (cg_ext ** pN), "--", color=VERMILION, lw=1.8)
    ax2.plot(C_arr, N_opt, "o", color=VERMILION, ms=6, mec="white", mew=0.6)
    ax2.set_yscale("log")
    ax2.set_ylim(5, 2200)
    ax2.set_yticks([10, 100, 1000])
    ax2.set_yticklabels(["10M", "100M", "1B"])
    ax2.yaxis.set_minor_locator(NullLocator())
    ax2.set_ylabel("Optimal N* / D*")
    ax2.set_title("b. Compute-Optimal Frontier", loc="left")
    ax2.text(3.2e16, 1100, rf"$D^* \propto C^{{{pD:.2f}}}$", color=COBALT, fontsize=9, fontweight="bold")
    ax2.text(3.2e16, 38, rf"$N^* \propto C^{{{pN:.2f}}}$", color=VERMILION, fontsize=9, fontweight="bold")

    # Panel C: Loss Power Law + Verified C4 Hit!
    neg_a, logK = np.polyfit(np.log10(C_arr), np.log10(L_opt - E_floor), 1)
    pred_L = lambda x: E_floor + (10 ** logK) * (x ** neg_a)
    L4_pred = float(pred_L(C4))

    ax3.plot(cg_fit, pred_L(cg_fit), "-", color=NAVY, lw=2.0)
    ax3.plot(cg_ext, pred_L(cg_ext), "--", color=NAVY, lw=1.8)
    ax3.plot(C_arr, L_opt, "D", color=NAVY, ms=6, mec="white", mew=0.6, label="Fitted C1–C3")
    ax3.plot(C4, L4_pred, "o", mfc="none", mec=VERMILION, mew=2.0, ms=9.5, label=f"Predicted C4: {L4_pred:.4f}", zorder=5)
    ax3.plot(C4, 3.2681, "*", color=EMERALD, ms=12, mec="white", mew=0.5, label="Measured C4: 3.2681 (0.05% err!)", zorder=6)
    ax3.set_ylim(3.18, 3.88)
    ax3.set_yticks([3.2, 3.4, 3.6, 3.8])
    ax3.set_xlabel("Training Compute C = 6ND (FLOPs)")
    ax3.set_ylabel("Val Loss (nats)")
    ax3.set_title("c. Out-of-Sample Loss Prediction vs. Measured C4", loc="left")
    ax3.legend(frameon=False, loc="upper right", fontsize=8.0)

    fig.savefig(OUT / "fig3_chinchilla_scaling.png")
    plt.close(fig)


# =============================================================================
# Figure 4: Round 4 Critical Batch Size + Round 5 GQA & WSD Tradeoffs
# =============================================================================
def make_fig4():
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))

    # Panel A: Critical Batch Size
    ax = axes[0]
    bs_k = np.array([32, 64, 128, 256, 512])
    best_loss = np.array([3.6652, 3.5985, 3.6102, 3.7529, 3.9731])
    ax.axvspan(52, 148, color=EMERALD, alpha=0.12, zorder=0)
    ax.plot(bs_k, best_loss, "-o", color=COBALT, lw=2.2, ms=7, mec="white", mew=0.7, zorder=4)
    ax.plot(64, 3.5985, "*", color=EMERALD, ms=14, mec="white", mew=0.7, zorder=6)
    for b, l in zip(bs_k, best_loss):
        if b == 256:
            ax.annotate(f"{l:.3f}", (b, l), xytext=(22, -4), textcoords="offset points", ha="center", fontsize=8.2, color=NAVY)
        else:
            ax.annotate(f"{l:.3f}", (b, l), xytext=(0, 10), textcoords="offset points",
                        ha="center", fontsize=8.2, fontweight="bold" if b == 64 else "normal",
                        color=EMERALD if b == 64 else NAVY)
    ax.annotate("Past B_crit:\nsharp cliff", xy=(245, 3.758), xytext=(175, 3.92),
                arrowprops=dict(arrowstyle="->", color=VERMILION, lw=1.4),
                fontsize=8.5, fontweight="bold", color=VERMILION, ha="center")
    ax.text(90, 3.545, "Optimal zone\n(64k–128k)", fontsize=8.2, fontweight="bold", color=EMERALD, ha="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks(bs_k)
    ax.set_xticklabels(["32k", "64k", "128k", "256k", "512k"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_ylim(3.52, 4.06)
    ax.set_xlabel("Global Batch Size (tokens / step)")
    ax.set_ylabel("Validation Loss @ 655M tokens")
    ax.set_title("a. Critical Batch Size (51M Mini-Llama, A100 BF16)", loc="left")
    ax.grid(True, alpha=0.8)

    # Panel B: Round 5 GQA & WSD Practical Tradeoffs (655M tokens)
    ax = axes[1]
    runs = [
        "GQA (kv=2) + WSD\n4x smaller KV",
        "MQA (kv=1) + Cosine\n8x smaller KV",
        "GQA (kv=2) + Cosine\n4x smaller KV",
        "MHA (kv=8) + WSD\nhorizon-free LR",
        "MHA (kv=8) + Cosine\n(anchor)",
    ]
    losses = [3.6529, 3.6466, 3.6336, 3.6294, 3.5985]
    deltas = ["+0.054", "+0.048", "+0.035", "+0.031", "anchor"]
    bar_cols = [VIOLET, VERMILION, COBALT, SKY, EMERALD]

    y = np.arange(len(runs))
    ax.barh(y, losses, height=0.56, color=bar_cols, zorder=3)
    for idx, (v, d) in enumerate(zip(losses, deltas)):
        ax.text(v + 0.004, idx, f"{v:.4f}  ({d})", va="center", ha="left",
                fontsize=8.2, fontweight="bold" if idx == 4 else "normal", color=NAVY)
    ax.set_yticks(y)
    ax.set_yticklabels(runs)
    ax.set_xlim(3.50, 3.74)
    ax.set_xlabel("Validation Loss @ 655M tokens (lower is better)")
    ax.set_title("b. Round 5: GQA & WSD Practical Tradeoffs", loc="left")
    ax.grid(axis="x", alpha=0.8)

    fig.tight_layout()
    fig.savefig(OUT / "fig4_batch_and_gqa_wsd.png")
    plt.close(fig)


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("Generated all 4 figures in", OUT)

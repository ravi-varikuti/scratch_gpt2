"""Render the paper figure using the measurements in ../fit_scaling_law.py."""
import ast
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator

OUT = Path(__file__).resolve().parent
# Read only literal data assignments, avoiding the original plotting side effects.
tree = ast.parse((OUT.parent / "fit_scaling_law.py").read_text())
data = {s.targets[0].id: ast.literal_eval(s.value) for s in tree.body
        if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name)
        and s.targets[0].id in ("NON_EMB", "RESULTS")}
counts, runs = data["NON_EMB"], data["RESULTS"]
C = np.array(sorted(runs))
forecast = 1e18
floor = 1.69
ink, gray, grid = "#151515", "#393939", "#DEDEDE"
mint, blue, purple = "#3EB4AD", "#395D9C", "#382A54"
coral, teal = "#FF6347", "#008080"
colors = [mint, blue, purple]
label_colors = [teal, blue, purple]
markers = ["o", "s", "^"]
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.5, "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "path",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6,
    "axes.edgecolor": gray, "axes.labelcolor": ink, "text.color": ink,
    "xtick.color": gray, "ytick.color": gray, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "xtick.major.size": 2.4, "ytick.major.size": 2.4, "xtick.major.width": .6,
    "ytick.major.width": .6, "axes.axisbelow": True, "lines.linewidth": 1.35,
})
fig = plt.figure(figsize=(7.2, 4.55))
a = fig.add_axes([.085, .128, .408, .777])
b = fig.add_axes([.607, .593, .376, .312])
c = fig.add_axes([.607, .128, .376, .312])
for ax, title in zip([a,b,c], ["a   IsoFLOP profiles", "b   Compute-optimal allocation",
                               "c   Optimal validation loss"]):
    ax.set_title(title, loc="left", fontsize=9, weight="bold", pad=8)
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.grid(axis="both", color=grid, lw=.5)
a.set(xlim=(6.7, 165), ylim=(3.36,4.32), xlabel="Non-embedding parameters (millions)",
      ylabel="Validation loss (nats per token)")
a.set_xticks([10,20,40,80,150], ["10","20","40","80","150"])
a.set_yticks(np.arange(3.4,4.31,.1))
opt = []
labels = [r"$3\times10^{16}$", r"$10^{17}$", r"$3\times10^{17}$"]
for i, (budget, color, marker) in enumerate(zip(C,colors,markers)):
    n, loss = np.array([(counts[k]/1e6, l) for k, _, l in runs[budget]]).T
    keep = np.arange(len(n)) < (3 if i == 0 else len(n))
    poly = np.poly1d(np.polyfit(np.log10(n[keep]),loss[keep],2))
    x0 = -poly[1]/(2*poly[2])
    n0, l0 = 10**x0, poly(x0)
    opt.append((n0, budget/(6*n0*1e12), l0))
    def profile(start, stop, style):
        x = np.geomspace(start,stop,150)
        a.plot(x,poly(np.log10(x)),style,color=color)
    profile(n.min(),n[keep].max(),"-")
    if n0 < n.min():
        profile(n0,n.min(),"--")
    a.plot(n[keep],loss[keep],marker,ms=5.5,mec="white",mew=.65,color=color,
           label=labels[i],zorder=4)
    a.plot(n0,l0,"D",ms=5.2,mfc="white",mec=color,mew=1.15,zorder=5)
    a.annotate(f"{n0:.1f}M",(n0,l0),xytext=[(0,-14),(0,-14),(0,10)][i],
               textcoords="offset points",ha="center",color=label_colors[i],weight="bold",fontsize=7)
    if i == 0:
        a.annotate("",(n[-1],4.315),(n[-1],4.228),
                   arrowprops=dict(arrowstyle="-|>",color=color,lw=1.05))
        a.text(n[-1],4.222,f"{loss[-1]:.4f}\n(excluded)",ha="center",va="top",
               fontsize=6.8,color=teal)
a.plot([],[],"D",ms=4.6,mfc="white",mec=ink,label="Fitted minimum")
a.legend(title="Budget (FLOPs)",frameon=False,loc="upper left",handlelength=1.1,
         labelspacing=.55,fontsize=7.2,title_fontsize=7.4,alignment="left")
N,D,L = np.array(opt).T
for ax in [b,c]:
    ax.set_xlim(2.45e16,1.25e18)
    ax.axvspan(C[-1],forecast,color="#F5F5F5",zorder=-2)
    ax.set_xticks([*C,forecast],labels+[r"$10^{18}$"])
b.set_yscale("log")
b.set_ylim(5,2100)
b.set_yticks([10,100,1000],["10","100","1,000"])
b.yaxis.set_minor_locator(NullLocator())
b.set_ylabel("Count (millions)")
b.plot([], [], "--*", color=gray, ms=6, lw=1, label="Extrapolation")
b.legend(loc="lower right", bbox_to_anchor=(1,.067), frameon=False, fontsize=6.8, handlelength=2.4)
c.set(ylim=(3.18,3.86),yticks=[3.2,3.4,3.6,3.8],ylabel="Loss (nats per token)",
      xlabel=r"Training compute $C$ (FLOPs)")
for ax, values, offset, color, symbol in [(b,D,0,teal,"D"),(b,N,0,coral,"N"),(c,L,floor,coral,"L")]:
    p,k = np.polyfit(np.log10(C),np.log10(values-offset),1)
    def predict(x):
        return offset + 10**k * x**p
    for start,stop,style in [(C[0],C[-1],"-"),(C[-1],forecast,"--")]:
        x = np.geomspace(start,stop,100)
        ax.plot(x,predict(x),style,color=color)
    ax.plot(C,values,"D",ms=4.5,mfc=ink,mec="white",mew=.5)
    y = predict(forecast)
    ax.plot(forecast,y,"*",color=ink,ms=8,mec="white",mew=.45)
    if ax == b:
        ax.text(3e16, 950 if symbol=="D" else 41,
                rf"${symbol}^* \propto C^{{{p:.3f}}}$",color=teal if symbol=="D" else "#BE3924",fontsize=8)
    else:
        ax.text(.96,.83,rf"$L^* = {floor} + {10**k:.2f}\,C^{{{p:.4f}}}$",
                ha="right",transform=ax.transAxes,fontsize=7.7)
        ax.annotate(f"{y:.3f}",(forecast,y),xytext=(0,14),textcoords="offset points",
                    ha="right",weight="bold",fontsize=7)
    print(symbol, p, y)
for ext in ("pdf","svg","png"):
    fig.savefig(OUT/f"scaling_laws_publication.{ext}",dpi=600,facecolor="white")

"""Figures for the first Paper-1 tests (run after the three example scripts)."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = ("#257de0", "#f47230", "#00b894", "#f2a600",
                                                       "#ee7fac", "#008a17", "#6a4ce2")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "savefig.dpi": 200})
COV = ["narrow", "full_V", "global"]
COV_LABEL = {"narrow": "narrow window\n1.5–2.5 V, 300 K, 1 d\n(10 points)",
             "full_V": "full bias\n0.5–4 V, 300 K, 1 d\n(40 points)",
             "global": "global\n4 T × 3 d\n(480 points)"}


def fig_evidence():
    tab = pd.read_csv("table8_bayes.csv")
    ps = pd.read_csv("prior_sensitivity.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.5), gridspec_kw={"width_ratios": [1, 1.25]})
    x = np.arange(3)
    for prior, col, mk, lab in (("sanity", BLUE, "o", "physical priors (ε$_r$ 1–30)"),
                                ("bounds", ORANGE, "s", "wide priors (ε$_r$ 0.3–100)")):
        s = ps[ps.prior == prior].set_index("coverage").loc[COV]
        a.plot(x, s.lnB_PF_vs_Schottky, color=col, lw=2, marker=mk, ms=7, mec="white", mew=1.5, label=lab)
    for yv in (1, 3, 5):
        a.axhline(yv, color=INK2, lw=0.8, ls=(0, (3, 3)))
    for yv, txt in ((1.25, "positive (1–3)"), (8, "very strong (>5)")):
        a.text(2.55, yv, txt, va="bottom", ha="right", fontsize=7, color=INK2)
    a.set_yscale("symlog", linthresh=1)
    a.set_ylim(-0.3, 3000)
    a.set_xticks(x, [COV_LABEL[c] for c in COV], fontsize=7)
    a.set_ylabel("ln B (Poole–Frenkel vs Schottky)")
    a.set_title("(a) Truth vs its closest impostor", loc="left", fontsize=9, color=INK, pad=18)
    a.legend(loc="upper left", fontsize=7)

    keys = ["schottky", "sclc_exp", "polaron", "nn_hopping", "vrh", "sclc_trap", "gdm", "glazman_matveev"]
    names = ["Schottky", "SCLC (exp. traps)", "polaron", "NN hopping", "VRH", "SCLC (trap level)",
             "Gaussian disorder", "Glazman–Matveev"]
    cols = {"narrow": YELLOW, "full_V": AQUA, "global": VIOLET}
    y = np.arange(len(keys))
    for j, c in enumerate(COV):
        t = tab[tab.coverage == c].set_index("key")
        lnb = -t.loc[keys, "lnB_vs_best"].to_numpy()
        b.scatter(lnb, y + (j - 1) * 0.22, s=36, color=cols[c], edgecolor="white", lw=1.2, zorder=3,
                  label=c.replace("_", " "))
    for xv in (1, 3, 5):
        b.axvline(xv, color=INK2, lw=0.8, ls=(0, (3, 3)))
    b.set_xscale("symlog", linthresh=1)
    b.set_xlim(0, 4000)
    b.set_yticks(y, names, fontsize=7.5)
    b.invert_yaxis()
    b.set_xlabel("ln B, Poole–Frenkel (true) vs each alternative")
    b.set_title("(b) Every alternative, physical priors", loc="left", fontsize=9, color=INK, pad=18)
    leg = b.legend(fontsize=7, loc="lower left", ncol=3, bbox_to_anchor=(-0.02, 0.995),
                   columnspacing=1.0, handletextpad=0.2, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig("fig_evidence_vs_coverage.png"); fig.savefig("fig_evidence_vs_coverage.pdf")


def fig_coherent():
    if not os.path.exists("coherent_posteriors.npz"):
        return
    z = np.load("coherent_posteriors.npz")
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0))
    for ax, key, col, lab in ((axes[0], "one_d", ORANGE, "(a) one thickness (2.0 nm), 4 T"),
                              (axes[1], "all_d", BLUE, "(b) three thicknesses, 4 T")):
        s = z[key]
        ax.scatter(s[:, 0], s[:, 1], s=4, color=col, alpha=0.35, lw=0, rasterized=True)
        ax.scatter([1.0], [0.4], marker="*", s=150, color=INK, edgecolor="white", lw=1, zorder=4)
        ax.annotate("truth", (1.0, 0.4), xytext=(8, -12), textcoords="offset points", fontsize=7, color=INK)
        q = np.quantile(s, [0.16, 0.5, 0.84], axis=0)
        txt = (f"Φ = {q[1,0]:.3f} ± {(q[2,0]-q[0,0])/2:.3f} eV\n"
               f"m* = {q[1,1]:.4f} ± {(q[2,1]-q[0,1])/2:.4f} mₑ\n"
               f"corr = {np.corrcoef(s[:,0], s[:,1])[0,1]:.2f}")
        ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", fontsize=7, color=INK2, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5), zorder=5)
        ax.set_xlabel("barrier height Φ (eV)")
        ax.set_title(lab, loc="left", fontsize=9, color=INK)
    axes[0].set_ylabel("tunnelling mass m* (mₑ)")
    fig.tight_layout()
    fig.savefig("fig_coherent_posterior.png"); fig.savefig("fig_coherent_posterior.pdf")


if __name__ == "__main__":
    fig_evidence()
    fig_coherent()

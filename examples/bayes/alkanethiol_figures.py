"""Figures for the two Wang-Lee-Reed devices (run after alkanethiol_bayes.py and c8_defect_bayes.py)."""
import numpy as np, pandas as pd, warnings
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from barista.bayes import BayesData, BayesModel
from barista.device import DeviceInfo
from barista.models import short_name
warnings.filterwarnings("ignore")
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "savefig.dpi": 200})

dev = DeviceInfo(fermi_energy_eV=5.5)
df = pd.read_csv("data/alkanethiol_wang_lee_reed.csv").rename(columns={"J (A/m2)": "I (A)"})
data = BayesData.from_frame(df, area_m2=1.0)
m = BayesModel("coherent", dev)
th = np.median(np.load("alkanethiol_posteriors_all.npz")["coherent"], axis=0)
pref = m.best_prefactor(th, data)
gnames = list(np.unique(df.group))

fig, ax = plt.subplots(2, 2, figsize=(8.4, 6.6))
# (a) C12 Arrhenius
a = ax[0, 0]
sel = np.isclose(data.d, 1.82e-9, rtol=1e-3, atol=0) & (data.group < 2)
Vs = [0.1, 0.3, 0.5, 0.7, 1.0]
cols = [ORANGE, YELLOW, AQUA, BLUE, VIOLET]
for V, c in zip(Vs, cols):
    k = sel & np.isclose(data.V, V)
    a.scatter(1000 / data.T[k], data.lnI[k] - np.log(1.0), s=12, color=c, edgecolor="white", lw=0.6, zorder=3)
    for gi in np.unique(data.group[k]):
        kk = k & (data.group == gi)
        Tg = np.linspace(data.T[kk].min(), data.T[kk].max(), 40)
        sub = BayesData(np.full(40, V), Tg, np.full(40, 1.82e-9), np.ones(40), np.zeros(40), np.full(40, gi))
        a.plot(1000 / Tg, m.predict_lnI(th, sub, log10_pref=pref), color=c, lw=1.4)
    a.text(12.75, data.lnI[k][np.argmin(data.T[k])], f"{V:.1f} V", fontsize=7, color=INK2, va="center")
a.axvline(1000 / 145, color=INK2, lw=0.8, ls=(0, (3, 3)))
a.text(1000 / 145 + 0.15, 13.25, "session\nboundary", fontsize=6.5, color=INK2, va="bottom")
a.set_xlim(3, 14.2)
a.set_xlabel("1000/T (1/K)"); a.set_ylabel("ln J  (J in A m⁻²)")
a.set_title("(a) C12, 80–300 K, with tunnelling fit", loc="left", fontsize=8.5, color=INK)

# (b) length dependence
b = ax[0, 1]
ls = df.group.values == "length_series"
for V, c in zip(Vs, cols):
    k = ls & np.isclose(df["V (V)"].values, V)
    b.scatter(df["d (nm)"].values[k] * 10, np.log(df["I (A)"].values[k]), s=16, color=c, edgecolor="white", lw=0.6, zorder=3, label=f"{V:.1f} V")
    L = np.linspace(1.3, 2.35, 30)
    gi = gnames.index("length_series")
    sub = BayesData(np.full(30, V), np.full(30, 300.0), L * 1e-9, np.ones(30), np.zeros(30), np.full(30, gi))
    b.plot(L * 10, m.predict_lnI(th, sub, log10_pref=pref), color=c, lw=1.4)
b.set_xlabel("molecular length (Å)"); b.set_ylabel("ln J  (J in A m⁻²)")
b.set_title("(b) C8, C12, C16, room temperature", loc="left", fontsize=8.5, color=INK)
b.legend(fontsize=6.5, loc="upper right", handletextpad=0.2)


def bars(axx, csv, title, truth_family):
    t = pd.read_csv(csv)
    t = t[np.isfinite(t.lnZ)].sort_values("lnZ")
    lnb = t.lnZ.values - t.lnZ.max()
    y = np.arange(len(t))
    colors = [BLUE if k == t.key.values[-1] else "#9fb7d6" for k in t.key]
    axx.barh(y, -lnb, color=colors, height=0.6)
    for yi, v in zip(y, -lnb):
        axx.text(max(v, 0) + 8, yi, "best" if v == 0 else f"{v:.0f}", va="center", fontsize=6.5, color=INK2)
    names = {"coherent": "coherent tunnelling", "glazman_matveev": "Glazman–Matveev", "tat": "trap-assisted tunn.",
             "nn_hopping": "NN hopping", "poole_frenkel": "Poole–Frenkel", "vrh": "VRH", "polaron": "polaron hopping",
             "ohmic_metallic": "metallic path", "schottky": "Schottky"}
    axx.set_yticks(y, [names.get(k, k) for k in t.key], fontsize=7)
    axx.set_xlabel("ln B, best model vs this one")
    axx.set_title(title, loc="left", fontsize=8.5, color=INK)
    axx.set_xlim(0, max(-lnb) * 1.18)


bars(ax[1, 0], "alkanethiol_compare_all.csv", "(c) Evidence, alkanethiol junctions", "tunnelling")
bars(ax[1, 1], "c8_defect_compare.csv", "(d) Evidence, C8 device with a defect", "hopping")
fig.tight_layout(w_pad=2.5, h_pad=1.5)
fig.savefig("fig_alkanethiol_bayes.png"); fig.savefig("fig_alkanethiol_bayes.pdf")

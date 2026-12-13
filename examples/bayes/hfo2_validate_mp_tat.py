"""Validate barista's multiphonon TAT against Vandelli et al., IEEE TED 58, 2878 (2011).

1. Henry-Lang L(m): values read off Vandelli's Fig. 4 and the low-temperature floor of
   L(0) normalised at 400 K (Fig. 11 inset).
2. The measured floor J(6.2 K)/J(400 K) at 1.7-2.0 V (Fig. 11) against that L(0) ratio.
3. The compact model, with Vandelli's IL-trap parameters (S = 6, hbar*omega = 60 meV) held
   fixed and the band/trap energies and voltage division fitted, against Vandelli's own
   simulated Arrhenius curves (Fig. 11 lines, data/hfo2_vandelli2011.csv rows '11sim').
4. A profile over S (hbar*omega, energies and division refitted at each S) to show how
   well those curves pin S down.

Writes hfo2_validation.csv, hfo2_validation_S_profile.csv and fig_hfo2_validation.{png,pdf}.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from barista.models import MultiphononTAT, VoltageDivision, ln_henry_lang

DATA = "data/hfo2_vandelli2011.csv"
df = pd.read_csv(DATA, dtype={"fig": str})
out = {}

# ---- 1. L(m) against Fig. 4 and the Fig. 11 inset
L = lambda m, S, hw, T: float(np.exp(ln_henry_lang([m], S, hw, [T]))[0, 0])
fig4 = [  # (S, T, value read off Fig. 4 for m = 0)
    (6, 100, 3e-3), (12, 100, 7e-6), (6, 600, 2.3e-2)]
out["fig4"] = [dict(S=S, T=T, read=v, model=L(0, S, 0.06, T)) for S, T, v in fig4]
floor_L0 = L(0, 6, 0.06, 6.2) / L(0, 6, 0.06, 400.0)
out["L0_floor_6K_over_400K"] = floor_L0

# ---- 2. measured floor
m11 = df[df["fig"] == "11"]
floors = {V: float(g.set_index("T (K)")["J (A/cm2)"][6.2] / g.set_index("T (K)")["J (A/cm2)"][400.0])
          for V, g in m11.groupby("V (V)")}
out["measured_floor"] = floors

# ---- 3. compact model against Vandelli's simulated curves
sim = df[df["fig"] == "11sim"]
V, T = sim["V (V)"].to_numpy(), sim["T (K)"].to_numpy()
d = np.full(V.size, 3e-9)
y = np.log(sim["J (A/cm2)"].to_numpy() * 1e4)
mech = VoltageDivision(MultiphononTAT(), d_layer_nm=1.1)   # IL traps: 1.1 nm SiO2, m* = 0.5


def fit(fixed, bounds, seed=1):
    names = list(bounds)

    def sse(th):
        p = dict(fixed, **dict(zip(names, th)))
        r = y - mech.lnJ(V, T, d, p, None)
        return float(((r - r.mean()) ** 2).sum())

    res = differential_evolution(sse, [bounds[n] for n in names], seed=seed, maxiter=80, popsize=15,
                                 tol=1e-8, polish=True)
    p = dict(fixed, **dict(zip(names, res.x)))
    r = y - mech.lnJ(V, T, d, p, None)
    return p, r - r.mean()


base = dict(mstar=0.5, delta=0.1, gamma=0.0)
B = dict(phi=(2.0, 3.6), ET=(1.5, 3.6), eta=(0.3, 0.6), V0=(-0.2, 0.8))
p6, r6 = fit(dict(base, S=6.0, hw=0.06), B)
out["fit_vandelli_params"] = dict(params={k: float(v) for k, v in p6.items()},
                                  rms_lnJ=float(np.sqrt(np.mean(r6**2))), max_abs_lnJ=float(np.abs(r6).max()),
                                  n=int(V.size))
pd.DataFrame(dict(V=V, T=T, J_vandelli_sim=np.exp(y) / 1e4, resid_lnJ=r6)).to_csv("hfo2_validation.csv", index=False)

# ---- 4. profile over S
prof = []
for S in [2.0, 4.0, 6.0, 8.0, 10.0, 14.0, 20.0]:
    # best of three optimiser starts: the S-hw valley is long and narrow
    fits = [fit(dict(base, S=S), dict(B, hw=(0.02, 0.12)), seed=k) for k in (1, 2, 3)]
    pS, rS = min(fits, key=lambda f: float((f[1] ** 2).sum()))
    prof.append(dict(S=S, hw=pS["hw"], E_REL=S * pS["hw"], rms_lnJ=float(np.sqrt(np.mean(rS**2)))))
prof = pd.DataFrame(prof)
prof.to_csv("hfo2_validation_S_profile.csv", index=False)
out["S_profile"] = prof.to_dict(orient="records")
print(json.dumps(out, indent=1, default=float))

# ---- figure
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8))
Tg = np.geomspace(5, 420, 200)
for mm, ls in [(0, "-"), (1, "--"), (2, ":")]:
    l = np.exp(ln_henry_lang([mm], 6, 0.06, Tg))[:, 0]
    ax[0].plot(1 / Tg, l / np.exp(ln_henry_lang([mm], 6, 0.06, [400.0]))[0, 0], "k" + ls, lw=1, label=f"L({mm})")
for Vb, g in m11.groupby("V (V)"):
    g = g.sort_values("T (K)")
    ax[0].plot(1 / g["T (K)"], g["J (A/cm2)"] / g.set_index("T (K)")["J (A/cm2)"][400.0], "o", ms=3, label=f"data {Vb} V")
ax[0].set_xscale("log"); ax[0].set_xlabel("1/T (1/K)"); ax[0].set_ylabel("normalised to 400 K")
ax[0].legend(fontsize=7, frameon=False); ax[0].set_title("Henry–Lang L(m), S = 6, ħω = 60 meV", fontsize=9)
pfit = dict(p6)
c0 = float(np.mean(y - mech.lnJ(V, T, d, pfit, None)))   # profiled prefactor
for (Vg, g), c in zip(m11.groupby("V (V)"), ["C3", "C0", "C2", "C5"]):
    ax[1].plot(1 / g["T (K)"], g["J (A/cm2)"], "o", mfc="none", color=c, ms=4)
    s = sim[sim["V (V)"] == Vg]
    ax[1].plot(1 / s["T (K)"], s["J (A/cm2)"], ".", color=c, ms=3)
    lj = mech.lnJ(np.full(Tg.size, Vg), Tg, np.full(Tg.size, 3e-9), pfit, None)
    ax[1].plot(1 / Tg, np.exp(lj + c0) / 1e4, "-", color=c, lw=1, label=f"{Vg} V")
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("1/T (1/K)"); ax[1].set_ylabel("J (A/cm²)")
ax[1].set_title("barista MP-TAT (lines) vs Vandelli model (dots), data (circles)", fontsize=9)
ax[1].legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig("fig_hfo2_validation.png", dpi=200)
fig.savefig("fig_hfo2_validation.pdf")
json.dump(out, open("hfo2_validation.json", "w"), indent=1, default=float)

"""Bayesian version of review Table 8 / Fig. 57.

Synthetic Poole-Frenkel data (Phi_t = 0.45 eV, eps_r = 5, d = 20/30/40 nm, 5 % noise,
0.5-4 V, 200-350 K) are compared against ten mechanisms by nested-sampling evidence,
for three data coverages:
  narrow : 1.5-2.5 V at 300 K, one thickness (the 'narrow window' of Table 8)
  full_V : full bias range at 300 K, one thickness
  global : all biases, temperatures and thicknesses
"""
import json, sys, time
from multiprocessing import Pool
import numpy as np
import pandas as pd

from barista.bayes import BayesData, BayesModel, run_nested, compare
from barista.synth import preset

KEYS = ["poole_frenkel", "schottky", "nn_hopping", "polaron", "gdm", "vrh",
        "sclc_trap", "sclc_exp", "ohmic_metallic", "glazman_matveev"]

df, dev, truth = preset("poole_frenkel", noise=0.05, seed=0)
full = BayesData.from_frame(df, area_m2=dev.area_m2 or 1e-12)
cov = {
    "narrow": (full.T == 300) & (full.d == 20e-9) & (full.V >= 1.5) & (full.V <= 2.5),
    "full_V": (full.T == 300) & (full.d == 20e-9),
    "global": np.ones(full.n, bool),
}


def job(args):
    key, cname = args
    data = full.subset(cov[cname])
    m = BayesModel(key, dev)
    r = run_nested(m, data, nlive=300, dlogz=0.1, seed=1)
    r.extra = {}
    return cname, r


if __name__ == "__main__":
    tasks = [(k, c) for c in cov for k in KEYS]
    t0 = time.time()
    with Pool(2) as pool:
        out = pool.map(job, tasks, chunksize=1)
    results = {c: [r for cc, r in out if cc == c] for c in cov}
    tabs = []
    for c, rs in results.items():
        t = compare(rs); t.insert(0, "coverage", c); t.insert(1, "n_points", rs[0].n_data); tabs.append(t)
    tab = pd.concat(tabs)
    tab.to_csv("table8_bayes.csv", index=False)
    pd.set_option("display.width", 200)
    print(tab[["coverage", "n_points", "key", "lnZ", "dlnZ_err", "lnB_vs_best", "P_model", "verdict"]].to_string(index=False))
    for r in results["global"][:2]:
        print(r.summary())
    np.savez("table8_posteriors.npz", **{f"{c}__{r.key}": r.samples for c, rs in results.items() for r in rs})
    print(f"total {time.time() - t0:.0f} s")

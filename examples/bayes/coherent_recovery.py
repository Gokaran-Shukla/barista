"""Posterior recovery for coherent tunnelling (the alkanethiol-like control case).

Synthetic Tsu-Esaki/WKB data (Phi = 1.0 eV, m* = 0.4 m_e, d = 1.5/2.0/2.5 nm,
T = 4.2-300 K, 5 % noise) are fitted by nested sampling. The posterior of (Phi, m*)
must contain the truth, and the Phi-m* correlation shows what the thickness series
adds: with one thickness only the product m*·Phi (the decay constant) is constrained.
Competing mechanisms are scored on the same data.
"""
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from barista.bayes import BayesData, BayesModel, run_nested, compare
from barista.synth import preset

df, dev, truth = preset("coherent", noise=0.05, seed=0)
full = BayesData.from_frame(df, area_m2=dev.area_m2)
one_d = full.subset(full.d == 2.0e-9)


def job(args):
    key, which = args
    data = full if which == "all_d" else one_d
    r = run_nested(BayesModel(key, dev), data, nlive=250, seed=4)
    r.extra = {}
    return which, r


if __name__ == "__main__":
    t0 = time.time()
    tasks = [("coherent", "all_d"), ("coherent", "one_d"), ("schottky", "all_d"),
             ("poole_frenkel", "all_d"), ("nn_hopping", "all_d"), ("glazman_matveev", "all_d")]
    with Pool(2) as pool:
        out = pool.map(job, tasks, chunksize=1)
    res = {(w, r.key): r for w, r in out}
    for w in ("all_d", "one_d"):
        print(w, res[(w, "coherent")].summary())
    tab = compare([r for (w, k), r in res.items() if w == "all_d"])
    pd.set_option("display.width", 200)
    print(tab[["key", "lnZ", "dlnZ_err", "lnB_vs_best", "P_model", "verdict"]].to_string(index=False))
    tab.to_csv("coherent_compare.csv", index=False)
    np.savez("coherent_posteriors.npz", all_d=res[("all_d", "coherent")].samples,
             one_d=res[("one_d", "coherent")].samples)
    print("truth", truth, f"total {time.time() - t0:.0f} s")

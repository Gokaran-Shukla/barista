"""Poole-Frenkel or multiphonon trap-assisted tunnelling in SiO2/HfO2 gate stacks?

Southwick et al., IEEE TDMR 10, 201 (2010) read the high-temperature gate current of
1.1 nm SiO2 / 3 or 5 nm HfO2 nMOS stacks as Poole-Frenkel emission from HfO2 traps.
Vandelli et al., IEEE TED 58, 2878 (2011) measured the same kind of stacks from 6 K to
400 K and explained the whole range with multiphonon trap-assisted tunnelling. This
script lets the data decide, by Bayesian evidence, on Vandelli's measured currents
(data/hfo2_vandelli2011.csv, digitised by data/extract_vandelli2011.py).

Every model gets the same gate-stack layer: V_layer = eta (V_gate - V0 - gamma (T - 300 K)),
with the same priors on eta, V0 and gamma, and every log10 prefactor gets the same
80-decade prior, so the comparison is decided by the physics and not by nuisance priors.
All physical priors are fixed below, before any fit.

Only the conduction-limited regime (Vandelli's region II, strong inversion) is used:
V_gate >= 1.0 V. Below it the current is limited by the inversion charge, which none of
the models describe.

Two temperature windows:
  full  6.2-400 K. Poole-Frenkel alone cannot carry current at 6 K, so the Southwick
        reading is tested as Poole-Frenkel in HfO2 in parallel with elastic tunnelling
        through IL traps (the low-temperature floor).
  hot   T >= 280 K, Southwick's own window, where Poole-Frenkel alone is a fair contender.

Usage:  python hfo2_gate_stack_bayes.py [full|hot|all] [nlive]
"""
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd

from barista.bayes import BayesData, BayesModel, compare, run_nested
from barista.models import REGISTRY, ParallelLayers, VoltageDivision

warnings.filterwarnings("ignore")
DATA = "data/hfo2_vandelli2011.csv"
VMIN = 1.0
AREA_M2 = (30e-6) ** 2
D_IL = 1.1                       # nm, interfacial SiO2
STACK_PRIORS = dict(eta=(0.3, 0.6), V0=(-0.2, 0.8), gamma=(-1.5, 0.5))
PREFACTOR_DECADES = 80.0


def stack_frame(stack, window="full", vmin=VMIN):
    df = pd.read_csv(DATA, dtype={"fig": str})
    if stack == "IL_3nm":
        # Fig. 6 (J-V at 6.2-400 K) and Fig. 11 (Arrhenius at 1.7-2.0 V, 6.2-400 K);
        # drop Fig. 6 points that Fig. 11 repeats
        a = df[(df["stack"] == stack) & df["fig"].isin(["6", "11"])]
        dup = (a["fig"] == "6") & (a["V (V)"] >= 1.7) & a["T (K)"].isin([6.2, 50.0, 200.0, 400.0])
        a = a[~dup]
    else:
        a = df[(df["stack"] == stack) & (df["fig"] == "7")]
    a = a[a["V (V)"] >= vmin].copy()
    if window == "hot":
        a = a[a["T (K)"] >= 280.0]
    a["group"] = a["fig"]          # one prefactor per figure (separate temperature sweeps)
    return a.reset_index(drop=True)


def model_specs(stack, window="full"):
    t_hf = 3.0 if stack == "IL_3nm" else 5.0
    tat_pri = dict(phi=(1.0, 3.5), phit=(0.5, 3.5))
    mp_pri = dict(phi=(1.0, 3.5), ET=(0.5, 3.5), S=(0.5, 25.0), hw=(0.02, 0.12))
    specs = {
        "poole_frenkel@HfO2": ("poole_frenkel", t_hf, dict(phit=(0.05, 2.0), eps_r=(3.0, 8.0)), {}),
        "schottky@HfO2": ("schottky", t_hf, dict(phi=(0.03, 2.0), eps_r=(3.0, 8.0)), {}),
        "nn_hopping@HfO2": ("nn_hopping", t_hf, dict(Ea=(0.005, 1.2), r=(0.1, 3.0)), {}),
        "tat@IL": ("tat", D_IL, tat_pri, dict(mstar=0.5)),
        "tat@HfO2": ("tat", t_hf, tat_pri, dict(mstar=0.18)),
        "mp_tat@IL": ("mp_tat", D_IL, mp_pri, dict(mstar=0.5)),
        "mp_tat@HfO2": ("mp_tat", t_hf, mp_pri, dict(mstar=0.18)),
    }
    if window == "full":
        specs["poole_frenkel@HfO2+tat@IL"] = ("parallel", t_hf, dict(
            **{"a.phit": (0.05, 2.0), "a.eps_r": (3.0, 8.0), "b.phi": (1.0, 3.5), "b.phit": (0.5, 3.5)}),
            {"b.mstar": 0.5})
    return specs


def build(stack, label, window="full", free_gamma=True):
    inner, d_layer, pri, fixed = model_specs(stack, window)[label]
    if inner == "parallel":
        mech = ParallelLayers("poole_frenkel", "tat", d_layer, D_IL, eta_a=STACK_PRIORS["eta"],
                              eta_b=STACK_PRIORS["eta"], V0=STACK_PRIORS["V0"], gamma=STACK_PRIORS["gamma"],
                              rho=(-40.0, 40.0), free_gamma=free_gamma, prefactor_decades=PREFACTOR_DECADES)
    else:
        mech = VoltageDivision(REGISTRY[inner], d_layer_nm=d_layer, free_gamma=free_gamma,
                               prefactor_decades=PREFACTOR_DECADES)
    mech.key = label
    over = dict(pri)
    over.update(STACK_PRIORS)
    over.update({"a.eta": STACK_PRIORS["eta"], "b.eta": STACK_PRIORS["eta"]})
    fixed = dict(fixed)
    if not free_gamma:
        fixed["gamma"] = 0.0
    return BayesModel(mech, overrides=over, fixed=fixed)


def job(args):
    stack, window, label, nlive = args
    data = BayesData.from_frame(stack_frame(stack, window), area_m2=AREA_M2)
    r = run_nested(build(stack, label, window), data, nlive=nlive, seed=7, maxcall=600_000)
    r.extra = {}
    return stack, window, r


def posterior_table(stack, window, results):
    rows = []
    for r in results:
        for j, n in enumerate(r.names):
            q = np.quantile(r.samples[:, j], [0.16, 0.5, 0.84])
            rows.append(dict(stack=stack, window=window, model=r.key, param=n, median=q[1], lo68=q[0], hi68=q[2],
                             map=r.theta_map[j]))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    nlive = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    windows = ["full", "hot"] if which == "all" else [which]
    stacks = ["IL_3nm", "IL_5nm"]
    jobs = [(s, w, lab, nlive) for w in windows for s in stacks for lab in model_specs(s, w)]
    # longest jobs first
    jobs.sort(key=lambda j: ("mp_tat" not in j[2] and "+" not in j[2], j[1] != "full", j[0] != "IL_3nm"))
    t0 = time.time()
    with Pool(4) as pool:
        out = pool.map(job, jobs, chunksize=1)
    pd.set_option("display.width", 220)
    for w in windows:
        for s in stacks:
            res = [r for st, ww, r in out if st == s and ww == w]
            for r in res:
                print(r.summary())
            tab = compare(res)
            tab.insert(0, "window", w)
            tab.insert(0, "stack", s)
            print(tab[["stack", "window", "key", "k", "lnZ", "dlnZ_err", "lnB_vs_best", "max_lnL", "verdict"]]
                  .to_string(index=False))
            tab.to_csv(f"hfo2_compare_{s}_{w}.csv", index=False)
            posterior_table(s, w, res).to_csv(f"hfo2_posteriors_{s}_{w}.csv", index=False)
            np.savez(f"hfo2_posteriors_{s}_{w}.npz", **{r.key: r.samples for r in res})
    print(f"total {time.time() - t0:.0f} s")

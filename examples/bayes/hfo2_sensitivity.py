"""Robustness of the HfO2 gate-stack verdict (full 6.2-400 K window).

The main run (hfo2_gate_stack_bayes.py) leaves two questions open:
  1. the Poole-Frenkel + elastic-TAT run stops at the 600k-call cap before dynesty's
     dlogz criterion is met, so its ln Z may be underestimated;
  2. the multiphonon fits sit on edges of the physical priors (hbar*omega at 0.12 eV,
     V0 at -0.2 V, the trap barrier at its lower edge, S at 25 for 5 nm), so the size of
     ln B could depend on where those edges were put.

Here both contenders get the same wider priors (V0 -0.8..0.8 V for both; wider trap
energies, S up to 40 and hbar*omega up to 0.2 eV for MP-TAT; wider elastic-TAT barrier),
and a 3M-call cap. If ln B keeps its sign and stays large, the verdict does not hinge on
the prior edges or on the call cap.

Usage:  python hfo2_sensitivity.py [nlive]     (writes hfo2_sensitivity.csv)
"""
import sys
import time
from multiprocessing import Pool

import pandas as pd

import hfo2_gate_stack_bayes as main
from barista.bayes import BayesData, compare, run_nested

WIDE_STACK = dict(eta=(0.3, 0.6), V0=(-0.8, 0.8), gamma=(-1.5, 0.5))
WIDE_MP = dict(phi=(0.5, 4.0), ET=(0.2, 3.5), S=(0.5, 40.0), hw=(0.02, 0.2))
WIDE_PAR = {"a.phit": (0.05, 2.0), "a.eps_r": (3.0, 8.0), "b.phi": (1.0, 4.5), "b.phit": (0.5, 4.0)}
MAXCALL = 3_000_000

_specs = main.model_specs


def wide_specs(stack, window="full"):
    s = dict(_specs(stack, window))
    inner, d, _, fixed = s["mp_tat@HfO2"]
    s["mp_tat@HfO2"] = (inner, d, WIDE_MP, fixed)
    inner, d, _, fixed = s["poole_frenkel@HfO2+tat@IL"]
    s["poole_frenkel@HfO2+tat@IL"] = (inner, d, WIDE_PAR, fixed)
    return s


main.model_specs = wide_specs
main.STACK_PRIORS = WIDE_STACK


def job(args):
    stack, label, nlive = args
    data = BayesData.from_frame(main.stack_frame(stack, "full"), area_m2=main.AREA_M2)
    t = time.time()
    r = run_nested(main.build(stack, label, "full"), data, nlive=nlive, seed=11, maxcall=MAXCALL)
    r.extra = {}
    print(f"[{time.time() - t:.0f} s] {stack}", r.summary(), flush=True)
    return stack, r


if __name__ == "__main__":
    nlive = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    jobs = [(s, lab, nlive) for s in ["IL_3nm", "IL_5nm"] for lab in ["mp_tat@HfO2", "poole_frenkel@HfO2+tat@IL"]]
    with Pool(4) as pool:
        out = list(pool.imap_unordered(job, jobs))
    rows = []
    for s in ["IL_3nm", "IL_5nm"]:
        tab = compare([r for st, r in out if st == s])
        tab.insert(0, "stack", s)
        rows.append(tab)
    tab = pd.concat(rows)
    print(tab[["stack", "key", "k", "lnZ", "dlnZ_err", "lnB_vs_best", "max_lnL", "verdict"]].to_string(index=False))
    tab.to_csv("hfo2_sensitivity.csv", index=False)

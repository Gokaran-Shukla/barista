"""First real dataset for Paper 1: Au/alkanethiol/Au nanopore junctions of
Wang, Lee & Reed, Phys. Rev. B 68, 035416 (2003) and Rep. Prog. Phys. 68, 523 (2005).

Data (data/alkanethiol_wang_lee_reed.csv, extracted exactly from the vector figures of the 2005 review):
  * C12, 0.1-1.0 V, 80-300 K (230 points). The curves jump by 0.2-0.35 in ln I between 150 K and
    140 K at every bias, which no conduction mechanism can do in 10 K; the two temperature ranges
    are therefore treated as two measurement sessions with independent prefactors.
  * C8, C12, C16 at 0.1-1.0 V, room temperature (30 points), one shared prefactor, so the length
    dependence constrains the decay constant.
Published answer (Simmons fit): Phi_B = 1.42 +- 0.04 eV, alpha = 0.65 (m* = 0.42 m_e),
beta_0 = 0.79 A^-1; tunnelling, 'temperature independent'.
"""
import sys, time, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
from barista.bayes import BayesData, BayesModel, TwoChannelModel, run_nested, compare
from barista.device import DeviceInfo

warnings.filterwarnings("ignore")
df = pd.read_csv("data/alkanethiol_wang_lee_reed.csv").rename(columns={"J (A/m2)": "I (A)"})
data = BayesData.from_frame(df, area_m2=1.0)          # current densities, so area = 1 m^2
dev = DeviceInfo(fermi_energy_eV=5.5)                  # Au
KEYS = ["coherent", "tat", "glazman_matveev", "poole_frenkel", "schottky", "nn_hopping", "vrh",
        "polaron", "ohmic_metallic"]


def job(key):
    if key == "coherent+nn_hopping":
        m = TwoChannelModel("coherent", "nn_hopping", dev, rho_range=(-12, 12))
    else:
        m = BayesModel(key, dev)
    r = run_nested(m, data, nlive=250, seed=11)
    r.extra = {}
    return r


if __name__ == "__main__":
    keys = sys.argv[1:] or KEYS
    t0 = time.time()
    with Pool(2) as pool:
        res = pool.map(job, keys, chunksize=1)
    for r in res:
        print(r.summary())
    tab = compare(res)
    pd.set_option("display.width", 200)
    print(tab[["key", "k", "lnZ", "dlnZ_err", "lnB_vs_best", "max_lnL", "verdict"]].to_string(index=False))
    tag = "_".join(k.replace("+", "-") for k in keys) if sys.argv[1:] else "all"
    tab.to_csv(f"alkanethiol_compare_{tag}.csv", index=False)
    np.savez(f"alkanethiol_posteriors_{tag}.npz", **{r.key: r.samples for r in res})
    print(f"total {time.time() - t0:.0f} s")

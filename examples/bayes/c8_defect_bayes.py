"""Second known-answer case: the C8 nanopore device of Wang, Lee & Reed, Rep. Prog. Phys. 68, 523
(2005), Fig. 4, which the authors assign to defect-mediated activated hopping (Ea = 190 meV,
bias independent). I(V) at 270-180 K, 0-0.2 V, extracted exactly from the vector figure."""
import sys, time, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
from barista.bayes import BayesData, BayesModel, run_nested, compare
from barista.device import DeviceInfo

warnings.filterwarnings("ignore")
df = pd.read_csv("data/c8_defect_device_wang_lee_reed.csv")
data = BayesData.from_frame(df, area_m2=np.pi * (23e-9) ** 2)
dev = DeviceInfo(fermi_energy_eV=5.5, area_um2=np.pi * 0.023 ** 2)
KEYS = ["nn_hopping", "polaron", "vrh", "coherent", "tat", "glazman_matveev", "poole_frenkel",
        "schottky", "ohmic_metallic"]


def job(key):
    r = run_nested(BayesModel(key, dev), data, nlive=250, seed=12)
    r.extra = {}
    return r


if __name__ == "__main__":
    t0 = time.time()
    with Pool(2) as pool:
        res = pool.map(job, KEYS, chunksize=1)
    for r in res:
        print(r.summary())
    tab = compare(res)
    pd.set_option("display.width", 200)
    print(tab[["key", "k", "lnZ", "dlnZ_err", "lnB_vs_best", "max_lnL", "verdict"]].to_string(index=False))
    tab.to_csv("c8_defect_compare.csv", index=False)
    np.savez("c8_defect_posteriors.npz", **{r.key: r.samples for r in res})
    print(f"total {time.time() - t0:.0f} s")

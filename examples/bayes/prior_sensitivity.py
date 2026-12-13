"""How much of the Poole-Frenkel vs Schottky decision comes from the data, and how much
from the physical prior on eps_r?  'sanity' priors use review Table 18 (eps_r in 1-30);
'bounds' priors use BARISTA's wide fit bounds (eps_r in 0.3-100)."""
import numpy as np, pandas as pd, warnings
from barista.bayes import BayesData, BayesModel, run_nested
from barista.synth import preset
warnings.filterwarnings("ignore")
df, dev, truth = preset("poole_frenkel", noise=0.05, seed=0)
full = BayesData.from_frame(df, area_m2=1e-12)
cov = {"narrow": (full.T == 300) & (full.d == 20e-9) & (full.V >= 1.5) & (full.V <= 2.5),
       "full_V": (full.T == 300) & (full.d == 20e-9), "global": np.ones(full.n, bool)}
rows = []
for c, mask in cov.items():
    data = full.subset(mask)
    for prior in ("sanity", "bounds"):
        z = {}
        for k in ("poole_frenkel", "schottky"):
            r = run_nested(BayesModel(k, dev, prior=prior), data, nlive=300, seed=5)
            z[k] = r
        q = z["schottky"].quantiles()["eps_r"]
        rows.append(dict(coverage=c, prior=prior, n=data.n,
                         lnB_PF_vs_Schottky=z["poole_frenkel"].logz - z["schottky"].logz,
                         err=np.hypot(z["poole_frenkel"].logzerr, z["schottky"].logzerr),
                         eps_PF=np.median(z["poole_frenkel"].samples[:, 1]), eps_Schottky=q[1]))
t = pd.DataFrame(rows); print(t.to_string(index=False)); t.to_csv("prior_sensitivity.csv", index=False)

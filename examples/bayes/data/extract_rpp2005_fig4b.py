"""Fig. 4(b) of Wang, Lee & Reed (2005): C8 device with a defect, I(V) at 270-180 K (10 K steps),
extracted exactly from the vector path. Authors: activated hopping, Ea = 190 meV (bias independent)."""
import pymupdf, numpy as np, pandas as pd

d = pymupdf.open("rpp2005.pdf"); p = d[10]
path = [dr for dr in p.get_drawings() if len(dr["items"]) > 100 and dr["rect"].x0 > 320][0]
curves, cur = [], []
for it in path["items"]:
    if it[0] != "l":
        continue
    a, b = it[1], it[2]
    if cur and (abs(cur[-1][0] - a.x) > 1e-3 or abs(cur[-1][1] - a.y) > 1e-3):
        curves.append(cur); cur = []
    if not cur:
        cur.append((a.x, a.y))
    cur.append((b.x, b.y))
curves.append(cur)
fx = lambda x: (np.asarray(x) - 330.0) / (448.0 - 330.0) * 0.20                       # V
fy = lambda y: 10 ** (-11 + (203.3 - np.asarray(y)) / ((203.3 - 101.0) / 3))          # A (10p .. 10n)
print(len(curves), [len(c) for c in curves])
# order curves by current at the right end: highest = 270 K
ends = [fy(c[-1][1]) for c in curves]
order = np.argsort(ends)[::-1]
rows = []
for T, k in zip(range(270, 179, -10), order):
    xs, ys = np.array(curves[k]).T
    V, I = fx(xs), fy(ys)
    keep = V > 0.005
    for v, i in zip(V[keep], I[keep]):
        rows.append((v, i, T))
df = pd.DataFrame(rows, columns=["V (V)", "I (A)", "T (K)"])
df["d (nm)"] = 1.33
df.to_csv("rpp_fig4b_C8_defect_IVT_vector.csv", index=False)
print(df.groupby("T (K)").size().to_dict())
g = df[(df["V (V)"] > 0.095) & (df["V (V)"] < 0.105)].groupby("T (K)")["I (A)"].mean()
print("I at 0.1 V:", g.map(lambda v: f"{v:.3g}").to_dict())
x = 1 / (8.617e-5 * g.index.values); s = np.polyfit(x, np.log(g.values / 0.1), 1)[0]
print(f"Arrhenius slope of ln(I/V) at 0.1 V: Ea = {-s*1000:.0f} meV (authors: 190 meV)")

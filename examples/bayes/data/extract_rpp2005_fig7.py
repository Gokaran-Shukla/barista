"""Fig. 7 of Wang, Lee & Reed (2005): J*d (A/cm, 0.1-0.4 V, left axis) and J*d^2 (A, 0.5-1.0 V,
right axis) versus molecular length, exact marker centres from the vector paths."""
import numpy as np, pandas as pd
from extract_rpp2005_fig3b import markers

lenx = lambda x: 12 + (x - 186.8) / ((329.4 - 186.8) / 12)
left = lambda y: -(y - 211.2) / ((330.2 - 211.2) / 8)          # log10(J d / A cm^-1)
right = lambda y: -15 + (330.2 - y) / ((330.75 - 228.85) / 6)   # log10(J d^2 / A)
mk = [m for m in markers(13, (186.8, 211.2, 334.1, 330.2)) if not (197 < m[0] < 200 or 303 < m[0] < 307)]
rows = []
for L in (13.3, 18.2, 23.2):
    col = sorted({round(cy, 2): (round(cy, 2), round(w, 2), round(h, 2), s[0]) for cx, cy, w, h, s in mk if abs(lenx(cx) - L) < 0.3}.values())
    ys = np.array([c[0] for c in col])
    cut = np.argmax(np.diff(ys)) + 1                      # largest gap separates the two groups
    hi, lo = col[:cut], col[cut:]
    assert len(hi) == 6 and len(lo) == 4, (L, len(hi), len(lo))
    # shape checks: 1.0 V is a square, 0.5 V a diamond, 0.1 V a square
    assert hi[0][3] == "re" and hi[-1][3] in ("llll", "qu") and lo[-1][3] == "re", (L, hi, lo)
    dcm = L * 1e-8
    for V, c in zip([1.0, 0.9, 0.8, 0.7, 0.6, 0.5], hi):
        Jd2 = 10 ** right(c[0]); rows.append((V, L, c[3], Jd2 / dcm**2))
    for V, c in zip([0.4, 0.3, 0.2, 0.1], lo):
        Jd = 10 ** left(c[0]); rows.append((V, L, c[3], Jd / dcm))
df = pd.DataFrame(rows, columns=["V", "L_A", "shape", "J_A_cm2"])
df["J_A_m2"] = df.J_A_cm2 * 1e4
df.to_csv("rpp_fig7_length_vector.csv", index=False)
print(df.pivot(index="V", columns="L_A", values="J_A_cm2").sort_index(ascending=False).map(lambda v: f"{v:.3g}"))

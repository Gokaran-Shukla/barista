"""Digitise Vandelli et al., IEEE TED 58, 2878 (2011), Fig. 11: measured Jgate vs 1/T at
Vgate = 1.7, 1.8, 1.9, 2.0 V (nMOS, IL 1.1 nm / HfO2 3 nm). Hollow coloured markers;
the solid lines of the same colours are the authors' simulations and are removed."""
import numpy as np, cv2, pandas as pd
from scipy import ndimage

img = cv2.imread("vand_p7_img0.png").astype(int)
B, G, R = img[..., 0], img[..., 1], img[..., 2]
X0, XD = 139.0, (786 - 139) / 3.0          # x: 1/T, log axis 1e-3 (frame left) .. 1e0 (frame right)
YD = 454.5 - 274.5                          # px per decade; 10^0 at y = 454.5
inv_T = lambda px: 10 ** (-3 + (px - X0) / XD)
J_of = lambda py: 10 ** ((454.5 - py) / YD)  # A/cm^2
masks = {
    1.7: (R > 170) & (G < 110) & (B < 110),                      # red triangles
    1.8: (B > 170) & (R < 110) & (G < 110),                      # blue squares
    1.9: (G > 70) & (R < 70) & (B < 70),                         # green circles
    2.0: (R > 60) & (R < 165) & (G < 50) & (B < 50),             # dark-red diamonds
}
frame = np.zeros(R.shape, bool); frame[97:547, 142:783] = True
frame[:300, 425:] = False      # inset
frame[:228, :340] = False      # legend
rows = []
for V, m in masks.items():
    m = m & frame
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
    f = ndimage.binary_fill_holes(m)
    mk = cv2.morphologyEx(f.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)).astype(bool)
    lab, n = ndimage.label(mk)
    areas = ndimage.sum(mk, lab, range(1, n + 1))
    single = np.median(areas)
    for i in range(1, n + 1):
        ys, xs = np.where(lab == i)
        k = max(1, int(round(areas[i - 1] / single)))
        if k == 1:
            rows.append((V, inv_T(xs.mean()), J_of(ys.mean()), 1))
        else:                                    # merged neighbours: split along x by k-means in 1-D
            order = np.argsort(xs); chunks = np.array_split(order, k)
            for c in chunks:
                rows.append((V, inv_T(xs[c].mean()), J_of(ys[c].mean()), k))
    print(V, "blobs", n, "single area", single, "merged", int((areas > 1.5 * single).sum()))
df = pd.DataFrame(rows, columns=["V_gate", "invT", "J_A_cm2", "merged"]).sort_values(["V_gate", "invT"])
df["T"] = 1 / df.invT
df.to_csv("vandelli_fig11_raw.csv", index=False)
print(df.groupby("V_gate").size().to_dict())
over = img.astype(np.uint8).copy()
for _, r in df.iterrows():
    x = int(X0 + XD * (np.log10(r.invT) + 3)); y = int(454.5 - YD * np.log10(r.J_A_cm2))
    cv2.circle(over, (x, y), 3, (0, 0, 0), -1)
cv2.imwrite("check_fig11.png", over)

# ---- second pass: known temperature grid, read each marker in a narrow column strip ------------
T_grid = [400, 360, 320, 280, 240, 200, 180, 160, 140, 120, 100, 90, 80, 70, 60, 50, 40, 30, 20, 15, 10, 8, 6]
rows2 = []
for V, m in masks.items():
    m = m & frame
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
    f = ndimage.binary_fill_holes(m)
    for T in T_grid:
        xc = int(round(X0 + XD * (np.log10(1 / T) + 3)))
        strip = f[:, xc - 2: xc + 3].any(1)
        lab, n = ndimage.label(strip)
        best = None
        for i in range(1, n + 1):
            ys = np.where(lab == i)[0]
            if len(ys) >= 9 and (best is None or len(ys) > len(best)):
                best = ys
        if best is not None:
            yc = best.mean() if len(best) <= 22 else best[:16].mean()    # two stacked markers: take the upper
            rows2.append((V, T, J_of(yc), len(best)))
d2 = pd.DataFrame(rows2, columns=["V_gate", "T", "J_A_cm2", "run_px"])
print(d2.groupby("V_gate").size().to_dict())
print(d2.pivot(index="T", columns="V_gate", values="J_A_cm2").sort_index(ascending=False).round(3).to_string())
over = cv2.imread("vand_p7_img0.png")
for _, r in d2.iterrows():
    x = int(X0 + XD * (np.log10(1 / r["T"]) + 3)); y = int(454.5 - YD * np.log10(r.J_A_cm2))
    cv2.circle(over, (x, y), 3, (0, 0, 0), -1)
cv2.imwrite("check_fig11_grid.png", over)
d2.to_csv("vandelli_fig11_grid.csv", index=False)

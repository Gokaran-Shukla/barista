"""Raster digitisation of the gate-current figures of

    D. Vandelli, L. Larcher, G. Bersuker, A. Padovani, P. Pavan, ...
    "A physical model of the temperature dependence of the current through
    SiO2/HfO2 stacks", IEEE Trans. Electron Devices 58, 2878 (2011).

Run next to a copy of the paper named vandelli2011.pdf (or pass its path as the
first argument). Writes hfo2_vandelli2011.csv in barista's long format.

The figures are embedded bitmaps, so this is raster digitisation, not vector
extraction. Markers are found by soft intersection-over-union of each colour
mask with that colour's legend marker, one marker per colour per bias (or
temperature) column, on the paper's own measurement grid. Lines (Fig. 1a) are
read column by column and kept only where a colour has one thin run, which
drops crossings and vertical steps. Expect about +-1 px, i.e. about +-0.005 V in
bias and +-2 to 5 % in J, plus the paper's own plotting precision.

Columns:
    fig       '1a' (measured lines), '6', '7' (measured markers), '11' (Arrhenius markers),
              '11sim' (Vandelli's simulated lines in Fig. 11, between the markers)
    stack     'SiO2_2nm', 'IL_3nm' (1.1 nm SiO2 + 3 nm HfO2) or 'IL_5nm' (+ 5 nm HfO2)
    d (nm)    HfO2 thickness (2 for the SiO2 control)
    V (V)     gate voltage (nMOS, positive gate)
    T (K)     temperature
    J (A/cm2) gate current density
    I (A)     J times the 30 x 30 um^2 device area
"""
import sys
import cv2
import numpy as np
import pandas as pd
import pymupdf

PDF = sys.argv[1] if len(sys.argv) > 1 else "vandelli2011.pdf"
AREA_CM2 = (30e-4) ** 2

REF = {"red": (255, 0, 0), "blue": (0, 0, 255), "green": (0, 128, 0),
       "darkred": (128, 0, 0), "purple": (128, 0, 128), "black": (0, 0, 0)}
T_OF = {"red": 6.2, "blue": 50.0, "green": 200.0, "darkred": 300.0, "purple": 400.0}


def page_image(doc, page, k=0):
    xref = doc[page].get_images(full=True)[k][0]
    pix = pymupdf.Pixmap(doc, xref)
    if pix.n != 3:
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3).astype(np.int32)


def score(im, name, R=110.0):
    """Colour membership in [0, 1]; zero where another reference colour is closer."""
    d = np.sqrt(((im - np.array(REF[name], float)) ** 2).sum(axis=2))
    s = np.clip(1 - d / R, 0, 1)
    others = [np.sqrt(((im - np.array(v, float)) ** 2).sum(axis=2)) for k, v in REF.items() if k != name]
    s[d > np.min(others, axis=0)] = 0
    return s.astype(np.float32)


def legend_box(im, region, name, thr=0.5):
    x0, y0, x1, y1 = region
    m = (score(im, name)[y0:y1, x0:x1] > thr).astype(np.uint8)
    _, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = st[i, :4]
    return int(x + x0), int(y + y0), int(w), int(h)


def iou_map(s, t):
    A = cv2.matchTemplate(s, t, cv2.TM_CCORR)
    B = float((t * t).sum())
    C = cv2.matchTemplate(s * s, np.ones_like(t), cv2.TM_CCORR)
    return A / (B + C - A + 1e-9)


def grid_markers(im, name, legend, area, xs, thr, win=4, blank=()):
    """Best marker of one colour within +-win px of each grid column xs."""
    x, y, w, h = legend
    pad = 2
    s_full = score(im, name)
    t = s_full[y - pad:y + h + pad, x - pad:x + w + pad].copy()
    s = s_full.copy()
    for bx0, by0, bx1, by1 in blank:
        s[by0:by1, bx0:bx1] = 0
    ax0, ay0, ax1, ay1 = area
    r = iou_map(s[ay0:ay1, ax0:ax1], t)
    th, tw = t.shape
    out = []
    for k, xc in enumerate(xs):
        j0 = int(round(xc - ax0 - (tw - 1) / 2)) - win
        lo, hi = max(j0, 0), min(j0 + 2 * win + 1, r.shape[1])
        if hi <= lo:
            continue
        col = r[:, lo:hi]
        i, j = np.unravel_index(np.argmax(col), col.shape)
        if col[i, j] >= thr:
            out.append((k, i + (th - 1) / 2 + ay0, float(col[i, j])))
    return out


doc = pymupdf.open(PDF)
rows = []

# ---------------- Figs. 6 and 7: J-V markers at five temperatures ----------------
# frame px (x at 0 and 2.1 V; y at the top and bottom decades), decades, legend region
FIGS = {
    "6": dict(page=4, stack="IL_3nm", d=3.0, x=(133.5, 745.0), y=(21.0, 494.0), dec=(2, -8),
              area=(137, 24, 744, 492)),
    "7": dict(page=5, stack="IL_5nm", d=5.0, x=(138.0, 740.0), y=(21.0, 487.0), dec=(-1, -10),
              area=(140, 23, 739, 486)),
}
LEGEND = (140, 25, 215, 205)
Vgrid = np.round(np.arange(0.0, 2.1001, 0.05), 2)
for fig, c in FIGS.items():
    im = page_image(doc, c["page"])
    (xa, xb), (ya, yb), (da, db) = c["x"], c["y"], c["dec"]
    xs = xa + (xb - xa) / 2.1 * Vgrid
    for name, T in T_OF.items():
        lb = legend_box(im, LEGEND, name)
        for k, py, sc in grid_markers(im, name, lb, c["area"], xs, thr=0.35, blank=[(140, 25, 215, 205)]):
            V = Vgrid[k]
            if V >= 0.7 and abs(V * 10 - round(V * 10)) > 1e-6:
                continue  # above 0.7 V the measurement grid is 0.1 V
            rows.append(dict(fig=fig, stack=c["stack"], **{"d (nm)": c["d"], "V (V)": V, "T (K)": T,
                             "J (A/cm2)": 10 ** (da - (py - ya) / (yb - ya) * (da - db)), "score": sc}))
    # 6.2 K triangles sit under the 50 K squares; read them with a looser threshold
    lb = legend_box(im, LEGEND, "red")
    have = {(r["fig"], r["V (V)"]) for r in rows if r["T (K)"] == 6.2}
    Vhi = np.round(np.arange(0.8, 2.0001, 0.1), 2)
    for k, py, sc in grid_markers(im, "red", lb, c["area"], xa + (xb - xa) / 2.1 * Vhi, thr=0.4, win=3):
        if (fig, Vhi[k]) not in have:
            rows.append(dict(fig=fig, stack=c["stack"], **{"d (nm)": c["d"], "V (V)": Vhi[k], "T (K)": 6.2,
                             "J (A/cm2)": 10 ** (da - (py - ya) / (yb - ya) * (da - db)), "score": sc}))

# ---------------- Fig. 11: Arrhenius markers of the IL/3nm stack ----------------
im = page_image(doc, 6)
# x: log10(1/T) = -3 at px 139, 216 px per decade; y: log10 J = 2 at px 94.5, 180.5 px per decade
Tgrid = [400, 360, 320, 280, 240, 200, 180, 160, 140, 120, 100, 90, 80, 70, 60, 50, 40, 30, 20, 15, 10, 8, 6.2]
xs = [139 + 216 * (np.log10(1 / T) + 3) for T in Tgrid]
for name, V in {"red": 1.7, "blue": 1.8, "green": 1.9, "darkred": 2.0}.items():
    lb = legend_box(im, (142, 98, 215, 260), name)
    for k, py, sc in grid_markers(im, name, lb, (141, 96, 784, 548), xs, thr=0.3,
                                  blank=[(140, 95, 225, 265), (425, 100, 790, 335)]):
        rows.append(dict(fig="11", stack="IL_3nm", **{"d (nm)": 3.0, "V (V)": V, "T (K)": float(Tgrid[k]),
                         "J (A/cm2)": 10 ** (2 - (py - 94.5) / 180.5), "score": sc}))

# ---------------- Fig. 11: Vandelli's simulated lines, read between the markers ----------------
boxes = []
for name in ["red", "blue", "green", "darkred"]:
    lb = legend_box(im, (142, 98, 215, 260), name)
    for k, py, sc in grid_markers(im, name, lb, (141, 96, 784, 548), xs, thr=0.3):
        cx = xs[k]
        boxes.append((cx - lb[2] / 2 - 5, py - lb[3] / 2 - 5, cx + lb[2] / 2 + 5, py + lb[3] / 2 + 5))
for name, V in {"red": 1.7, "blue": 1.8, "green": 1.9, "darkred": 2.0}.items():
    m = score(im, name) > 0.45
    m[100:335, 425:790] = False
    m[95:265, 140:225] = False
    for bx0, by0, bx1, by1 in boxes:
        m[int(by0):int(by1) + 1, int(bx0):int(bx1) + 1] = False
    pts = []
    for x in range(150, 785, 2):
        idx = np.where(m[96:548, x])[0]
        if len(idx) == 0:
            continue
        grp = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
        if len(grp) != 1 or len(grp[0]) > 8:
            continue
        py = grp[0].mean() + 96
        pts.append((1 / 10 ** (-3 + (x - 139) / 216.0), 10 ** (2 - (py - 94.5) / 180.5)))
    pts = np.array(sorted(pts))
    lj = np.log(pts[:, 1])
    med = pd.Series(lj).rolling(5, center=True, min_periods=1).median().to_numpy()
    for T, J in pts[np.abs(lj - med) < 0.08]:     # drop stray pixels (ticks, marker edges)
        rows.append(dict(fig="11sim", stack="IL_3nm", **{"d (nm)": 3.0, "V (V)": V, "T (K)": round(T, 2),
                         "J (A/cm2)": J, "score": np.nan}))

# ---------------- Fig. 1(a): measured nMOS lines, three stacks ----------------
im = page_image(doc, 1)
# per panel: px at 0 V, px per V, column limits; y: log10 J = -(py - 23) / 58
PANELS = {"SiO2_2nm": (141.5, 211.0, 144, 392, 2.0), "IL_3nm": (416.0, 210.5, 419, 665, 3.0),
          "IL_5nm": (689.5, 210.0, 693, 939, 5.0)}
S = {n: score(im, n) for n in T_OF}
for n in S:
    S[n][430:592, 225:335] = 0  # legend of the first panel
for stack, (x0, k, a, b, d) in PANELS.items():
    for name, T in T_OF.items():
        m = S[name] > 0.45
        for V in np.round(np.arange(0.0, 1.2001, 0.025), 3):
            x = int(round(x0 + k * V))
            if x < a or x > b:
                continue
            idx = np.where(m[25:601, x - 1:x + 2].any(1))[0]
            if len(idx) == 0:
                continue
            grp = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
            if len(grp) != 1 or len(grp[0]) > 9:
                continue  # crossing, overlap or steep step: ambiguous
            py = grp[0].mean() + 25
            rows.append(dict(fig="1a", stack=stack, **{"d (nm)": d, "V (V)": V, "T (K)": T,
                             "J (A/cm2)": 10 ** (-(py - 23) / 58), "score": np.nan}))

df = pd.DataFrame(rows)
df["I (A)"] = df["J (A/cm2)"] * AREA_CM2
df = df.sort_values(["fig", "stack", "T (K)", "V (V)"]).reset_index(drop=True)
df.to_csv("hfo2_vandelli2011.csv", index=False, float_format="%.6g")
print(df.groupby(["fig", "stack", "T (K)"]).size().to_string())

"""Run next to a copy of the review PDF named rpp2005.pdf (W. Wang, T. Lee, M. A. Reed,
Rep. Prog. Phys. 68, 523 (2005)). Writes rpp_fig3b_C12_IVT_vector.csv."""
"""Exact extraction of marker positions from the vector figures of Wang, Lee & Reed,
Rep. Prog. Phys. 68, 523 (2005)."""
import pymupdf, numpy as np, pandas as pd

doc = pymupdf.open("rpp2005.pdf")


def markers(page, frame, maxsize=6.0):
    """Centres, sizes and shape signature of every small path strictly inside a plot frame."""
    x0, y0, x1, y1 = frame
    out = []
    for dr in doc[page - 1].get_drawings():
        r = dr["rect"]
        if r.width > maxsize or r.height > maxsize or r.width < 1.0:
            continue
        cx, cy = (r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2
        if x0 + 0.5 < cx < x1 - 0.5 and y0 + 0.5 < cy < y1 - 0.5:
            sig = ("".join(it[0] for it in dr["items"]), dr.get("fill") is not None)
            out.append((cx, cy, r.width, r.height, sig))
    return out


def lin(p_ref, v_ref):
    a, b = np.polyfit(p_ref, v_ref, 1)
    return lambda p: a * np.asarray(p) + b


def dedupe(df, tol):
    """Merge fill + outline paths of the same marker (centres closer than tol in plot units)."""
    keep = []
    for _, g in df.groupby("T"):
        g = g.sort_values("lnI")
        used = np.zeros(len(g), bool)
        for i in range(len(g)):
            if used[i]: continue
            same = (np.abs(g.lnI.values - g.lnI.values[i]) < tol) & (np.abs(g.T_raw.values - g.T_raw.values[i]) < 1.0)
            used |= same
            keep.append(g.iloc[i])
    return pd.DataFrame(keep)


if __name__ == '__main__':
    # ---------------- Fig. 3(b): ln I vs 1/T, C12, 0.1-1.0 V ----------------------------------
    fx = lin([293.8, 316.8, 339.7, 362.7, 385.7, 408.6, 431.5], [0.002, 0.004, 0.006, 0.008, 0.010, 0.012, 0.014])
    fy = lin([99.1, 119.3, 139.5, 159.7, 179.9, 200.2], [-17, -18, -19, -20, -21, -22])
    mk = markers(9, (293.8, 99.2, 431.6, 210.5))
    pts = pd.DataFrame([(1 / fx(cx), fy(cy), w, h, s) for cx, cy, w, h, s in mk], columns=["T_raw", "lnI", "w", "h", "sig"])
    pts["T"] = (np.round(pts.T_raw / 10) * 10).astype(int)
    print("Fig 3b markers:", len(pts), "T values:", sorted(pts["T"].unique()))
    print("max |T_raw - T|:", round(float((pts.T_raw - pts["T"]).abs().max()), 2))
    print(pts.groupby("T").size().to_dict())
    print(pts.sig.value_counts().to_dict())
    pts.to_pickle("fig3b_raw.pkl")

    V_rows = np.round(np.arange(1.0, 0.05, -0.1), 1)
    u = dedupe(pts, 0.02)
    print("after merge:", u.groupby("T").size().value_counts().to_dict())
    rows = []
    for T, g in u.groupby("T"):
        g = g.sort_values("lnI", ascending=False)
        assert len(g) == 10, (T, len(g))
        rows += [(V, T, l) for V, l in zip(V_rows, g.lnI)]
    f3 = pd.DataFrame(rows, columns=["V", "T", "lnI"])
    f3.to_csv("rpp_fig3b_C12_IVT_vector.csv", index=False)
    # compare with the raster digitisation of the 2003 paper
    import os
    if not os.path.exists("wlr_fig4a_C12_IVT.csv"):   # optional raster digitisation of PRB 68, 035416 Fig. 4a
        raise SystemExit
    r = pd.read_csv("wlr_fig4a_C12_IVT.csv")
    m = r.merge(f3, on=["V", "T"], suffixes=("_raster", "_vector"))
    dd = m.lnI_raster - m.lnI_vector
    print(f"raster vs vector: n={len(m)}, mean diff {dd.mean():+.3f}, rms {np.sqrt((dd**2).mean()):.3f}, max {dd.abs().max():.3f}")

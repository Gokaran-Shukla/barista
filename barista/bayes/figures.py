"""Figures for the Bayesian comparison: evidence, corner plot, posterior predictive check.

Same conventions as :mod:`barista.plots`: journal column widths, inward ticks, panel labels,
temperature on the purple ramp, measured data as open markers and model bands as fills.
"""
from __future__ import annotations

import os

import numpy as np
from matplotlib.ticker import MaxNLocator

from ..plots import Style, _save, panel_label, ACCENT, OTHER, INK, INK2, _ramp, plt
from .checks import posterior_predictive


def _split(path):
    return os.path.dirname(path) or ".", os.path.basename(path)


def evidence_figure(run, path, style: Style = None):
    """Horizontal bars of ln B relative to the best model, with ln Z errors and Jeffreys bands."""
    style = style or Style(formats=("pdf", "png"))
    t = run.table
    t = t[np.isfinite(t.lnZ)]
    with style.ctx():
        fig, ax = plt.subplots(figsize=(style.single, 0.6 + 0.22 * len(t)))
        y = np.arange(len(t))[::-1]
        lb = -t.lnB_vs_best.to_numpy()
        cols = [ACCENT] + [OTHER] * (len(t) - 1)
        logx = lb.max() > 30
        floor = 0.3 if logx else 0.0
        ax.barh(y, np.maximum(lb, floor) - floor, left=floor, xerr=t.dlnZ_err.to_numpy(), color=cols, height=0.65,
                error_kw=dict(lw=0.6, capsize=1.5, ecolor=INK2))
        ax.set_yticks(y)
        ax.set_yticklabels(t.mechanism.to_list())
        ax.tick_params(axis="y", which="minor", left=False, right=False)
        for x in (1, 3, 5):                       # Kass–Raftery: positive / strong / very strong
            ax.axvline(x, color=INK2, lw=0.4, ls=":")
        if logx:
            ax.set_xscale("log")
            ax.set_xlim(floor, lb.max() * 2)
        else:
            ax.set_xlim(0, max(8.0, lb.max() * 1.15))
        ax.set_xlabel(r"ln $B$ (best model over this one)")
        return _save(fig, *_split(path), style)


def corner_figure(result, path, style: Style = None, max_params: int = 6, bins: int = 30):
    """Corner plot of the equal-weight posterior samples (1D histograms and 2D density)."""
    style = style or Style(formats=("pdf", "png"))
    names = result.names[:max_params]
    s = result.samples[:, :len(names)]
    k = len(names)
    with style.ctx():
        size = min(style.double, max(style.single, 1.15 * k))
        fig, axes = plt.subplots(k, k, figsize=(size, size), squeeze=False,
                                 gridspec_kw=dict(hspace=0.06, wspace=0.06))
        fig.set_layout_engine("none")
        for i in range(k):
            for j in range(k):
                ax = axes[i, j]
                if j > i:
                    ax.axis("off")
                    continue
                if i == j:
                    ax.hist(s[:, i], bins=bins, histtype="step", color=ACCENT, lw=0.8)
                    for q in np.quantile(s[:, i], [0.16, 0.5, 0.84]):
                        ax.axvline(q, color=INK2, lw=0.5, ls="--" if q != np.median(s[:, i]) else "-")
                    ax.set_yticks([])
                else:
                    ax.hist2d(s[:, j], s[:, i], bins=bins, cmap="Blues")
                if i < k - 1:
                    ax.set_xticklabels([])
                else:
                    ax.set_xlabel(names[j])
                if i != j:
                    if j == 0:
                        ax.set_ylabel(names[i])
                    else:
                        ax.set_yticklabels([])
                ax.tick_params(labelsize=style.fs - 2)
                ax.xaxis.set_major_locator(MaxNLocator(3))
                if i != j:
                    ax.yaxis.set_major_locator(MaxNLocator(3))
                if i == k - 1:
                    for lab in ax.get_xticklabels():
                        lab.set_rotation(40); lab.set_ha("right")
        return _save(fig, *_split(path), style)


def ppc_figure(model, result, data, path, style: Style = None, n_draws: int = 200):
    """(a) data with the 68/95 % posterior predictive bands per curve; (b) standardised residuals vs V."""
    style = style or Style(formats=("pdf", "png"))
    pp = posterior_predictive(model, result, data, n_draws)
    rep, mu = pp["rep"], pp["mu"]
    lo95, lo68, med, hi68, hi95 = np.quantile(rep, [0.025, 0.16, 0.5, 0.84, 0.975], axis=0)
    resid = (data.lnI - np.median(mu, axis=0)) / np.median(pp["sigma"])
    key = np.stack([data.group, data.T, np.round(data.d * 1e12)], axis=1)
    curves = np.unique(key, axis=0)
    Ts = np.unique(data.T)
    tcol = dict(zip(Ts, _ramp("Purples", len(Ts))))
    with style.ctx():
        fig, (a, b) = plt.subplots(1, 2, figsize=(style.double, 0.42 * style.double))
        for c in curves:
            m = np.all(key == c, axis=1)
            o = np.argsort(data.V[m])
            V = data.V[m][o]; col = tcol[c[1]]
            a.fill_between(V, np.exp(lo95[m][o]), np.exp(hi95[m][o]), color=col, alpha=0.18, lw=0)
            a.fill_between(V, np.exp(lo68[m][o]), np.exp(hi68[m][o]), color=col, alpha=0.35, lw=0)
            a.plot(V, np.exp(data.lnI[m][o]), "o", mfc="none", mec=col, mew=0.6, ms=2.4)
            b.plot(V, resid[m][o], "-o", color=col, lw=0.5, ms=1.8)
        a.set_xscale("log"); a.set_yscale("log")
        a.set_xlabel(r"$V$ (V)"); a.set_ylabel(r"$I$ (A)")
        b.set_xscale("log")
        b.axhline(0, color=INK, lw=0.5)
        for yv in (-2, 2):
            b.axhline(yv, color=INK2, lw=0.4, ls=":")
        b.set_xlabel(r"$V$ (V)"); b.set_ylabel(r"$(\ln I - \mu)/\sigma$")
        if len(Ts) > 1:
            sm = plt.cm.ScalarMappable(cmap="Purples", norm=plt.Normalize(Ts.min(), Ts.max()))
            fig.colorbar(sm, ax=b, label=r"$T$ (K)", fraction=0.05, pad=0.02)
        panel_label(a, 0, style); panel_label(b, 1, style)
        return _save(fig, *_split(path), style)

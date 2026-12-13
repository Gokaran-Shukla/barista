"""Posterior predictive checks: does the winning mechanism actually describe the data?

The evidence ranks the mechanisms that were offered; it cannot say whether the best of
them is adequate. A posterior predictive check (Gelman, Meng & Stern, Stat. Sinica 6, 733
(1996)) answers that: draw θ, the prefactor and the noise level from the posterior,
simulate replicate data, and ask whether the measured data look like a typical replicate.

Two discrepancies are used:

* χ² = Σ (y − μ)²/σ²: the overall scatter. With σ inferred from the same data this is
  rarely extreme; it flags outliers and wrong error models.
* ρ, the lag-1 correlation of the residuals along each I(V) curve (sorted by bias),
  pooled over curves. A mechanism with the wrong functional form leaves smooth, same-sign
  residual runs, so ρ ≫ 0 for the data but ρ ≈ 0 for replicates: this is the sensitive test
  of "a good fit is not proof". Correlated measurement errors (digitised curves, slow drift)
  also raise ρ, so a low p_ρ means "systematic misfit or correlated noise", and both are worth
  knowing.

Posterior predictive p-values p = P(T(y_rep, θ) ≥ T(y, θ) | y) near 0 (or near 1 for χ²) mean
the model does not reproduce that feature of the data.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .model import BayesData, BayesModel
from .samplers import BayesResult


def _curve_order(data: BayesData):
    """Indices sorted by (group, T, d, V) and a mask of consecutive pairs within one curve."""
    order = np.lexsort((data.V, data.d, data.T, data.group))
    key = np.stack([data.group[order], data.T[order], data.d[order]], axis=1)
    same = np.all(key[1:] == key[:-1], axis=1)
    return order, same


def _lag1(r, order, same):
    rs = r[order]
    a, b = rs[:-1][same], rs[1:][same]
    if a.size < 3:
        return np.nan
    a = a - a.mean(); b = b - b.mean()
    den = np.sqrt(np.sum(a * a) * np.sum(b * b))
    return float(np.sum(a * b) / den) if den > 0 else np.nan


def posterior_predictive(model: BayesModel, result: BayesResult, data: BayesData,
                         n_draws: int = 300, seed: int = 0):
    """Posterior draws of the mean ln I (μ), noise σ and one replicate data set per draw.

    Returns dict with arrays ``mu`` (n_draws, n), ``sigma`` (n_draws,), ``rep`` (n_draws, n).
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(result.samples), size=min(n_draws, len(result.samples)), replace=False)
    mus, sig, reps = [], [], []
    for i in idx:
        th = result.samples[i]
        c, s = model.nuisance(th, data, rng)
        mu = model.predict_lnI(th, data, c)
        mus.append(mu); sig.append(s)
        reps.append(mu + s * rng.standard_normal(data.n))
    return dict(mu=np.array(mus), sigma=np.array(sig), rep=np.array(reps))


def ppc(model: BayesModel, result: BayesResult, data: BayesData, n_draws: int = 300,
        seed: int = 0, alpha: float = 0.01) -> dict:
    """Posterior predictive check. Returns coverage, p-values and a one-line verdict."""
    pp = posterior_predictive(model, result, data, n_draws, seed)
    mu, sig, rep = pp["mu"], pp["sigma"], pp["rep"]
    y = data.lnI
    order, same = _curve_order(data)
    chi_obs = np.sum((y[None, :] - mu) ** 2, axis=1) / sig**2
    chi_rep = np.sum((rep - mu) ** 2, axis=1) / sig**2
    rho_obs = np.array([_lag1(y - m, order, same) for m in mu])
    rho_rep = np.array([_lag1(r - m, order, same) for r, m in zip(rep, mu)])
    p_chi = float(np.mean(chi_rep >= chi_obs))
    ok = np.isfinite(rho_obs) & np.isfinite(rho_rep)
    p_rho = float(np.mean(rho_rep[ok] >= rho_obs[ok])) if ok.any() else np.nan
    lo95, hi95 = np.quantile(rep, [0.025, 0.975], axis=0)
    lo68, hi68 = np.quantile(rep, [0.16, 0.84], axis=0)
    cov95 = float(np.mean((y >= lo95) & (y <= hi95)))
    cov68 = float(np.mean((y >= lo68) & (y <= hi68)))
    worst = int(np.argmax(np.abs(y - np.median(mu, axis=0)) / np.median(sig)))
    if np.isfinite(p_rho) and p_rho < alpha:
        verdict = ("SYSTEMATIC MISFIT: residuals run in smooth same-sign stretches along the curves "
                   "(wrong functional form, a missing channel, or correlated measurement errors)")
    elif p_chi < alpha or p_chi > 1 - alpha:
        verdict = "SCATTER MISMATCH: the residual scatter is not what the noise model predicts (outliers?)"
    else:
        verdict = "ADEQUATE: the data look like typical replicates of the model"
    return dict(key=result.key, n=data.n, coverage68=cov68, coverage95=cov95, p_chi2=p_chi,
                p_autocorr=p_rho, rho_data=float(np.nanmedian(rho_obs)), sigma=float(np.median(sig)),
                worst_point=dict(V=float(data.V[worst]), T=float(data.T[worst]), d_nm=float(data.d[worst] * 1e9)),
                verdict=verdict)


def check_all(run, specs: Optional[list] = None, n_draws: int = 300, seed: int = 0) -> dict:
    """PPC for the given models of a :class:`~barista.bayes.run.ComparisonRun` (default: the best two)."""
    specs = specs or list(run.table.key.head(2))
    return {s: ppc(run.model(s), run.result(s), run.data, n_draws, seed) for s in specs}

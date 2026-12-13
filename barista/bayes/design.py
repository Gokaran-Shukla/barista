"""Which measurement would best tell the competing mechanisms apart? (Bayesian design)

For every candidate condition (V, T, d) each model's posterior gives a predictive
distribution of ln I, approximated as Gaussian with mean μ_i and variance
v_i = Var_θ[μ_i] + E[σ²] (parameter uncertainty plus measurement noise). The Box–Hill
discrimination criterion (G. E. P. Box and W. J. Hill, Technometrics 9, 57 (1967))

    D = ½ Σ_i Σ_j P_i P_j [ (v_i − v_j)² / (v_i v_j) + (μ_i − μ_j)² (1/v_i + 1/v_j) ]

weights the symmetrised Kullback–Leibler divergence between each pair of predictive
distributions by the current posterior model probabilities P_i. It is the expected
information a single new point brings about *which* model is true: D ≈ 0 where the models
predict the same current, and D is large where they disagree by more than their combined
uncertainty. Conditions whose predicted current falls outside the instrument range are dropped.

    >>> from barista.bayes.design import suggest
    >>> table = suggest(run)               # run = barista.bayes.run.run_comparison(...)
    >>> table.head()                       # V, T, d_nm, D, which axis is new, per-model predictions
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from .model import BayesData, BayesModel
from .samplers import BayesResult


def predictive_moments(model: BayesModel, result: BayesResult, data: BayesData, cand: BayesData,
                       n_draws: int = 150, seed: int = 0, group: int = 0):
    """Mean and total variance of ln I at the candidate points under one model's posterior.

    The prefactor is drawn from its conditional posterior given the fitted ``data`` and the
    value for prefactor group ``group`` is used at the candidate points.
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(result.samples), size=min(n_draws, len(result.samples)), replace=False)
    mus, s2 = [], []
    for i in idx:
        th = result.samples[i]
        c, s = model.nuisance(th, data, rng)
        c = np.atleast_1d(c)
        cg = float(c[min(group, len(c) - 1)])
        with np.errstate(all="ignore"):
            mus.append(model.predict_lnI(th, cand, cg))
        s2.append(s * s)
    mus = np.array(mus)
    mus = np.where(np.isfinite(mus), mus, np.nan)
    mean = np.nanmean(mus, axis=0)
    var = np.nanvar(mus, axis=0) + float(np.mean(s2))
    return mean, var


def box_hill(means, variances, probs) -> np.ndarray:
    """Box–Hill criterion for K models at M points: means, variances (K, M); probs (K,)."""
    m = np.asarray(means, float); v = np.asarray(variances, float); P = np.asarray(probs, float)
    D = np.zeros(m.shape[1])
    for i in range(len(P)):
        for j in range(len(P)):
            if i == j:
                continue
            D += P[i] * P[j] * ((v[i] - v[j]) ** 2 / (v[i] * v[j])
                                + (m[i] - m[j]) ** 2 * (1.0 / v[i] + 1.0 / v[j]))
    return 0.5 * D


def default_grid(data: BayesData, nV: int = 12, nT: int = 8, extend: float = 2.0,
                 T_floor: float = 4.2, T_ceiling: Optional[float] = None) -> pd.DataFrame:
    """Candidate (V, T, d): the measured bias range stretched by ``extend`` either way, the
    measured temperatures plus a log grid from max(T_floor, T_min/2) to 1.5 × T_max, the measured
    thicknesses plus one thinner and one thicker."""
    V = np.geomspace(data.V.min() / extend, data.V.max() * extend, nV)
    Tm = np.unique(data.T)
    Thi = T_ceiling if T_ceiling is not None else 1.5 * Tm.max()
    Tlo = max(T_floor, Tm.min() / 2.0)
    T = np.unique(np.concatenate([Tm, np.geomspace(Tlo, Thi, nT)]).round(1))
    dm = np.unique(np.round(data.d * 1e9, 4))
    d = np.unique(np.concatenate([dm, [dm.min() / 1.5, dm.max() * 1.5]]).round(4))
    VV, TT, DD = np.meshgrid(V, T, d, indexing="ij")
    return pd.DataFrame(dict(V=VV.ravel(), T=TT.ravel(), d_nm=DD.ravel()))


def suggest(run, specs: Optional[list] = None, grid: Optional[pd.DataFrame] = None,
            area_m2: Optional[float] = None, i_min: float = 1e-14, i_max: float = 1e-1,
            n_draws: int = 150, seed: int = 0, group: int = 0, weights: str = "posterior") -> pd.DataFrame:
    """Rank candidate measurements by the Box–Hill criterion.

    ``run`` is a :class:`~barista.bayes.run.ComparisonRun`. ``specs`` defaults to every model
    with posterior probability above 1e-4 (at least the best two). ``grid`` is a DataFrame
    with columns V, T, d_nm (default :func:`default_grid`). The current at each candidate is
    predicted with the best model for ``area_m2`` (default: the median measured area), and
    candidates outside [i_min, i_max] amperes are dropped as unmeasurable.

    ``weights``: 'posterior' (Box–Hill: the current model probabilities) or 'equal' (where would
    the models differ most if they were equally probable; useful when the evidence is already
    decisive and you want the measurement that would confirm it independently).
    """
    tab = run.table
    if specs is None:
        keep = tab[tab.P_model > 1e-4]
        specs = list(keep.key) if len(keep) >= 2 else list(tab.key.head(2))
    if len(specs) < 2:
        raise ValueError("design needs at least two competing models")
    if weights == "equal":
        P = np.ones(len(specs))
    else:
        P = np.array([float(tab.set_index("key").P_model[s]) for s in specs])
    P = P / P.sum()
    data = run.data
    grid = default_grid(data) if grid is None else grid.reset_index(drop=True)
    area = float(np.median(data.area)) if area_m2 is None else float(area_m2)
    cand = BayesData(V=grid.V.to_numpy(float), T=grid["T"].to_numpy(float),
                     d=grid.d_nm.to_numpy(float) * 1e-9, area=np.full(len(grid), area),
                     lnI=np.zeros(len(grid)))
    means, vars_ = [], []
    for s in specs:
        mu, v = predictive_moments(run.model(s), run.result(s), data, cand, n_draws, seed, group)
        means.append(mu); vars_.append(v)
    means = np.array(means); vars_ = np.array(vars_)
    D = box_hill(np.nan_to_num(means, nan=0.0), np.where(np.isfinite(vars_), vars_, 1.0), P)
    D = np.where(np.all(np.isfinite(means), axis=0), D, np.nan)
    out = grid.copy()
    out["D"] = D
    out["I_pred"] = np.exp(means[0])                     # best model's prediction
    for s, mu in zip(specs, means):
        out[f"lnI[{s}]"] = mu
    Tm = np.unique(data.T); dm = np.unique(np.round(data.d * 1e9, 4))
    newT = ~np.isin(out["T"].round(1), Tm.round(1))
    newd = ~np.isin(out.d_nm.round(4), dm)
    newV = (out.V < data.V.min()) | (out.V > data.V.max())
    out["new_axis"] = np.select([newT & newd, newT, newd, newV], ["T and d", "temperature", "thickness", "bias"],
                                default="inside measured window")
    ok = np.isfinite(out.D) & (out.I_pred >= i_min) & (out.I_pred <= i_max)
    out = out[ok].sort_values("D", ascending=False).reset_index(drop=True)
    out.attrs["models"] = specs
    out.attrs["probs"] = P.tolist()
    out.attrs["weights"] = weights
    return out


def best_per_axis(table: pd.DataFrame) -> pd.DataFrame:
    """The most informative candidate on each kind of new axis (bias, temperature, thickness)."""
    return table.groupby("new_axis", sort=False).head(1).reset_index(drop=True)

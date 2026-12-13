"""Model comparison from nested-sampling evidences."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..models import short_name


def jeffreys(dlnz: float) -> str:
    """Kass–Raftery reading of ln B (evidence against the model, relative to the best)."""
    b = abs(dlnz)
    if b < 1.0:
        return "not worth more than a bare mention"
    if b < 3.0:
        return "positive"
    if b < 5.0:
        return "strong"
    return "very strong"


def compare(results, prior_odds=None) -> pd.DataFrame:
    """Table of ln Z, ln B relative to the best model, and posterior model probabilities.

    ``prior_odds``: optional {key: prior probability}; equal prior probabilities otherwise.
    The uncertainty of each posterior probability is propagated from the ln Z errors by
    resampling ln Z ~ N(ln Z, δ ln Z²).
    """
    keys = [r.key for r in results]
    lz = np.array([r.logz for r in results], float)
    # a model whose prefactor cannot reach the measured current at any θ returns the
    # likelihood floor everywhere: its evidence is zero for practical purposes
    excluded = lz < -1e299
    lz = np.where(excluded, -np.inf, lz)
    dz = np.array([r.logzerr for r in results])
    if prior_odds is None:
        lp = np.zeros(len(results))
    else:
        lp = np.log(np.array([prior_odds.get(k, 1.0) for k in keys]))
    post = lz + lp
    post = np.exp(post - np.max(post)); post /= post.sum()
    rng = np.random.default_rng(0)
    draws = np.where(excluded, -np.inf, rng.normal(np.where(excluded, 0, lz), dz, size=(4000, len(lz)))) + lp
    draws = np.exp(draws - draws.max(axis=1, keepdims=True)); draws /= draws.sum(axis=1, keepdims=True)
    best = int(np.argmax(lz))
    rows = []
    for i, r in enumerate(results):
        dl = lz[i] - lz[best]
        rows.append(dict(
            mechanism=short_name(r.key.split("+")[0]) + (" ∥ " + short_name(r.key.split("+")[1]) if "+" in r.key else ""),
            key=r.key, k=len(r.names), lnZ=lz[i], dlnZ_err=dz[i], lnB_vs_best=dl,
            P_model=post[i], P_lo=np.quantile(draws[:, i], 0.16), P_hi=np.quantile(draws[:, i], 0.84),
            max_lnL=r.loglike_max,
            verdict="best" if i == best else ("excluded: prefactor outside its prior range" if excluded[i] else jeffreys(dl))))
    return pd.DataFrame(rows).sort_values("lnZ", ascending=False).reset_index(drop=True)

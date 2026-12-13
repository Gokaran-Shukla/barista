"""Bayesian mechanism identification for BARISTA (Paper 1).

Evidence-based model comparison and full posteriors for the transport mechanisms in
:mod:`barista.models`, with the prefactor and noise level integrated out analytically.

    >>> from barista.bayes import BayesData, BayesModel, run_nested, compare
    >>> data = BayesData.from_frame(df, area_m2=1e-10)
    >>> res = [run_nested(BayesModel(k, dev), data) for k in ("poole_frenkel", "schottky")]
    >>> compare(res)
"""
from .model import BayesData, BayesModel, TwoChannelModel, Prior
from .samplers import BayesResult, run_nested, run_emcee, gelman_rubin
from .compare import compare, jeffreys

__all__ = ["BayesData", "BayesModel", "TwoChannelModel", "Prior", "BayesResult",
           "run_nested", "run_emcee", "gelman_rubin", "compare", "jeffreys"]

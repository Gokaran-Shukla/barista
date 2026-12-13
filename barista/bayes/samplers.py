"""Nested sampling (evidence + posterior) and MCMC (cross-check) for BayesModel."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .model import BayesData, BayesModel


@dataclass
class BayesResult:
    key: str
    names: list
    logz: float
    logzerr: float
    samples: np.ndarray            # equal-weight posterior samples (n, ndim)
    loglike_max: float
    theta_map: np.ndarray          # sample with the highest posterior density
    n_data: int
    ncall: int
    seconds: float
    sampler: str = "dynesty"
    extra: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    def quantiles(self, q=(0.16, 0.5, 0.84)) -> dict:
        return {n: np.quantile(self.samples[:, i], q) for i, n in enumerate(self.names)}

    def summary(self) -> str:
        lines = [f"{self.key}: ln Z = {self.logz:.2f} ± {self.logzerr:.2f}  "
                 f"(max ln L = {self.loglike_max:.2f}, {self.ncall} likelihood calls, {self.seconds:.0f} s)"]
        for n, (lo, med, hi) in self.quantiles().items():
            lines.append(f"    {n:>10s} = {med:.4g}  (+{hi - med:.2g} / −{med - lo:.2g})")
        return "\n".join(lines)


def run_nested(model: BayesModel, data: BayesData, nlive: int = 500, dlogz: float = 0.1,
               sample: str = "auto", bound: str = "multi", seed: int = 0,
               pool=None, queue_size: Optional[int] = None, print_progress: bool = False,
               maxcall: Optional[int] = None) -> BayesResult:
    """Static nested sampling with dynesty. Returns evidence and equal-weight samples."""
    import dynesty
    from dynesty.utils import resample_equal

    rng = np.random.default_rng(seed)

    def loglike(theta):
        return model.log_likelihood(theta, data)

    if sample == "auto":
        # uniform sampling inside ellipsoids is efficient in 1-2 dimensions; slice
        # sampling copes better with the curved, correlated posteriors of 3+ parameters
        sample = "unif" if model.ndim <= 2 else "rslice"
    t0 = time.time()
    sampler = dynesty.NestedSampler(loglike, model.prior_transform, model.ndim, nlive=nlive,
                                    bound=bound, sample=sample, rstate=rng, pool=pool,
                                    queue_size=queue_size)
    sampler.run_nested(dlogz=dlogz, print_progress=print_progress, maxcall=maxcall)
    res = sampler.results
    w = np.exp(res.logwt - res.logz[-1])
    w /= w.sum()
    eq = resample_equal(res.samples, w, rstate=rng)
    i_max = int(np.argmax(res.logl))
    return BayesResult(key=model.key, names=list(model.names), logz=float(res.logz[-1]),
                       logzerr=float(res.logzerr[-1]), samples=eq, loglike_max=float(res.logl[i_max]),
                       theta_map=np.array(res.samples[i_max]), n_data=data.n, ncall=int(np.sum(res.ncall)),
                       seconds=time.time() - t0, extra={"dynesty": res})


def run_emcee(model: BayesModel, data: BayesData, nwalkers: int = 32, nsteps: int = 4000,
              burn: int = 1000, thin: int = 5, start: Optional[np.ndarray] = None, seed: int = 0,
              pool=None) -> BayesResult:
    """Affine-invariant MCMC as an independent cross-check of the nested-sampling posterior.

    Returns the integrated autocorrelation time per parameter in ``extra['tau']``; the
    chain is long enough when nsteps > 50 τ.
    """
    import emcee

    rng = np.random.default_rng(seed)
    if start is None:
        u = rng.uniform(0.2, 0.8, size=model.ndim)
        start = model.prior_transform(u)
    scale = np.array([1e-3 * (p.hi - p.lo) if not p.log else 1e-3 * start[i]
                      for i, p in enumerate(model.priors)])
    p0 = start + scale * rng.standard_normal((nwalkers, model.ndim))
    for i, p in enumerate(model.priors):
        p0[:, i] = np.clip(p0[:, i], p.lo + 1e-9 * (p.hi - p.lo), p.hi - 1e-9 * (p.hi - p.lo))

    t0 = time.time()
    sampler = emcee.EnsembleSampler(nwalkers, model.ndim, model.log_posterior, args=(data,), pool=pool)
    sampler.run_mcmc(p0, nsteps, progress=False)
    chain = sampler.get_chain(discard=burn, thin=thin, flat=True)
    lp = sampler.get_log_prob(discard=burn, thin=thin, flat=True)
    try:
        tau = sampler.get_autocorr_time(discard=burn, quiet=True)
    except Exception:
        tau = np.full(model.ndim, np.nan)
    i = int(np.argmax(lp))
    return BayesResult(key=model.key, names=list(model.names), logz=np.nan, logzerr=np.nan,
                       samples=chain, loglike_max=float(model.log_likelihood(chain[i], data)),
                       theta_map=chain[i], n_data=data.n, ncall=nwalkers * nsteps,
                       seconds=time.time() - t0, sampler="emcee",
                       extra={"tau": tau, "acceptance": float(np.mean(sampler.acceptance_fraction))})


def gelman_rubin(chains: np.ndarray) -> np.ndarray:
    """Split-R̂ for an array of shape (n_chains, n_steps, ndim)."""
    m, n, k = chains.shape
    half = n // 2
    split = np.concatenate([chains[:, :half], chains[:, half:2 * half]], axis=0)
    m2 = split.shape[0]
    means = split.mean(axis=1)
    W = split.var(axis=1, ddof=1).mean(axis=0)
    B = half * means.var(axis=0, ddof=1)
    var = (half - 1) / half * W + B / half
    return np.sqrt(var / W)

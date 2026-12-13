"""Bayesian likelihood and priors for BARISTA mechanisms.

Data model
----------
For every measured point i (bias V_i, temperature T_i, thickness d_i, area A_i),

    ln I_i = ln J(V_i, T_i, d_i; θ) + ln A_i + c + ε_i,      ε_i ~ N(0, σ²),

where θ are the physical parameters of the mechanism, c = ln(10) · (log10 prefactor)
is the mechanism's pure prefactor (the parameter flagged ``profile=True`` in
:mod:`barista.models`), and σ is a multiplicative (log-space) noise level that is the
same for every point.

Analytic marginalisation
------------------------
Both nuisance parameters are integrated out exactly, which leaves only the physical
parameters for the sampler:

* c has a uniform prior over [c_lo, c_hi] (the prefactor bounds of the mechanism).
  These bounds span tens of decades, so the Gaussian mass in c lies inside them and
  the truncation is neglected (it is checked, and -inf is returned if the best c falls
  outside the prior range).
* σ has a log-uniform prior on [σ_lo, σ_hi]; the integral is an incomplete gamma
  function.

With r_i = ln I_i − ln J_i − ln A_i, S = Σ (r_i − r̄)², n points and k = (n − 1)/2,

    ln L(θ) = −k ln π − ½ ln n − ln W − ln ln(σ_hi/σ_lo) − ln 2 − k ln S + ln Γ(k)
              + ln[P(k, S/2σ_lo²) − P(k, S/2σ_hi²)],

with W = c_hi − c_lo and P the regularised lower incomplete gamma function. A model
without a prefactor parameter uses S = Σ r_i², k = n/2 and drops the ½ ln n and ln W
terms.

With G measurement groups (sessions or devices, ``BayesData.group``), each group has its
own prefactor c_g; then S = Σ_i (r_i − r̄_{g(i)})², k = (n − G)/2, and the ½ ln n and ln W
terms become ½ Σ_g ln n_g and G ln W.

Because the nuisance integrals are exact, ``ln Z`` from nested sampling over θ is the
full marginal likelihood (Bayesian evidence) of the mechanism.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from scipy.special import gammainc, gammaln

from ..device import DeviceInfo
from ..models import REGISTRY
from ..models.base import LN10, Mechanism, Param


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
@dataclass
class BayesData:
    """Positive-bias I(V, T, d) points in SI units (d in metres, area in m²)."""
    V: np.ndarray
    T: np.ndarray
    d: np.ndarray
    area: np.ndarray
    lnI: np.ndarray
    group: Optional[np.ndarray] = None   # integer label per point; each group gets its own prefactor

    def __post_init__(self):
        if self.group is None:
            self.group = np.zeros(len(self.V), dtype=int)
        self.group = np.asarray(self.group)
        _, self.group = np.unique(self.group, return_inverse=True)   # relabel 0..G-1

    @property
    def n_groups(self) -> int:
        return int(self.group.max()) + 1 if len(self.group) else 0

    @classmethod
    def from_frame(cls, df, area_m2: float = 1e-12):
        """Accept BARISTA's long format: 'V (V)', 'I (A)', 'T (K)', 'd (nm)' (or V, I, T, d).

        An optional 'group' column assigns points to measurement sessions or devices; each
        group then has its own (independently marginalised) prefactor.
        """
        cols = {c.split(" ")[0]: c for c in df.columns}
        V = df[cols["V"]].to_numpy(float)
        I = df[cols["I"]].to_numpy(float)
        T = df[cols["T"]].to_numpy(float)
        d = df[cols["d"]].to_numpy(float) * 1e-9
        if "area" in cols:
            A = df[cols["area"]].to_numpy(float)
        else:
            A = np.full_like(V, float(area_m2))
        G = df[cols["group"]].to_numpy() if "group" in cols else np.zeros(len(V), int)
        keep = (V > 0) & (I > 0)
        return cls(V[keep], T[keep], d[keep], A[keep], np.log(I[keep]), G[keep])

    @property
    def n(self) -> int:
        return len(self.V)

    def subset(self, mask):
        return BayesData(self.V[mask], self.T[mask], self.d[mask], self.area[mask], self.lnI[mask],
                         self.group[mask])


# ---------------------------------------------------------------------------
# priors
# ---------------------------------------------------------------------------
@dataclass
class Prior:
    """Uniform or log-uniform prior on one physical parameter."""
    name: str
    lo: float
    hi: float
    log: bool = False
    unit: str = ""

    def from_unit(self, u):
        if self.log:
            return float(np.exp(np.log(self.lo) + u * (np.log(self.hi) - np.log(self.lo))))
        return float(self.lo + u * (self.hi - self.lo))

    def logpdf(self, x):
        if not (self.lo <= x <= self.hi):
            return -np.inf
        if self.log:
            return -np.log(x) - np.log(np.log(self.hi / self.lo))
        return -np.log(self.hi - self.lo)


def _default_prior(p: Param, mode: str) -> Prior:
    lo, hi = p.lo, p.hi
    if mode == "sanity" and p.sanity is not None:
        lo, hi = p.sanity
    log = p.log and lo > 0
    return Prior(p.name, float(lo), float(hi), log, p.unit)


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
class BayesModel:
    """A BARISTA mechanism with priors, ready for nested sampling or MCMC.

    Parameters
    ----------
    mechanism : Mechanism or str
        A mechanism from :data:`barista.models.REGISTRY` (or its key).
    dev : DeviceInfo, optional
        Device information (Fermi energy, optical index, ...), passed to ``lnJ``.
    prior : {'sanity', 'bounds'}
        'sanity' (default) uses the physically reasonable range of review Table 18
        where the mechanism defines one, else the fit bounds; 'bounds' always uses the
        fit bounds.
    overrides : dict
        {name: (lo, hi)} or {name: Prior} to replace individual priors.
    fixed : dict
        {name: value} parameters held fixed. Parameters flagged ``fixed_default`` are
        fixed at their initial value unless listed in ``free``.
    free : list
        Names of ``fixed_default`` parameters to sample anyway.
    sigma_range : (float, float)
        Bounds of the log-uniform prior on the log-space noise σ.
    """

    def __init__(self, mechanism, dev: Optional[DeviceInfo] = None, prior: str = "sanity",
                 overrides: Optional[dict] = None, fixed: Optional[dict] = None,
                 free: Optional[list] = None, sigma_range=(1e-3, 3.0)):
        self.mech: Mechanism = REGISTRY[mechanism] if isinstance(mechanism, str) else mechanism
        self.dev = dev or DeviceInfo()
        self.key = self.mech.key
        self.sigma_lo, self.sigma_hi = map(float, sigma_range)
        overrides = overrides or {}
        fixed = dict(fixed or {})
        free = set(free or [])

        self.prefactor: Optional[Param] = None
        self.priors: list[Prior] = []
        self.fixed: dict = {}
        for p in self.mech.params:
            if p.profile:
                self.prefactor = p
                continue
            if p.name in fixed:
                self.fixed[p.name] = float(fixed[p.name])
                continue
            if p.fixed_default and p.name not in free:
                self.fixed[p.name] = float(p.init)
                continue
            ov = overrides.get(p.name)
            if isinstance(ov, Prior):
                pr = ov
            elif ov is not None:
                pr = Prior(p.name, float(ov[0]), float(ov[1]), p.log and ov[0] > 0, p.unit)
            else:
                pr = _default_prior(p, prior)
            self.priors.append(pr)
        self.names = [pr.name for pr in self.priors]
        self.ndim = len(self.priors)

    # -- prior transforms ------------------------------------------------
    def prior_transform(self, u):
        return np.array([pr.from_unit(ui) for pr, ui in zip(self.priors, u)])

    def log_prior(self, theta):
        return float(sum(pr.logpdf(x) for pr, x in zip(self.priors, theta)))

    def params(self, theta) -> dict:
        p = dict(self.fixed)
        p.update(dict(zip(self.names, map(float, theta))))
        return p

    # -- physics ---------------------------------------------------------
    def lnJ(self, theta, data: BayesData):
        return self.mech.lnJ(data.V, data.T, data.d, self.params(theta), self.dev)

    def residuals(self, theta, data: BayesData):
        return data.lnI - self.lnJ(theta, data) - np.log(data.area)

    # -- likelihood --------------------------------------------------------
    def log_likelihood(self, theta, data: BayesData) -> float:
        """ln L(θ) with the prefactor and noise level integrated out exactly."""
        with np.errstate(all="ignore"):
            r = self.residuals(theta, data)
        if not np.all(np.isfinite(r)):
            return -1e300
        n = r.size
        if self.prefactor is not None:
            g = data.group
            G = data.n_groups
            ng = np.bincount(g, minlength=G)
            rbar = np.bincount(g, weights=r, minlength=G) / ng
            c_lo, c_hi = LN10 * self.prefactor.lo, LN10 * self.prefactor.hi
            if np.any(rbar <= c_lo) or np.any(rbar >= c_hi):
                return -1e300
            S = float(np.sum((r - rbar[g]) ** 2))
            k = 0.5 * (n - G)
            const = -0.5 * float(np.sum(np.log(ng))) - G * np.log(c_hi - c_lo)
        else:
            S = float(np.sum(r * r))
            k = 0.5 * n
            const = 0.0
        S = max(S, 1e-300)
        u_hi = S / (2 * self.sigma_lo**2)
        u_lo = S / (2 * self.sigma_hi**2)
        mass = gammainc(k, u_hi) - gammainc(k, u_lo)
        if mass <= 0:
            return -1e300
        return float(-k * np.log(np.pi) + const - np.log(np.log(self.sigma_hi / self.sigma_lo))
                     - np.log(2.0) - k * np.log(S) + gammaln(k) + np.log(mass))

    def log_posterior(self, theta, data: BayesData) -> float:
        lp = self.log_prior(theta)
        if not np.isfinite(lp):
            return -np.inf
        return lp + self.log_likelihood(theta, data)

    # -- nuisance parameters, conditional on θ ----------------------------
    def nuisance(self, theta, data: BayesData, rng=None):
        """Draw (log10 prefactor, σ) from their exact conditional posterior given θ."""
        rng = np.random.default_rng(rng)
        r = self.residuals(theta, data)
        n = r.size
        if self.prefactor is not None:
            g = data.group; G = data.n_groups; ng = np.bincount(g, minlength=G)
            rbar = np.bincount(g, weights=r, minlength=G) / ng
            S = np.sum((r - rbar[g]) ** 2); dof = n - G
        else:
            rbar = 0.0; S = np.sum(r * r); dof = n
        # σ | θ : p(σ) ∝ σ^{-dof-1} exp(-S/2σ²) on [σ_lo, σ_hi]  (inverse-gamma in σ²)
        for _ in range(1000):
            s2 = S / rng.chisquare(dof)
            s = np.sqrt(s2)
            if self.sigma_lo <= s <= self.sigma_hi:
                break
        if self.prefactor is None:
            return 0.0, s
        c = rng.normal(rbar, s / np.sqrt(ng))
        return (c / LN10 if len(c) > 1 else float(c[0]) / LN10), s

    def best_prefactor(self, theta, data: BayesData) -> float:
        """Best log10 prefactor; an array (one per group) when the data have several groups."""
        if self.prefactor is None:
            return 0.0
        r = self.residuals(theta, data)
        g = data.group
        c = np.bincount(g, weights=r) / np.bincount(g) / LN10
        return float(c[0]) if len(c) == 1 else c

    def predict_lnI(self, theta, data: BayesData, log10_pref: Optional[float] = None):
        if log10_pref is None:
            log10_pref = self.best_prefactor(theta, data)
        pref = np.asarray(log10_pref)
        pref = pref[data.group] if pref.ndim else pref
        return self.lnJ(theta, data) + np.log(data.area) + LN10 * pref

    def __repr__(self):
        return f"<BayesModel {self.key}: {', '.join(self.names)}>"


class TwoChannelModel(BayesModel):
    """Two mechanisms in parallel: I = A·e^c·[J_a + 10^ρ J_b] with ρ = log10(B/A) sampled.

    The common prefactor c is still marginalised analytically; the relative weight ρ
    is a sampled parameter with a uniform prior on ``rho_range``.
    """

    def __init__(self, a, b, dev: Optional[DeviceInfo] = None, prior: str = "sanity",
                 rho_range=(-12.0, 12.0), sigma_range=(1e-3, 3.0), fixed_a=None, fixed_b=None):
        self.ma = BayesModel(a, dev, prior, fixed=fixed_a, sigma_range=sigma_range)
        self.mb = BayesModel(b, dev, prior, fixed=fixed_b, sigma_range=sigma_range)
        self.dev = self.ma.dev
        self.key = f"{self.ma.key}+{self.mb.key}"
        self.mech = None
        self.sigma_lo, self.sigma_hi = map(float, sigma_range)
        pa = self.ma.prefactor or self.mb.prefactor
        self.prefactor = pa
        self.priors = ([copy.copy(p) for p in self.ma.priors] + [copy.copy(p) for p in self.mb.priors]
                       + [Prior("rho", float(rho_range[0]), float(rho_range[1]))])
        for p in self.priors[:self.ma.ndim]:
            p.name = "a." + p.name
        for p in self.priors[self.ma.ndim:-1]:
            p.name = "b." + p.name
        self.names = [p.name for p in self.priors]
        self.ndim = len(self.priors)
        self.fixed = {}

    def lnJ(self, theta, data: BayesData):
        ta = theta[:self.ma.ndim]
        tb = theta[self.ma.ndim:self.ma.ndim + self.mb.ndim]
        rho = theta[-1]
        la = self.ma.lnJ(ta, data)
        lb = self.mb.lnJ(tb, data) + LN10 * rho
        return np.logaddexp(la, lb)

    def channel_fraction(self, theta, data: BayesData):
        """Fraction of the current carried by channel b at each point."""
        ta = theta[:self.ma.ndim]
        tb = theta[self.ma.ndim:self.ma.ndim + self.mb.ndim]
        la = self.ma.lnJ(ta, data)
        lb = self.mb.lnJ(tb, data) + LN10 * theta[-1]
        return 1.0 / (1.0 + np.exp(la - lb))

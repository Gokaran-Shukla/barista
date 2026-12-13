"""One-call Bayesian mechanism comparison: data in, evidence table and posteriors out.

    >>> from barista import io
    >>> from barista.bayes.run import data_from_dataset, run_comparison
    >>> ds = io.load("my_data/")
    >>> data = data_from_dataset(ds)
    >>> out = run_comparison(data, ["poole_frenkel", "schottky", "tat", "poole_frenkel+tat"], workers=4)
    >>> out.table                       # ln Z, ln B and posterior probabilities

Each model runs nested sampling in its own process. ``"a+b"`` names a two-channel model
(:class:`~barista.bayes.model.TwoChannelModel`). Parameters listed in a mechanism's
``d_axis_params`` (for example the length decay β of ``single_level``) are freed
automatically when the data hold two or more thicknesses.
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from ..device import DeviceInfo
from ..models import REGISTRY, short_name
from .compare import compare
from .model import BayesData, BayesModel, TwoChannelModel, Prior
from .samplers import BayesResult, run_nested


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def data_from_dataset(ds, group: Optional[str] = None, vmin: Optional[float] = None,
                      vmax: Optional[float] = None, tmin: Optional[float] = None,
                      tmax: Optional[float] = None) -> BayesData:
    """Positive-bias points of a :class:`barista.io.Dataset` as :class:`BayesData`.

    ``group`` names a column of ``ds.df`` ('curve', 'src', 'd', 'T', or any user column such
    as 'device' or 'session'); each value then gets its own marginalised prefactor. Use it
    when curves were measured on different devices or in different sessions, so that a
    common offset does not masquerade as a mechanism. ``None`` (default) shares one prefactor.
    """
    df = ds.positive()
    keep = np.ones(len(df), bool)
    if vmin is not None:
        keep &= df.V.to_numpy() >= vmin
    if vmax is not None:
        keep &= df.V.to_numpy() <= vmax
    if tmin is not None:
        keep &= df["T"].to_numpy() >= tmin
    if tmax is not None:
        keep &= df["T"].to_numpy() <= tmax
    df = df[keep]
    if len(df) < 5:
        raise ValueError(f"only {len(df)} positive-bias points left after the cuts")
    if group is not None and group not in df.columns:
        raise ValueError(f"no column '{group}' in the data; columns: {', '.join(map(str, df.columns))}")
    g = df[group].astype(str).to_numpy() if group else np.zeros(len(df), int)
    return BayesData(V=df.V.to_numpy(float), T=df["T"].to_numpy(float), d=df.d.to_numpy(float) * 1e-9,
                     area=df.area.to_numpy(float), lnI=np.log(df.I.to_numpy(float)), group=g)


# ---------------------------------------------------------------------------
# model construction
# ---------------------------------------------------------------------------
def _split(spec: dict, key: str) -> dict:
    """Pick entries of {name: v} or {"key.name": v} that apply to mechanism ``key``."""
    out = {}
    for k, v in (spec or {}).items():
        if "." in k:
            mk, name = k.split(".", 1)
            if mk == key:
                out[name] = v
        else:
            out[k] = v
    return out


def _known(key: str, d: dict) -> dict:
    names = {p.name for p in REGISTRY[key].params}
    return {k: v for k, v in d.items() if k in names}


def build_model(spec: str, dev: Optional[DeviceInfo] = None, prior: str = "sanity",
                overrides: Optional[dict] = None, fixed: Optional[dict] = None,
                free: Optional[list] = None, n_thicknesses: int = 1,
                sigma_range=(1e-3, 3.0)) -> BayesModel:
    """BayesModel for a mechanism key, or a TwoChannelModel for ``"a+b"``.

    ``overrides`` ({name: (lo, hi)}), ``fixed`` ({name: value}) and ``free`` ([names]) apply to
    every model that has the parameter; prefix a name with ``key.`` to target one mechanism.
    """
    dev = dev or DeviceInfo()
    keys = spec.split("+")
    for k in keys:
        if k not in REGISTRY:
            raise KeyError(f"unknown mechanism '{k}'; see `barista mechanisms`")

    def free_for(k):
        f = set(_split({n: 1 for n in (free or [])}, k))
        if n_thicknesses >= 2:
            f |= set(getattr(REGISTRY[k], "d_axis_params", ()))
        return sorted(f & {p.name for p in REGISTRY[k].params})

    if len(keys) == 1:
        k = keys[0]
        return BayesModel(k, dev, prior, overrides=_known(k, _split(overrides, k)),
                          fixed=_known(k, _split(fixed, k)), free=free_for(k), sigma_range=sigma_range)
    if len(keys) != 2:
        raise ValueError("two-channel models take exactly two mechanisms, e.g. poole_frenkel+tat")
    a, b = keys
    tc = TwoChannelModel(a, b, dev, prior, fixed_a=_known(a, _split(fixed, a)),
                         fixed_b=_known(b, _split(fixed, b)), sigma_range=sigma_range)
    # rebuild the two halves with overrides / freed parameters, then refresh the joint prior list
    tc.ma = build_model(a, dev, prior, overrides, fixed, free, n_thicknesses, sigma_range)
    tc.mb = build_model(b, dev, prior, overrides, fixed, free, n_thicknesses, sigma_range)
    import copy
    pa = [copy.copy(p) for p in tc.ma.priors]
    pb = [copy.copy(p) for p in tc.mb.priors]
    for p in pa:
        p.name = "a." + p.name
    for p in pb:
        p.name = "b." + p.name
    tc.priors = pa + pb + [tc.priors[-1]]
    tc.names = [p.name for p in tc.priors]
    tc.ndim = len(tc.priors)
    tc.prefactor = tc.ma.prefactor or tc.mb.prefactor
    return tc


# ---------------------------------------------------------------------------
# running
# ---------------------------------------------------------------------------
def _run_one(args):
    spec, data, dev, kw, sampler_kw = args
    model = build_model(spec, dev, **kw)
    t0 = time.time()
    try:
        res = run_nested(model, data, **sampler_kw)
    except Exception as exc:              # a failing model should not sink the comparison
        return spec, None, f"{type(exc).__name__}: {exc}", time.time() - t0
    res.extra.pop("dynesty", None)        # large and not needed downstream
    return spec, res, None, time.time() - t0


@dataclass
class ComparisonRun:
    data: BayesData
    specs: list
    results: list                      # BayesResult per spec that ran
    table: pd.DataFrame
    failed: dict = field(default_factory=dict)
    settings: dict = field(default_factory=dict)
    dev: Optional[DeviceInfo] = None

    def model(self, spec: str) -> BayesModel:
        kw = {k: self.settings[k] for k in ("prior", "overrides", "fixed", "free", "sigma_range")
              if k in self.settings}
        return build_model(spec, self.dev, n_thicknesses=_n_thick(self.data), **kw)

    def result(self, spec: str) -> BayesResult:
        return next(r for r in self.results if r.key == spec)

    @property
    def best(self) -> str:
        return str(self.table.key.iloc[0])


def _n_thick(data: BayesData) -> int:
    return int(len(np.unique(np.round(data.d * 1e12))))


def run_comparison(data: BayesData, specs, dev: Optional[DeviceInfo] = None, prior: str = "sanity",
                   overrides: Optional[dict] = None, fixed: Optional[dict] = None,
                   free: Optional[list] = None, sigma_range=(1e-3, 3.0), nlive: int = 400,
                   dlogz: float = 0.1, maxcall: Optional[int] = None, seed: int = 0,
                   workers: int = 1, progress=None) -> ComparisonRun:
    """Nested sampling for every model in ``specs``; returns evidences, posteriors and the table."""
    dev = dev or DeviceInfo()
    say = progress or (lambda m: None)
    specs = list(dict.fromkeys(specs))
    kw = dict(prior=prior, overrides=overrides, fixed=fixed, free=free, sigma_range=sigma_range,
              n_thicknesses=_n_thick(data))
    for s in specs:                       # fail early on unknown names
        build_model(s, dev, **kw)
    sampler_kw = dict(nlive=nlive, dlogz=dlogz, maxcall=maxcall, seed=seed)
    tasks = [(s, data, dev, kw, sampler_kw) for s in specs]
    results, failed = [], {}
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as ex:
            outs = ex.map(_run_one, tasks)
            for spec, res, err, dt in outs:
                say(f"{spec}: " + (f"ln Z = {res.logz:.2f} ± {res.logzerr:.2f} ({dt:.0f} s)" if res else err))
                (results.append(res) if res else failed.__setitem__(spec, err))
    else:
        for t in tasks:
            spec, res, err, dt = _run_one(t)
            say(f"{spec}: " + (f"ln Z = {res.logz:.2f} ± {res.logzerr:.2f} ({dt:.0f} s)" if res else err))
            (results.append(res) if res else failed.__setitem__(spec, err))
    if not results:
        raise RuntimeError("every model failed: " + "; ".join(f"{k}: {v}" for k, v in failed.items()))
    table = compare(results)
    if maxcall is not None:
        capped = {r.key for r in results if r.ncall >= 0.98 * maxcall}
        table["hit_call_cap"] = table.key.isin(capped)
    settings = dict(prior=prior, overrides=overrides or {}, fixed=fixed or {}, free=list(free or []),
                    sigma_range=tuple(sigma_range), nlive=nlive, dlogz=dlogz, maxcall=maxcall, seed=seed)
    return ComparisonRun(data=data, specs=specs, results=results, table=table, failed=failed,
                         settings=settings, dev=dev)


# ---------------------------------------------------------------------------
# export
# ---------------------------------------------------------------------------
def posterior_table(run: ComparisonRun) -> pd.DataFrame:
    rows = []
    for r in run.results:
        model = run.model(r.key)
        for i, n in enumerate(r.names):
            s = r.samples[:, i]
            lo95, lo, med, hi, hi95 = np.quantile(s, [0.025, 0.16, 0.5, 0.84, 0.975])
            pr = model.priors[i]
            span = pr.hi - pr.lo
            edge = (med - pr.lo < 0.02 * span) or (pr.hi - med < 0.02 * span)
            rows.append(dict(model=r.key, parameter=n, unit=pr.unit, median=med, lo68=lo, hi68=hi,
                             lo95=lo95, hi95=hi95, prior_lo=pr.lo, prior_hi=pr.hi,
                             prior="log-uniform" if pr.log else "uniform", at_prior_edge=bool(edge)))
    return pd.DataFrame(rows)


def export(run: ComparisonRun, outdir: str, checks: Optional[dict] = None,
           design: Optional[pd.DataFrame] = None, figures: bool = True, max_samples: int = 4000) -> dict:
    """Write the comparison to ``outdir``: CSV tables, samples, JSON, a text summary and figures."""
    os.makedirs(outdir, exist_ok=True)
    paths = {}
    run.table.to_csv(p := os.path.join(outdir, "evidence.csv"), index=False); paths["evidence"] = p
    post = posterior_table(run)
    post.to_csv(p := os.path.join(outdir, "posteriors.csv"), index=False); paths["posteriors"] = p
    sdir = os.path.join(outdir, "samples")
    os.makedirs(sdir, exist_ok=True)
    rng = np.random.default_rng(0)
    for r in run.results:
        s = r.samples
        if len(s) > max_samples:
            s = s[rng.choice(len(s), max_samples, replace=False)]
        pd.DataFrame(s, columns=r.names).to_csv(os.path.join(sdir, f"{r.key}.csv"), index=False)
    if checks:
        pd.DataFrame([{"model": k, **{kk: vv for kk, vv in v.items() if np.isscalar(vv)}}
                      for k, v in checks.items()]).to_csv(p := os.path.join(outdir, "posterior_checks.csv"),
                                                           index=False)
        paths["checks"] = p
    if design is not None:
        design.to_csv(p := os.path.join(outdir, "next_measurements.csv"), index=False); paths["design"] = p

    summary = summary_text(run, checks, design)
    with open(p := os.path.join(outdir, "summary.txt"), "w") as fh:
        fh.write(summary)
    paths["summary"] = p

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return float(o) if np.isfinite(o) else None
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        if isinstance(o, np.ndarray):
            return clean(o.tolist())
        return o

    js = dict(best=run.best, settings=run.settings, n_points=run.data.n, n_groups=run.data.n_groups,
              evidence=run.table.to_dict(orient="records"), posteriors=post.to_dict(orient="records"),
              failed=run.failed, checks=checks or {},
              next_measurements=design.head(20).to_dict(orient="records") if design is not None else [])
    with open(p := os.path.join(outdir, "bayes_results.json"), "w") as fh:
        json.dump(clean(js), fh, indent=1)
    paths["json"] = p

    if figures:
        from .figures import evidence_figure, corner_figure, ppc_figure
        fdir = os.path.join(outdir, "figures")
        os.makedirs(fdir, exist_ok=True)
        paths["fig_evidence"] = evidence_figure(run, os.path.join(fdir, "evidence"))
        best = run.best
        paths["fig_corner"] = corner_figure(run.result(best), os.path.join(fdir, f"corner_{best}"))
        paths["fig_ppc"] = ppc_figure(run.model(best), run.result(best), run.data,
                                      os.path.join(fdir, f"ppc_{best}"))
    return paths


def summary_text(run: ComparisonRun, checks: Optional[dict] = None, design: Optional[pd.DataFrame] = None) -> str:
    t = run.table
    lines = [f"BARISTA Bayesian mechanism comparison: {run.data.n} points, {run.data.n_groups} prefactor group(s), "
             f"{run.settings.get('prior')} priors, nlive = {run.settings.get('nlive')}", ""]
    best = t.iloc[0]
    lines.append(f"Best model: {best.mechanism} ({best.key}), P = {best.P_model:.3f} "
                 f"(68 % range {best.P_lo:.3f}–{best.P_hi:.3f}) with equal prior odds.")
    if len(t) > 1:
        r = t.iloc[1]
        lines.append(f"Runner-up: {r.mechanism}, ln B = {-r.lnB_vs_best:.2f} in favour of the best ({r.verdict}).")
    lines += ["", f"{'model':38s} {'ln Z':>10s} {'± ':>6s} {'ln B':>8s} {'P':>7s}  verdict"]
    for _, r in t.iterrows():
        lines.append(f"{r.key[:38]:38s} {r.lnZ:10.2f} {r.dlnZ_err:6.2f} {r.lnB_vs_best:8.2f} {r.P_model:7.3f}  {r.verdict}"
                     + ("  [call cap reached: evidence not converged]" if r.get("hit_call_cap", False) else ""))
    if run.failed:
        lines += ["", "Failed: " + "; ".join(f"{k}: {v}" for k, v in run.failed.items())]
    lines += ["", f"Posterior of {best.key} (median, 68 % interval):"]
    post = posterior_table(run)
    for _, r in post[post.model == best.key].iterrows():
        lines.append(f"  {r.parameter:>10s} = {r['median']:.4g}  [{r.lo68:.4g}, {r.hi68:.4g}] {r.unit}"
                     + ("   <- at the edge of its prior" if r.at_prior_edge else ""))
    if checks:
        lines += ["", "Posterior predictive checks (does the model describe the data, not just beat the others?):"]
        for k, c in checks.items():
            lines.append(f"  {k}: {c['verdict']}; 95 % band covers {100 * c['coverage95']:.0f} % of points, "
                         f"p(χ²) = {c['p_chi2']:.2f}, p(residual correlation) = {c['p_autocorr']:.3f}")
    if design is not None and len(design):
        w = design.attrs.get("weights", "posterior")
        lines += ["", "Most informative next measurements (Box–Hill discrimination between "
                  + ", ".join(design.attrs.get("models", [])) + ("; equal prior weights" if w == "equal" else "")
                  + "; higher D = more decisive):"]
        for _, r in design.head(5).iterrows():
            lines.append(f"  V = {r.V:.3g} V, T = {r['T']:.4g} K, d = {r.d_nm:.3g} nm: D = {r.D:.3g}"
                         f"  (predicted I ≈ {r.I_pred:.2e} A)")
    lines.append("")
    return "\n".join(lines)

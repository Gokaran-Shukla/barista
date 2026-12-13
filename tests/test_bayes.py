"""Tests for barista.bayes: exact marginalisation, recovery and sampler agreement."""
import numpy as np
import pytest
from scipy import integrate

from barista.bayes import BayesData, BayesModel, TwoChannelModel, Prior, run_nested, run_emcee, compare
from barista.models.base import LN10
from barista.synth import preset


@pytest.fixture(scope="module")
def pf():
    df, dev, truth = preset("poole_frenkel", noise=0.05, seed=0)
    return BayesData.from_frame(df, area_m2=1e-12), dev, truth


def _small(data, step=8):
    return data.subset(np.arange(data.n) % step == 0)


def test_marginal_matches_numerical_integral(pf):
    data, dev, _ = pf
    m = BayesModel("poole_frenkel", dev, sigma_range=(0.01, 0.5))
    m.prefactor = type(m.prefactor)(**{**m.prefactor.__dict__, "lo": -6.0, "hi": 2.0})
    sub = _small(data)
    th = np.array([0.45, 5.0])
    r = m.residuals(th, sub); n = r.size

    def f(c, s):
        return (np.exp(np.sum(-0.5 * ((r - c) / s) ** 2) - n * np.log(s * np.sqrt(2 * np.pi)))
                / (LN10 * 8.0) / (s * np.log(0.5 / 0.01)))

    val, _ = integrate.dblquad(f, 0.01, 0.5, -6 * LN10, 2 * LN10, epsabs=0, epsrel=1e-9)
    assert m.log_likelihood(th, sub) == pytest.approx(np.log(val), abs=1e-6)


def test_no_prefactor_branch_matches_numerical_integral(pf):
    data, dev, _ = pf
    m = BayesModel("poole_frenkel", dev, sigma_range=(0.01, 0.5))
    sub = _small(data)
    th = np.array([0.45, 5.0])
    shift = m.best_prefactor(th, sub)
    m.prefactor = None
    sub.lnI = sub.lnI - LN10 * shift          # put the data on the model's absolute scale
    r = m.residuals(th, sub); n = r.size

    def f(s):
        return np.exp(np.sum(-0.5 * (r / s) ** 2) - n * np.log(s * np.sqrt(2 * np.pi))) / (s * np.log(50.0))

    val, _ = integrate.quad(f, 0.01, 0.5, epsabs=0, epsrel=1e-10, limit=200)
    assert m.log_likelihood(th, sub) == pytest.approx(np.log(val), abs=1e-6)


def test_prior_transform_and_density():
    p = Prior("x", 1.0, 100.0, log=True)
    assert p.from_unit(0.5) == pytest.approx(10.0)
    xs = np.array([p.from_unit(u) for u in np.linspace(0.001, 0.999, 20001)])
    # density integrates to one
    grid = np.geomspace(1, 100, 20001)
    assert np.trapezoid(np.exp([p.logpdf(x) for x in grid]), grid) == pytest.approx(1.0, rel=1e-3)
    assert xs.min() >= 1.0 and xs.max() <= 100.0


@pytest.fixture(scope="module")
def pf_runs(pf):
    data, dev, _ = pf
    return {k: run_nested(BayesModel(k, dev), data, nlive=200, seed=2)
            for k in ("poole_frenkel", "schottky", "nn_hopping")}


def test_poole_frenkel_recovered_and_preferred(pf, pf_runs):
    _, _, truth = pf
    r = pf_runs["poole_frenkel"]
    q = r.quantiles((0.025, 0.975))
    assert q["phit"][0] < truth["phit"] < q["phit"][1]
    assert q["eps_r"][0] < truth["eps_r"] < q["eps_r"][1]
    tab = compare(list(pf_runs.values()))
    assert tab.key[0] == "poole_frenkel"
    assert tab.lnB_vs_best[1] < -5          # 'very strong' against the runner-up


def test_emcee_agrees_with_nested(pf, pf_runs):
    data, dev, _ = pf
    m = BayesModel("poole_frenkel", dev)
    rn = pf_runs["poole_frenkel"]
    re = run_emcee(m, data, nwalkers=16, nsteps=2000, burn=500, start=rn.theta_map, seed=3)
    for i, name in enumerate(m.names):
        mu_n, sd_n = rn.samples[:, i].mean(), rn.samples[:, i].std()
        assert abs(re.samples[:, i].mean() - mu_n) < 0.5 * sd_n + 1e-12, name
        assert re.samples[:, i].std() == pytest.approx(sd_n, rel=0.3), name


def test_two_channel_reduces_to_single_channel(pf):
    data, dev, _ = pf
    tc = TwoChannelModel("poole_frenkel", "schottky", dev)
    single = BayesModel("poole_frenkel", dev)
    th_b = tc.mb.prior_transform(np.full(tc.mb.ndim, 0.5))
    theta = np.concatenate([[0.45, 5.0], th_b, [-30.0]])      # channel b switched off
    assert tc.log_likelihood(theta, data) == pytest.approx(single.log_likelihood(np.array([0.45, 5.0]), data), abs=1e-6)
    assert np.all(tc.channel_fraction(theta, data) < 1e-10)


def test_group_offsets_match_numerical_integral(pf):
    """Two groups with independent prefactors: analytic marginal vs 3-D numerical integral."""
    data, dev, _ = pf
    sub = data.subset(np.arange(data.n) % 40 == 0)            # 12 points
    sub.group = (np.arange(sub.n) % 2).astype(int)
    m = BayesModel("poole_frenkel", dev, sigma_range=(0.01, 0.5))
    m.prefactor = type(m.prefactor)(**{**m.prefactor.__dict__, "lo": -6.0, "hi": 2.0})
    th = np.array([0.45, 5.0])
    r = m.residuals(th, sub); g = sub.group; W = 8 * LN10

    def f(c1, c0, s):
        c = np.where(g == 0, c0, c1)
        return (np.exp(np.sum(-0.5 * ((r - c) / s) ** 2) - r.size * np.log(s * np.sqrt(2 * np.pi)))
                / W**2 / (s * np.log(50.0)))

    val, _ = integrate.tplquad(f, 0.01, 0.5, -6 * LN10, 2 * LN10, -6 * LN10, 2 * LN10, epsabs=0, epsrel=1e-7)
    assert m.log_likelihood(th, sub) == pytest.approx(np.log(val), abs=1e-4)

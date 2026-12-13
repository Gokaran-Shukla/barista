"""Multiphonon TAT (Henry-Lang L(m)), gate-stack voltage division and the HfO2 data."""
from math import exp, factorial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from barista.models import REGISTRY, MultiphononTAT, ParallelLayers, VoltageDivision, ln_henry_lang

DATA = Path(__file__).resolve().parents[1] / "examples" / "bayes" / "data" / "hfo2_vandelli2011.csv"


def L(m, S, hw, T):
    return np.exp(ln_henry_lang(m, S, hw, T))


# ---------------------------------------------------------------- Henry-Lang L(m)
@pytest.mark.parametrize("S,hw", [(6, 0.06), (12, 0.06), (17, 0.07), (1, 0.03)])
@pytest.mark.parametrize("T", [1.0, 6.2, 100.0, 300.0, 600.0])
def test_L_is_normalised(S, hw, T):
    m = np.arange(-400, 401)
    assert L(m, S, hw, [T]).sum() == pytest.approx(1.0, abs=1e-9)


def test_L_zero_temperature_is_poisson():
    m = np.arange(0, 25)
    want = np.array([exp(-6) * 6**k / factorial(k) for k in m])
    assert np.allclose(L(m, 6, 0.06, [0.5])[0], want, rtol=1e-10, atol=1e-300)
    assert L([-1, -3], 6, 0.06, [0.5]).max() < 1e-100


@pytest.mark.parametrize("T", [50.0, 300.0, 600.0])
def test_L_detailed_balance(T):
    from barista.constants import kB_eV
    m = np.arange(1, 15)
    lp = ln_henry_lang(m, 8, 0.06, [T])[0]
    ln_ = ln_henry_lang(-m, 8, 0.06, [T])[0]
    assert np.allclose(ln_, lp - m * 0.06 / (kB_eV * T), atol=1e-9)


def test_L_matches_vandelli_fig4_and_inset():
    # Vandelli 2011 Fig. 4: L(0) at 100 K is ~3e-3 (S = 6) and ~7e-6 (S = 12); ~2.3e-2 at 600 K (S = 6)
    assert L([0], 6, 0.06, [100])[0, 0] == pytest.approx(2.5e-3, rel=0.15)
    assert L([0], 12, 0.06, [100])[0, 0] == pytest.approx(6.9e-6, rel=0.15)
    assert L([0], 6, 0.06, [600])[0, 0] == pytest.approx(2.35e-2, rel=0.15)
    # Fig. 11 inset: L(0) normalised at 400 K levels off at ~0.15-0.2 at low T (S = 6, 60 meV)
    r = L([0], 6, 0.06, [6.2, 400])[:, 0]
    assert 0.15 < r[0] / r[1] < 0.2


# ---------------------------------------------------------------- the mechanism
P3 = dict(phi=2.5, ET=3.2, S=6.0, hw=0.06, mstar=0.5, delta=0.1)


def test_mp_tat_registered_but_not_screened():
    from barista.models import ALL
    assert "mp_tat" in REGISTRY
    assert all(m.key != "mp_tat" for m in ALL)


def test_mp_tat_bias_and_temperature_shape():
    m = MultiphononTAT()
    d = np.full(4, 1.1e-9)
    lj = m.lnJ(np.array([0.6, 0.7, 0.8, 0.9]), np.full(4, 300.0), d, P3, None)
    assert np.all(np.isfinite(lj)) and np.all(np.diff(lj) > 0)
    T = np.array([6.2, 10.0, 20.0, 200.0, 400.0])
    lt = m.lnJ(np.full(5, 0.9), T, np.full(5, 1.1e-9), P3, None)
    assert abs(lt[1] - lt[0]) < 0.02          # nuclear tunnelling: flat at liquid-helium T
    assert lt[4] - lt[0] > 0.5                # activated at high T
    weak = m.lnJ(np.full(5, 0.9), T, np.full(5, 1.1e-9), dict(P3, S=0.5), None)
    assert (weak[4] - weak[0]) < (lt[4] - lt[0])   # less lattice coupling, weaker T dependence


def test_mp_tat_quadrature_converged():
    V = np.repeat([0.7, 0.9, 1.1], 3)
    T = np.tile([6.2, 100.0, 400.0], 3)
    d = np.full(V.size, 1.1e-9)
    coarse = MultiphononTAT()
    fine = MultiphononTAT()
    fine.nx = 160
    a, b = coarse.lnJ(V, T, d, P3, None), fine.lnJ(V, T, d, P3, None)
    e = (a - b) - np.mean(a - b)
    assert np.abs(e).max() < 0.1


# ---------------------------------------------------------------- gate-stack wrappers
def test_voltage_division_maps_gate_to_layer_voltage():
    pf = REGISTRY["poole_frenkel"]
    vd = VoltageDivision(pf, d_layer_nm=3.0)
    p = dict(phit=0.4, eps_r=4.0, eta=0.45, V0=0.3, gamma=-1.0)
    V = np.array([0.2, 1.0, 1.5]); T = np.array([300.0, 300.0, 400.0]); d = np.full(3, 5e-9)
    out = vd.lnJ(V, T, d, p, None)
    Vl = 0.45 * (V - 0.3 + 1e-3 * (T - 300.0))
    want = pf.lnJ(Vl[1:], T[1:], np.full(2, 3e-9), p, None)
    assert out[0] == pytest.approx(-700.0)                 # below V0: no layer field
    assert np.allclose(out[1:], want)


def test_voltage_division_common_prefactor_width():
    vd = VoltageDivision("schottky", prefactor_decades=80)
    q = next(q for q in vd.params if q.profile)
    assert q.hi - q.lo == pytest.approx(80.0)
    names = [q.name for q in vd.params]
    assert names[-3:] == ["eta", "V0", "gamma"]


def test_parallel_layers_is_the_sum_of_channels():
    par = ParallelLayers("poole_frenkel", "tat", 3.0, 1.1)
    p = {"a.phit": 0.4, "a.eps_r": 4.0, "b.phi": 3.0, "b.phit": 2.5, "b.mstar": 0.5,
         "a.eta": 0.45, "b.eta": 0.55, "V0": 0.3, "gamma": 0.0, "rho": 2.0}
    V = np.array([1.2, 1.6]); T = np.array([50.0, 400.0]); d = np.full(2, 3e-9)
    la = REGISTRY["poole_frenkel"].lnJ(0.45 * (V - 0.3), T, np.full(2, 3e-9), dict(phit=0.4, eps_r=4.0), None)
    lb = REGISTRY["tat"].lnJ(0.55 * (V - 0.3), T, np.full(2, 1.1e-9), dict(phi=3.0, phit=2.5, mstar=0.5), None)
    assert np.allclose(par.lnJ(V, T, d, p, None), np.logaddexp(la, lb + 2.0 * np.log(10)))


def test_bayes_model_with_gate_stack_mp_tat():
    pytest.importorskip("dynesty")
    from barista.bayes import BayesData, BayesModel
    df = pd.read_csv(DATA, dtype={"fig": str})
    a = df[(df["fig"] == "11") & (df["V (V)"] == 2.0)]
    data = BayesData.from_frame(a, area_m2=(30e-6) ** 2)
    mech = VoltageDivision(MultiphononTAT(), d_layer_nm=1.1, prefactor_decades=80)
    bm = BayesModel(mech, overrides=dict(phi=(2.0, 3.5), ET=(2.0, 3.5)))
    assert bm.names == ["phi", "ET", "S", "hw", "eta", "V0", "gamma"]
    theta = bm.prior_transform(np.full(bm.ndim, 0.5))
    assert np.isfinite(bm.log_likelihood(theta, data))


# ---------------------------------------------------------------- digitised data
def test_vandelli_data_low_temperature_floor():
    """Fig. 11 inset: J(6 K)/J(400 K) levels off at 0.15-0.2 for every bias."""
    df = pd.read_csv(DATA, dtype={"fig": str})
    a = df[df["fig"] == "11"]
    assert set(a["V (V)"]) == {1.7, 1.8, 1.9, 2.0}
    for V, g in a.groupby("V (V)"):
        g = g.set_index("T (K)")["J (A/cm2)"]
        assert 0.1 < g[6.2] / g[400.0] < 0.25
        assert g.sort_index().is_monotonic_increasing or (np.diff(np.log(g.sort_index().values)) > -0.05).all()
    for fig in ["6", "7", "1a"]:
        assert (df["fig"] == fig).sum() > 80

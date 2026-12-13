"""Single-level (Landauer/Breit–Wigner) molecular junction model."""
import numpy as np
import pytest
from scipy import integrate

from barista.models import ALL, EXTRA, REGISTRY
from barista.models.molecular import (SingleLevel, occupied_fraction, window_integral, current_T0,
                                      transition_voltage)
from barista.constants import kB, e


def _fermi(E, mu, T):
    return 0.5 * (1 - np.tanh((E - mu) / (2 * kB * T / e)))


def _lorentz(E, eps, G):
    return (G / (2 * np.pi)) / ((E - eps) ** 2 + (G / 2) ** 2)


@pytest.mark.parametrize("eps,G,mu,T", [(0.5, 0.02, 0.0, 300.0), (0.1, 0.005, 0.05, 77.0), (-0.3, 0.05, 0.1, 30.0)])
def test_occupied_fraction_matches_quadrature(eps, G, mu, T):
    L = 40.0
    f = lambda E: _lorentz(E, eps, G) * _fermi(E, mu, T)
    edges = np.unique(np.r_[-L, np.linspace(min(eps, mu) - 1, max(eps, mu) + 1, 401), L])
    num = sum(integrate.quad(f, a, b, epsabs=1e-14, limit=200)[0] for a, b in zip(edges[:-1], edges[1:]))
    num += G / (2 * np.pi) / (L + eps)            # analytic Lorentzian tail below −L (f ≈ 1 there)
    assert occupied_fraction(eps, G, mu, T) == pytest.approx(num, abs=2e-7)


def test_zero_temperature_closed_form():
    """The digamma form at 0.05 K reproduces the closed-form T = 0 Landauer current."""
    from barista.models.molecular import PREF_LANDAUER
    V = np.linspace(0.05, 2.5, 25)
    GL = GR = 0.005
    w = window_integral(V, 0.05, 0.9, 0.1, GL + GR)
    I = PREF_LANDAUER * e * (2 * np.pi * GL * GR / (GL + GR)) * w
    assert np.allclose(I, current_T0(V, 0.9, 0.1, GL, GR), rtol=1e-6)


def test_transition_voltage_symmetric_is_2eps_over_sqrt3():
    assert transition_voltage(0.9, 0.0) == pytest.approx(2 * 0.9 / np.sqrt(3))


@pytest.mark.parametrize("eps0,gamma", [(0.9, 0.0), (0.6, 0.1), (1.2, -0.15)])
def test_transition_voltage_is_the_fowler_nordheim_minimum(eps0, gamma):
    V = np.linspace(0.3, 3.0, 6001)
    lnJ = np.log(window_integral(V, 4.2, eps0, gamma, 1e-3)) - 2 * np.log(V)
    assert V[np.argmin(lnJ)] == pytest.approx(transition_voltage(eps0, gamma), rel=1e-3)


def test_registered_as_opt_in():
    assert "single_level" in REGISTRY
    assert any(m.key == "single_level" for m in EXTRA)
    assert not any(m.key == "single_level" for m in ALL)


def test_default_screen_excludes_opt_in_models():
    """`barista analyze` without --mechanisms screens ALL only (the opt-in models stay out)."""
    import inspect
    from barista import engine
    src = inspect.getsource(engine)
    assert "for m in ALL" in src


def test_lnJ_finite_and_beta_decay():
    m = SingleLevel()
    p = {q.name: q.init for q in m.params}
    V = np.geomspace(0.01, 2, 30)
    a = m.lnJ(V, np.full_like(V, 300.0), np.full_like(V, 1e-9), p, None)
    b = m.lnJ(V, np.full_like(V, 300.0), np.full_like(V, 2e-9), p, None)
    assert np.all(np.isfinite(a))
    assert np.allclose(a - b, p["beta"] * 1.0)

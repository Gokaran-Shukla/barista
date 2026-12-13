"""Configuration-coordinate trap phonons (barista.mlff)."""
import numpy as np
import pytest

from barista.constants import e, hbar
from barista.mlff import AMU, delta_Q, fit_cc, huang_rhys, hw_from_curvature, TrapPhonons

ase = pytest.importorskip("ase")
from ase import Atoms                                                    # noqa: E402
from ase.build import bulk                                               # noqa: E402
from ase.calculators.calculator import Calculator, all_changes           # noqa: E402
from barista.mlff import trap_phonons, cc_scan, curvature_along, get_calculator  # noqa: E402


class Spring(Calculator):
    """E = ½ k |R − R0|² (eV, Å)."""
    implemented_properties = ["energy", "forces"]

    def __init__(self, k, R0):
        super().__init__()
        self.k, self.R0 = k, np.asarray(R0, float)

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        dR = atoms.get_positions() - self.R0
        self.results = {"energy": 0.5 * self.k * np.sum(dR * dR), "forces": -self.k * dR}


def test_delta_Q_mass_weighting_and_minimum_image():
    m = np.array([16.0, 1.0])
    a = np.zeros((2, 3)); b = a.copy(); b[0, 0] = 0.1; b[1, 1] = 0.2
    assert delta_Q(a, b, m) == pytest.approx(np.sqrt(16 * 0.01 + 0.04))
    cell = np.eye(3) * 5.0
    b2 = a.copy(); b2[0, 0] = 4.9                       # = −0.1 through the boundary
    assert delta_Q(a, b2, m, cell) == pytest.approx(0.4)


def test_harmonic_oscillator_is_exact():
    k, m = 10.0, 15.999                                 # eV/Å², amu
    hw_exact = hbar * np.sqrt(k * e / 1e-20 / (m * AMU)) / e
    a = Atoms("O", positions=[[0, 0, 0]]); b = Atoms("O", positions=[[0.2, 0, 0]])
    tp = trap_phonons(a, b, calc=Spring(k, [[0, 0, 0]]))
    assert tp.hw_a == pytest.approx(hw_exact, rel=1e-9)
    assert tp.dQ == pytest.approx(0.2 * np.sqrt(m))
    # two displaced parabolas of equal curvature: S = E_rel/ħω with E_rel = ½ k Δx²
    Q = np.linspace(-0.1, 0.3, 21) * np.sqrt(m)
    Ea = 0.5 * k * (Q / np.sqrt(m)) ** 2
    Eb = 0.5 * k * (Q / np.sqrt(m) - 0.2) ** 2
    tp2 = trap_phonons(a, b, energies={"a": (Q, Ea), "b": (Q, Eb)})
    assert tp2.E_rel == pytest.approx(0.5 * k * 0.04)
    assert tp2.S == pytest.approx(0.5 * k * 0.04 / hw_exact)


def test_fit_cc_quartic_ignores_anharmonic_tail():
    Q = np.linspace(-1, 1, 41)
    E = 0.3 * Q**2 + 0.05 * Q**3 + 0.02 * Q**4
    assert fit_cc(Q, E, quartic=True)["hw"] == pytest.approx(hw_from_curvature(0.3), rel=1e-9)
    assert fit_cc(Q, E)["hw"] != pytest.approx(hw_from_curvature(0.3), rel=1e-3)


def test_huang_rhys_inverts():
    S, Er = huang_rhys(1.5, 0.04)
    assert Er == pytest.approx(S * 0.04)


def test_curvature_from_scan_matches_forces_emt():
    calc = get_calculator("emt")
    cu = bulk("Cu", "fcc", a=3.6, cubic=True).repeat(2)
    disp = np.zeros((len(cu), 3)); disp[0] = [0.05, 0.03, 0.0]
    b = cu.copy(); b.set_positions(cu.get_positions() + disp)
    Q, E = cc_scan(cu, b, calc, np.linspace(-1, 1, 21))
    a_fit = fit_cc(Q, E, quartic=True)["curvature"]
    a_force = 0.5 * curvature_along(cu, disp, calc, h=0.005)
    assert a_fit == pytest.approx(a_force, rel=1e-3)


def test_priors_feed_mp_tat():
    from barista.bayes.run import build_model
    tp = TrapPhonons(dQ=2.0, hw=0.05, S=4.0, E_rel=0.2)
    pr = tp.priors(rel=0.25)
    assert pr["mp_tat.S"] == pytest.approx((3.0, 5.0)) and pr["mp_tat.hw"] == pytest.approx((0.0375, 0.0625))
    m = build_model("mp_tat", overrides=pr)
    p = {q.name: q for q in m.priors}
    assert (p["S"].lo, p["S"].hi) == pytest.approx((3.0, 5.0))


def test_unknown_calculator():
    with pytest.raises(KeyError):
        get_calculator("nope")


def test_cli_trap_phonons(tmp_path, capsys):
    from ase.io import write
    from barista.cli import main
    cu = bulk("Cu", "fcc", a=3.6, cubic=True).repeat(2)
    b = cu.copy(); p = b.get_positions(); p[0] += [0.05, 0.0, 0.0]; b.set_positions(p)
    write(tmp_path / "a.xyz", cu, format="extxyz"); write(tmp_path / "b.xyz", b, format="extxyz")
    main(["trap-phonons", str(tmp_path / "a.xyz"), str(tmp_path / "b.xyz"), "--calc", "emt"])
    out = capsys.readouterr().out
    assert "mp_tat.S=" in out and "ħω" in out

"""Trap–phonon coupling (Huang–Rhys S, phonon energy ħω) from atomistic structures,
with machine-learned force fields (or any ASE calculator) supplying the energies.

Why this is in BARISTA
----------------------
The multiphonon trap-assisted tunnelling model (``mp_tat``) and the polaron model depend on
how strongly a trapped carrier couples to the lattice. From I(V, T) alone S and ħω trade off
along a valley (see ``examples/bayes/hfo2_validate_mp_tat.py``), so an independent atomistic
estimate is the natural prior. This module computes it with the one-dimensional
configuration-coordinate (CC) model (A. Alkauskas, Q. Yan and C. G. Van de Walle,
Phys. Rev. B 90, 075202 (2014); K. Huang and A. Rhys, Proc. R. Soc. A 204, 406 (1950)):

* the mass-weighted distance between the two relaxed geometries of the trap (empty and
  occupied), ΔQ² = Σ_a m_a |R_a^(1) − R_a^(0)|²  (amu Å²);
* the effective phonon energy from the curvature of E(Q) along the straight path between
  them, E(Q) = ½ ω² Q²  →  ħω;
* the relaxation energy E_rel = ½ ω² ΔQ² and the Huang–Rhys factor S = E_rel / ħω.

The energies along Q can come from (i) a machine-learned interatomic potential through ASE
(MACE-MP, CHGNet, SevenNet, ORB, …: see :func:`get_calculator`), which makes a scan of a few
hundred atoms take seconds, (ii) DFT energies you computed yourself (:func:`fit_cc`), or (iii)
any other ASE calculator.

A caution that matters: the universal ML potentials are trained on neutral DFT data and know
nothing about the charge state of a defect. Use them for the curvature (ħω) of a given
geometry and for pre-relaxation; take the two charge-state geometries (hence ΔQ) from DFT
when the trap changes charge. :func:`trap_phonons` reports which route each number came from.

The result converts straight into priors for the Bayesian comparison:

    >>> from barista.mlff import trap_phonons, get_calculator
    >>> tp = trap_phonons(atoms_empty, atoms_filled, calc=get_calculator("mace-mp"))
    >>> tp.S, tp.hw
    >>> overrides = tp.priors()               # {'mp_tat.S': (lo, hi), 'mp_tat.hw': (lo, hi)}
    >>> run_comparison(data, ["mp_tat", "poole_frenkel"], overrides=overrides)

ASE and the ML potentials are optional: ``pip install "barista-transport[mlff]"`` installs ASE,
and each potential is installed on its own (``pip install mace-torch``, ``chgnet``, …). The
pure-numpy parts (:func:`delta_Q`, :func:`fit_cc`, :func:`huang_rhys`) need neither.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .constants import e, hbar

AMU = 1.66053906660e-27              # kg
ANG = 1e-10                          # m
# ħω (eV) of a parabola E = ½ ω² Q², with E in eV and Q in amu^½ Å:  ω² = 2a e / (amu Å²)
_HW_FROM_CURV = hbar / e * np.sqrt(e / (AMU * ANG**2))


# ---------------------------------------------------------------------------
# configuration-coordinate algebra (numpy only)
# ---------------------------------------------------------------------------
def _mic(disp, cell):
    """Minimum-image displacement for a periodic cell (rows = lattice vectors, Å)."""
    cell = np.asarray(cell, float)
    frac = np.linalg.solve(cell.T, disp.T).T
    frac -= np.round(frac)
    return frac @ cell


def delta_Q(pos_a, pos_b, masses, cell=None) -> float:
    """Mass-weighted displacement ΔQ (amu^½ Å) between two geometries (positions in Å, masses in amu)."""
    d = np.asarray(pos_b, float) - np.asarray(pos_a, float)
    if cell is not None:
        d = _mic(d, cell)
    m = np.asarray(masses, float)
    return float(np.sqrt(np.sum(m[:, None] * d * d)))


def hw_from_curvature(a: float) -> float:
    """ħω (eV) for E(Q) = a Q² (a in eV per amu Å²)."""
    return float(_HW_FROM_CURV * np.sqrt(2.0 * a)) if a > 0 else float("nan")


def huang_rhys(dQ: float, hw: float):
    """(S, E_rel in eV) for a mass-weighted shift dQ (amu^½ Å) and phonon energy hw (eV)."""
    omega = hw * e / hbar                                   # rad/s
    E_rel = 0.5 * omega**2 * (dQ * np.sqrt(AMU) * ANG) ** 2 / e
    return float(E_rel / hw), float(E_rel)


def fit_cc(Q, E, Q0: float = 0.0, window: Optional[float] = None, quartic: bool = False) -> dict:
    """Fit E(Q) near its minimum: ħω from the curvature, plus the fitted minimum.

    ``Q`` in amu^½ Å, ``E`` in eV. ``window`` keeps |Q − Q0| ≤ window (default: all points).
    With ``quartic`` the fit is a + b q + c q² + d q³ + f q⁴ and ħω comes from c, which guards
    against anharmonic tails far from the minimum.
    """
    Q = np.asarray(Q, float); E = np.asarray(E, float)
    q = Q - Q0
    keep = np.ones_like(q, bool) if window is None else np.abs(q) <= window
    deg = 4 if quartic else 2
    if keep.sum() < deg + 1:
        raise ValueError(f"need at least {deg + 1} points for the fit, have {keep.sum()}")
    c = np.polynomial.polynomial.polyfit(q[keep], E[keep], deg)
    a = c[2]
    resid = E[keep] - np.polynomial.polynomial.polyval(q[keep], c)
    qmin = -c[1] / (2 * c[2]) if c[2] > 0 else np.nan
    return dict(hw=hw_from_curvature(a), curvature=float(a), Q_min=float(Q0 + qmin),
                E_min=float(np.polynomial.polynomial.polyval(qmin, c)) if np.isfinite(qmin) else np.nan,
                rms=float(np.sqrt(np.mean(resid**2))), coeffs=c)


# ---------------------------------------------------------------------------
# ASE / ML-potential layer (optional dependencies)
# ---------------------------------------------------------------------------
_CALCS = {
    "mace-mp": "MACE-MP foundation model (pip install mace-torch)",
    "mace-off": "MACE-OFF organic-molecule model (pip install mace-torch)",
    "chgnet": "CHGNet universal potential (pip install chgnet)",
    "sevennet": "SevenNet-0 universal potential (pip install sevenn)",
    "orb": "ORB universal potential (pip install orb-models)",
    "emt": "ASE effective-medium theory (Cu, Ag, Au, Ni, Pd, Pt, Al, …; for tests)",
}


def available_calculators() -> dict:
    """Names accepted by :func:`get_calculator`, with what each needs."""
    return dict(_CALCS)


def get_calculator(name: str, device: str = "cpu", **kw):
    """An ASE calculator by short name: 'mace-mp', 'mace-off', 'chgnet', 'sevennet', 'orb', 'emt'.

    Extra keywords go to the underlying constructor (e.g. ``model="medium"`` for MACE-MP).
    """
    key = name.lower()
    try:
        if key == "mace-mp":
            from mace.calculators import mace_mp
            kw.setdefault("model", "medium")
            kw.setdefault("default_dtype", "float64")
            return mace_mp(device=device, **kw)
        if key == "mace-off":
            from mace.calculators import mace_off
            kw.setdefault("default_dtype", "float64")
            return mace_off(device=device, **kw)
        if key == "chgnet":
            from chgnet.model.dynamics import CHGNetCalculator
            return CHGNetCalculator(use_device=device, **kw)
        if key == "sevennet":
            from sevenn.calculator import SevenNetCalculator
            return SevenNetCalculator(kw.pop("model", "7net-0"), device=device, **kw)
        if key == "orb":
            from orb_models.forcefield import pretrained
            from orb_models.forcefield.calculator import ORBCalculator
            return ORBCalculator(pretrained.orb_v2(device=device), device=device, **kw)
        if key == "emt":
            from ase.calculators.emt import EMT
            return EMT(**kw)
    except ImportError as exc:
        raise ImportError(f"calculator '{name}' needs: {_CALCS.get(key, '?')} ({exc})") from exc
    raise KeyError(f"unknown calculator '{name}'; known: {', '.join(_CALCS)}")


def relax(atoms, calc, fmax: float = 0.02, steps: int = 500, fix_cell: bool = True):
    """Relax ionic positions with ASE's BFGS; returns a relaxed copy and its energy (eV)."""
    from ase.optimize import BFGS
    a = atoms.copy()
    a.calc = calc
    BFGS(a, logfile=None).run(fmax=fmax, steps=steps)
    return a, float(a.get_potential_energy())


def cc_scan(atoms_a, atoms_b, calc, fractions: Sequence[float] = np.linspace(-0.3, 1.3, 17)):
    """Energies along the straight line R(x) = R_a + x (R_b − R_a); returns Q (amu^½ Å), E (eV)."""
    pa = atoms_a.get_positions(); pb = atoms_b.get_positions()
    d = pb - pa
    if atoms_a.pbc.any():
        d = _mic(d, atoms_a.cell.array)
    dQ = delta_Q(pa, pa + d, atoms_a.get_masses())
    Q, E = [], []
    for x in fractions:
        a = atoms_a.copy()
        a.set_positions(pa + x * d)
        a.calc = calc
        E.append(float(a.get_potential_energy()))
        Q.append(x * dQ)
    return np.array(Q), np.array(E)


def curvature_along(atoms, direction, calc, h: float = 0.01) -> float:
    """d²E/dQ² (eV per amu Å²) at ``atoms`` along a Cartesian displacement pattern, from forces.

    Central difference of the projected force: an independent check of the parabola fit.
    """
    m = atoms.get_masses()
    u = np.asarray(direction, float) * np.sqrt(m)[:, None]   # mass-weighted direction
    u /= np.linalg.norm(u)
    dx = u / np.sqrt(m)[:, None]                              # Cartesian step per unit Q
    f = []
    for s in (+h, -h):
        a = atoms.copy()
        a.set_positions(atoms.get_positions() + s * dx)
        a.calc = calc
        f.append(np.sum(a.get_forces() * dx))                 # −dE/dQ
    return float(-(f[0] - f[1]) / (2 * h))


@dataclass
class TrapPhonons:
    dQ: float                      # amu^½ Å
    hw: float                      # eV (geometric mean of the two states when both are known)
    S: float
    E_rel: float                   # eV
    hw_a: float = float("nan")
    hw_b: float = float("nan")
    source: dict = field(default_factory=dict)
    scan: dict = field(default_factory=dict)

    def priors(self, rel: float = 0.5, model: str = "mp_tat", S_bounds=(0.1, 40.0), hw_bounds=(0.01, 0.2)) -> dict:
        """Prior ranges for ``run_comparison(overrides=...)``: value × [1 − rel, 1 + rel], clipped."""
        def rng(v, lo, hi):
            return (float(max(lo, v * (1 - rel))), float(min(hi, v * (1 + rel))))
        return {f"{model}.S": rng(self.S, *S_bounds), f"{model}.hw": rng(self.hw, *hw_bounds)}

    def summary(self) -> str:
        return (f"ΔQ = {self.dQ:.3f} amu^½ Å, ħω = {1e3 * self.hw:.1f} meV, E_rel = {self.E_rel:.3f} eV, "
                f"S = {self.S:.2f}  [" + "; ".join(f"{k}: {v}" for k, v in self.source.items()) + "]")


def trap_phonons(atoms_a, atoms_b, calc=None, energies=None, fractions=np.linspace(-0.3, 1.3, 17),
                 window: Optional[float] = None) -> TrapPhonons:
    """S and ħω of a trap from its two relaxed geometries (ASE Atoms, same atom order).

    ``calc``: an ASE calculator (e.g. :func:`get_calculator`) used to scan E(Q) through both
    minima; ħω is fitted around each end point and combined as their geometric mean.
    ``energies``: alternatively {'a': (Q, E), 'b': (Q, E)} from your own DFT scans (Q measured
    from geometry a, in amu^½ Å). One of the two is required.
    """
    pa = atoms_a.get_positions(); pb = atoms_b.get_positions()
    cell = atoms_a.cell.array if atoms_a.pbc.any() else None
    dQ = delta_Q(pa, pb, atoms_a.get_masses(), cell)
    src = {"ΔQ": "the two supplied geometries"}
    scan = {}
    if energies is None:
        if calc is None:
            raise ValueError("give an ASE calculator (calc=...) or your own E(Q) scans (energies=...)")
        Q, E = cc_scan(atoms_a, atoms_b, calc, fractions)
        scan = dict(Q=Q, E=E)
        w = window if window is not None else 0.35 * dQ
        fa = fit_cc(Q, E, 0.0, w)
        fb = fit_cc(Q, E, dQ, w)
        hw_a, hw_b = fa["hw"], fb["hw"]
        src["ħω"] = f"curvature of {type(calc).__name__} energies at both geometries"
    else:
        fa = fit_cc(*energies["a"], Q0=0.0, window=window) if "a" in energies else None
        fb = fit_cc(*energies["b"], Q0=dQ, window=window) if "b" in energies else None
        hw_a = fa["hw"] if fa else np.nan
        hw_b = fb["hw"] if fb else np.nan
        src["ħω"] = "user-supplied E(Q)"
    hws = [h for h in (hw_a, hw_b) if np.isfinite(h)]
    if not hws:
        raise ValueError("no positive curvature found along Q; check the geometries and the scan range")
    hw = float(np.exp(np.mean(np.log(hws))))
    S, E_rel = huang_rhys(dQ, hw)
    return TrapPhonons(dQ=dQ, hw=hw, S=S, E_rel=E_rel, hw_a=hw_a, hw_b=hw_b, source=src, scan=scan)

"""Resonant transport through one molecular level (Landauer, Breit–Wigner).

``SingleLevel`` is the single-level model used throughout molecular electronics
(e.g. I. Bâldea, Phys. Rev. B 85, 035442 (2012); J. M. Beebe et al., Phys. Rev. Lett.
97, 026801 (2006)): one orbital at energy ε0 from the electrode Fermi level, broadened by
its couplings Γ_L, Γ_R to the electrodes, gives the transmission

    T(E, V) = Γ_L Γ_R / [(E − ε(V))² + Γ²/4],   Γ = Γ_L + Γ_R,   ε(V) = ε0 + γ eV,

and the Landauer current

    I = (2e/h) ∫ dE T(E, V) [f(E − eV/2) − f(E + eV/2)].

Writing T = (2π Γ_L Γ_R / Γ) · L(E) with L a normalised Lorentzian of FWHM Γ, the energy
integral at any temperature is exact:

    ∫ L(E) f(E − μ) dE = ½ − (1/π) Im ψ(½ + (Γ/2 + i(ε − μ)) / (2π kT)),

with ψ the digamma function (Lorentzian ⊗ Fermi function). At T → 0 this becomes
½ + arctan((μ − ε)/(Γ/2))/π, so

    I(T = 0) = (2e/h)(2Γ_LΓ_R/Γ)[arctan((eV/2 − ε)/(Γ/2)) + arctan((eV/2 + ε)/(Γ/2))].

Fingerprints
------------
* Off resonance (Γ ≪ |ε0|) the current is I ∝ V / (ε² − V²/4): ohmic at low bias,
  super-linear at high bias, with almost no temperature dependence.
* Transition-voltage spectroscopy: the minimum of ln(I/V²) vs 1/V (the Fowler–Nordheim
  plot) sits at eV_t = 2|ε0|/√3 for a symmetric junction (γ = 0) (Bâldea 2012). With the
  level following the bias, ε = ε0 + γV, the same off-resonance algebra gives
  eV_t = 2|ε0| / (√(3 + 4γ²) − 4γ) (derived here; it reduces to 2|ε0|/√3 at γ = 0).
* Thickness (molecular length) enters only through the couplings: Γ_LΓ_R ∝ e^{−β d}, so
  ln J falls linearly in d with slope −β while the shape of I(V) is unchanged.
* Temperature enters only through the Fermi tails: weak, unless ε0 is within a few kT
  of the bias window.

Parameters: ε0 (eV, taken > 0; a HOMO at −ε0 with asymmetry −γ gives the same current),
γ (level shift per volt), Γ (total broadening, eV) and β (nm⁻¹, length decay of the coupling
product; fixed by default because a single-thickness data set cannot determine it). The
prefactor log10_C absorbs (2e/h)(2π Γ_LΓ_R/Γ) × (molecules per unit area) e^{β d_ref}.
"""
from __future__ import annotations

import numpy as np
from scipy.special import psi

from ..constants import e, h
from .base import Mechanism, Param, Check, LN_FLOOR, kT, fmt

PREF_LANDAUER = 2.0 * e / h          # A per eV of transmission-weighted energy window (2e/h × 1 eV / e)


def occupied_fraction(eps, Gamma, mu, T):
    """∫ L(E) f(E − μ) dE for a Lorentzian of centre ``eps`` and FWHM ``Gamma`` (eV).

    Exact at any temperature (digamma form); falls back to the T = 0 arctan form below 1 mK.
    """
    eps, Gamma, mu, T = np.broadcast_arrays(*(np.asarray(x, float) for x in (eps, Gamma, mu, T)))
    kt = kT(np.maximum(T, 1e-3))
    z = 0.5 + (0.5 * Gamma + 1j * (eps - mu)) / (2.0 * np.pi * kt)
    finite = 0.5 - np.imag(psi(z)) / np.pi
    zero = 0.5 + np.arctan((mu - eps) / (0.5 * Gamma)) / np.pi
    return np.where(T < 1e-3, zero, finite)


def window_integral(V, T, eps0, gamma, Gamma):
    """∫ L(E) [f(E − V/2) − f(E + V/2)] dE, the Lorentzian weight inside the bias window."""
    V = np.asarray(V, float)
    eps = eps0 + gamma * V
    return occupied_fraction(eps, Gamma, 0.5 * V, T) - occupied_fraction(eps, Gamma, -0.5 * V, T)


def current_T0(V, eps0, gamma, GammaL, GammaR):
    """Closed-form zero-temperature current (A) of one molecule (reference for tests)."""
    G = GammaL + GammaR
    eps = eps0 + gamma * np.asarray(V, float)
    return PREF_LANDAUER * e * (2.0 * GammaL * GammaR / G) * (
        np.arctan((0.5 * V - eps) / (0.5 * G)) + np.arctan((0.5 * V + eps) / (0.5 * G)))


def transition_voltage(eps0, gamma=0.0):
    """Off-resonance transition voltage eV_t = 2|ε0| / (√(3 + 4γ²) − 4γ)."""
    return 2.0 * abs(eps0) / (np.sqrt(3.0 + 4.0 * gamma**2) - 4.0 * gamma)


class SingleLevel(Mechanism):
    key = "single_level"
    name = "Resonant tunnelling through one molecular level (Landauer / Breit–Wigner)"
    family = "coherent tunnelling"
    section = "VI (molecular junctions)"
    short = ("I = (2e/h) ∫ Γ_LΓ_R/[(E−ε0−γeV)² + Γ²/4] [f_L − f_R] dE; exact at all T through the "
             "digamma function. Transition voltage eV_t = 2|ε0|/√3 for a symmetric junction.")
    linearising_plot = "ln(I/V²) vs 1/V (transition-voltage minimum at 2ε0/√3)"
    d_axis_params = ("beta",)       # freed automatically by barista.bayes.run when ≥ 2 thicknesses
    params = [
        Param("eps0", "eV", 0.02, 3.0, 0.8, "level offset |ε0| from the electrode Fermi level",
              sanity=(0.05, 2.5)),
        Param("gamma", "", -0.5, 0.5, 0.0, "voltage-division asymmetry γ: ε(V) = ε0 + γ eV",
              sanity=(-0.5, 0.5)),
        Param("Gamma", "eV", 1e-5, 0.5, 0.01, "total level broadening Γ = Γ_L + Γ_R",
              sanity=(1e-5, 0.3), log=True),
        Param("beta", "nm⁻¹", 0.0, 25.0, 8.0, "length decay of Γ_LΓ_R (ln J ∝ −β d)",
              sanity=(1.0, 20.0), fixed_default=True),
        Param("log10_C", "", -40, 40, 0.0, "(2e/h)(2πΓ_LΓ_R/Γ) × molecules per area (A m⁻²)",
              profile=True),
    ]
    T_dependence = "weak (Fermi tails); activated only when ε0 approaches the bias window"
    V_dependence = "ohmic → I ∝ V/(ε² − V²/4); TVS minimum at eV_t = 2ε0/√3; step at resonance"
    d_scaling = "ln J ∝ −β d (couplings), shape of I(V) unchanged"
    key_condition = "one orbital dominates; Γ ≪ ε0 off resonance; no vibronic or Coulomb effects"
    necessary = "weak T dependence; V_t independent of T; same I(V) shape at every length"
    falsified_by = "Arrhenius behaviour with Ea ≫ kT; V_t that shifts with temperature; length-dependent shape"
    alternatives = "coherent barrier tunnelling (Simmons); nearest-neighbour hopping; polaron hopping"
    minimum_measurements = "I(V) up to beyond V_t; T series; molecular-length series"

    def lnJ(self, V, T, d, p, dev):
        V = np.maximum(np.asarray(V, float), 1e-9)
        T = np.asarray(T, float)
        d = np.asarray(d, float)
        w = window_integral(V, T, p["eps0"], p["gamma"], p["Gamma"])
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.log(np.maximum(w, 1e-300)) - p.get("beta", 0.0) * d * 1e9
        return np.maximum(out, LN_FLOOR)

    def checks(self, p, perr, ds, dev, diag):
        out = []
        eps0, Gamma, gamma = p["eps0"], p["Gamma"], p["gamma"]
        Vt = transition_voltage(eps0, gamma)
        Vmax = float(ds.positive().V.max()) if ds is not None and len(ds.positive()) else np.nan
        if np.isfinite(Vmax):
            if Vmax < 0.8 * Vt:
                out.append(Check("warn", f"the data stop at {Vmax:.2f} V, below the predicted transition voltage "
                                 f"V_t = {Vt:.2f} V: ε0 is set by curvature only; extend the bias range", -1))
            else:
                out.append(Check("ok", f"predicted transition voltage V_t = {Vt:.2f} V lies inside the measured range; "
                                 "compare with the minimum of ln(I/V²) vs 1/V", +1))
        if Gamma > 0.5 * eps0:
            out.append(Check("warn", f"Γ = {Gamma:.3g} eV is not small against ε0 = {eps0:.2f} eV: the level is "
                             "strongly hybridised, so a single-orbital picture is questionable", -1))
        if abs(gamma) > 0.45:
            out.append(Check("warn", f"γ = {gamma:.2f} at the edge of its physical range (|γ| ≤ ½)", -1))
        return out

    def summary(self, p, perr):
        Vt = transition_voltage(p["eps0"], p["gamma"])
        return (f"ε0 = {fmt(p['eps0'], perr.get('eps0'), 'eV')}, γ = {fmt(p['gamma'], perr.get('gamma'))}, "
                f"Γ = {fmt(p['Gamma'], perr.get('Gamma'), 'eV')}, V_t = {Vt:.3g} V")

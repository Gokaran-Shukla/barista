"""Multiphonon trap-assisted tunnelling and gate-stack voltage division.

``MultiphononTAT`` is a compact single-trap version of the statistical multiphonon
TAT model of Vandelli et al., IEEE TED 58, 2878 (2011), Eqs. (1)-(10):

* a trap of thermal ionisation energy E_T below the barrier band edge sits at depth x
  in a layer of thickness d; traps are uniform in x;
* capture from the cathode releases m phonons (m < 0: absorbs |m|),
  rate c(x) = sum_m L(m) f_cath(E_t + m hw) P_T(0 -> x, E_t + m hw);
* emission to the anode absorbs n >= 0 phonons,
  rate e(x) = sum_n L(n) exp(-n hw / kT) [1 - f_an(E_t + n hw)] P_T(x -> d, E_t + n hw);
* each trap carries c e / (c + e) (Eq. 1 for a one-trap path), and
  J = C * int_0^d c e / (c + e) dx, with C a free prefactor (N_T c0 q);
* L(m) is the Henry-Lang multiphonon transition probability (Eq. 9) with Huang-Rhys
  factor S and phonon energy hw, and P_T the WKB probability through the tilted band.

Energies are in eV relative to the cathode Fermi level: the band edge is Phi at the
cathode and Phi - V at the anode, the trap level is E_t(x) = Phi - E_T - V x/d, and the
cathode supplies electrons from its band edge at -delta upwards with Fermi occupancy.

``VoltageDivision`` wraps any mechanism for one layer of a gate stack: the layer sees
V_layer = eta (V_gate - V0 - gamma (T - 300 K)), with eta the capacitive division ratio
and V0 the flat-band voltage plus surface potential (gamma its temperature drift).
"""
from __future__ import annotations

import dataclasses

import numpy as np
from scipy.special import gammaln, ive, logsumexp

from ..constants import kB_eV
from .base import LN_FLOOR, Check, Mechanism, Param, fmt, kT, softplus
from .tunnelling import _trapezoid_integral, _wkb_c0


# ---------------------------------------------------------------------------
# Henry-Lang multiphonon transition probability
# ---------------------------------------------------------------------------
def ln_henry_lang(m, S, hw, T, nseries=40):
    """ln L(m) of Vandelli Eq. (9), for integer m (any sign) and temperatures T.

    L(m) = ((fB+1)/fB)^{m/2} exp[-S(2fB+1)] I_m(2S sqrt(fB(fB+1))),  fB = 1/(e^{hw/kT}-1).

    Returns an array of shape (len(T), len(m)). Stable down to T -> 0, where
    L(m) -> e^{-S} S^m / m! for m >= 0 and L(m < 0) -> 0, and it obeys detailed
    balance L(-m) = L(m) exp(-m hw / kT) at every T.
    """
    m = np.atleast_1d(np.asarray(m, int))
    T = np.atleast_1d(np.asarray(T, float))
    S = float(S)
    hw = float(hw)
    x = hw / np.maximum(kB_eV * T, 1e-30)                       # hw / kT
    with np.errstate(over="ignore"):
        fB = np.where(x < 700, 1.0 / np.expm1(np.minimum(x, 700)), 0.0)
    ma = np.abs(m)[None, :].astype(float)
    fBc = fB[:, None]
    xc = x[:, None]
    z = 2.0 * S * np.sqrt(fBc * (fBc + 1.0))
    base = -S * (2.0 * fBc + 1.0)

    # series form, exact for any z but used where z << m:
    # ln L = m ln S + m ln(1+fB) - S(2fB+1) - ln m! + ln sum_k (z^2/4)^k m! / (k! (m+k)!)
    k = np.arange(nseries)[:, None, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        lq = np.log(z * z / 4.0)
        terms = np.where(k == 0, 0.0,
                         k * lq[None] - gammaln(k + 1.0) - (gammaln(ma[None] + k + 1.0) - gammaln(ma[None] + 1.0)))
    ln_series = (ma * np.log(S) + ma * np.log1p(fBc) + base - gammaln(ma + 1.0)
                 + logsumexp(terms, axis=0))

    # Bessel form where I_m(z) is representable
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        iv = ive(ma, z)
        ln_bessel = 0.5 * ma * np.log1p(1.0 / np.where(fBc > 0, fBc, 1.0)) + base + np.log(iv) + z
    use_b = (iv > 1e-250) & (fBc > 1e-300) & np.isfinite(ln_bessel)
    out = np.where(use_b, ln_bessel, ln_series)
    # detailed balance for m < 0 (absorption of |m| phonons)
    out = np.where(m[None, :] < 0, out - ma * xc, out)
    return out


# ---------------------------------------------------------------------------
# the mechanism
# ---------------------------------------------------------------------------
class MultiphononTAT(Mechanism):
    key = "mp_tat"
    name = "Multiphonon trap-assisted tunnelling (Henry–Lang, Vandelli 2011)"
    family = "defect-mediated tunnelling"
    section = "IX.A"
    short = ("Sequential capture/emission through traps of ionisation energy E_T, each step "
             "dressed by the Henry–Lang multiphonon factor L(m; S, ħω, T): "
             "J ∝ ∫ c·e/(c+e) dx over trap depth.")
    linearising_plot = "ln J vs 1/T at fixed V (saturates as T → 0, follows L(0) when emission-limited)"
    params = [
        Param("phi", "eV", 0.3, 4.5, 2.0, "band edge above the cathode Fermi level Φ", sanity=(1.0, 3.5),
              device_key="barrier_eV"),
        Param("ET", "eV", 0.2, 4.0, 1.8, "trap thermal ionisation energy below the band edge",
              sanity=(0.5, 3.5), device_key="trap_depth_eV"),
        Param("S", "", 0.1, 40.0, 6.0, "Huang–Rhys factor (E_REL = S ħω)", sanity=(0.5, 25.0)),
        Param("hw", "eV", 0.01, 0.2, 0.06, "effective phonon energy ħω", sanity=(0.02, 0.12)),
        Param("mstar", "m_e", 0.05, 3.0, 0.5, "tunnelling mass", device_key="mass_ratio", fixed_default=True),
        Param("delta", "eV", 0.0, 1.0, 0.1, "cathode band edge below its Fermi level", fixed_default=True),
        Param("log10_C", "", -60, 60, 10.0, "N_T c0 q prefactor (A m⁻²)", profile=True),
    ]
    expensive = True
    T_dependence = "saturates at low T (nuclear tunnelling), activated at high T; set by S and ħω"
    V_dependence = "field-enhanced through the WKB factors; resonant capture/emission windows"
    d_scaling = "∝ trap number; ~e^{−κd}"
    key_condition = "trap–phonon coupling S ≳ 1; traps between the electrodes"
    necessary = "J(T) flattens to a non-zero floor below ~ħω/3k; S, ħω physical"
    falsified_by = "pure Arrhenius down to the lowest T; T-independent current at all biases"
    alternatives = "Poole–Frenkel; elastic TAT; hopping"
    minimum_measurements = "wide T range (≲ 50 K to ≳ 300 K); several biases; thickness series"

    nx = 32          # trap positions
    edge_width = 0.01  # eV, broadening of the electrode Fermi edges
    nc_max = 60      # capture phonon terms per trap
    ne_max = 120     # emission phonon terms per trap

    def lnJ(self, V, T, d, p, dev):
        V = np.maximum(np.asarray(V, float), 1e-6)
        T = np.asarray(T, float)
        d = np.asarray(d, float)
        V, T, d = np.broadcast_arrays(V, T, d)
        phi, ET, S, hw = float(p["phi"]), float(p["ET"]), float(p["S"]), float(p["hw"])
        delta = float(p.get("delta", 0.1))
        c0 = _wkb_c0(float(p["mstar"]))
        nx = self.nx
        u = ((np.arange(nx) + 0.5) / nx)[:, None]                     # (nx, 1)
        x = u * d[None, :]                                            # (nx, n) metres
        Vu = V[None, :] * u                                           # drop up to x (eV)
        Et = phi - ET - Vu                                            # trap level (nx, n)
        # electrode occupancies use kT broadened by edge_width: real electrodes (an
        # inversion layer, a metal under bias) have no infinitely sharp Fermi edge, and the
        # broadening keeps the trap-position quadrature accurate at liquid-helium T
        kt = np.sqrt(kT(T) ** 2 + self.edge_width ** 2)[None, :]       # (1, n)

        # unique temperatures -> rows of the L(m) table
        Tu, iT = np.unique(T, return_inverse=True)
        kt_max = float(kB_eV * Tu.max())

        # capture: m = m0 + j covers cathode energies from -delta to ~14 kT
        nc = int(min(self.nc_max, np.ceil((delta + 14.0 * kt_max) / hw) + 2))
        m0 = np.ceil((-delta - Et) / hw).astype(int)                  # (nx, n)
        mc = m0[None] + np.arange(nc)[:, None, None]                  # (nc, nx, n)
        # emission: n = 0..ne
        ne = int(min(self.ne_max, np.ceil(max(ET, 0.2) / hw) + 4))
        me_ = np.arange(ne)

        M = int(max(np.abs(mc).max(), ne)) + 1
        mm = np.arange(-M, M + 1)
        lnL = ln_henry_lang(mm, S, hw, Tu)                            # (nT, 2M+1)
        # drop emission terms that are > e^-40 below the zero-phonon term at every T;
        # no WKB gain over the remaining barrier can make up for that
        rel = lnL[:, M - me_] - lnL[:, [M]]                           # (nT, ne)
        keep = np.nonzero((rel > -40.0).any(axis=0))[0]
        ne = int(keep.max()) + 1 if keep.size else 1
        me_ = me_[:ne]

        # ---- capture rate
        Ec = Et[None] + mc * hw                                       # (nc, nx, n)
        lnLc = lnL[iT[None, None, :], mc + M]
        lnf = -softplus(Ec / kt[None])                                # Fermi occupancy of the cathode
        a1 = phi - Ec
        lnT1 = -c0 * _trapezoid_integral(a1, Vu[None], x[None])
        lnc = logsumexp(lnLc + lnf + lnT1, axis=0)                     # (nx, n)

        # ---- emission rate
        Ee = Et[None] + me_[:, None, None] * hw                       # (ne, nx, n)
        lnLe = lnL[iT[None, None, :], (-me_ + M)[:, None, None]]
        lnempty = -softplus(-(Ee + V[None, None, :]) / kt[None])       # empty anode states
        a2 = phi - Vu[None] - Ee
        rem = (d[None, :] - x)[None]
        lnT2 = -c0 * _trapezoid_integral(a2, (V[None, :] * (1.0 - u))[None], rem)
        lne = logsumexp(lnLe + lnempty + lnT2, axis=0)

        lnr = lnc + lne - np.logaddexp(lnc, lne)
        lnJ = logsumexp(lnr, axis=0) + np.log(d / nx)
        lnJ = np.where(np.isfinite(lnJ), lnJ, LN_FLOOR)
        return np.maximum(lnJ, LN_FLOOR)

    def checks(self, p, perr, ds, dev, diag):
        out = []
        erel = p["S"] * p["hw"]
        if erel > p["ET"] + 0.5:
            out.append(Check("warn", f"relaxation energy S·ħω = {erel:.2f} eV exceeds the ionisation "
                             f"energy E_T = {p['ET']:.2f} eV by a lot", -1))
        return out

    def summary(self, p, perr):
        return (f"E_T = {fmt(p['ET'], perr.get('ET'), 'eV')}, S = {fmt(p['S'], perr.get('S'))}, "
                f"ħω = {fmt(p['hw'], perr.get('hw'), 'eV')} (E_REL = {p['S'] * p['hw']:.2f} eV), "
                f"Φ = {fmt(p['phi'], perr.get('phi'), 'eV')}")


# ---------------------------------------------------------------------------
# gate-stack voltage division
# ---------------------------------------------------------------------------
class VoltageDivision(Mechanism):
    """Apply a mechanism to one layer of a gate stack.

    The layer sees V_layer = eta (V_gate - V0 - gamma_mV_K 1e-3 (T - 300 K)); points with
    V_layer <= 0 get the floor current. ``d_layer_nm`` (optional) replaces the data
    thickness by the active layer's thickness, e.g. the 1.1 nm interfacial SiO2.

    Default priors: eta in [0.3, 0.6] (capacitive division of SiO2/HfO2 stacks),
    V0 in [-0.2, 0.8] V, gamma in [-1.5, 0.5] mV/K.

    ``prefactor_decades`` (optional) gives the log10 prefactor a range of that many
    decades centred on the inner model's range, so that models compared by evidence
    carry the same prefactor prior width.
    """

    def __init__(self, inner, eta=(0.3, 0.6), V0=(-0.2, 0.8), gamma=(-1.5, 0.5),
                 d_layer_nm=None, free_gamma=True, prefactor_decades=None):
        from . import REGISTRY
        self.inner = REGISTRY[inner] if isinstance(inner, str) else inner
        self.key = f"{self.inner.key}@stack"
        self.name = f"{self.inner.name} (gate-stack layer)"
        self.short = self.inner.short + " Layer voltage η(V − V0 − γ(T − 300 K))."
        self.family = self.inner.family
        self.section = self.inner.section
        self.expensive = getattr(self.inner, "expensive", False)
        self.d_layer = None if d_layer_nm is None else float(d_layer_nm) * 1e-9
        inner_params = []
        for q in self.inner.params:
            if q.profile and prefactor_decades is not None:
                mid = 0.5 * (q.lo + q.hi)
                q = dataclasses.replace(q, lo=mid - 0.5 * prefactor_decades, hi=mid + 0.5 * prefactor_decades)
            inner_params.append(q)
        self.params = inner_params + [
            Param("eta", "", 0.05, 1.0, float(np.mean(eta)), "layer share of the gate voltage", sanity=tuple(eta)),
            Param("V0", "V", -1.0, 1.5, float(np.mean(V0)), "flat band + surface potential", sanity=tuple(V0)),
            Param("gamma", "mV/K", -5.0, 5.0, 0.0, "temperature drift of V0", sanity=tuple(gamma),
                  fixed_default=not free_gamma),
        ]

    def layer_voltage(self, V, T, p):
        return p["eta"] * (np.asarray(V, float) - p["V0"] - 1e-3 * p["gamma"] * (np.asarray(T, float) - 300.0))

    def lnJ(self, V, T, d, p, dev):
        V, T, d = np.broadcast_arrays(np.asarray(V, float), np.asarray(T, float), np.asarray(d, float))
        Vl = self.layer_voltage(V, T, p)
        dl = d if self.d_layer is None else np.full(d.shape, self.d_layer)
        ok = Vl > 1e-4
        out = np.full(Vl.shape, LN_FLOOR, float)
        if ok.any():
            out[ok] = self.inner.lnJ(Vl[ok], T[ok], dl[ok], p, dev)
        return out

    def checks(self, p, perr, ds, dev, diag):
        return self.inner.checks(p, perr, ds, dev, diag)

    def summary(self, p, perr):
        return (self.inner.summary(p, perr) + f"; η = {fmt(p['eta'], perr.get('eta'))}, "
                f"V0 = {fmt(p['V0'], perr.get('V0'), 'V')}, γ = {fmt(p['gamma'], perr.get('gamma'), 'mV/K')}")


class ParallelLayers(Mechanism):
    """Two conduction channels in parallel, each in its own layer of a gate stack.

    Channel a sees eta_a (V_gate - V0 - gamma (T - 300 K)) across d_a, channel b sees
    eta_b (...) across d_b; V0 and gamma are shared. J = J_a + 10^rho J_b, with a's
    log10 prefactor marginalised as usual and rho sampled. Inner parameters are named
    'a.<name>' and 'b.<name>'.
    """

    def __init__(self, a, b, d_a_nm, d_b_nm, eta_a=(0.3, 0.6), eta_b=(0.3, 0.6), V0=(-0.2, 0.8),
                 gamma=(-1.5, 0.5), rho=(-12.0, 12.0), free_gamma=True, prefactor_decades=None):
        from . import REGISTRY
        self.a = REGISTRY[a] if isinstance(a, str) else a
        self.b = REGISTRY[b] if isinstance(b, str) else b
        self.d_a, self.d_b = float(d_a_nm) * 1e-9, float(d_b_nm) * 1e-9
        self.key = f"{self.a.key}+{self.b.key}@stack"
        self.name = f"{self.a.name} in parallel with {self.b.name} (gate stack)"
        self.family = "parallel"
        self.expensive = getattr(self.a, "expensive", False) or getattr(self.b, "expensive", False)
        ps = []
        for q in self.a.params:
            if q.profile:
                if prefactor_decades is not None:
                    mid = 0.5 * (q.lo + q.hi)
                    q = dataclasses.replace(q, lo=mid - 0.5 * prefactor_decades, hi=mid + 0.5 * prefactor_decades)
                ps.append(q)
            else:
                ps.append(dataclasses.replace(q, name="a." + q.name))
        ps += [dataclasses.replace(q, name="b." + q.name) for q in self.b.params if not q.profile]
        ps += [
            Param("a.eta", "", 0.05, 1.0, float(np.mean(eta_a)), "channel a share of the gate voltage", sanity=tuple(eta_a)),
            Param("b.eta", "", 0.05, 1.0, float(np.mean(eta_b)), "channel b share of the gate voltage", sanity=tuple(eta_b)),
            Param("V0", "V", -1.0, 1.5, float(np.mean(V0)), "flat band + surface potential", sanity=tuple(V0)),
            Param("gamma", "mV/K", -5.0, 5.0, 0.0, "temperature drift of V0", sanity=tuple(gamma),
                  fixed_default=not free_gamma),
            Param("rho", "", rho[0], rho[1], 0.0, "log10 weight of channel b", sanity=tuple(rho)),
        ]
        self.params = ps

    @staticmethod
    def _channel(mech, eta, d, V, T, p, prefix, dev):
        Vl = eta * (V - p["V0"] - 1e-3 * p["gamma"] * (T - 300.0))
        q = {k[len(prefix):]: v for k, v in p.items() if k.startswith(prefix)}
        out = np.full(V.shape, LN_FLOOR, float)
        ok = Vl > 1e-4
        if ok.any():
            out[ok] = mech.lnJ(Vl[ok], T[ok], np.full(int(ok.sum()), d), q, dev)
        return out

    def lnJ(self, V, T, d, p, dev):
        V, T, d = np.broadcast_arrays(np.asarray(V, float), np.asarray(T, float), np.asarray(d, float))
        la = self._channel(self.a, p["a.eta"], self.d_a, V, T, p, "a.", dev)
        lb = self._channel(self.b, p["b.eta"], self.d_b, V, T, p, "b.", dev) + np.log(10.0) * p["rho"]
        return np.logaddexp(la, lb)

    def summary(self, p, perr):
        return f"{self.a.key} ∥ {self.b.key}: ρ = {p['rho']:.2f}, η_a = {p['a.eta']:.2f}, η_b = {p['b.eta']:.2f}"

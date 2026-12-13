# barista.bayes — first tests (Paper 1)

Bayesian evidence and full posteriors for the BARISTA mechanisms. The log-prefactor and the
log-space noise level are integrated out analytically (see the docstring of
`barista/bayes/model.py`), so nested sampling runs only over the physical parameters and
`ln Z` is the full marginal likelihood of each mechanism.

Install: `pip install -e ".[bayes]"`

| script | what it does | runtime (2 cores) |
|---|---|---|
| `table8_bayes.py` | review Table 8 data (Poole–Frenkel truth) vs 10 mechanisms at three data coverages | ~9 min |
| `prior_sensitivity.py` | PF vs Schottky with physical (Table 18) vs wide priors | ~1 min |
| `coherent_recovery.py` | posterior of (Φ, m*) for coherent tunnelling, one vs three thicknesses | ~12 min |
| `make_figures.py` | `fig_evidence_vs_coverage.*`, `fig_coherent_posterior.*` | seconds |

## First real data: Wang, Lee & Reed alkanethiol junctions

`data/` holds I(V, T, d) extracted exactly from the vector figures of W. Wang, T. Lee and
M. A. Reed, Rep. Prog. Phys. 68, 523 (2005) (same devices as Phys. Rev. B 68, 035416 (2003)),
with the extraction scripts:

| file | content |
|---|---|
| `alkanethiol_wang_lee_reed.csv` | C12, 0.1–1.0 V, 80–300 K (Fig. 3b, 230 points); C8/C12/C16 at 0.1–1.0 V (Fig. 7, 30 points) |
| `c8_defect_device_wang_lee_reed.csv` | C8 device with a defect, 0–0.2 V, 180–270 K (Fig. 4b, ~190 points) |

The C12 curves jump by 0.2–0.35 in ln I between 150 K and 140 K at every bias, so the two
temperature ranges are given separate prefactors (`group` column, marginalised analytically).

| script | result |
|---|---|
| `alkanethiol_bayes.py` | coherent tunnelling preferred by ln B ≥ 208; β₀ = 0.799 ± 0.012 Å⁻¹ (published 0.79 ± 0.01) |
| `alkanethiol_bayes.py coherent+nn_hopping` | no evidence for a parallel activated channel (ln B = −0.6 against adding it) |
| `c8_defect_bayes.py` | hopping preferred over tunnelling by ln B > 400; NN Ea = 173 meV (published 190 meV) |
| `alkanethiol_figures.py` | `fig_alkanethiol_bayes.*` |

### The same data from the command line, with the single-level model

```bash
barista bayes data/alkanethiol_wang_lee_reed.csv --models coherent,single_level --group group --no-design
```

The opt-in `single_level` model (one Lorentzian level, Landauer) recovers the length decay
β = 7.95 [7.87, 8.04] nm⁻¹, the published 0.79 ± 0.01 Å⁻¹, and has a higher evidence than
`coherent` (ln B = 73.6 at nlive = 200). Do not read that as a molecular-orbital result: its level offset
ε0 = 0.47 eV and a broadening Γ pinned at the 0.3 eV prior edge are not physical for alkanethiols, whose
frontier orbitals lie well over 1 eV from the Fermi level, and the posterior predictive check flags both models
as SYSTEMATIC MISFIT (residual correlation along the curves, p < 0.001). With data only up to 1 V, below
any transition voltage, the single level acts as a flexible off-resonant curve. This is the case the check is
there for: a large Bayes factor between two models that both miss the shape.

## HfO2/SiO2 gate stacks: Poole–Frenkel or multiphonon TAT?

Southwick et al., IEEE TDMR 10, 201 (2010) read the 320–400 K gate current of
1.1 nm SiO2 / 3 or 5 nm HfO2 nMOS stacks as Poole–Frenkel emission. Vandelli et al.,
IEEE TED 58, 2878 (2011) measured such stacks from 6.2 K to 400 K and explained the
whole range with multiphonon trap-assisted tunnelling (MP-TAT). New in barista for this case:

| piece | where |
|---|---|
| `MultiphononTAT` (`mp_tat`): Henry–Lang L(m) (Vandelli Eq. 9), capture/emission rates through a trap level, parameters φ, E_T, S, ħω | `barista/models/multiphonon.py` |
| `VoltageDivision`: any mechanism inside a stack, V_layer = η (V_gate − V₀ − γ (T − 300 K)) | same file |
| `ParallelLayers`: two mechanisms in two layers, each with its own η, shared V₀ | same file |

`mp_tat` is in `REGISTRY` but not in `ALL`, so the default screens are unchanged.

Data: `data/hfo2_vandelli2011.csv`, digitised from the raster figures of Vandelli 2011
by `data/extract_vandelli2011.py` (Figs. 1a, 6, 7, 11, plus the simulated lines of Fig. 11
as `fig = 11sim`). Points were matched to the legend markers on the measurement grid and
checked on overlays; expect a few per cent in J.

| script | result |
|---|---|
| `hfo2_validate_mp_tat.py` | L(m) reproduces Vandelli's Fig. 4 to the reading precision; L(0) floor 6.2 K/400 K = 0.175 (data 0.14–0.19). With his S = 6, ħω = 60 meV fixed, the compact model follows his simulated Fig. 11 curves to rms 0.037 in ln J (max 0.13). S and ħω trade off along a valley: any S from about 4 to 14 fits as well (rms ≤ 0.041), so the Arrhenius curves alone pin S only to that range. The L(1) and L(2) floors come out 15–20 % above the inset of Fig. 11. |
| `hfo2_gate_stack_bayes.py all` | see the table below (~45 min on 4 cores; writes `hfo2_compare_*.csv` and `hfo2_posteriors_*.csv`) |
| `hfo2_sensitivity.py` | the full-window verdict with wider priors and a 3M-call cap |

ln B of the best model over the runner-up (physical priors fixed before fitting; V ≥ 1.0 V):

| stack | 6.2–400 K | 280–400 K (Southwick's window) |
|---|---|---|
| 3 nm HfO2 | MP-TAT over PF ∥ elastic TAT: 52.5 | PF ≈ MP-TAT: 0.01 |
| 5 nm HfO2 | MP-TAT over PF ∥ elastic TAT: 9.9 | PF over MP-TAT: 2.4 |

The full-window verdict holds with wider priors for both contenders (V₀ −0.8…0.8 V; for
MP-TAT φ 0.5–4 eV, E_T 0.2–3.5 eV, S ≤ 40, ħω ≤ 0.2 eV; for the elastic-TAT barrier up to
4.5 eV) and a 3M-call cap, under which every run converged: MP-TAT over PF ∥ elastic TAT by
ln B = 80.8 (3 nm) and 22.5 (5 nm). With the physical priors the PF ∥ TAT run for 3 nm stopped
at the 600k-call cap, so its 52.5 above is a lower-quality number; the sensitivity run is the
converged one. In Southwick's 280–400 K window alone the data cannot tell the two apart.

Caveats: the MP-TAT posteriors sit on edges of the physical priors (ħω, V₀, φ; S for 5 nm),
and the fitted trap energies (E_T ≈ 0.6–0.9 eV) are well below Vandelli's (1.4–3.4 eV), so this
compact single-level, single-layer model is a stand-in for his distributed-trap two-layer
simulation, not a re-derivation of his parameters. Vandelli's own simulation also misses the
5 nm data at 300 K.

Tests: `pytest tests/test_bayes.py` (analytic marginal vs numerical integral, recovery,
nested sampling vs emcee agreement, two-channel limit).

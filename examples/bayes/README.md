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

Tests: `pytest tests/test_bayes.py` (analytic marginal vs numerical integral, recovery,
nested sampling vs emcee agreement, two-channel limit).

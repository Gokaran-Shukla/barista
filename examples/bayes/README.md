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

Tests: `pytest tests/test_bayes.py` (analytic marginal vs numerical integral, recovery,
nested sampling vs emcee agreement, two-channel limit).

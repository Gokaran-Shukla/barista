# HfO2/SiO2 gate stacks — work in progress (not yet usable)

Target: settle Southwick et al., IEEE TDMR 10, 201 (2010) [Poole–Frenkel fails] vs
Vandelli et al., IEEE TED 58, 2878 (2011) [multiphonon trap-assisted tunnelling] on the same
TiN / HfO2 (3, 5 nm) / SiO2 (1.1 nm) / Si nMOSFETs, 6–400 K.

The PDFs are not in the repo (copyright). Put them next to these scripts as `vandelli2011.pdf`
and `southwick2010.pdf`, then extract the figure bitmaps (all figures are raster images):

    python -c "import pymupdf as f; d=f.open('vandelli2011.pdf'); [f.Pixmap(d,im[0]).save(f'vand_p{i+1}_img{j}.png') for i,p in enumerate(d) for j,im in enumerate(p.get_images(full=True))]"

Status
- `digitise_vandelli_fig11.py`: Fig. 11 (Jgate vs 1/T at Vgate = 1.7–2.0 V, 3 nm stack).
  Calibration is correct (x: 1/T log axis, frame 139–786 px = 1e-3..1e0; y: 10^0 at 454.5 px,
  180 px/decade). The 6–100 K plateau is read correctly. ABOVE ~150 K THE OUTPUT IS WRONG: hollow
  markers overlap each other and the authors' simulated curves (same colours), and the strip
  reader picks up the curves. Needs shape template matching; the assumed temperature grid
  (400, 360, 320, ... 6 K) is also unverified.
- `vandelli_fig11_grid_PARTIAL.csv`: output of the current script; trust only T <= 100 K.

Still needed before any Bayesian comparison
1. Digitise Vandelli Figs. 1(a), 6, 7, 11 (and Southwick Figs. 3, 5) correctly; use only
   region II (strong inversion, Vgate above ~0.7–0.8 V).
2. Gate-voltage division: V_layer = eta * (Vgate - V0), eta from the capacitive divider
   (Southwick Eq. 7), V0 = flat-band + surface potential as a sampled nuisance parameter.
   Southwick Fig. 2 gives E_HfO2(Vgate) for the 3 nm stack as a check.
3. New mechanism: multiphonon trap-assisted tunnelling (Henry–Lang L(m), Vandelli Eq. 9),
   parameters trap ionisation energy E_T, Huang–Rhys S, phonon energy hbar*omega_0.
   Validate against Vandelli's simulated curves before using it.

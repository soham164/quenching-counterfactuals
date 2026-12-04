# Getting CAMELS data and running cfq on it

Sources: camels.readthedocs.io (Data Access, Data organization, SubLink catalogs, News) and the CAMELS
public data release paper (arXiv:2201.01300). Docs were reorganised in 2024 and updated in 2026 -- always re-check
paths with `globus ls` instead of trusting any path written here.

## 1. Where the data lives and how to reach it
CAMELS is hosted at the Flatiron Institute (Rusty cluster, NYC). Access routes: Binder, Globus, plain URL,
FlatHUB (catalog browser), or directly on Rusty (/mnt/ceph/users/camels/PUBLIC_RELEASE) if you have an account.
Start at https://camels.readthedocs.io/en/latest/data_access.html (links there are kept current).
- Some simulations are marked private: fill the access form on that page; contact camel.simulations@gmail.com if
  there is no access after 1-2 days.
- Binder: explore/read data in a Jupyter notebook without downloading. Ephemeral (wiped after days idle); not for heavy compute.
- Globus (recommended for downloads): create a Globus account, install Globus Connect Personal on your machine, then
      globus login
      globus endpoint search "CAMELS"        # docs list endpoint 58bdcd24-6590-11ec-9b60-f9dfb1abb183
      globus ls  <CAMELS_EP>:/               # browse; confirm current folder layout
      globus transfer <CAMELS_EP>:<src> <YOUR_EP>:<dst> --recursive --label "camels subfind"
- URL: fine for a few small files, slow/unstable for bulk.

## 2. What to download (do NOT download snapshots; they are huge)
Top-level type folders: Sims, FOF_Subfind, Rockstar, SubLink, SubLink_gal, SCSAM.
Suite folders: IllustrisTNG, SIMBA, Astrid, ... (+ *_DM N-body counterparts). Volume folder (e.g. L25n256). Set folder.
For this project:
 1. FOF_Subfind catalogues  (subhalo/halo properties per snapshot)
 2. SubLink (DM-linked) and/or SubLink_gal (baryon-linked) merger trees -- same subhalo properties in both
 3. Parameter files for each set (format: simulation_name [params...] seed)
Sets (per suite): LH 1000 sims (random seeds, latin hypercube) = TRAINING; 1P 61 sims (one parameter at a time,
SAME seed) = PAIRED VALIDATION; CV 27 sims (same params, different seeds) = cosmic variance; EX 4 sims (extreme feedback).
IllustrisTNG also has BE ("Butterfly Effect"): 27 sims, identical ICs AND parameters, differing only by chaos
= the NOISE FLOOR for paired differences. This is exactly what the paired-validation needs.
Also: SB28 set (28-parameter Sobol, 2048 sims, with its own 1P sets) and, per the June 2026 news item, a new
second-generation TNG set -- optional extensions, check docs.

## 3. WARNINGS to check before trusting results
- Docs report a bug in FOF/Subfind catalogues for SIMBA, SIMBA_DM, Illustris_DM 1P and CV sets, a few Astrid_DM
  1P sims and EX sims (and all sets of Swift-EAGLE). The docs say studies using these 1P sets may be non-negligibly
  affected. Re-read the News page for current status; prefer IllustrisTNG hydro 1P for validation unless the docs
  say fixed. Cross-suite transfer must wait on this.
- Snapshot numbering was unified (TNG/SIMBA now follow the 91-snapshot numbering) -- map snapshot -> redshift from headers.
- Parameter meanings differ between codes (A_SN1/A_SN2/A_AGN1/A_AGN2): map to physical language before cross-code claims.
- L25n256 is low resolution: apply a minimum stellar mass / particle-number cut; sSFR thresholds are resolution-limited.

## 4. Procedure after download
1. Parse parameter files -> theta in [0,1] using prior ranges from the Parameters doc page.
2. Read SubLink trees (standard SubLink HDF5 format; consult the TNG SubLink docs for exact field names). Walk back from each
   z=0 central/satellite subhalo: spine = main progenitor branch; other progenitors merging into the spine = side branches.
   Pool deeper side-branch subtrees into leaf features (mass-weighted) -- document the choice.
3. Choose snapshot cut z_cut (e.g. z~0.5-1) and truncate the graph there; compute label y at z=0 from Subfind SFR / M* with a
   fixed sSFR threshold (test several). Nothing after z_cut may enter inputs (see test_no_leakage).
4. Fill the schema in cfq/data_camels.py (build_tree_batch) and call validate_batch.
5. Train: LH sims split BY SIMULATION (train/val/test boxes). Total-effect model on theta-independent covariates
   (DM halo mass history, merger ratios, environment, central flag); direct-effect model on full history + theta.
6. Validate total effects on 1P:
   a. No galaxy matching needed (population level): for each parameter step, compare predicted change in quenched fraction per
      halo-mass/central/environment bin with the empirical 1P difference. Express the discrepancy in units of BE-set scatter.
   b. Galaxy-level (optional): match subhalos between 1P sims (same ICs): position+mass at fixed snapshot or shared DM particle
      IDs from snapshots (heavy). Report match rate; drop poor matches.
7. Uncertainty: calibrate interval widths conformally on 1P pairs of some parameters, test on held-out parameters.
8. Report: factual metrics, TE agreement vs 1P with BE noise floor, DE/mediation (assumption-labelled), attribution by mass and
   central/satellite, bootstrap over boxes, repeated seeds.

# Paper plan: paired-simulation-validated counterfactual attribution of quenching

## Claim (what is actually novel)
Prior ML on CAMELS infers parameters from galaxies. We estimate *per-galaxy effects of feedback
parameters on outcomes* and, crucially, **validate them against held-out paired simulations**
(same ICs, different theta) -- plus a **direct vs history-mediated decomposition** of each effect.
Standalone "GNN + SHAP on CAMELS" is NOT novel; the paired validation + mediation decomposition + calibrated
uncertainty is the contribution. Verify novelty with a fresh literature search before submission.

## Estimands (must be stated in the paper)
- Total effect  TE_i(g)  = p(Y|ICs,theta_i') - p(Y|ICs,theta)         (history re-evolves)  -> model on theta-independent covariates
- Direct effect DE_i(g)  = p(Y|H_g,theta_i') - p(Y|H_g,theta)          (history frozen)       -> model on history + theta
- Mediated      ME_i(g)  = TE - DE
The brief's "history held fixed" corresponds to DE only, and is a *model-based* quantity, not an
observable. Only TE is checkable against paired sims; DE needs sequential-ignorability assumptions.

## Validation hierarchy
1. Synthetic universe with exact truth (this repo; done).
2. CAMELS 1P/CV paired sets: population-level (binned) TE vs empirical paired differences, with the
   chaos noise floor measured from repeated-seed/CV variance. Galaxy-level truth is unobservable.
3. Cross-suite transfer (TNG <-> SIMBA <-> Astrid) with parameter-meaning mapping; report where
   attributions *disagree* -- that is a result, not a failure.
4. Cosmic variance: split by simulation box; bootstrap over boxes.

## Hypotheses -> falsifiable tests
H1/H2 mass- and satellite-dependence of A_i: bin by halo mass/central flag, bootstrap CIs, compare with paired TE.
H3 modulation by merger/environment: interaction terms in TE, tested against paired sims per bin.
H4 cross-code disagreement: need genuinely different sub-grid codes (synthetic code B here is too mild).
H5 "merger-tree structure stabilises explanations": NOT supported in the synthetic run (spine-only
   matches the tree model); must be tested on real data and may be dropped.

## Required before submission (not done)
- Real CAMELS run (data_camels.py is an unvalidated interface).
- Calibrated uncertainty: ensemble intervals under-cover badly (see results); apply conformal calibration
  using paired sims and report coverage.
- Fix/justify direct-effect scale bias (estimates ~2x too small in synthetic).
- Multiple seeds of the whole experiment, with CIs on every table entry.
- Baselines from the literature (e.g. parameter-conditional emulators, SHAP on GBT) with equal tuning budget.

# Scientific and code credibility audit

Date: 2026-10-09. This continues the earlier findings in AUDIT_REPORT.md and
reviews the uncommitted simplification changes too.

**Energy correction following the audit:** at the user's direction, the shared
and DeepSets analyses now use 3.9 GeV, matching the generator. DeepSets caches
record energy and use a new version/energy-specific filename; the volume-response
cache key also changes. Dependent studies reject legacy cached model inputs.
The historical findings below refer to the saved 3.5 GeV results. DeepSets has
subsequently been regenerated as described below; the other studies remain historical.
Collision energy is still not metadata in the old
ROOT file, but the analysis configuration mismatch is corrected.
The updated suite passes all 29 tests, including a track at the eta acceptance
boundary, agreement between the two 3.9 GeV loaders, and rejection of legacy inputs.

## Completed DeepSets rerun

The corrected study now reads 500,000 entries at 3.9 GeV and retains 424,988
inelastic events: 212,494 train and 212,494 held out. All four networks were
retrained and all 12 PNG/PDF plot pairs regenerated with 200 paired bootstrap
replicas. The old DeepSets output is archived under
`data/results/archive/deepset_3p5_before_corrected_rerun_20261009/`.

The global penalty reduces DeepSets Npart MAE from 13.074 to 12.815 and its
held-out CDF distance from 0.00011846 to 0.00002115. Primary C4/C2 errors are
0.4817 for RefMult, 0.5279 for DeepSets, 0.5356 for constrained DeepSets, 0.5248
for MLP, and 0.5556 for constrained MLP. All paired model-minus-RefMult 95%
intervals include zero in both grouping schemes. These results do not establish
a clear cumulant improvement.

Direct CBWC reproduces the saved primary and shared-class cumulants. Saved
regression metrics and event alignment verify against the new cache. All four
checkpoints reproduce saved predictions within 0.0000611 Npart. Bootstrap
weights, common-fine-bin identity, and all PNGs were checked; details are in
`data/results/deepset/verification.json`.

The unbounded DeepSets regressors predict outside [0,394] for 225 and 256 of
212,494 events, respectively; each MLP has one such event. The report records
these tails and the histogram includes them. No prediction was clipped in the
metrics or cumulants. The current study report is `data/results/deepset/report.md`.

## Assessment

The saved regression numbers are internally reproducible, and the shared CBWC
calculation matches direct event resampling. The historical plots do **not** yet
justify a claim that a neural network improves a real-data cumulant measurement.
Event selection, source-energy assumptions, historical methods, finite-sample
bias, and missing DeepSets artifacts limit that interpretation. Code corrections
below apply to future runs; no historical physics result was silently replaced.

## Verified against saved data

- RefMult-only and eta/phi train/test splits are disjoint and cover their samples.
  Prediction event IDs, truth, RefMult, and proton counts match the held-out rows.
  Recomputed MAE, RMSE, and bias agree with every stored model metric.
- Accepted eta/phi histogram counts sum to RefMult. A synthetic ROOT test adds
  protons and antiprotons and verifies that RefMult, eta, phi, and **momentum**
  inputs do not change. It separately verifies that the proton observable does.
- The first 2,000 ROOT entries reproduce cached Npart, RefMult, and proton counts
  in all three event caches. This is a source-slice check, not a full-file checksum.
- Historical DeepSets raw cumulants, six-quantity arrays, C4/C2 error scores, and
  bootstrap standard deviations agree with each other. Its original event-level
  predictions and bootstrap weights are absent, preventing full reproduction.
- Seeded ties change some saved cumulants: the maximum absolute C1–C4 change is
  5.112 for the true-Npart reference and 1.941 for RefMult in the older studies.
  These are differences across quantities with different units, not effect sizes
  or significance estimates. They confirm that old plots are not current plots.

Reproduce these checks with `.venv/bin/python notebooks/audit_results.py`.
Detailed numerical checks, including occupancy by class, are in
`data/results/credibility_audit/checks.json`.

## Findings and corrections

1. **Noninteracting events changed the centrality denominator.** The 250k cache
   contains 37,729 Npart=0 events (15.09%); the 500k cache contains 75,012 (15.00%).
   Ranking all attempts makes the percentile population differ from an
   inelastic-event sample. The shared loader and standalone DeepSets loader now
   select Npart>0 before splitting/ranking and preserve original ROOT entry IDs.
   `n_events` limits entries read before selection; the retained count is smaller.
   `inelastic_only=False` remains available to reproduce legacy samples. This is
   a simulation event selection, not a model-input feature or detector trigger.

2. **DeepSets global-CDF batches were not representative.** Multiplicity sorting
   put narrow multiplicity ranges into batches, each penalized against the full
   training Npart distribution. That conflicts with regression within a narrow
   range. Training now randomly permutes events each epoch. Tests verify mixed
   multiplicities under a nonzero penalty and invariance to track permutation.
   The fixed target CDF still uses training labels only. Correcting this objective
   requires retraining; it does not establish that the penalty improves performance.

3. **The DeepSets Npart histogram omitted unconstrained DeepSets.** A list slice
   started at the second network. It now includes all four networks, excluding
   raw RefMult and the calibration lookup as intended.

4. **Distribution evaluation used training truth against held-out predictions.**
   The CDF metric now compares predictions against true Npart in the same held-out
   population. The training CDF remains exclusively the penalty target.

5. **Paired score plots centered on bootstrap means.** Absolute-error statistics
   are nonlinear, so their bootstrap means need not equal measured values. Paired
   plots/reports now use measured model-minus-RefMult scores, record the bootstrap
   means separately, and draw percentile interval endpoints directly. The fraction
   of bootstrap replicas favoring a model is labeled `bootstrap_fraction_lower`,
   not presented as a posterior probability that the model is better.

6. **Undefined ratios could be silently omitted from overall rankings.** The
   DeepSets score path now rejects undefined measured/bootstrap quantities and
   averages the fixed full set of centrality classes. It cannot improve a score
   merely by excluding a class with zero C2.

7. **The simplification broke notebook plotting and saved metadata.** The shared
   plotter again accepts the named C1–C4 dictionaries used by the main notebook
   and computes both ratios. A regression test covers that API. DeepSets exports
   quantity labels as strings, rather than accidentally storing the imported
   `quantities` function in an object array requiring pickle.

8. **Empty bootstrap classes could fail.** Grouped CBWC returns NaN for an empty
   or zero-weight class and rejects nonfinite scores and invalid masks/weights.
   The weighted calculation is tested against an explicitly repeated event sample.

9. **Momentum cumulants depended on another study's event ordering.** New momentum
   results save their own event IDs, split indices, RefMult, and proton observable.
   The cumulant helper uses those aligned arrays and refuses ambiguous legacy
   outputs rather than borrowing rows from the eta/phi cache.

10. **Counts, epochs, and artifacts were incompletely recorded.** Plot captions
    use actual held-out counts. Metadata records the inelastic selection and boost
    assumption. DeepSets reports its 20 epochs separately from the MLP's 60 and
    saves all four model state dictionaries, predictions, IDs, and bootstrap weights.
    RefMult-only runs now regenerate their report from their actual metrics.
    The volume-response notebook cache key is versioned for the new event selection
    so an old cache cannot silently bypass the corrected loader.

11. **Glauber NBD fitting used a discontinuous sampled-histogram objective.**
    Fixed-seed random draws do not make that objective differentiable, so a
    finite-difference optimizer can stop near its initial parameters. Fitting now
    uses expected NBD mixture probabilities and an explicit overflow probability,
    avoiding artificial renormalization when simulated counts exceed data support.
    Generation checks optimizer success and saves fit parameters/seed/loss.
    A synthetic recovery test fits parameters near (0.25, 0.9, 1.8). The full
    Glauber fit has not been rerun or physically calibrated in this audit.

12. **The toy volume plot displayed zero as the corrected cumulant.** It now plots
    its computed corrected values. Polynomial coefficients/scenario labels are
    described as perturbations; they do not independently prescribe reduced
    volume cumulants, especially after clipping. The compound inversion assumes
    cumulants proportional to volume; it is a toy-model demonstration.

## Unresolved limitations

- **Collision energy:** `generators/urqmd/urqmd.cc` specifies 3.9 GeV while both
  analysis loaders use a 3.5 GeV lab boost. Historical ROOT files lack energy
  metadata. Reprocessing the same first 2,000 entries with a 3.9 rather than 3.5
  boost changes RefMult in 1,100 events. The analysis has now been changed to
  3.9 GeV at the user's direction. Old results remain historical; that code change
  does not retroactively verify the ROOT file's provenance or regenerate its features.
- **Sparse-bin bias:** population cumulants are plug-in estimates, not unbiased
  k-statistics. Some RefMult/model fine bins contain one event; up to 2.448% of
  RefMult events in a class lie in bins with fewer than 20 entries. A 100k-replica
  Poisson(3) control with 20 observations per bin gives mean C2=2.851 and C4=-0.511,
  despite true C2=C4=3. More bootstrap replicas reduce Monte Carlo noise in the
  estimated uncertainty, not this estimator bias. Bin-width/occupancy sensitivity
  and finite-sample closure must accompany higher-cumulant comparisons. I retained
  the documented population convention rather than silently substituting a new
  estimator or dropping low-statistics bins.
- **Different conditioning:** excluding protons prevents direct shared-track
  autocorrelation, but does not remove physical meson/proton correlations at fixed
  volume. RefMult and true-Npart conditioning need not produce equal cumulants.
  Shared RefMult broad/fine-bin curves are identically equal by construction and
  serve as an implementation control, not evidence of model quality.
- **Conditional uncertainty:** existing paired bootstraps keep models and class
  memberships fixed. They exclude retraining, boundary/calibration uncertainty,
  detector effects, generator systematics, and bias correction. The PyTorch
  models have fixed epoch budgets without saved validation histories; convergence
  and seed stability remain unestablished.
- **Simulation-to-data:** matching the global Npart histogram is not sufficient
  for accurate event ordering or preserving proton fluctuations. Npart truth is
  unavailable in real data. Detector response, acceptance/efficiency variations,
  a realistic trigger selection, independent generator/run closure, and injected
  fluctuation signals are needed before claiming a real-data improvement.
- **Glauber calibration:** the configured 42 mb NN cross section is not verified
  for this source energy. The fitted ROOT `mul` branch is total multiplicity,
  not the accepted pion/kaon RefMult used by the studies. The new smooth fitter
  fixes numerical optimization, not those physical calibration assumptions.

The general volume-fluctuation assumptions are discussed in
[Skokov, Friman and Redlich](https://arxiv.org/abs/1205.4756).
Multiplicity conditioning and autocorrelation require care, as discussed by
[Luo et al.](https://arxiv.org/abs/1302.2332). The sparse-bin numbers above are
independent checks performed on this code, not numbers taken from those papers.

## Validation and results status

- Full project-environment tests: 27 passing, including the actual ROOT readers.
- Compilation of analysis, models, generator Python modules and standalone studies;
  notebook Python cells are parsed without executing expensive analyses.
- DeepSets full orchestration/export smoke test in a temporary folder: synthetic
  events and stub predictors exercise every plot, report and numeric export. Real
  DeepSets training/prediction are covered by the small nonzero-penalty test; the
  orchestration smoke is not a trained-model performance validation.
- Constrained MLP training/prediction smoke test with a nonzero CDF penalty.
- Deterministic NBD fit recovery, direct-vs-grouped resampling, source-slice/cache
  equality, saved metric reproduction, and a Poisson finite-statistics control.

The historical RefMult-only, eta/phi, and momentum study reports still need
regeneration with the corrected 3.9 GeV acceptance. Revisit tree diagnostics after
eta/phi retraining. DeepSets has now been fully retrained and its plots regenerated,
as documented above. No full expensive analysis was rerun during the initial audit;
the subsequent DeepSets rerun is complete. Changes remain uncommitted.

The native UrQMD wrapper and Glauber geometry were reviewed, but this audit does
not revalidate the vendored transport dynamics. Glauber uses independent
Woods–Saxon nucleons without explicit recentering or a minimum nucleon separation;
those are additional geometry-model assumptions to test before physical calibration.

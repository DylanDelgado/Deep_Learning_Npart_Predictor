# Centrality and cumulant code audit

## Findings and fixes

1. **Cumulant plots mixed estimator performance with different event populations.** The primary plots assign each estimator its own broad centrality classes, so a difference can come from changed event membership rather than better (N_\text{part}) ordering. I retained that view but added explicit common-RefMult-class controls to the RefMult-only, eta/phi, DeepSets, momentum-constrained, and main comparison notebook workflows. The controls separately keep each estimator's fine score or force RefMult fine bins for every estimator.

2. **Some controls were mislabeled and did not hold broad-class memberships fixed.** The old controls used each estimator's own broad classes while changing only the fine-bin score; reports called them common-RefMult controls. They now use RefMult masks for all estimators and name the broad-class and fine-bin choices explicitly.

3. **Integer-score ties were assigned by input row order.** RefMult and true (N_\text{part}) contain many ties, so stable input-order splitting can make results depend on file ordering. The shared centrality selector now applies a reproducible seeded random tie-break (default seed 12345). Its reported cut values now follow the rank boundaries used by the masks rather than interpolated quantiles, which could disagree with exact rank membership.

4. **The global Npart constraint was minibatch-local rather than global.** Both constrained trainers compared each predicted minibatch with the target histogram of that same minibatch. They now compare prediction minibatches against a fixed, chunk-computed soft CDF from all training targets. Test data do not enter the target distribution. This changes the training objective, so old constrained-model metrics are not results for the corrected implementation.

5. **The DeepSets C4/C2 bar chart used the wrong central values.** It plotted bootstrap means of absolute differences instead of the measured absolute differences. The chart now uses the measured point estimates and reports the bootstrap spread. The workflow also computes paired model-minus-RefMult intervals for estimator-defined and shared-RefMult classes.

6. **The momentum cumulant helper lacked statistical error bars and broad-class controls.** It now uses paired event-bootstrap resampling and produces the standard six cumulants/ratios, paired differences, and both common-RefMult-class controls.

7. **DeepSets outputs did not preserve enough information for another bootstrap.** Future runs now save held-out event IDs, train/test indices, event-level predictions and proton counts, plus the actual bootstrap event weights. This makes the exact fixed-membership bootstrap reproducible without retraining.

8. **Documentation described input-order ties and ambiguous controls.** README and generated study-report templates now document seeded ties, the own-class primary view, and the shared-class controls.

## Validation

- Added tests for deterministic tie assignment, exact rank-boundary values, common-class membership, and chunked full-sample soft-CDF calculation.
- Ran Python compilation over analysis/model modules and standalone study scripts.
- Parsed all notebook code cells.
- Ran `python -m unittest discover -s tests -v`: all 20 tests passed.
- Smoke-tested both constrained trainers with a small synthetic sample and a nonzero global-penalty weight.

## Results that need regeneration

Existing figures and numerical files under `data/results/` were produced before the seeded tie handling and corrected global-distribution penalty. I did not regenerate their numerical results or plots during this code audit; I added notices to the existing reports. Rerun the study scripts to create results consistent with the corrected methods; in particular, rerun DeepSets before using any constrained-model comparison. The old saved DeepSets output lacks the event-level predictions and bootstrap weights now saved by future runs.

This audit fixes code-level comparison and implementation problems. It does not establish that any model improves a real-data result. Generator/acceptance mismatch, detector efficiency, background effects, training-seed spread, finite-sample cumulant bias, and real-data closure remain to be studied.

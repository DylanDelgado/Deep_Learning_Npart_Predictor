# DeepSets, MLP, and global-constraint comparison

The lab acceptance uses sqrt(sNN) = 3.9 GeV for the CM-to-lab boost.

This run reads 500,000 ROOT entries and retains 424,988 inelastic events (Npart > 0), split into 212,494 training and 212,494 held-out events. DeepSets trains for 20 epochs and the MLP for 60, with standardized Npart targets. DeepSets receives accepted-track sets plus RefMult at its prediction head; the MLP receives RefMult and event-level sums of the accepted-track features. The global soft-CDF penalty weights are 1.0 for DeepSets and 0.1 for the MLP.

Each track input is an accepted pion or kaon with (px, py, pz, E, pT, eta, species). Protons and antiprotons are excluded from estimator inputs and used only for the proton cumulants. RefMult remains in the cumulant comparison. The Npart histogram compares true held-out Npart against the four neural-network predictions; raw RefMult and the calibrated RefMult lookup are excluded from that histogram. The lookup is included in the MAE plot as a RefMult-only calibrated baseline.

![Npart histograms](png/npart_histograms.png)

![Npart CDF](png/npart_cdf.png)

![Cumulants](png/cumulants.png)

![Cumulant differences](png/cumulant_differences.png)

![Npart MAE by centrality](png/mae_by_centrality.png)

![Overall C4/C2 MAE](png/c4_c2_mae.png)

![C4/C2 absolute error by centrality](png/c4_c2_mae_by_centrality.png)

![Paired score comparison with RefMult](png/c4_c2_paired_vs_refmult.png)

![Shared RefMult classes](png/cumulants_common_refmult_classes.png)

![Shared RefMult classes and fine bins](png/cumulants_common_refmult_classes_and_fine_bins.png)

| Estimator | Mean absolute C4/C2 difference | Bootstrap std. |
|---|---:|---:|
| RefMult | 0.4817 | 0.1890 |
| DeepSets | 0.5279 | 0.1990 |
| DeepSets + global constraint | 0.5356 | 0.1929 |
| MLP | 0.5248 | 0.1946 |
| MLP + global constraint | 0.5556 | 0.2062 |

| Estimator | Own-class score difference vs RefMult (95% paired CI) | Shared-RefMult-class difference (95% paired CI) |
|---|---:|---:|
| DeepSets | +0.0462 [-0.2059, +0.2183] | +0.0374 [-0.2533, +0.1332] |
| DeepSets + global constraint | +0.0539 [-0.2422, +0.2444] | -0.0857 [-0.3347, +0.0650] |
| MLP | +0.0431 [-0.2439, +0.2281] | -0.1348 [-0.3683, +0.0241] |
| MLP + global constraint | +0.0738 [-0.2378, +0.3546] | -0.1137 [-0.3823, +0.0391] |

| Predictor | MAE | RMSE |
|---|---:|---:|
| RefMult lookup | 12.866 | 17.304 |
| DeepSets | 13.074 | 17.459 |
| DeepSets + global constraint | 12.815 | 17.301 |
| MLP | 12.853 | 17.317 |
| MLP + global constraint | 12.851 | 17.287 |

| Neural-network prediction | Held-out Npart CDF distance |
|---|---:|
| DeepSets | 0.0001185 |
| DeepSets + global constraint | 0.0000212 |
| MLP | 0.0000369 |
| MLP + global constraint | 0.0000401 |

Cumulants use descending rank with reproducibly randomized tied scores, shared 0–80% edges, population C1–C4, C3/C2 and C4/C2, and event-weighted unit-score CBWC. The primary cumulant plots use each estimator’s own broad classes. Two added controls use common RefMult broad classes: one retains each estimator’s own fine score, and one uses RefMult for every fine bin. The RefMult lookup is fit using training events only; raw RefMult is not assigned an Npart MAE.

The overall cumulant score is the unweighted mean across the nine centrality classes of |(C4/C2)_estimator − (C4/C2)_true-Npart|. Lower is better; it is reported in C4/C2 units and includes RefMult. The paired score comparison reports model-minus-RefMult differences and 95% paired bootstrap percentile intervals; negative differences favor the model. Both estimator-defined classes and common RefMult classes are shown. These are conditional statistical intervals and do not include retraining or class-boundary variation.

Cumulant error bars use 200 paired event-bootstrap resamples of the held-out sample. Centrality memberships are held fixed to the original held-out rankings in each replica, so these conditional statistical errors do not include retraining or centrality-boundary variation.

With the global penalty, the DeepSets MAE decreases by 0.258 and its CDF distance decreases by 0.0000973; the MLP MAE decreases by 0.002 and its CDF distance increases by 0.0000033. Distribution matching and event-by-event accuracy are distinct objectives, so interpret the CDF, MAE, centrality widths, and cumulant differences together. This is a single-seed exploratory comparison.

## Interpretation and checks

RefMult has the smallest measured own-class C4/C2 error (0.4817). Own-class and shared-class comparisons answer different conditioning questions.

No model has a paired 95% interval wholly below zero in either grouping scheme; this run does not establish a clear cumulant improvement over RefMult.

The Npart-shape penalty is not a hard participant-count bound. The histogram shows all predictions, including tails outside [0,394]; predictions were not clipped in the metrics or cumulant calculations.

| Network | Minimum prediction | Maximum prediction | Outside [0,394] |
|---|---:|---:|---:|
| DeepSets | 0.739 | 416.917 | 225 / 212,494 |
| DeepSets + global constraint | -0.032 | 419.358 | 256 / 212,494 |
| MLP | 3.103 | 394.568 | 1 / 212,494 |
| MLP + global constraint | 3.635 | 395.472 | 1 / 212,494 |

Population cumulants remain sensitive to sparse fine-bin bias. Bootstrap intervals are conditional on the trained models and fixed class memberships; matching a global histogram does not establish preservation of proton fluctuations.

Model checkpoints and batch-averaged normalized training MSE histories are in `data/models/deepset/`. Training histories are not validation curves.

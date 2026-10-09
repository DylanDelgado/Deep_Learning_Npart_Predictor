> **Audit notice:** This saved report and its plots predate the centrality tie-break and/or global-constraint corrections documented in [AUDIT_REPORT.md](../../../AUDIT_REPORT.md). Rerun the corresponding study before interpreting the results as current.

# DeepSets, MLP, and global-constraint comparison

This run uses 500,000 events, split equally into 250,000 training and 250,000 held-out events. Networks train for 20 epochs with standardized Npart targets. DeepSets receives accepted-track sets plus RefMult at its prediction head; the MLP receives RefMult and event-level sums of the accepted-track features. The global soft-CDF penalty weights are 1.0 for DeepSets and 0.1 for the MLP.

Each track input is an accepted pion or kaon with (px, py, pz, E, pT, eta, species). Protons and antiprotons are excluded from estimator inputs and used only for the proton cumulants. RefMult remains in the cumulant comparison. The Npart histogram compares true held-out Npart against the four neural-network predictions; raw RefMult and the calibrated RefMult lookup are excluded from that histogram. The lookup is included in the MAE plot as a RefMult-only calibrated baseline.

![Npart histograms](png/npart_histograms.png)

![Npart CDF](png/npart_cdf.png)

![Cumulants](png/cumulants.png)

![Cumulant differences](png/cumulant_differences.png)

![Npart MAE by centrality](png/mae_by_centrality.png)

![Overall C4/C2 MAE](png/c4_c2_mae.png)

![C4/C2 absolute error by centrality](png/c4_c2_mae_by_centrality.png)

| Estimator | Mean absolute C4/C2 difference | Bootstrap std. |
|---|---:|---:|
| RefMult | 0.5646 | 0.1870 |
| DeepSets | 0.4895 | 0.1777 |
| DeepSets + global constraint | 0.5998 | 0.1908 |
| MLP | 0.4472 | 0.1638 |
| MLP + global constraint | 0.4653 | 0.1564 |

| Predictor | MAE | RMSE |
|---|---:|---:|
| RefMult lookup | 11.014 | 15.838 |
| DeepSets | 11.539 | 15.986 |
| DeepSets + global constraint | 11.835 | 17.069 |
| MLP | 11.057 | 15.869 |
| MLP + global constraint | 11.087 | 15.871 |

| Neural-network prediction | Held-out Npart CDF distance |
|---|---:|
| DeepSets | 0.0003162 |
| DeepSets + global constraint | 0.0001048 |
| MLP | 0.0001337 |
| MLP + global constraint | 0.0001379 |

Cumulants use descending stable rank, shared 0–80% centrality edges, population C1–C4, C3/C2 and C4/C2, and event-weighted unit-score CBWC. The MAE plot shows common RefMult classes and each predictor’s own classes. The RefMult baseline is a conditional-mean lookup fit using training events only; raw RefMult counts are not Npart-valued and therefore are not assigned an Npart MAE.

The overall cumulant score is the unweighted mean across the nine centrality classes of |(C4/C2)_estimator − (C4/C2)_true-Npart|. Lower is better; it is reported in C4/C2 units and includes RefMult. Its uncertainty is the standard deviation across paired event-bootstrap replicas of that same aggregate. The class-level absolute differences are saved in metrics.json.

Cumulant error bars use 200 paired event-bootstrap resamples of the held-out sample. Centrality memberships are held fixed to the original held-out rankings in each replica, so these conditional statistical errors do not include retraining or centrality-boundary variation.

With the global penalty, the DeepSets MAE increases by 0.296 and its CDF distance decreases by 0.0002114; the MLP MAE increases by 0.030 and its CDF distance increases by 0.0000042. Distribution matching and event-by-event accuracy are distinct objectives, so interpret the CDF, MAE, centrality widths, and cumulant differences together. This is a single-seed exploratory comparison.

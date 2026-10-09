# Centrality and cumulant analysis

Compare MLP, boosted decision tree (BDT), and RefMult centrality estimators through
accepted-proton cumulants on the same held-out UrQMD events.

## Layout

- `generators/glauber/`: nuclear geometry, event generation, and NBD multiplicity fitting.
- `generators/urqmd/`: the existing UrQMD Fortran source, ROOT wrapper, and run scripts.
- `models/`: one small module per estimator, with `train` and `predict` functions. RefMult only needs `predict`.
- `analysis/`: event loading and acceptance cuts in `data.py`, centrality selections and response plots in `centrality.py`, and cumulants, CBWC, and comparison plots in `cumulants.py`.
- `data/`: all generated data, saved models, predictions, and results; ignored by Git.
- `notebooks/`: the comparison workflow and retained exploratory studies.
- `tests/`: analysis checks and the existing volume-response tests.

```
data/
├── raw/glauber/          # Worker geometry and combined multiplicity files
├── raw/urqmd/            # combined.root, individual ROOT files, and run directories
├── processed/           # Event observables, features, and train/test indices
├── predictions/         # Event IDs and centrality scores
├── models/              # Fitted models, including the MLP scaler
└── results/             # Cumulant arrays and figures
```

## Start

```bash
conda env create -f environment.yml
conda activate urqmd
jupyter lab
```

Open `notebooks/Centrality_Comparison.ipynb`. Run from the project root or the
notebook directory. It loads `data/raw/urqmd/combined.root`, prepares events,
trains both models, saves their held-out predictions, and compares C1–C4 and
C4/C2 with CBWC. Settings are near the top of the notebook. Running it again
replaces its named processed data, model, prediction, and result files.

The MLP is a scikit-learn `MLPRegressor` with a scaler fitted only on training
events. The BDT is a scikit-learn `HistGradientBoostingRegressor`. These are new
baseline implementations: the original notebooks had smeared-Npart toy models,
not trained MLP/BDT code. Both baselines predict Npart from twelve lab eta-bin
counts of accepted pions and kaons. The input counts sum to RefMult. Model tuning
and feature studies remain future analysis work.

The shared UrQMD loader uses sqrt(sNN) = 3.9 GeV, matching the generator:

- RefMult: charged pions and kaons, pT > 0.06 GeV, 0 < eta_lab < 2.4 after the CM-to-lab boost.
- Proton observable: pid = 2212, 0.4 < pT < 2.0 GeV, -0.5 < y_CM < 0.

New analyses select `Npart > 0` before splitting or ranking events. `n_events`
limits ROOT entries read before that selection; event IDs retain the original
entry indices. Set `inelastic_only=False` only to reproduce the legacy sample.
The standalone DeepSets loader applies the same selection to its existing cache.

The shared and DeepSets loaders now use a 3.9 GeV boost. Historical analyses used
3.5 GeV; their features, models, and plots need regeneration. DeepSets and the
volume-response notebook use new cache keys, and studies reject reuse of legacy
model inputs. Legacy ROOT files do not store collision energy; 3.9 GeV is the
chosen analysis setting matching the generator, rather than ROOT metadata.

Event IDs are ROOT entry indices within the saved source file, not global IDs
across independent files. Saved processed data includes the source path, energy,
feature bin edges, and train/test indices. Predictions use the same test-event
order for every estimator, with no training events in the comparison.

Centrality ranks scores from high to low. Tied values are reproducibly
randomized with a fixed seed so RefMult/Npart ties are not assigned by ROOT file
row order. Reported cut values are rank boundaries; exact membership comes
from the saved selection masks. Cumulants use population moments. CBWC weights
fine-bin cumulants by event counts; empty classes return NaN. The primary
cumulant plots use each estimator's own broad classes. Studies also save
common-RefMult-class comparisons, separating broad-class membership from the
fine-bin score used by CBWC. Paired event bootstraps estimate conditional
statistical errors; they do not include boundary variation, retraining,
finite-sample bias correction, or volume-fluctuation corrections.

## Generate data

From the project root:

```bash
bash generators/glauber/paralel_glauber.sh
python generators/glauber/generate_multiplicity.py
make -C generators/urqmd
make -C generators/urqmd local-parallel NUM=16 JOBS=8
make -C generators/urqmd collect
```

Glauber settings remain in `init_glauber.py`; the parallel script launches 16
workers. Outputs go to `data/raw/glauber/`. Re-running replaces worker outputs.
Multiplicity fitting uses the ROOT `mul` branch, preserving the existing fitting
choice; this is distinct from the pion/kaon RefMult constructed by the analysis.

UrQMD simulation settings remain in `generators/urqmd/urqmd.cc`. Runs and collected
ROOT files go to `data/raw/urqmd/`. Run commands refuse to overwrite an existing
run directory; move it before starting a new batch. `make clean` only removes
build products. To combine collected ROOT files with ROOT's `hadd` utility:

```bash
hadd data/raw/urqmd/combined.root data/raw/urqmd/roots/*.root
```

The existing combined file has been preserved; choose a new filename when
combining a new sample. Details of the native build are in `generators/urqmd/README`.

## Retained studies

`Volume_Fluctuations.ipynb` retains the toy resolution and volume-correction
study, now using the shared data loader and cumulant functions.
`Volume_Response_Explorer.ipynb` retains the volume-reweighting experiment, with
its helper `volume_response.py` and outputs in `data/results/volume_response/`.
`volume_fluctuation_cumulant_study.py` is the standalone toy study.
Existing processed feature caches are preserved but are not automatically used
by the new workflow, whose feature definition is explicit in `analysis/data.py`.

## Checks

From the project root:

```bash
python -m unittest discover -s tests -v
```

## RefMult-only baseline study

Run `python notebooks/refmult_only_study.py` to train MLP and BDT using only
RefMult, reading up to 250,000 ROOT entries and splitting the retained inelastic
events equally for training and held-out paired-bootstrap CBWC plots.
The completed study and interpretation are in
[`data/results/refmult_only/report.md`](data/results/refmult_only/report.md).

Each study keeps a `report.md` with its settings, results, and interpretation.
Store plot exports in `png/` and `pdf/` subfolders of its results directory;
keep numerical outputs beside the report.

Every estimator experiment includes RefMult as the experimental reference,
alongside true Npart and the learned estimators. Cumulant comparisons use the
shared convention in `analysis/cumulants.py`: centrality edges 0–5, 5–10, then
10%-wide bins through 70–80%; descending rank with seeded tie randomization; population C1–C4;
C3/C2 and C4/C2; and event-weighted CBWC in unit-score fine bins. Reports must
state any intentional deviation from this convention.

## Eta and phi study

Run `python notebooks/eta_phi_study.py` after the RefMult-only study. It compares
RefMult-only, RefMult + eta, and RefMult + eta + phi models on the same event
split. All input tracks are accepted charged pions/kaons; phi is randomly rotated
per event to avoid a fixed simulation orientation. The study produces proton
CBWC plots, MAE/RMSE/bias by centrality, paired improvement plots, and a generated
[`report.md`](data/results/eta_phi/report.md), with plots under `png/` and `pdf/`.

## Tree feature importance

Run `python notebooks/tree_importance.py` after the eta/phi study. It saves held-out
permutation rankings, fixed-RefMult histogram-group controls, and a diagnostic
[`report.md`](data/results/tree_importance/report.md), with PNG/PDF exports.

## DeepSets and global Npart constraint

Run `python notebooks/deepset_study.py` to compare DeepSets and MLP estimators,
each with and without a global Npart-distribution penalty, against RefMult and
true Npart. The default run reads 500,000 ROOT entries, retains inelastic events,
uses a 50/50 train/test split, and
200 paired event-bootstrap replicas for cumulant uncertainties. Selected input
events are cached under `data/processed/`; plots and the report go under
`data/results/deepset/`. Training uses CUDA when available and otherwise falls
back to CPU.

## Credibility audit

Read [CREDIBILITY_REPORT.md](CREDIBILITY_REPORT.md) for verified results,
implementation fixes, and unresolved physical/statistical limitations. Run
`python notebooks/audit_results.py` to reproduce the saved-result checks;
the numerical audit is written to `data/results/credibility_audit/checks.json`.
Historical plots require regeneration with the 3.9 GeV boost and corrected
event selection before interpreting model-performance rankings.

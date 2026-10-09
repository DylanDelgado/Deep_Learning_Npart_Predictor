"""Compare RefMult, eta, and eta+phi inputs on the same held-out UrQMD events."""

import pathlib as path
import sys
import json
import csv
import warnings

import joblib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

project_dir = path.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_dir))
from analysis import data
from analysis.centrality import select_centrality, DEFAULT_CENTRALITY_EDGES
from analysis.cumulants import (compare_estimators, compare_estimators_common_classes, cbwc,
                                prepare_groups, grouped_cbwc, quantities, plot_cumulants)
from analysis.plotting import save_figure
from analysis.performance import cbwc_errors
from models import mlp, bdt

n_events = 250_000
seed = 12345
n_bootstrap = 100
edges = DEFAULT_CENTRALITY_EDGES
labels = [f'{lo:g}-{hi:g}%' for lo, hi in zip(edges[:-1], edges[1:])]
out = data.data_dir / 'results/eta_phi'
model_names = ['MLP RefMult', 'BDT RefMult', 'MLP eta', 'BDT eta', 'MLP eta+phi', 'BDT eta+phi']
colors = ['#b75b19', '#238b45', '#de9d51', '#80b68b', '#c23b22', '#007a65']


def savefig(fig, name):
    save_figure(fig, out, name)


def save_csv(name, rows):
    with (out / name).open('w') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def draw_performance(values, errors, name, title):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for j, (ax, ylabel) in enumerate(zip(axes, ['MAE of Npart', 'RMSE of Npart', 'Mean prediction bias'])):
        for i, model in enumerate(model_names):
            ax.errorbar(np.arange(len(labels)) + (i-2.5)*.035, values[i, :, j],
                        yerr=errors[i, :, j], label=model, color=colors[i],
                        linestyle=[':', ':', '--', '--', '-', '-'][i],
                        marker='o', markersize=3, capsize=2, linewidth=1)
        ax.set_xticks(np.arange(len(labels)), labels, rotation=40)
        ax.set(xlabel='Centrality', ylabel=ylabel)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle(title)
    savefig(fig, name)


def draw_features(events, test):
    selection = select_centrality(events['refmult'][test], edges)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for j in [0, 4, 6]:
        mask = selection.masks[j]
        for ax, feature, bin_edges in zip(axes, ['features', 'phi_features'], ['eta_edges', 'phi_edges']):
            ax.stairs(events[feature][test][mask].mean(axis=0), events[bin_edges], label=labels[j])
    for ax, label in zip(axes, ['Lab eta', 'Event-rotated phi (radians)']):
        ax.set(xlabel=label, ylabel='Mean accepted pion/kaon count per bin per event')
        ax.legend(title='RefMult centrality'); ax.grid(alpha=.2)
    fig.suptitle('Input distributions | protons and antiprotons excluded')
    savefig(fig, 'input_distributions')


def main():
    for suffix in ['png', 'pdf']:
        (out / suffix).mkdir(parents=True, exist_ok=True)
    print('Loading eta and phi distributions...', flush=True)
    events = data.load_urqmd(n_events=n_events, include_phi=True, phi_seed=seed)
    train, test = data.split_events(len(events['npart']), test_fraction=.5, seed=seed)
    old = data.load_events(data.data_dir/'processed/refmult_only_events.npz')
    data.require_current_acceptance(old)
    for name in ['npart', 'refmult', 'protons', 'event_id']:
        np.testing.assert_array_equal(events[name], old[name])
    np.testing.assert_array_equal(train, old['train'])
    np.testing.assert_array_equal(test, old['test'])
    for feature in ['features', 'phi_features']:
        np.testing.assert_array_equal(events[feature].sum(axis=1), events['refmult'])
    draw_features(events, test)
    x_ref = events['refmult'][:, None]
    x_eta = np.column_stack([x_ref, events['features']])
    x_phi = np.column_stack([x_eta, events['phi_features']])
    truth = events['npart'][test]
    protons = events['protons'][test]
    scores = {'True Npart': truth, 'RefMult': events['refmult'][test]}
    metrics = {}
    warning_messages = {}
    model_dir = data.data_dir/'models/eta_phi'
    model_dir.mkdir(parents=True, exist_ok=True)
    for feature_name, x in [('RefMult', x_ref), ('eta', x_eta), ('eta+phi', x_phi)]:
        for model_name, module in [('MLP', mlp), ('BDT', bdt)]:
            name = f'{model_name} {feature_name}'
            print('Fitting/evaluating', name, flush=True)
            if feature_name == 'RefMult':
                model = joblib.load(data.data_dir/'models/refmult_only'/f'{model_name.lower()}.joblib')
            else:
                with warnings.catch_warnings(record=True) as caught:
                    model = module.train(x[train], events['npart'][train], seed=seed)
                warning_messages[name] = [str(w.message) for w in caught]
                joblib.dump(model, model_dir / f'{model_name.lower()}_{feature_name.replace("+", "_")}.joblib')
            scores[name] = module.predict(model, x[test])
            assert np.isfinite(scores[name]).all()
            error = scores[name] - truth
            metrics[name] = dict(mae=float(abs(error).mean()), rmse=float(np.sqrt(np.mean(error**2))),
                                 bias=float(error.mean()), n_features=x.shape[1])
            print(name, metrics[name], flush=True)
    # Confirm the reused scalar models reproduce the saved baseline predictions.
    old_predictions = data.load_events(data.data_dir/'predictions/refmult_only.npz')
    for name in ['MLP', 'BDT']:
        np.testing.assert_allclose(scores[name+' RefMult'], old_predictions[name])

    main_names = ['True Npart', 'RefMult', 'MLP eta+phi', 'BDT eta+phi']
    selections = {name: select_centrality(score, edges) for name, score in scores.items()}
    groups = {name: prepare_groups(protons, scores[name], selections[name].masks)
              for name in main_names}
    ref_masks = selections['RefMult'].masks
    shared_class_groups = {name: prepare_groups(protons, scores[name], ref_masks)
                           for name in main_names}
    shared_ref_fine_groups = {name: prepare_groups(protons, scores['RefMult'], ref_masks)
                              for name in main_names}
    weights = np.ones(len(test))
    measured = np.array([grouped_cbwc(groups[name], weights) for name in main_names])
    direct = compare_estimators(protons, {name:scores[name] for name in main_names}, edges)
    for i, name in enumerate(main_names):
        np.testing.assert_allclose(measured[i], direct[name], atol=1e-7, rtol=1e-9)
    shared_class_measured = np.array([grouped_cbwc(shared_class_groups[name], weights) for name in main_names])
    shared_ref_fine_measured = np.array([grouped_cbwc(shared_ref_fine_groups[name], weights) for name in main_names])
    shared_direct = compare_estimators_common_classes(
        protons, {name: scores[name] for name in main_names}, scores['RefMult'], edges)
    for i, name in enumerate(main_names):
        np.testing.assert_allclose(shared_class_measured[i], shared_direct[name], atol=1e-7, rtol=1e-9)

    def performance(weights, own=False):
        return np.array([cbwc_errors(scores[name]-truth,
                                    scores[name] if own else scores['RefMult'],
                                    selections[name if own else 'RefMult'].masks, weights)
                         for name in model_names])

    perf = performance(weights)
    own_perf = performance(weights, own=True)
    for i, name in enumerate(model_names):
        for j, mask in enumerate(selections['RefMult'].masks):
            np.testing.assert_allclose(perf[i,j,0], abs(scores[name][mask]-truth[mask]).mean())
    boot, shared_class_boot, shared_ref_fine_boot, perf_boot, own_boot = [], [], [], [], []
    rng = np.random.default_rng(seed+1)
    for b in range(n_bootstrap):
        index = rng.integers(0, len(test), len(test))
        weights = np.bincount(index, minlength=len(test))
        replica = np.array([grouped_cbwc(groups[name], weights) for name in main_names])
        if b == 0:
            for i, name in enumerate(main_names):
                expected = cbwc(protons[index], scores[name][index], [mask[index] for mask in selections[name].masks])
                np.testing.assert_allclose(replica[i], expected, atol=1e-7, rtol=1e-8)
        boot.append(replica)
        shared_class_boot.append(np.array([grouped_cbwc(shared_class_groups[name], weights) for name in main_names]))
        shared_ref_fine_boot.append(np.array([grouped_cbwc(shared_ref_fine_groups[name], weights) for name in main_names]))
        perf_boot.append(performance(weights))
        own_boot.append(performance(weights, own=True))
        if (b+1) % 20 == 0:
            print(f'Bootstrap {b+1}/{n_bootstrap}', flush=True)
    boot, shared_class_boot, shared_ref_fine_boot, perf_boot, own_boot = map(
        np.array, [boot, shared_class_boot, shared_ref_fine_boot, perf_boot, own_boot])
    q, bq = quantities(measured), quantities(boot)
    for values, errors, filename, title, differences in [
        (q, bq.std(axis=0, ddof=1), 'cumulants',
         f'RefMult + eta + phi | proton cumulants with unit-score CBWC\n{len(test):,} held-out events; conditional bootstrap errors', False),
        (q-q[0], (bq-bq[:, :1]).std(axis=0, ddof=1), 'differences',
         'Differences from true-Npart centrality | paired bootstrap errors', True),
        (quantities(shared_class_measured), quantities(shared_class_boot).std(axis=0, ddof=1),
         'common_refmult_classes', 'Shared RefMult classes; estimator-specific fine score', False),
        (quantities(shared_ref_fine_measured), quantities(shared_ref_fine_boot).std(axis=0, ddof=1),
         'common_refmult_classes_and_fine_bins', 'Shared RefMult classes and RefMult fine bins', False),
    ]:
        fig, _ = plot_cumulants(values, edges, errors=errors, names=main_names,
                                differences=differences, title=title)
        save_figure(fig, out, filename)
    draw_performance(perf, perf_boot.std(axis=0, ddof=1), 'performance_common', 'Common RefMult centrality classes | event-weighted fine-bin errors')
    draw_performance(own_perf, own_boot.std(axis=0, ddof=1), 'performance_own', 'Each model\'s own centrality classes | event-weighted fine-bin errors')
    gain = np.array([perf[0]-perf[4], perf[1]-perf[5]])
    gain_boot = np.array([perf_boot[:,0]-perf_boot[:,4], perf_boot[:,1]-perf_boot[:,5]])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, name in enumerate(['MLP', 'BDT']):
        for j, ax in enumerate(axes):
            ax.errorbar(labels, gain[i,:,j], yerr=gain_boot[i,:,:,j].std(axis=0, ddof=1), label=name, marker='o', capsize=2)
    for ax, ylabel in zip(axes, ['MAE reduction', 'RMSE reduction']):
        ax.axhline(0, color='0.4'); ax.set(xlabel='RefMult centrality', ylabel=ylabel)
        ax.tick_params(axis='x', rotation=40); ax.legend(); ax.grid(alpha=.2)
    fig.suptitle('RefMult-only error minus eta+phi error | positive means improvement')
    savefig(fig, 'performance_gain')

    rows, performance_rows, widths = [], [], {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for i, name in enumerate(main_names):
        widths[name] = []
        means = []
        for j, mask in enumerate(selections[name].masks):
            widths[name].append(float(truth[mask].std()))
            means.append(float(truth[mask].mean()))
            counts = np.unique(np.floor(scores[name][mask]), return_counts=True)[1]
            row = dict(estimator=name, centrality=labels[j], events=int(mask.sum()),
                       std_npart=widths[name][-1], min_fine_bin=int(counts.min()),
                       events_in_bins_under_20=int(counts[counts<20].sum()))
            for k, quantity in enumerate(['C1','C2','C3','C4','C3_C2','C4_C2']):
                row[quantity]=float(q[i,j,k]);row[quantity+'_error']=float(bq[:,i,j,k].std(ddof=1))
            rows.append(row)
        axes[0].plot(labels, means, marker='o', label=name)
        axes[1].plot(labels, widths[name], marker='o', label=name)
    for ax, label in zip(axes, ['Mean true Npart', 'Standard deviation of true Npart']):
        ax.set(xlabel='Estimator centrality', ylabel=label);ax.tick_params(axis='x', rotation=40);ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    savefig(fig, 'npart_resolution')
    for scheme, values, replicas in [('common RefMult',perf,perf_boot),('own estimator',own_perf,own_boot)]:
        for i, name in enumerate(model_names):
            for j, label in enumerate(labels):
                row=dict(model=name, selection=scheme, centrality=label)
                for k, metric in enumerate(['mae','rmse','bias']):
                    row[metric]=float(values[i,j,k]); row[metric+'_error']=float(replicas[:,i,j,k].std(ddof=1))
                performance_rows.append(row)
    save_csv('cumulants.csv', rows)
    save_csv('performance.csv', performance_rows)
    data.save_events(out/'bootstrap.npz', cumulants=measured, bootstrap=boot,
                     shared_refmult_class_cumulants=shared_class_measured,
                     shared_refmult_class_bootstrap=shared_class_boot,
                     shared_refmult_class_and_fine_cumulants=shared_ref_fine_measured,
                     shared_refmult_class_and_fine_bootstrap=shared_ref_fine_boot,
                     performance=perf, performance_bootstrap=perf_boot,
                     own_performance=own_perf, own_bootstrap=own_boot, names=np.array(main_names),
                     model_names=np.array(model_names), centrality_edges=edges)
    data.save_events(data.data_dir/'processed/eta_phi_events.npz', **events, train=train, test=test)
    data.save_events(data.data_dir/'predictions/eta_phi.npz', event_id=events['event_id'][test], protons=protons, **scores)
    summary=dict(metrics=metrics, warnings=warning_messages, n_events=len(x_ref), n_train=len(train), n_test=len(test),
                 n_source_events=int(events['n_source_events']), inelastic_only=True,
                 sqrt_sNN_assumed=float(events['sqrt_sNN']),
                 seed=seed, centrality_tie_seed=12345, n_bootstrap=n_bootstrap, phi_seed=seed, eta_edges=events['eta_edges'].tolist(),
                 phi_edges=events['phi_edges'].tolist(), source=str(events['source']),
                 features='RefMult + 12 eta counts + 12 randomly event-rotated phi counts; charged pions/kaons only',
                 std_npart=widths)
    (out/'metrics.json').write_text(json.dumps(summary,indent=2)+'\n')
    write_report(summary, rows)
    print('Saved', out, flush=True)


def write_report(summary, rows):
    lines=['# Eta and phi feature study', '',
           'Models predict Npart using only accepted charged pions and kaons. Protons and antiprotons are excluded from every input feature. Proton counts are used only for held-out cumulant analysis.', '',
           '## Setup', '',
           f"First {summary['n_events']:,} UrQMD events; {summary['n_train']:,} train / {summary['n_test']:,} test, seed {seed}. The event IDs, split, observables, and scalar-model predictions match the RefMult-only study exactly.", '',
           'Inputs: RefMult; RefMult + 12 eta-bin counts; RefMult + 12 eta-bin and 12 phi-bin counts. Eta bins cover 0–2.4 in the lab, phi bins cover -pi–pi. The counts in each distribution sum to RefMult. A common random phi rotation is applied to every track within each event (seed 12345), preserving relative angles without exposing a fixed simulation orientation. These are separate one-dimensional distributions, not a joint eta–phi histogram.', '',
           'RefMult cuts: charged pions/kaons, pT > 0.06 GeV, 0 < eta_lab < 2.4 with the 3.9 GeV boost. Proton observable: pid=2212, 0.4 < pT < 2.0 GeV, -0.5 < y_CM < 0.', '',
           'MLP: StandardScaler fitted on training data, hidden layers (64,32), early stopping, max 300 iterations. BDT: HistGradientBoostingRegressor, max 300 iterations, max 15 leaves. Same settings for all feature sets; no test-set tuning. Scalar baselines reuse the saved RefMult-only models.', '',
           '![Input distributions](png/input_distributions.png)', '',
           'The plot shows class-averaged input histograms; the models receive the individual event histograms.', '',
           '## Held-out prediction performance', '',
           '| Model | Inputs | MAE | RMSE | Bias |','|---|---:|---:|---:|---:|']
    for name in model_names:
        m=summary['metrics'][name]
        lines.append(f"| {name} | {m['n_features']} | {m['mae']:.3f} | {m['rmse']:.3f} | {m['bias']:+.3f} |")
    lines += ['', 'Global metrics above cover all test events, including 80–100%; centrality plots cover 0–80%.', '',
              '## MAE and RMSE by centrality', '',
              '![Common-class performance](png/performance_common.png)', '',
              'All models are compared on identical RefMult-defined broad classes and integer RefMult fine bins in this primary performance plot. Within each fine bin, compute MAE and MSE, then event-weight across the broad class; RMSE is the square root of the weighted MSE. Bias is averaged in the same way. Event-weighted MAE equals the ordinary broad-class MAE exactly: there is no additional MAE correction from CBWC. Fine-bin RMSEs are not averaged.', '',
              '![Paired improvement](png/performance_gain.png)', '',
              'Positive values mean a lower error than the corresponding RefMult-only model. Error bars use paired bootstrap samples.', '',
              '![Own-class performance](png/performance_own.png)', '',
              'The secondary plot uses each model’s own centrality classes and unit predicted-Npart fine bins. Its event populations differ between models. Raw RefMult has multiplicity units, so it is not assigned an Npart MAE; the trained scalar models are the calibrated RefMult baselines.', '',
              '## Proton cumulants with CBWC', '',
              '![Cumulants](png/cumulants.png)', '',
              '![Differences from truth](png/differences.png)', '',
              'Centrality uses descending ranks with seeded randomized ties, independently for each estimator in the primary plot. Fine bins are floor(score), width one. Population cumulants are event-weighted within each broad class.', '',
              '![Shared RefMult classes](png/common_refmult_classes.png)', '',
              'This comparison uses identical RefMult-defined broad-class memberships for true Npart, RefMult, and both eta+phi estimators, while each retains its own estimator score for unit-width CBWC fine bins.', '',
              '![Shared RefMult classes and fine bins](png/common_refmult_classes_and_fine_bins.png)', '',
              'This control uses identical RefMult-defined broad classes and integer RefMult fine bins for every estimator, including true Npart. This isolates changes due to broad-class membership from changes in the CBWC fine-bin score.', '',
              '![True Npart widths](png/npart_resolution.png)', '',
              '## Interpretation', '']
    for model in ['MLP','BDT']:
        m=summary['metrics']; ref=m[model+' RefMult'];eta=m[model+' eta'];phi=m[model+' eta+phi']
        lines.append(f"- {model}: adding eta+phi changes global MAE by {phi['mae']-ref['mae']:+.3f} and RMSE by {phi['rmse']-ref['rmse']:+.3f} Npart relative to RefMult only. Adding phi on top of eta changes MAE by {phi['mae']-eta['mae']:+.3f} and RMSE by {phi['rmse']-eta['rmse']:+.3f}. Negative changes mean improvement.")
    lines += ['', 'These are single-training-seed baseline results. Regression gains do not alone establish better fluctuation measurements; inspect true-Npart widths and cumulants together, with the common-fine-bin control.', '',
              '## Uncertainty and validation', '',
              f"{summary['n_bootstrap']} paired event-bootstrap samples (seed 12346), with trained models and observed centrality memberships fixed. Bars show one bootstrap standard deviation. They exclude training-seed and centrality-boundary variation and do not correct finite-sample cumulant bias. No efficiency or volume-fluctuation corrections are applied.", '',
              'Both feature histograms sum exactly to RefMult for every event. Existing observables and splits match the prior study. Grouped cumulants match the direct CBWC implementation, and the first bootstrap sample matches explicit event resampling. The event-weighted MAE identity is checked on every common class.', '',
              'Training warnings: '+json.dumps(summary['warnings']), '',
              '## Files and reproduction', '',
              'Plots are in `png/` and `pdf/`. `cumulants.csv` includes fine-bin occupancy diagnostics; `performance.csv` includes both class conventions. `bootstrap.npz` stores cumulants and performance replicas, and `metrics.json` records settings and global metrics. Processed inputs, model files, and held-out predictions are in the corresponding `data/` subfolders under `eta_phi` names.', '',
              'Run from the project root in the configured environment:', '',
              '```bash', 'python notebooks/eta_phi_study.py', '```', '',
              'This requires the existing RefMult-only study’s saved data, models, and predictions; run `python notebooks/refmult_only_study.py` first if those are absent. The report is regenerated with every run.']
    (out/'report.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()

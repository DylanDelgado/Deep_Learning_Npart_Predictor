"""Train RefMult-only Npart estimators and compare held-out proton cumulants."""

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
from analysis.centrality import select_centrality
from analysis.cumulants import compare_estimators, compare_estimators_common_classes
from models import mlp, bdt

n_events = 250_000
seed = 12345
n_bootstrap = 100
centrality_edges = np.array([0, 5, 10, 20, 30, 40, 50, 60, 70, 80])
labels = [f'{lo}-{hi}%' for lo, hi in zip(centrality_edges[:-1], centrality_edges[1:])]
names = ['True Npart', 'RefMult', 'MLP', 'BDT']
colors = ['#222222', '#0072B2', '#D55E00', '#009E73']
out = data.data_dir / 'results/refmult_only'


def prepare_groups(protons, fine_score, masks):
    groups = []
    for mask in masks:
        index = np.flatnonzero(mask)
        _, inverse = np.unique(np.floor(fine_score[index]).astype(int), return_inverse=True)
        counts = np.bincount(inverse)
        means = np.bincount(inverse, weights=protons[index]) / counts
        centered = protons[index] - means[inverse]
        groups.append((index, inverse, means, [centered**k for k in range(1, 5)]))
    return groups


def grouped_cbwc(groups, weights):
    results = []
    for index, inverse, means, powers in groups:
        counts = np.bincount(inverse, weights=weights[index], minlength=len(means))
        moments = [np.divide(np.bincount(inverse, weights=weights[index] * power,
                                        minlength=len(means)), counts,
                             out=np.zeros(len(means)), where=counts > 0) for power in powers]
        m1, m2, m3, m4 = moments
        c2 = m2 - m1**2
        values = np.column_stack([means + m1, c2, m3 - 3*m1*m2 + 2*m1**3,
                                  m4 - 4*m1*m3 + 6*m1**2*m2 - 3*m1**4 - 3*c2**2])
        results.append(np.average(values, axis=0, weights=counts))
    return np.array(results)


def quantities(c):
    return np.concatenate([c, (c[..., 2] / c[..., 1])[..., None],
                           (c[..., 3] / c[..., 1])[..., None]], axis=-1)


def draw(values, errors, filename, title, difference=False):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for j, (ax, label) in enumerate(zip(axes.ravel(), ['C1', 'C2', 'C3', 'C4', 'C3/C2', 'C4/C2'])):
        for i, name in enumerate(names):
            if difference and i == 0:
                continue
            ax.errorbar(np.arange(len(labels)) + (i-1.5)*0.06, values[i, :, j],
                        yerr=errors[i, :, j], color=colors[i], label=name,
                        marker=['o', 's', '^', 'D'][i], markersize=4, linewidth=1, capsize=2)
        if difference:
            ax.axhline(0, color='0.4', linewidth=0.8)
        ax.set_ylabel(('Difference in ' if difference else '') + label)
        ax.set_xticks(np.arange(len(labels)), labels, rotation=40)
        ax.set_xlabel('Centrality')
        ax.grid(alpha=0.2)
    axes[0, 0].legend(frameon=False)
    fig.suptitle(title)
    fig.tight_layout()
    for suffix in ['png', 'pdf']:
        fig.savefig(out / suffix / f'{filename}.{suffix}', dpi=180)
    plt.close(fig)


def main():
    out.mkdir(parents=True, exist_ok=True)
    for suffix in ['png', 'pdf']:
        (out / suffix).mkdir(exist_ok=True)
    print('Loading events...', flush=True)
    events = data.load_urqmd(n_events=n_events)
    # Equal training and test sizes leave enough events for the cumulant comparison.
    train, test = data.split_events(len(events['npart']), test_fraction=0.5, seed=seed)
    x = events['refmult'][:, None]
    assert x.shape[1] == 1
    model_dir = data.data_dir / 'models/refmult_only'
    model_dir.mkdir(parents=True, exist_ok=True)
    scores = {'True Npart': events['npart'][test], 'RefMult': events['refmult'][test]}
    metrics = {}
    messages = []
    for name, module in [('MLP', mlp), ('BDT', bdt)]:
        print(f'Training {name} with RefMult only...', flush=True)
        with warnings.catch_warnings(record=True) as caught:
            model = module.train(x[train], events['npart'][train], seed=seed)
        messages.extend(str(w.message) for w in caught)
        joblib.dump(model, model_dir / f'{name.lower()}.joblib')
        scores[name] = module.predict(model, x[test])
        residual = scores[name] - scores['True Npart']
        metrics[name] = dict(rmse=float(np.sqrt(np.mean(residual**2))),
                             mae=float(np.mean(abs(residual))), bias=float(np.mean(residual)))
        print(name, metrics[name], flush=True)

    protons = events['protons'][test]
    selections = {name: select_centrality(scores[name], centrality_edges) for name in names}
    groups = {name: prepare_groups(protons, scores[name], selections[name].masks) for name in names}
    # Control: use the same integer-RefMult CBWC bins for each non-truth estimator.
    ref_masks = selections['RefMult'].masks
    common_own_fine = {name: prepare_groups(protons, scores[name], ref_masks)
                       for name in names}
    common_ref_fine = {name: prepare_groups(protons, scores['RefMult'], ref_masks)
                       for name in names}
    weights = np.ones(len(test))
    measured = np.array([grouped_cbwc(groups[name], weights) for name in names])
    direct = compare_estimators(protons, scores, centrality_edges, fine_width=1)
    for i, name in enumerate(names):
        np.testing.assert_allclose(measured[i], direct[name], rtol=1e-9, atol=1e-7)
    shared_class_measured = np.array([grouped_cbwc(common_own_fine[name], weights) for name in names])
    shared_ref_fine_measured = np.array([grouped_cbwc(common_ref_fine[name], weights) for name in names])
    shared_direct = compare_estimators_common_classes(
        protons, scores, scores['RefMult'], centrality_edges, fine_width=1)
    for i, name in enumerate(names):
        np.testing.assert_allclose(shared_class_measured[i], shared_direct[name], rtol=1e-9, atol=1e-7)

    rng = np.random.default_rng(seed + 1)
    boot = []
    shared_class_boot = []
    shared_ref_fine_boot = []
    for b in range(n_bootstrap):
        weights = np.bincount(rng.integers(0, len(test), len(test)), minlength=len(test))
        replica = np.array([grouped_cbwc(groups[name], weights) for name in names])
        boot.append(replica)
        shared_class_boot.append(np.array([grouped_cbwc(common_own_fine[name], weights) for name in names]))
        shared_ref_fine_boot.append(np.array([grouped_cbwc(common_ref_fine[name], weights) for name in names]))
        if (b + 1) % 20 == 0:
            print(f'Bootstrap {b + 1}/{n_bootstrap}', flush=True)
    boot = np.array(boot)
    q = quantities(measured)
    bq = quantities(boot)
    errors = bq.std(axis=0, ddof=1)
    draw(q, errors, 'cumulants', 'RefMult-only models | proton cumulants with unit-score CBWC\n125,000 held-out events; conditional bootstrap errors')
    delta = q - q[0]
    delta_error = (bq - bq[:, :1]).std(axis=0, ddof=1)
    draw(delta, delta_error, 'differences', 'Difference from true-Npart centrality | paired bootstrap errors', True)
    draw(quantities(shared_class_measured), quantities(np.array(shared_class_boot)).std(axis=0, ddof=1),
         'common_refmult_classes', 'Shared RefMult broad classes; each estimator uses its own fine score')
    draw(quantities(shared_ref_fine_measured), quantities(np.array(shared_ref_fine_boot)).std(axis=0, ddof=1),
         'common_refmult_classes_and_fine_bins', 'Shared RefMult broad classes and RefMult fine bins')

    rows = []
    membership = {}
    occupancy = {}
    ref_class = np.full(len(test), -1)
    for j, mask in enumerate(selections['RefMult'].masks):
        ref_class[mask] = j
    for i, name in enumerate(names):
        classes = np.full(len(test), -1)
        occupancy[name] = []
        for j, mask in enumerate(selections[name].masks):
            classes[mask] = j
            _, counts = np.unique(np.floor(scores[name][mask]), return_counts=True)
            occupancy[name].append(dict(centrality=labels[j], min_count=int(counts.min()),
                                        median_count=float(np.median(counts)), fine_bins=len(counts),
                                        events_in_bins_under_20=int(counts[counts < 20].sum())))
            row = dict(estimator=name, centrality=labels[j], events=int(mask.sum()),
                       mean_npart=float(scores['True Npart'][mask].mean()),
                       std_npart=float(scores['True Npart'][mask].std()))
            for k, quantity in enumerate(['C1', 'C2', 'C3', 'C4', 'C3_C2', 'C4_C2']):
                row[quantity] = q[i, j, k]
                row[quantity + '_error'] = errors[i, j, k]
            rows.append(row)
        membership[name] = float(np.mean(classes == ref_class))
    with (out/'cumulants.csv').open('w') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, name in enumerate(names):
        r = [row for row in rows if row['estimator'] == name]
        axes[0].plot(labels, [v['mean_npart'] for v in r], marker='o', label=name, color=colors[i])
        axes[1].plot(labels, [v['std_npart'] for v in r], marker='o', label=name, color=colors[i])
    for ax, label in zip(axes, ['Mean true Npart', 'Standard deviation of true Npart']):
        ax.set(xlabel='Centrality', ylabel=label); ax.tick_params(axis='x', rotation=40); ax.grid(alpha=.2)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    for suffix in ['png', 'pdf']:
        fig.savefig(out / suffix / f'npart_resolution.{suffix}', dpi=180)
    plt.close(fig)

    data.save_events(data.data_dir/'processed/refmult_only_events.npz',
                     event_id=events['event_id'], npart=events['npart'], refmult=events['refmult'],
                     protons=events['protons'], train=train, test=test, source=events['source'])
    data.save_events(data.data_dir/'predictions/refmult_only.npz', event_id=events['event_id'][test],
                     protons=protons, source=events['source'], **scores)
    data.save_events(out/'bootstrap.npz', cumulants=measured, bootstrap=boot,
                     shared_refmult_class_cumulants=shared_class_measured,
                     shared_refmult_class_bootstrap=np.array(shared_class_boot),
                     shared_refmult_class_and_fine_cumulants=shared_ref_fine_measured,
                     shared_refmult_class_and_fine_bootstrap=np.array(shared_ref_fine_boot),
                     centrality_edges=centrality_edges, names=np.array(names))
    report = dict(n_events=len(x), n_train=len(train), n_test=len(test), seed=seed,
                  centrality_tie_seed=12345,
                  n_bootstrap=n_bootstrap, features=['refmult'], metrics=metrics,
                  class_agreement_with_refmult=membership, occupancy=occupancy, warnings=messages,
                  source=str(events['source']), source_mtime=data.data_dir.joinpath('raw/urqmd/combined.root').stat().st_mtime,
                  bootstrap='Paired event resampling; trained models and observed centrality membership fixed.',
                  cbwc='floor(score), width=1; control uses integer RefMult bins for non-truth estimators.')
    (out/'metrics.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:report[k] for k in ['metrics','class_agreement_with_refmult','warnings']}, indent=2), flush=True)
    print('Saved results:', out, flush=True)


if __name__ == '__main__':
    main()

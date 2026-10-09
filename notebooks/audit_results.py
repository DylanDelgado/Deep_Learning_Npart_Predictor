"""Check saved event alignment and numerical results without retraining models."""

from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis import data
from analysis.centrality import select_centrality
from analysis.cumulants import quantities, prepare_groups, grouped_cbwc


def audit_study(name):
    """Validate the stored sample, prediction order, metrics, and CBWC occupancy."""
    events = data.load_events(data.data_dir / f'processed/{name}_events.npz')
    predictions = data.load_events(data.data_dir / f'predictions/{name}.npz')
    metrics = json.loads((data.data_dir / f'results/{name}/metrics.json').read_text())
    train, test = events['train'], events['test']
    np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(len(events['npart'])))
    assert len(np.intersect1d(train, test)) == 0
    for field, values in [('event_id', events['event_id']), ('True Npart', events['npart']),
                          ('RefMult', events['refmult']), ('protons', events['protons'])]:
        np.testing.assert_array_equal(predictions[field], values[test])
    if 'features' in events:
        np.testing.assert_array_equal(events['features'].sum(1), events['refmult'])
    if 'phi_features' in events:
        np.testing.assert_array_equal(events['phi_features'].sum(1), events['refmult'])
    regression = {}
    truth = predictions['True Npart']
    for model, recorded in metrics['metrics'].items():
        residual = predictions[model] - truth
        regression[model] = dict(mae=float(abs(residual).mean()),
                                 rmse=float(np.sqrt(np.mean(residual**2))),
                                 bias=float(residual.mean()))
        for metric, value in regression[model].items():
            np.testing.assert_allclose(value, recorded[metric], rtol=1e-6, atol=1e-6)
    saved = data.load_events(data.data_dir / f'results/{name}/bootstrap.npz')
    differences, occupancy = {}, {}
    for i, model in enumerate(saved['names']):
        selection = select_centrality(predictions[model])
        groups = prepare_groups(predictions['protons'], predictions[model], selection.masks)
        current = grouped_cbwc(groups, np.ones(len(test)))
        stored = saved['cumulants'][i]
        if stored.shape[-1] == 6:
            current = quantities(current)
        differences[model] = float(np.max(abs(current-stored)))
        occupancy[model] = [dict(centrality=label, events=int(mask.sum()),
            minimum=int(counts.min()), median=float(np.median(counts)),
            fraction_in_bins_under_20=float(counts[counts < 20].sum()/counts.sum()))
            for label, mask in zip(selection.labels, selection.masks)
            for counts in [np.unique(np.floor(predictions[model][mask]), return_counts=True)[1]]]
    return dict(alignment_and_regression='verified', n_events=len(events['npart']),
                zero_npart_events=int((events['npart'] == 0).sum()),
                regression=regression, bootstrap_replicas=len(saved['bootstrap']),
                max_absolute_cumulant_change_with_current_ties=differences,
                occupancy=occupancy,
                note=('Stored cumulants differ from current tie handling; regenerate.'
                      if max(differences.values()) > 1e-7 else 'Current tie handling agrees.'))


def main():
    summary = {name: audit_study(name) for name in ('refmult_only', 'eta_phi')}
    with np.load(data.data_dir / 'results/deepset/bootstrap.npz', allow_pickle=False) as saved:
        results = data.load_events(data.data_dir / 'results/deepset/results.npz')
        for i, name in enumerate(saved['names']):
            np.testing.assert_allclose(quantities(results[name]), saved['cumulants'][i])
        measured = saved['cumulants']
        replicas = saved['bootstrap']
        score = abs(measured-measured[:1])[..., 5].mean(1)
        error = abs(replicas-replicas[:, :1])[..., 5].mean(2).std(0, ddof=1)
        metrics = json.loads((data.data_dir / 'results/deepset/metrics.json').read_text())
        for i, name in enumerate(saved['names'][1:], start=1):
            np.testing.assert_allclose(score[i], metrics['c4_c2_mae'][name]['mae_c4_c2'])
            np.testing.assert_allclose(error[i], metrics['c4_c2_mae'][name]['bootstrap_std'])
        summary['deepset'] = dict(saved_array_and_score_consistency='verified',
            bootstrap_replicas=len(replicas),
            reproducibility=('Historical held-out predictions and bootstrap weights are missing.'
                if not (data.data_dir / 'predictions/deepset.npz').exists() or
                   'bootstrap_weights' not in saved else 'Event predictions and bootstrap weights are present.'))
    prediction_file = data.data_dir / 'predictions/deepset.npz'
    if prediction_file.exists():
        prediction = data.load_events(prediction_file)
        energy = float(prediction['sqrt_sNN_assumed'])
        cache = data.data_dir / f'processed/deepset_events_500000_vectorized_v4_snn{energy:g}.npz'
        with np.load(cache, allow_pickle=False) as cached:
            eligible = np.flatnonzero(cached['npart'] > 0)
            train, test = prediction['train_indices'], prediction['test_indices']
            np.testing.assert_array_equal(np.sort(np.r_[train, test]), np.arange(len(eligible)))
            assert len(np.intersect1d(train, test)) == 0
            np.testing.assert_array_equal(prediction['event_id'], eligible[test])
            for field, stored in [('npart', 'True Npart'), ('refmult', 'RefMult'), ('protons', 'protons')]:
                np.testing.assert_array_equal(prediction[stored], cached[field][eligible[test]])
        for name, recorded in metrics['regression'].items():
            residual = prediction[name]-prediction['True Npart']
            np.testing.assert_allclose(abs(residual).mean(), recorded['mae'])
            np.testing.assert_allclose(np.sqrt(np.mean(residual**2)), recorded['rmse'])
        summary['deepset']['event_alignment_and_regression'] = 'verified'
    # Rebuild a small slice from the source to verify both cached loaders.
    # Historical v3 caches used 3.5; do not reinterpret their acceptance when
    # the production loader default changes. New caches record their energy.
    raw = data.load_urqmd(n_events=2000, sqrt_sNN=3.5, inelastic_only=False)
    source_slices = {3.5: raw}
    for cache in ('refmult_only_events', 'eta_phi_events', 'deepset_events_500000_vectorized_v3'):
        with np.load(data.data_dir / f'processed/{cache}.npz', allow_pickle=False) as saved:
            energy = float(saved['sqrt_sNN']) if 'sqrt_sNN' in saved else 3.5
            if energy not in source_slices:
                source_slices[energy] = data.load_urqmd(n_events=2000, sqrt_sNN=energy, inelastic_only=False)
            cached_raw = source_slices[energy]
            indices = saved['event_id'] if 'event_id' in saved else np.arange(len(saved['npart']))
            keep = indices < len(raw['npart'])
            for field in ('npart', 'refmult', 'protons'):
                np.testing.assert_array_equal(cached_raw[field][indices[keep]], saved[field][keep])
    alternate = data.load_urqmd(n_events=2000, sqrt_sNN=3.9, inelastic_only=False)
    summary['source_slice'] = dict(entries=2000, cached_observables='verified',
        zero_npart_events=int((raw['npart'] == 0).sum()),
        events_with_refmult_changed_by_3_5_vs_3_9_boost=int((raw['refmult'] != alternate['refmult']).sum()))
    output = data.data_dir / 'results/credibility_audit'
    output.mkdir(parents=True, exist_ok=True)
    (output / 'checks.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({name: {k: v for k, v in result.items() if k not in ('occupancy', 'regression')}
                      for name, result in summary.items()}, indent=2))


if __name__ == '__main__':
    main()

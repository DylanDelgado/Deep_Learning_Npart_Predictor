"""Held-out permutation diagnostics for the eta+phi boosted tree."""

import pathlib as path
import sys
import json
import csv
import joblib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

project_dir = path.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_dir))
from analysis import data

seed = 2026
n_sample = 20_000
n_repeats = 10
out = data.data_dir/'results/tree_importance'


def errors(truth, prediction):
    residual = prediction-truth
    return np.array([abs(residual).mean(), np.sqrt(np.mean(residual**2))])


def savefig(fig, name):
    fig.tight_layout()
    for suffix in ['png','pdf']:
        fig.savefig(out/suffix/f'{name}.{suffix}', dpi=180)
    plt.close(fig)


def main():
    for suffix in ['png','pdf']:
        (out/suffix).mkdir(parents=True, exist_ok=True)
    events=data.load_events(data.data_dir/'processed/eta_phi_events.npz')
    x=np.column_stack([events['refmult'],events['features'],events['phi_features']])
    model=joblib.load(data.data_dir/'models/eta_phi/bdt_eta_phi.joblib')
    rng=np.random.default_rng(seed)
    chosen=rng.choice(events['test'],size=min(n_sample,len(events['test'])),replace=False)
    assert not np.intersect1d(chosen,events['train']).size
    xs=x[chosen]; truth=events['npart'][chosen]
    original=errors(truth,model.predict(xs))
    eta=events['eta_edges'];phi=events['phi_edges']
    names=['RefMult']+[f'eta [{lo:.1f}, {hi:.1f})' for lo,hi in zip(eta[:-1],eta[1:])]
    names += [f'phi [{lo:.2f}, {hi:.2f})' for lo,hi in zip(phi[:-1],phi[1:])]
    permutations=[rng.permutation(len(chosen)) for _ in range(n_repeats)]
    importance=np.empty((len(names),n_repeats,2))
    for j,name in enumerate(names):
        for r,order in enumerate(permutations):
            changed=xs.copy();changed[:,j]=xs[order,j]
            importance[j,r]=errors(truth,model.predict(changed))-original
        print(name,importance[j].mean(axis=0),flush=True)
    # Group permutation at fixed RefMult preserves the exact histogram sums.
    strata=[np.flatnonzero(xs[:,0]==value) for value in np.unique(xs[:,0])]
    conditional=[]
    for _ in range(n_repeats):
        order=np.arange(len(xs))
        for index in strata:
            order[index]=rng.permutation(index)
        conditional.append(order)
    group_names=['All inputs jointly','eta shape | fixed RefMult','phi shape | fixed RefMult','eta+phi shapes | fixed RefMult']
    columns=[np.arange(25),np.arange(1,13),np.arange(13,25),np.arange(1,25)]
    grouped=np.empty((4,n_repeats,2))
    for j,cols in enumerate(columns):
        for r,order in enumerate(permutations if j==0 else conditional):
            changed=xs.copy();changed[:,cols]=xs[order][:,cols]
            np.testing.assert_array_equal(changed[:,1:13].sum(axis=1),changed[:,0])
            np.testing.assert_array_equal(changed[:,13:25].sum(axis=1),changed[:,0])
            grouped[j,r]=errors(truth,model.predict(changed))-original
    means=importance.mean(axis=1); std=importance.std(axis=1,ddof=1)
    order=np.argsort(means[1:,1])+1
    fig,axes=plt.subplots(1,2,figsize=(14,9),gridspec_kw={'width_ratios':[1,3]})
    axes[0].barh(['RefMult'],[means[0,1]],xerr=[std[0,1]],color='#0072B2',capsize=3)
    axes[0].set_title('Multiplicity input')
    axes[1].barh(np.array(names)[order],means[order,1],xerr=std[order,1],
                 color=['#D55E00' if j<13 else '#009E73' for j in order],capsize=2)
    axes[1].set_title('Individual eta / phi bins (separate scale)')
    for ax in axes:
        ax.axvline(0,color='0.4');ax.set_xlabel('Increase in held-out RMSE (Npart)');ax.grid(axis='x',alpha=.2)
    fig.suptitle('BDT permutation importance | 20,000 test events, 10 shuffles\nSingle-column shuffles break histogram-sum consistency; interpret with grouped control')
    savefig(fig,'feature_importance')
    fig,axes=plt.subplots(1,2,figsize=(13,5))
    for k,ax in enumerate(axes):
        ax.barh(group_names[1:],grouped[1:,:,k].mean(axis=1),xerr=grouped[1:,:,k].std(axis=1,ddof=1),capsize=3,color=['#D55E00','#009E73','#0072B2'])
        ax.axvline(0,color='0.4');ax.set_xlabel('Increase in '+['MAE','RMSE'][k]+' (Npart)');ax.grid(axis='x',alpha=.2)
    fig.suptitle('Distribution-shape importance at fixed RefMult\nHistogram totals preserved; error bars are shuffle-to-shuffle standard deviations')
    savefig(fig,'conditional_group_importance')
    rows=[]
    for kind,labels,values in [('individual',names,importance),('group',group_names,grouped)]:
        for j,label in enumerate(labels):
            rows.append(dict(kind=kind,feature=label,mae_increase=values[j,:,0].mean(),
                             mae_shuffle_std=values[j,:,0].std(ddof=1),rmse_increase=values[j,:,1].mean(),
                             rmse_shuffle_std=values[j,:,1].std(ddof=1)))
    with (out/'importance.csv').open('w') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    # Simple lookup comparator uses training labels only, with interpolation for unseen counts.
    train=events['train'];test=events['test'];npart=events['npart'];ref=events['refmult']
    unique=np.unique(ref[train]);avg=np.array([npart[train][ref[train]==value].mean() for value in unique])
    med=np.array([np.median(npart[train][ref[train]==value]) for value in unique])
    diagnostics={
        'BDT eta+phi train':errors(npart[train],model.predict(x[train])).tolist(),
        'BDT eta+phi test':errors(npart[test],model.predict(x[test])).tolist(),
        'RefMult training-mean lookup test':errors(npart[test],np.interp(ref[test],unique,avg)).tolist(),
        'RefMult training-median lookup test':errors(npart[test],np.interp(ref[test],unique,med)).tolist(),
    }
    summary=dict(seed=seed,n_sample=len(chosen),n_repeats=n_repeats,baseline_mae_rmse=original.tolist(),
                 diagnostic_metric_order=['MAE','RMSE'],diagnostics=diagnostics,
                 singleton_refmult_events=sum(len(index) for index in strata if len(index)==1))
    (out/'metrics.json').write_text(json.dumps(summary,indent=2)+'\n')
    data.save_events(out/'importance.npz',individual=importance,grouped=grouped,feature_names=np.array(names),
                     group_names=np.array(group_names),event_id=events['event_id'][chosen])
    lines=['# Boosted-tree feature importance','',
           'Inspected the existing RefMult + eta + phi BDT without retraining or changing its inputs. All features remain based on charged pions/kaons only. This is a diagnostic of the fitted model, not a measurement of universal physics importance.','',
           '## Method','',
           f'Random sample of {len(chosen):,} held-out events, seed {seed}; {n_repeats} permutations on the same events for each feature. Positive importance means shuffling worsens prediction. Bars are shuffle standard deviations, not confidence intervals or training uncertainties. Importance uses all centralities in the sample.','',
           '![Individual feature importance](png/feature_importance.png)','',
           'RefMult equals the sum of the eta bins and also the sum of the phi bins. Independent column permutations violate these relationships, so the individual rankings are sensitivity diagnostics with unrealistic feature combinations. A small value does not imply that a correlated input contains no information. The two panels use different horizontal scales.','',
           '![Conditional group importance](png/conditional_group_importance.png)','',
           'For the grouped control, entire histograms are exchanged only between events with exactly equal RefMult. Thus each histogram sum remains valid and within-histogram correlations are retained. Shuffling eta and phi jointly also preserves their mutual correlation. Separate group shuffles can break cross-correlations between eta and phi. This tests the model’s use of shape information beyond multiplicity, not its total reliance on multiplicity.','',
           '| Shuffled group | MAE increase | RMSE increase |','|---|---:|---:|']
    for j,label in enumerate(group_names):
        lines.append(f'| {label} | {grouped[j,:,0].mean():.5f} | {grouped[j,:,1].mean():.5f} |')
    lines+=['', 'The fitted tree uses little shape information beyond RefMult: exchanging eta shapes at fixed multiplicity raises RMSE by '
            f'{grouped[1,:,1].mean():.4f} Npart, while exchanging phi shapes raises it by {grouped[2,:,1].mean():.4f}. '
            'These are small compared with the baseline RMSE. This supports testing richer inputs before increasing model capacity; it does not prove an irreducible information limit.', '',
            'The all-inputs joint shuffle preserves complete feature vectors but breaks their event/target association. It is reported as a reference, not as a conditional shape test.','',
            '## Model diagnostics','','| Predictor / sample | MAE | RMSE |','|---|---:|---:|']
    for label,value in diagnostics.items():lines.append(f'| {label} | {value[0]:.3f} | {value[1]:.3f} |')
    lines+=['','The lookup models are learned on training data only. The median is a comparator for MAE, while the mean is a comparator for squared error. Neither is a proven irreducible-error bound.','',
            '## Next experiments','',
            '1. Add pion/kaon pT information: a small eta × pT count grid, summed pT, and mean pT. These are hypotheses for extra information at fixed RefMult, not guaranteed gains.',
            '2. Replace absolute phi bins with rotation-invariant angular summaries, such as magnitudes of mean exp(i n phi) for n=1,2. Sparse-event multiplicity dependence must be checked; keep the proton exclusion.',
            '3. Test broader detector-accessible pion/kaon acceptance if appropriate for the intended measurement. Validate revised cuts rather than silently changing the current acceptance.',
            '4. Tune learning rate, leaf count, regularization, and training objectives using a validation split inside the training sample, then repeat across seeds. Use MSE/RMSE and true-Npart widths as well as MAE: changing the loss to reduce MAE alone need not improve cumulants.',
            '5. Compare feature sets with retrained ablations and common centrality classes. Existing eta/phi ablations show little gain for this BDT, so a larger model alone is not yet justified.', '',
            'Future model selection should use training/validation data. The repeatedly inspected test sample now serves as a development benchmark; reserve fresh simulation events for final confirmation.','',
            '## Files and reproduction','',
            '`importance.csv` gives individual and grouped MAE/RMSE sensitivities. `importance.npz` stores all repeat values and sampled event IDs. `metrics.json` stores sample settings and lookup/train/test diagnostics. Plots are in `png/` and `pdf/`.','',
            '```bash','python notebooks/tree_importance.py','```','',
            'Method reference: [scikit-learn permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html), including its discussion of correlated inputs.']
    (out/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(summary,indent=2),flush=True)
    print('Grouped:',grouped.mean(axis=1),flush=True)


if __name__=='__main__':
    main()

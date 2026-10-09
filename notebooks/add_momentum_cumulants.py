"""Add CBWC proton cumulants to the momentum-constrained study."""
import pathlib as path
import sys
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

project_dir = path.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_dir))
from analysis import data
from analysis.centrality import select_centrality
from analysis.cumulants import cbwc
from notebooks.refmult_only_study import prepare_groups, grouped_cbwc

out = data.data_dir / 'results/momentum_constrained'
edges = np.array([0, 5, 10, 20, 30, 40, 50, 60, 70, 80])
labels = [f'{lo}-{hi}%' for lo, hi in zip(edges[:-1], edges[1:])]
N_BOOTSTRAP = 200
SEED = 12346


def quantities(values):
    values = np.asarray(values)
    ratios = np.stack([
        np.divide(values[..., 2], values[..., 1], out=np.full(values.shape[:-1], np.nan),
                  where=values[..., 1] != 0),
        np.divide(values[..., 3], values[..., 1], out=np.full(values.shape[:-1], np.nan),
                  where=values[..., 1] != 0),
    ], axis=-1)
    return np.concatenate([values, ratios], axis=-1)


def plot_comparison(values, errors, filename, title, differences=False):
    names = ['True Npart', 'RefMult', 'BDT momentum', 'MLP constrained']
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for j, (ax, label) in enumerate(zip(axes.ravel(), ['C1','C2','C3','C4','C3/C2','C4/C2'])):
        for i, name in enumerate(names):
            if differences and i == 0:
                continue
            ax.errorbar(labels, values[i,:,j], yerr=errors[i,:,j], marker='o', capsize=2,
                        label=name, color=['#222222','#0072B2','#2ca02c','#d62728'][i])
        if differences:
            ax.axhline(0,color='.4')
        ax.set(title=label,xlabel='Centrality'); ax.tick_params(axis='x',rotation=40); ax.grid(alpha=.2)
    axes[0,0].legend(frameon=False);fig.suptitle(title);fig.tight_layout()
    for suffix in ['png','pdf']:fig.savefig(out/suffix/f'{filename}.{suffix}',dpi=180)
    plt.close(fig)

def main():
    events = data.load_events(data.data_dir/'processed/eta_phi_events.npz')
    with np.load(out/'results.npz') as saved:
        scores = {name: saved[name] for name in ['BDT momentum','MLP constrained']}
        scores['True Npart'] = saved['true']
    scores['RefMult'] = events['refmult'][events['test']]
    protons = events['protons'][events['test']]
    names = ['True Npart','RefMult','BDT momentum','MLP constrained']
    selections = {name: select_centrality(scores[name], edges) for name in names}
    results = {}
    for name in names:
        score = scores[name]
        selection = selections[name]
        results[name] = cbwc(protons, score, selection.masks, fine_width=1.0)
    measured = quantities(np.stack([results[name] for name in names]))
    groups = {name:prepare_groups(protons,scores[name],selections[name].masks) for name in names}
    ref_masks = selections['RefMult'].masks
    shared_groups = {name:prepare_groups(protons,scores[name],ref_masks) for name in names}
    shared_ref_fine_groups = {name:prepare_groups(protons,scores['RefMult'],ref_masks) for name in names}
    shared = quantities(np.stack([grouped_cbwc(shared_groups[name],np.ones(len(protons))) for name in names]))
    shared_ref_fine = quantities(np.stack([grouped_cbwc(shared_ref_fine_groups[name],np.ones(len(protons))) for name in names]))
    rng=np.random.default_rng(SEED); boot=[];shared_boot=[];shared_ref_fine_boot=[]
    for b in range(N_BOOTSTRAP):
        weights=np.bincount(rng.integers(0,len(protons),len(protons)),minlength=len(protons))
        boot.append(quantities(np.stack([grouped_cbwc(groups[name],weights) for name in names])))
        shared_boot.append(quantities(np.stack([grouped_cbwc(shared_groups[name],weights) for name in names])))
        shared_ref_fine_boot.append(quantities(np.stack([grouped_cbwc(shared_ref_fine_groups[name],weights) for name in names])))
    boot=np.asarray(boot);shared_boot=np.asarray(shared_boot);shared_ref_fine_boot=np.asarray(shared_ref_fine_boot)
    errors=boot.std(axis=0,ddof=1)
    plot_comparison(measured,errors,'cumulants','Momentum-constrained models | estimator-defined classes; paired bootstrap errors')
    plot_comparison(measured-measured[0],(boot-boot[:,0:1]).std(axis=0,ddof=1),
                    'cumulant_differences','Differences from true Npart | paired bootstrap errors',True)
    plot_comparison(shared,shared_boot.std(axis=0,ddof=1),'common_refmult_classes',
                    'Shared RefMult broad classes; estimator-specific fine scores')
    plot_comparison(shared_ref_fine,shared_ref_fine_boot.std(axis=0,ddof=1),
                    'common_refmult_classes_and_fine_bins','Shared RefMult broad classes and RefMult fine bins')
    np.savez_compressed(out/'cumulants.npz',cumulants=measured,bootstrap=boot,
        differences=measured-measured[0],difference_bootstrap=boot-boot[:,0:1],
        shared_refmult_class_cumulants=shared,shared_refmult_class_bootstrap=shared_boot,
        shared_refmult_class_and_fine_cumulants=shared_ref_fine,
        shared_refmult_class_and_fine_bootstrap=shared_ref_fine_boot,
        centrality_edges=edges,names=np.array(names))
    lines=['## Proton cumulants with CBWC\n',
           'The same held-out events are used for the proton cumulant analysis. Protons are excluded from every model input. RefMult is always included as the experimental reference. Centrality uses descending ranks with seeded randomized ties; CBWC averages population cumulants in unit-score fine bins. Error bars are one standard deviation from paired event bootstrap resamples with memberships fixed.\n',
           '![Cumulants](png/cumulants.png)\n',
           '![Cumulant differences](png/cumulant_differences.png)\n',
           '![Shared RefMult classes](png/common_refmult_classes.png)\n',
           '![Shared RefMult classes and fine bins](png/common_refmult_classes_and_fine_bins.png)\n',
           'The histogram constraint is applied during MLP training; it does not directly constrain proton cumulants. Interpret these plots together with the predicted Npart histogram and true-Npart widths. The momentum-constrained MLP should only be considered an improvement if its cumulants and centrality widths move closer to the true-Npart reference without creating a worse event-level calibration.\n']
    report=out/'report.md'
    base=report.read_text().split('## Proton cumulants with CBWC',1)[0].rstrip()
    report.write_text(base+'\n\n'+'\n'.join(lines)+'\n')
    print('Saved momentum-constrained cumulants.')

if __name__=='__main__': main()

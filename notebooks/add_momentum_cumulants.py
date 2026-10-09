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

out = data.data_dir / 'results/momentum_constrained'
edges = np.array([0, 5, 10, 20, 30, 40, 50, 60, 70, 80])
labels = [f'{lo}-{hi}%' for lo, hi in zip(edges[:-1], edges[1:])]

def main():
    events = data.load_events(data.data_dir/'processed/eta_phi_events.npz')
    with np.load(out/'results.npz') as saved:
        scores = {name: saved[name] for name in ['BDT momentum','MLP constrained']}
        scores['True Npart'] = saved['true']
    scores['RefMult'] = events['refmult'][events['test']]
    protons = events['protons'][events['test']]
    results = {}
    for name, score in scores.items():
        selection = select_centrality(score, edges)
        results[name] = cbwc(protons, score, selection.masks, fine_width=1.0)
    names = ['True Npart','RefMult','BDT momentum','MLP constrained']
    colors = ['#222222','#0072B2','#2ca02c','#d62728']
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for j, (ax, title) in enumerate(zip(axes.ravel(), ['C1','C2','C3','C4','C3/C2','C4/C2'])):
        for name,color in zip(names,colors):
            value = results[name][:,j] if j < 4 else results[name][:,2 if j == 4 else 3] / results[name][:,1]
            ax.plot(labels,value,marker='o',label=name,color=color)
        ax.set(title=title,xlabel='Centrality'); ax.tick_params(axis='x',rotation=40); ax.grid(alpha=.2)
    axes[0,0].legend(frameon=False); fig.suptitle('Momentum-constrained models | proton cumulants with unit-score CBWC')
    fig.tight_layout()
    for suffix in ['png','pdf']: fig.savefig(out/suffix/f'cumulants.{suffix}',dpi=180)
    plt.close(fig)
    truth=results['True Npart']
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for name,color in zip(['RefMult','BDT momentum','MLP constrained'],colors[1:]):
        ratio=results[name][:,3]/results[name][:,1]-truth[:,3]/truth[:,1]
        axes[0].plot(labels,ratio,marker='o',label=name,color=color)
        axes[1].plot(labels,results[name][:,1]-truth[:,1],marker='o',label=name,color=color)
    for ax,title in zip(axes,['Difference in C4/C2 from true Npart','Difference in C2 from true Npart']):
        ax.axhline(0,color='.4');ax.set(title=title,xlabel='Centrality');ax.tick_params(axis='x',rotation=40);ax.grid(alpha=.2);ax.legend(frameon=False)
    fig.tight_layout()
    for suffix in ['png','pdf']: fig.savefig(out/suffix/f'cumulant_differences.{suffix}',dpi=180)
    plt.close(fig)
    np.savez_compressed(out/'cumulants.npz',**results,centrality_edges=edges)
    lines=['\n## Proton cumulants with CBWC\n',
           'The same 125,000 held-out events are used for the proton cumulant analysis. Protons are excluded from every model input. RefMult is always included as the experimental reference. Centrality is defined by descending stable ranks for each score, and CBWC averages population cumulants in unit-score fine bins.\n',
           '![Cumulants](png/cumulants.png)\n',
           '![Cumulant differences](png/cumulant_differences.png)\n',
           'The histogram constraint is applied during MLP training; it does not directly constrain proton cumulants. Interpret these plots together with the predicted Npart histogram and true-Npart widths. The momentum-constrained MLP should only be considered an improvement if its cumulants and centrality widths move closer to the true-Npart reference without creating a worse event-level calibration.\n']
    report=out/'report.md'; report.write_text(report.read_text()+'\n'+'\n'.join(lines))
    print('Saved momentum-constrained cumulants.')

if __name__=='__main__': main()

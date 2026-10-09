"""Compare four-momentum inputs and a globally constrained MLP."""
import pathlib as path
import sys
import json
import joblib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

project_dir = path.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_dir))
from analysis import data
from analysis.plotting import save_figure
from analysis.centrality import select_centrality
from analysis.cumulants import cbwc
from models import bdt, constrained_mlp

n_events = 250_000
seed = 12345
edges = np.array([0, 5, 10, 20, 30, 40, 50, 60, 70, 80])
labels = [f'{lo}-{hi}%' for lo, hi in zip(edges[:-1], edges[1:])]
out = data.data_dir / 'results/momentum_constrained'

def metrics(y, p):
    return dict(mae=float(np.mean(abs(p-y))), rmse=float(np.sqrt(np.mean((p-y)**2))),
                bias=float(np.mean(p-y)))

def savefig(fig, name):
    save_figure(fig, out, name)

def main():
    for suffix in ['png', 'pdf']:
        (out/suffix).mkdir(parents=True, exist_ok=True)
    events = data.load_urqmd(n_events=n_events, include_momentum=True)
    train, test = data.split_events(len(events['npart']), .5, seed)
    x = np.column_stack([events['refmult'], events['features'], events['momentum_features']])
    truth = events['npart'][test]
    models = {}
    model_dir = data.data_dir/'models/momentum_constrained'
    model_dir.mkdir(parents=True, exist_ok=True)
    models['BDT momentum'] = bdt.train(x[train], events['npart'][train], seed=seed)
    models['MLP constrained'] = constrained_mlp.train(x[train], events['npart'][train],
                                                       histogram_weight=.2, seed=seed)
    scores = {name: (m.predict(x[test]) if name.startswith('BDT') else constrained_mlp.predict(m, x[test]))
              for name,m in models.items()}
    summary = {name: metrics(truth, score) for name, score in scores.items()}
    for name, model in models.items():
        if name.startswith('BDT'): joblib.dump(model, model_dir/'bdt.joblib')
        else: __import__('torch').save(model.state_dict(), model_dir/'constrained_mlp.pt')
    # Global histogram comparison.
    fig, ax = plt.subplots(figsize=(8,5)); bins=np.arange(0, 402, 4)
    ax.hist(events['npart'][train], bins=bins, density=True, histtype='step', linewidth=2, label='True Npart, train')
    ax.hist(truth, bins=bins, density=True, histtype='step', linewidth=2, label='True Npart, test')
    for name, score in scores.items(): ax.hist(score, bins=bins, density=True, histtype='step', linewidth=1.8, label=name)
    ax.set(xlabel='Npart', ylabel='Probability density'); ax.set_yscale('log')
    ax.legend(frameon=False); ax.grid(alpha=.2, which='both')
    savefig(fig, 'npart_histograms')
    # Histogram distances and centrality widths.
    hist_rows=[]
    true_hist,_=np.histogram(truth,bins=bins,density=True)
    for name,score in scores.items():
        h,_=np.histogram(score,bins=bins,density=True); hist_rows.append((name,float(np.mean(abs(h-true_hist))),float(np.sqrt(np.mean((h-true_hist)**2)))))
    fig,ax=plt.subplots(figsize=(7,4)); ax.bar([r[0] for r in hist_rows],[r[1] for r in hist_rows]); ax.set_ylabel('Mean absolute histogram difference'); savefig(fig,'histogram_distance')
    # Centrality performance and proton cumulants.
    fig,axes=plt.subplots(1,2,figsize=(12,4.5)); rows=[]
    for name,score in scores.items():
        sel=select_centrality(score,edges); mae=[]; widths=[]
        for label,mask in zip(labels,sel.masks):
            mae.append(float(abs(score[mask]-truth[mask]).mean())); widths.append(float(truth[mask].std())); rows.append(dict(model=name,centrality=label,mae=mae[-1],true_npart_width=widths[-1]))
        axes[0].plot(labels,mae,marker='o',label=name); axes[1].plot(labels,widths,marker='o',label=name)
    for ax,title in zip(axes,['MAE by model-defined centrality','True Npart width by model-defined centrality']): ax.set(title=title);ax.tick_params(axis='x',rotation=40);ax.grid(alpha=.2)
    axes[0].legend(frameon=False);savefig(fig,'centrality_performance')
    np.savez_compressed(out/'results.npz', true=truth, event_id=events['event_id'][test],
                       refmult=events['refmult'][test], protons=events['protons'][test],
                       sqrt_sNN=events['sqrt_sNN'], inelastic_only=events['inelastic_only'],
                       train_indices=train, test_indices=test, **scores)
    (out/'metrics.json').write_text(json.dumps(dict(summary=summary,histogram_distances=hist_rows,features=['RefMult','eta counts','pT counts','sum px','sum py','sum pz','sum energy']),indent=2)+'\n')
    (out/'report.md').write_text('# Four-momentum features and constrained MLP\n\n'
        'The models use RefMult, eta-bin counts, pT-bin counts, and the signed sums of px, py, pz and energy for accepted pions and kaons only. Protons and antiprotons are excluded. The constrained MLP adds a differentiable soft-histogram penalty to event-level MSE so the predicted global Npart distribution follows the training target.\n\n'
        '![Npart histograms](png/npart_histograms.png)\n\n![Centrality performance](png/centrality_performance.png)\n\n'
        f'Global metrics: `{json.dumps(summary)}`\n\nThe histogram penalty is a global shape regularizer, not a guarantee of better event-level resolution. Compare histogram distance, MAE, RMSE, true-Npart widths and proton cumulants together.\n')
    print(json.dumps(summary,indent=2))

if __name__ == '__main__': main()

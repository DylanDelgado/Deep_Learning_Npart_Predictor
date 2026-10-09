"""Export original saved training histories without retraining or touching test data."""
from pathlib import Path
import csv
import json
import joblib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/results/training_curves'


def main():
    for ext in ('png', 'pdf'):
        (OUT / ext).mkdir(parents=True, exist_ok=True)
    summaries, rows = [], []
    paths = sorted((ROOT / 'data/models').rglob('*.joblib'))
    fig, axes = plt.subplots(len(paths), 2, figsize=(13, 3.1 * len(paths)), squeeze=False)
    for path, (left, right) in zip(paths, axes):
        saved = joblib.load(path)
        model = saved.steps[-1][1] if hasattr(saved, 'steps') else saved
        name = str(path.relative_to(ROOT / 'data/models').with_suffix(''))
        if hasattr(model, 'loss_curve_'):
            train = np.asarray(model.loss_curve_)
            validation = 1 - np.asarray(model.validation_scores_)
            steps = np.arange(1, len(train) + 1)
            train_label = 'Training objective (half MSE + L2)'
            val_label = 'Validation normalized MSE (1 − R²)'
            unit = 'Epoch'
            note = 'Training loss is batch-averaged and regularized; validation is evaluated at epoch end. Best validation weights are restored.'
        elif len(getattr(model, 'validation_score_', [])):
            if model.scoring != 'loss' or model.loss != 'squared_error':
                raise ValueError(f'Unsupported score definition: {name}')
            train = np.sqrt(np.maximum(0, -2 * np.asarray(model.train_score_)))
            validation = np.sqrt(np.maximum(0, -2 * np.asarray(model.validation_score_)))
            steps = np.arange(len(train))
            train_label = 'Training RMSE (Npart)'
            val_label = 'Validation RMSE (Npart)'
            unit = 'Boosting iteration (0 = initial baseline)'
            note = 'RMSE = sqrt(−2 × saved negative half-MSE). Final iteration is retained; best validation iteration is marked.'
        else:
            raise ValueError(f'No usable history: {name}')
        best = int(np.nanargmin(validation))
        left.plot(steps, train, color='#0072B2')
        right.plot(steps, validation, color='#D55E00')
        right.axvline(steps[best], color='#333333', ls='--', lw=1, label=f'Best: {steps[best]}')
        right.scatter(steps[best], validation[best], color='#333333', zorder=4)
        for ax, ylabel in [(left, train_label), (right, val_label)]:
            ax.set(xlabel=unit, ylabel=ylabel, title=name)
            ax.grid(alpha=.25)
            ax.set_yscale('log')
        # A tail inset makes late plateaus visible despite large initial errors.
        inset = right.inset_axes([.42, .38, .55, .48])
        tail = min(15, len(steps))
        inset.plot(steps[-tail:], validation[-tail:], color='#D55E00')
        inset.set_title(f'Last {tail} steps (linear scale)', fontsize=8)
        inset.tick_params(labelsize=7)
        inset.grid(alpha=.2)
        right.legend(loc='upper right', fontsize=8)
        summary = dict(model=name, completed_steps=int(steps[-1]), best_step=int(steps[best]),
                       best_validation=float(validation[best]), final_validation=float(validation[-1]),
                       validation_metric=val_label, max_iter=model.max_iter,
                       final_vs_best_percent=float(100*(validation[-1]/validation[best]-1)), note=note)
        summaries.append(summary)
        for step, tr, va in zip(steps, train, validation):
            rows.append(dict(model=name, step=int(step), training_metric=train_label,
                             training_value=float(tr), validation_metric=val_label, validation_value=float(va)))
    fig.suptitle('Original saved learning curves • lower is better\nValidation is the internal early-stopping split; test data are not used', fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, .97))
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / ext / f'all_models.{ext}', dpi=160)
    plt.close(fig)
    with (OUT / 'history.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (OUT / 'summary.json').write_text(json.dumps(summaries, indent=2) + '\n')
    lines = ['# Saved-model learning curves', '', '![Learning curves](png/all_models.png)', '',
             'These are original recorded histories, not reconstructed or retrained runs. Lower is better in every panel. Main panels use logarithmic scales; validation insets show the final 15 steps on linear scales.', '',
             'MLP training objective includes regularization and is not directly comparable to validation normalized MSE (1 − R²). Trees use RMSE derived from saved negative half-squared-error loss. Validation is the internal training-time split, not the external test sample.', '',
             '| Model | Stopped | Best validation step | Final above best |', '|---|---:|---:|---:|']
    for s in summaries:
        lines.append(f"| {s['model']} | {s['completed_steps']} | {s['best_step']} | {s['final_vs_best_percent']:.2f}% |")
    lines += ['', 'All seven runs stopped before their 300-step cap. The MLPs restore their best validation weights; the trees retain the final iteration. A decreasing training error alone does not justify longer training: compare the validation tail and its best step. Small late fluctuations are not evidence of a reliable improvement.', '',
              '## Missing histories', '',
              '`momentum_constrained/constrained_mlp.pt` contains final weights and normalization buffers only. The DeepSets results also contain no epoch histories or checkpoints. Their historical learning curves cannot be recovered from these artifacts; monitored reruns are required before judging longer training. No saved model or existing study result was overwritten.', '',
              'Reproduce from the project root: `python notebooks/training_curves.py`. Raw plotted values are in `history.csv`; metric definitions and best steps are in `summary.json`.']
    (OUT / 'report.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(summaries, indent=2))


if __name__ == '__main__':
    main()

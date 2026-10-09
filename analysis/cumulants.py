import numpy as np
from analysis.centrality import select_centrality, DEFAULT_CENTRALITY_EDGES

# Shared convention for every estimator study:
# descending stable rank, these centrality edges, population cumulants, and
# event-weighted unit-score CBWC. RefMult is kept as the experimental reference
# alongside true Npart and every learned estimator.
STANDARD_CENTRALITY_EDGES = DEFAULT_CENTRALITY_EDGES


def cumulants(values):
    """Return C1 through C4 using the original notebook's population moments."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError('Observable must be a finite one-dimensional array.')
    if values.size == 0:
        return np.full(4, np.nan)
    centered = values - values.mean()
    c2 = np.mean(centered**2)
    return np.array([values.mean(), c2, np.mean(centered**3),
                     np.mean(centered**4) - 3 * c2**2])


def cbwc(observable, estimator, masks, fine_width=1.0):
    """Average fine-bin cumulants with event-count weights in each centrality class."""
    observable = np.asarray(observable, dtype=float)
    estimator = np.asarray(estimator, dtype=float)
    if observable.ndim != 1 or observable.shape != estimator.shape:
        raise ValueError('Observable and estimator must be aligned one-dimensional arrays.')
    if not np.all(np.isfinite(observable)) or not np.all(np.isfinite(estimator)):
        raise ValueError('Observable and estimator must be finite.')
    if not np.isfinite(fine_width) or fine_width <= 0:
        raise ValueError('fine_width must be positive and finite.')
    fine_bin = np.floor(estimator / fine_width).astype(np.int64)
    output = []
    for mask in masks:
        obs, fine = observable[mask], fine_bin[mask]
        if obs.size == 0:
            output.append(np.full(4, np.nan))
            continue
        _, inverse, counts = np.unique(fine, return_inverse=True, return_counts=True)
        fine_cumulants = np.vstack([cumulants(obs[inverse == i]) for i in range(counts.size)])
        output.append(np.average(fine_cumulants, axis=0, weights=counts))
    return np.vstack(output)


def compare_estimators(observable, estimators, centrality_edges=DEFAULT_CENTRALITY_EDGES,
                       fine_width=1.0):
    """Compare aligned scores; fine_width can be a scalar or a dictionary by estimator."""
    results = {}
    for name, estimator in estimators.items():
        selection = select_centrality(estimator, centrality_edges)
        width = fine_width[name] if isinstance(fine_width, dict) else fine_width
        results[name] = cbwc(observable, estimator, selection.masks, width)
    return results


def compare_estimators_common_classes(observable, estimators, class_estimator,
                                      centrality_edges=DEFAULT_CENTRALITY_EDGES,
                                      fine_width=1.0):
    """Compare cumulants for identical broad-class event memberships.

    Each estimator retains its own score for the CBWC fine bins. Use a common
    ``fine_width`` or estimator-name mapping to control that part separately.
    """
    selection = select_centrality(class_estimator, centrality_edges)
    observable = np.asarray(observable, dtype=float)
    if observable.ndim != 1 or observable.size != selection.percentiles.size:
        raise ValueError("observable and class_estimator must be aligned vectors.")
    output = {}
    for name, estimator in estimators.items():
        estimator = np.asarray(estimator, dtype=float)
        if estimator.shape != observable.shape:
            raise ValueError(f"Estimator {name!r} is not aligned with observable.")
        width = fine_width[name] if isinstance(fine_width, dict) else fine_width
        output[name] = cbwc(observable, estimator, selection.masks, width)
    return output


def plot_cumulants(results, centrality_edges=DEFAULT_CENTRALITY_EDGES):
    import matplotlib.pyplot as plt

    labels = [f'{lo:g}-{hi:g}%' for lo, hi in zip(centrality_edges[:-1], centrality_edges[1:])]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.ravel()
    for name, values in results.items():
        for i in range(4):
            axes[i].plot(labels, values[:, i], marker='o', label=name)
        ratio = np.divide(values[:, 3], values[:, 1], out=np.full(len(values), np.nan),
                          where=values[:, 1] != 0)
        axes[4].plot(labels, ratio, marker='o', label=name)
    for ax, label in zip(axes[:5], ['C1', 'C2', 'C3', 'C4', 'C4/C2']):
        ax.set(xlabel='Centrality', ylabel=label)
        ax.tick_params(axis='x', rotation=45)
    axes[5].axis('off')
    axes[5].legend(*axes[0].get_legend_handles_labels(), loc='center')
    fig.tight_layout()
    return fig, axes

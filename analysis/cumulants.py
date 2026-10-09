import numpy as np
from analysis.centrality import select_centrality, DEFAULT_CENTRALITY_EDGES

# Shared convention for every estimator study:
# descending rank with seeded random ties, population cumulants, and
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


def quantities(values):
    """Append C3/C2 and C4/C2 to an array whose last axis is C1 through C4."""
    values = np.asarray(values, dtype=float)
    if values.ndim == 0 or values.shape[-1] != 4:
        raise ValueError("The last axis must contain C1 through C4.")
    ratios = np.divide(values[..., 2:], values[..., 1, None],
                       out=np.full(values.shape[:-1] + (2,), np.nan),
                       where=values[..., 1, None] != 0)
    return np.concatenate([values, ratios], axis=-1)


def prepare_groups(observable, fine_score, masks, fine_width=1.0):
    """Precompute fine-bin moments for fast event-bootstrap CBWC replicas."""
    observable = np.asarray(observable, dtype=float)
    fine_score = np.asarray(fine_score, dtype=float)
    if observable.ndim != 1 or observable.shape != fine_score.shape:
        raise ValueError("Observable and fine score must be aligned vectors.")
    if not np.isfinite(observable).all() or not np.isfinite(fine_score).all():
        raise ValueError("Observable and fine score must be finite.")
    if fine_width <= 0 or not np.isfinite(fine_width):
        raise ValueError("fine_width must be positive and finite.")

    groups = []
    fine_bins = np.floor(fine_score / fine_width).astype(np.int64)
    for mask in masks:
        mask = np.asarray(mask)
        if mask.dtype != bool or mask.shape != observable.shape:
            raise ValueError("Each mask must be a boolean vector aligned with events.")
        index = np.flatnonzero(mask)
        if index.size == 0:
            groups.append((index, np.empty(0, dtype=np.int64), np.empty(0),
                           [np.empty(0) for _ in range(4)]))
            continue
        _, inverse = np.unique(fine_bins[index], return_inverse=True)
        counts = np.bincount(inverse)
        means = np.bincount(inverse, weights=observable[index]) / counts
        centered = observable[index] - means[inverse]
        groups.append((index, inverse, means, [centered**k for k in range(1, 5)]))
    return groups


def grouped_cbwc(groups, weights):
    """Compute CBWC cumulants from prepared groups and event multiplicities."""
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 1 or np.any(weights < 0) or not np.isfinite(weights).all():
        raise ValueError("weights must be a finite, nonnegative vector.")
    results = []
    for index, inverse, means, powers in groups:
        if index.size == 0:
            results.append(np.full(4, np.nan))
            continue
        counts = np.bincount(inverse, weights=weights[index], minlength=len(means))
        if counts.sum() == 0:
            results.append(np.full(4, np.nan))
            continue
        moments = [np.divide(np.bincount(inverse, weights=weights[index] * power,
                                         minlength=len(means)), counts,
                             out=np.zeros(len(means)), where=counts > 0)
                   for power in powers]
        m1, m2, m3, m4 = moments
        c2 = m2 - m1**2
        fine_cumulants = np.column_stack([
            means + m1,
            c2,
            m3 - 3*m1*m2 + 2*m1**3,
            m4 - 4*m1*m3 + 6*m1**2*m2 - 3*m1**4 - 3*c2**2,
        ])
        results.append(np.average(fine_cumulants, axis=0, weights=counts))
    return np.asarray(results)


QUANTITY_LABELS = ("C1", "C2", "C3", "C4", "C3/C2", "C4/C2")


def plot_cumulants(values, centrality_edges=DEFAULT_CENTRALITY_EDGES, *, errors=None,
                   names=None, colors=None, differences=False, title=None,
                   figsize=(15, 8)):
    """Plot cumulants or cumulant ratios by centrality, with optional errors.

    ``values`` has shape ``(estimator, centrality, quantity)``. If
    ``differences`` is true, the first estimator (the reference) is omitted.
    """
    import matplotlib.pyplot as plt

    labels = [f'{lo:g}-{hi:g}%' for lo, hi in zip(centrality_edges[:-1], centrality_edges[1:])]
    if isinstance(values, dict):
        names = list(values) if names is None else list(names)
        values = np.stack([values[name] for name in names])
        if values.shape[-1] == 4:
            values = quantities(values)
    values = np.asarray(values, dtype=float)
    if values.ndim != 3 or values.shape[1:] != (len(labels), 6):
        raise ValueError("values must have shape (estimator, centrality, 6 quantities).")
    names = list(names) if names is not None else [f"Estimator {i + 1}" for i in range(len(values))]
    colors = list(colors) if colors is not None else [None] * len(names)
    if len(names) != len(values) or len(colors) != len(values):
        raise ValueError("names and colors must have one entry per estimator.")
    errors = None if errors is None else np.asarray(errors, dtype=float)
    if errors is not None and errors.shape != values.shape:
        raise ValueError("errors must have the same shape as values.")

    fig, axes = plt.subplots(2, 3, figsize=figsize, sharex=True)
    axes = axes.ravel()
    for i, name in enumerate(names):
        if differences and i == 0:
            continue
        for j, ax in enumerate(axes):
            kwargs = dict(marker="o", label=name, color=colors[i])
            if errors is None:
                ax.plot(labels, values[i, :, j], **kwargs)
            else:
                ax.errorbar(labels, values[i, :, j], yerr=errors[i, :, j],
                            capsize=2, **kwargs)
    for ax, label in zip(axes, QUANTITY_LABELS):
        ax.set(xlabel="Centrality", ylabel=("Difference in " if differences else "") + label,
               title=label)
        ax.tick_params(axis='x', rotation=45)
        ax.grid(alpha=0.2)
    axes[0].legend(frameon=False)
    if differences:
        for ax in axes:
            ax.axhline(0, color="0.4", linewidth=0.8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig, axes

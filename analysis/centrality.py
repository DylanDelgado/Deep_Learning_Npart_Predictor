"""Centrality selections and response plots for event-level Npart estimators.

Centrality is defined by ranking the estimator from large to small: the events
with the largest estimator values occupy the 0--5% bin. Tied scores are
reproducibly randomized so percentile membership does not follow input row
order. The same event masks are then used to inspect true Npart in each bin.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


DEFAULT_CENTRALITY_EDGES = np.array(
    [0.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]
)
DEFAULT_TIE_SEED = 12345


def _vector(values, name):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be a non-empty, finite 1D array.")
    return values


def _edges(values):
    values = _vector(values, "centrality_edges")
    if (
        values.size < 2
        or values[0] < 0
        or values[-1] > 100
        or np.any(np.diff(values) <= 0)
    ):
        raise ValueError(
            "centrality_edges must increase and lie between 0 and 100."
        )
    return values


def centrality_percentile(estimator, tie_seed=DEFAULT_TIE_SEED):
    """Return each event's percentile, randomizing tied values reproducibly.

    Tied integer scores (especially RefMult and true Npart) cannot be split
    scientifically by input row order. A seeded tie-break gives near-exact
    percentile populations without making membership depend on file ordering.
    The tie assignment is deterministic for a fixed event ordering and seed.
    """
    estimator = _vector(estimator, "estimator")
    tie_order = np.random.default_rng(tie_seed).random(estimator.size)
    order = np.lexsort((tie_order, -estimator))
    percentile = np.empty(estimator.size, dtype=float)
    percentile[order] = 100.0 * (np.arange(estimator.size) + 0.5) / estimator.size
    return percentile


def centrality_cut_values(estimator, centrality_edges=DEFAULT_CENTRALITY_EDGES):
    """Return rank-boundary estimator values used by the stable selection.

    With ties (common for integer multiplicities), a value cut alone cannot
    reproduce exact percentile membership. The returned value is therefore a
    diagnostic boundary; ``select_centrality(...).masks`` is authoritative.
    """
    estimator = _vector(estimator, "estimator")
    edges = _edges(centrality_edges)
    order = np.argsort(-estimator, kind="stable")
    ranked = estimator[order]
    rank_percentiles = 100.0 * (np.arange(estimator.size) + 0.5) / estimator.size
    positions = np.searchsorted(rank_percentiles, edges, side="left")
    positions = np.clip(positions, 0, estimator.size - 1)
    return ranked[positions]


@dataclass(frozen=True)
class CentralitySelection:
    """Event masks and estimator cuts for one centrality definition."""

    centrality_edges: np.ndarray
    percentiles: np.ndarray
    cut_values: np.ndarray

    @property
    def labels(self):
        return tuple(
            f"{lo:g}-{hi:g}%"
            for lo, hi in zip(self.centrality_edges[:-1], self.centrality_edges[1:])
        )

    @property
    def masks(self):
        return tuple(
            (self.percentiles >= lo) & (self.percentiles < hi)
            for lo, hi in zip(self.centrality_edges[:-1], self.centrality_edges[1:])
        )

    @property
    def counts(self):
        return np.array([np.count_nonzero(mask) for mask in self.masks])

    def summarize(self, true_npart):
        """Summarize the true-Npart response in every selected bin."""
        true_npart = _vector(true_npart, "true_npart")
        if true_npart.size != self.percentiles.size:
            raise ValueError("true_npart and estimator must have equal lengths.")

        rows = []
        for label, mask in zip(self.labels, self.masks):
            values = true_npart[mask]
            rows.append(
                {
                    "centrality": label,
                    "events": values.size,
                    "mean_true_npart": np.mean(values) if values.size else np.nan,
                    "std_true_npart": np.std(values) if values.size else np.nan,
                    "median_true_npart": np.median(values) if values.size else np.nan,
                    "q16_true_npart": np.quantile(values, 0.16) if values.size else np.nan,
                    "q84_true_npart": np.quantile(values, 0.84) if values.size else np.nan,
                }
            )
        return rows


def select_centrality(estimator, centrality_edges=DEFAULT_CENTRALITY_EDGES,
                      tie_seed=DEFAULT_TIE_SEED):
    """Build a reproducible rank-based selection with randomized tie breaks."""
    estimator = _vector(estimator, "estimator")
    edges = _edges(centrality_edges)
    return CentralitySelection(
        centrality_edges=edges.copy(),
        percentiles=centrality_percentile(estimator, tie_seed=tie_seed),
        cut_values=centrality_cut_values(estimator, edges),
    )


def _get_axis(ax, figsize):
    import matplotlib.pyplot as plt

    if ax is None:
        return plt.subplots(figsize=figsize)
    return ax.figure, ax


def plot_npart_with_centrality_lines(
    estimator,
    *,
    centrality_edges=DEFAULT_CENTRALITY_EDGES,
    selection=None,
    estimator_label=r"estimated $N_{part}$",
    bins=80,
    ax=None,
    log_y=False,
    color="#4C78A8",
):
    """Plot an Npart estimator and its numerical centrality cut lines."""
    estimator = _vector(estimator, "estimator")
    selection = selection or select_centrality(estimator, centrality_edges)
    if estimator.size != selection.percentiles.size:
        raise ValueError("selection was built from a different number of events.")

    fig, ax = _get_axis(ax, (8.0, 4.8))
    ax.hist(estimator, bins=bins, histtype="stepfilled", alpha=0.35, color=color)
    ax.hist(estimator, bins=bins, histtype="step", linewidth=1.4, color=color)

    ymax = ax.get_ylim()[1]
    visible_boundaries = (
        (selection.centrality_edges > 0) & (selection.centrality_edges < 100)
    )
    for edge, cut in zip(
        selection.centrality_edges[visible_boundaries],
        selection.cut_values[visible_boundaries],
    ):
        ax.axvline(cut, color="0.25", linestyle="--", linewidth=0.9, alpha=0.8)
        ax.annotate(
            f"{edge:g}%",
            xy=(cut, ymax),
            xytext=(2, -4),
            textcoords="offset points",
            rotation=90,
            ha="left",
            va="top",
            fontsize=8,
        )

    ax.set(
        xlabel=estimator_label,
        ylabel="events",
        title="Centrality cuts from the estimator distribution",
        yscale="log" if log_y else "linear",
    )
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig, ax


def plot_npart_comparison(
    npart_from_refmult,
    npart_from_boosted_tree,
    *,
    true_npart=None,
    bins=None,
    density=False,
    ax=None,
    title=r"Held-out $N_{part}$ distributions",
):
    """Overlay RefMult and boosted-tree Npart estimates on common bins.

    ``true_npart`` is optional and, when supplied, is drawn as a thin reference
    histogram. All inputs must describe the same event sample.
    """
    refmult = _vector(npart_from_refmult, "npart_from_refmult")
    boosted = _vector(npart_from_boosted_tree, "npart_from_boosted_tree")
    if refmult.size != boosted.size:
        raise ValueError("RefMult and boosted-tree estimates must have equal lengths.")

    truth = None if true_npart is None else _vector(true_npart, "true_npart")
    if truth is not None and truth.size != refmult.size:
        raise ValueError("true_npart and the estimates must have equal lengths.")

    values = [refmult, boosted] if truth is None else [refmult, boosted, truth]
    if bins is None:
        low = np.floor(min(value.min() for value in values)) - 0.5
        high = np.ceil(max(value.max() for value in values)) + 0.5
        bins = np.arange(low, high + 1.0, 1.0)

    fig, ax = _get_axis(ax, (8.0, 4.8))
    if truth is not None:
        ax.hist(
            truth, bins=bins, density=density, histtype="step",
            color="0.25", linewidth=1.2, linestyle=":", label="True Npart",
        )
    ax.hist(
        refmult, bins=bins, density=density, histtype="step",
        color="#0072B2", linewidth=1.8, label="Npart from RefMult",
    )
    ax.hist(
        boosted, bins=bins, density=density, histtype="step",
        color="#D55E00", linewidth=1.8, label="Boosted tree",
    )
    ax.set(
        xlabel=r"estimated $N_{part}$",
        ylabel="density" if density else "events",
        title=title,
    )
    ax.legend(frameon=False)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig, ax


def plot_true_npart_distributions(
    true_npart,
    estimator=None,
    *,
    centrality_edges=DEFAULT_CENTRALITY_EDGES,
    selection=None,
    bins=None,
    density=True,
    ncols=3,
    color="#E45756",
    title=r"True $N_{part}$ in estimator-defined centrality bins",
):
    """Plot true-Npart distributions selected by an estimator's centrality.

    Pass either ``estimator`` or a previously constructed ``selection``.  A
    shared integer-width binning is used by default so panel widths can be
    compared directly.
    """
    import matplotlib.pyplot as plt

    true_npart = _vector(true_npart, "true_npart")
    if selection is None:
        if estimator is None:
            raise ValueError("Pass estimator or selection.")
        selection = select_centrality(estimator, centrality_edges)
    if true_npart.size != selection.percentiles.size:
        raise ValueError("true_npart and estimator must have equal lengths.")
    if not isinstance(ncols, (int, np.integer)) or ncols < 1:
        raise ValueError("ncols must be a positive integer.")

    if bins is None:
        low = np.floor(true_npart.min()) - 0.5
        high = np.ceil(true_npart.max()) + 0.5
        bins = np.arange(low, high + 1.0, 1.0)

    nplots = len(selection.labels)
    ncols = min(ncols, nplots)
    nrows = int(np.ceil(nplots / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(3.45 * ncols, 2.65 * nrows),
        sharex=True, sharey=True, squeeze=False,
    )
    flat_axes = axes.ravel()
    for ax, label, mask in zip(flat_axes, selection.labels, selection.masks):
        values = true_npart[mask]
        if values.size:
            ax.hist(
                values, bins=bins, density=density, histtype="stepfilled",
                alpha=0.40, color=color,
            )
            ax.hist(
                values, bins=bins, density=density, histtype="step",
                linewidth=1.2, color=color,
            )
            stats = rf"$\mu={values.mean():.1f}$, $\sigma={values.std():.1f}$"
        else:
            stats = "no events"
        ax.set_title(f"{label}  ({values.size:,} events)", fontsize=10)
        ax.text(0.97, 0.93, stats, transform=ax.transAxes, ha="right", va="top", fontsize=8)
        ax.grid(axis="x", visible=False)

    for ax in flat_axes[nplots:]:
        ax.set_visible(False)
    for ax in axes[-1, :]:
        if ax.get_visible():
            ax.set_xlabel(r"true $N_{part}$")
    for ax in axes[:, 0]:
        ax.set_ylabel("density" if density else "events")
    fig.suptitle(title, fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig, axes


def plot_npart_centrality(
    true_npart,
    estimator,
    *,
    centrality_edges=DEFAULT_CENTRALITY_EDGES,
    estimator_label=r"estimated $N_{part}$",
    bins=80,
    distribution_bins=None,
    ncols=3,
):
    """Create both centrality-cut and true-Npart response figures."""
    selection = select_centrality(estimator, centrality_edges)
    cut_figure, cut_axis = plot_npart_with_centrality_lines(
        estimator,
        selection=selection,
        estimator_label=estimator_label,
        bins=bins,
    )
    response_figure, response_axes = plot_true_npart_distributions(
        true_npart,
        selection=selection,
        bins=distribution_bins,
        ncols=ncols,
    )
    return selection, (cut_figure, cut_axis), (response_figure, response_axes)


__all__ = [
    "CentralitySelection",
    "DEFAULT_CENTRALITY_EDGES",
    "centrality_cut_values",
    "centrality_percentile",
    "plot_npart_comparison",
    "plot_npart_centrality",
    "plot_npart_with_centrality_lines",
    "plot_true_npart_distributions",
    "select_centrality",
]

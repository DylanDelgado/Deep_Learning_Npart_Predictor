"""Toy study of how volume-fluctuation cumulants feed into proton cumulants.

The model is intentionally simple and follows the same logic as the earlier Gaussian
smear study:

  - the event volume V fluctuates with polynomial coefficients v2, v3, v4,
  - conditional on V, the accepted proton count is sampled as a Poisson variable,
  - the measured cumulants of the proton distribution are compared to the inferred
    volume-fluctuation-corrected values from the standard compound-cumulant system.

The script is designed to be read as a small analysis module and can also be run
as a script to print a scenario table and produce a diagnostic plot.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class Scenario:
    label: str
    v2: float
    v3: float
    v4: float


def cumulants(values: np.ndarray, order: int = 4) -> np.ndarray:
    """Return the first ``order`` central cumulants in the convention used here.

    For a set of values x, the returned array is
        [mean(x), K2(x), K3(x), K4(x)]
    where K4 is the excess cumulant (fourth central moment minus 3*K2^2).
    """
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return np.full(order, np.nan, dtype=float)
    mean = values.mean()
    centered = values - mean
    c2 = np.mean(centered**2)
    c3 = np.mean(centered**3)
    c4 = np.mean(centered**4) - 3.0 * c2**2
    return np.array([mean, c2, c3, c4], dtype=float)[:order]


def reduced_cumulants(values: np.ndarray) -> np.ndarray:
    """Reduced cumulants defined as K_n / <V> for n >= 1."""
    raw = cumulants(values, order=4)
    mean_value = raw[0]
    if not np.isfinite(mean_value) or mean_value <= 0:
        return np.full(4, np.nan, dtype=float)
    return np.array([1.0, raw[1] / mean_value, raw[2] / mean_value, raw[3] / mean_value], dtype=float)


def generate_volume_fluctuations(
    mean_volume: float,
    v2: float,
    v3: float,
    v4: float,
    size: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Create a positive toy volume distribution from polynomial coefficients.

    The model is built from a Gaussian seed and a small set of Hermite-polynomial
    perturbations. This is not exact to arbitrary target cumulants, but it is a
    change in one coefficient generally changes several actual cumulants. Clipping
    also changes the moments; always inspect the measured volume_reduced values.
    """
    rng = np.random.default_rng() if rng is None else rng
    z = rng.standard_normal(size)

    # Use a Normal reference and a controlled polynomial distortion. The coefficients
    # below are chosen to make the variance, skewness, and kurtosis of the
    # fluctuations grow roughly with v2, v3, and v4 while preserving positivity for
    # the moderate parameter values used in the study.
    fluctuation = (
        np.sqrt(max(v2, 0.0)) * z
        + 0.5 * v3 * (z**2 - 1.0)
        + (v4 / 6.0) * (z**3 - 3.0 * z)
    )
    volume = mean_volume * (1.0 + fluctuation)
    volume = np.clip(volume, 1e-6, None)
    return volume


def volume_fluctuation_corrected_cumulants(observable: np.ndarray, volume: np.ndarray) -> np.ndarray:
    """Invert the reduced compound cumulant equations for the first four moments."""
    measured = cumulants(observable, order=4)
    volume_cumulants = cumulants(volume, order=4)
    mean_volume = volume_cumulants[0]
    if not np.isfinite(mean_volume) or mean_volume <= 0:
        return np.full(4, np.nan, dtype=float)

    measured_reduced = measured / mean_volume
    volume_reduced = volume_cumulants / mean_volume

    corrected = np.empty(4, dtype=float)
    corrected[0] = measured_reduced[0]
    corrected[1] = measured_reduced[1] - corrected[0] ** 2 * volume_reduced[1]
    corrected[2] = (
        measured_reduced[2]
        - 3.0 * corrected[1] * corrected[0] * volume_reduced[1]
        - corrected[0] ** 3 * volume_reduced[2]
    )
    corrected[3] = (
        measured_reduced[3]
        - (4.0 * corrected[2] * corrected[0] + 3.0 * corrected[1] ** 2) * volume_reduced[1]
        - 6.0 * corrected[1] * corrected[0] ** 2 * volume_reduced[2]
        - corrected[0] ** 4 * volume_reduced[3]
    )
    return mean_volume * corrected


def simulate_proton_distribution(
    mean_volume: float = 100.0,
    v2: float = 0.05,
    v3: float = 0.0,
    v4: float = 0.0,
    mean_protons_per_volume: float = 0.08,
    size: int = 200000,
    seed: int = 1234,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate volume and proton counts and return the relevant cumulant arrays."""
    rng = np.random.default_rng(seed)
    volume = generate_volume_fluctuations(mean_volume, v2, v3, v4, size=size, rng=rng)
    proton_mean = mean_protons_per_volume * volume
    protons = rng.poisson(proton_mean)

    observed = cumulants(protons, order=4)
    corrected = volume_fluctuation_corrected_cumulants(protons, volume)
    volume_cumulants = cumulants(volume, order=4)
    volume_reduced = reduced_cumulants(volume)
    return volume, protons, observed, corrected, volume_reduced


def scenario_table() -> list[dict[str, float | str]]:
    scenarios = [
        Scenario("baseline", 0.00, 0.00, 0.00),
        Scenario("linear perturbation", 0.12, 0.00, 0.00),
        Scenario("quadratic perturbation", 0.00, 0.18, 0.00),
        Scenario("cubic perturbation", 0.00, 0.00, 0.22),
        Scenario("mixed", 0.10, 0.15, 0.18),
    ]

    rows: list[dict[str, float | str]] = []
    for scenario in scenarios:
        volume, protons, observed, corrected, volume_reduced = simulate_proton_distribution(
            mean_volume=100.0,
            v2=scenario.v2,
            v3=scenario.v3,
            v4=scenario.v4,
            mean_protons_per_volume=0.08,
            size=200000,
            seed=2026,  # common random seed across the exploratory scenarios
        )
        rows.append(
            {
                "label": scenario.label,
                "v2": volume_reduced[1],
                "v3": volume_reduced[2],
                "v4": volume_reduced[3],
                "C2": observed[1],
                "C3": observed[2],
                "C4": observed[3],
                "corrected_C2": corrected[1],
                "corrected_C3": corrected[2],
                "corrected_C4": corrected[3],
            }
        )
    return rows


def plot_scenario_summary(rows: Iterable[dict[str, float | str]]) -> None:
    labels = []
    observed_c2 = []
    observed_c3 = []
    observed_c4 = []
    corrected_c2 = []
    corrected_c3 = []
    corrected_c4 = []

    for row in rows:
        labels.append(str(row["label"]))
        observed_c2.append(float(row["C2"]))
        observed_c3.append(float(row["C3"]))
        observed_c4.append(float(row["C4"]))
        corrected_c2.append(float(row["corrected_C2"]))
        corrected_c3.append(float(row["corrected_C3"]))
        corrected_c4.append(float(row["corrected_C4"]))

    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, values, corrected_values, title in zip(
        axes,
        [observed_c2, observed_c3, observed_c4],
        [corrected_c2, corrected_c3, corrected_c4],
        [r"$C_2$", r"$C_3$", r"$C_4$"],
    ):
        ax.bar(x - 0.19, values, width=0.35, color="#4C78A8", alpha=0.8, label="observed")
        ax.bar(x + 0.19, corrected_values, width=0.35, color="#E45756",
               alpha=0.8, label="volume-corrected (toy assumption)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.2)

    axes[0].legend(frameon=False)
    fig.suptitle("Proton cumulants under polynomial volume perturbations", y=1.02)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    rows = scenario_table()
    for row in rows:
        print(
            f"{row['label']:<16s} "
            f"v2={float(row['v2']):.3f}  v3={float(row['v3']):.3f}  v4={float(row['v4']):.3f}  "
            f"C2={float(row['C2']):.4f}  C3={float(row['C3']):.4f}  C4={float(row['C4']):.4f}  "
            f"corrC2={float(row['corrected_C2']):.4f}  corrC3={float(row['corrected_C3']):.4f}  corrC4={float(row['corrected_C4']):.4f}"
        )
    plot_scenario_summary(rows)

"""Empirical volume reweighting: retain the observed proton distribution at each V.

Targets are [standard deviation, skewness, excess kurtosis]; the mean is fixed.
Distributions minimize KL(q || observed volume probabilities) under four moment
constraints. These plug-in cumulants describe weighted empirical distributions;
they are not finite-sample unbiased estimates or uncertainty intervals.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import qmc


def _vector(values, name):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not x.size or not np.all(np.isfinite(x)):
        raise ValueError(f"{name} must be a nonempty finite one-dimensional array")
    return x


def cumulants(values, weights=None):
    """Return weighted empirical [mean, K2, K3, K4], with K4 = mu4 - 3*mu2**2."""
    x = _vector(values, "values")
    w = np.ones(x.size) if weights is None else _vector(weights, "weights")
    if w.shape != x.shape or np.any(w < 0) or not 0 < w.sum() < np.inf:
        raise ValueError("weights must match values, be nonnegative, and have positive finite sum")
    w = w / w.sum()
    mean = np.dot(w, x)
    z = x - mean
    m2 = np.dot(w, z**2)
    return np.array([mean, m2, np.dot(w, z**3), np.dot(w, z**4) - 3 * m2**2])


def _shape(k):
    if k[1] <= 0:
        return np.array([0.0, np.nan, np.nan])
    return np.array([np.sqrt(k[1]), k[2] / k[1]**1.5, k[3] / k[1]**2])


def _reference(volume):
    v = _vector(volume, "volume")
    if np.any(v < 0) or np.any(v != np.rint(v)):
        raise ValueError("volume must contain nonnegative integer Npart values")
    support, inverse, counts = np.unique(v, return_inverse=True, return_counts=True)
    if support.size < 5:
        raise ValueError("At least five populated Npart values are needed to vary four moments")
    p = counts / counts.sum()
    k = cumulants(support, p)
    z = (support - k[0]) / np.sqrt(k[1])
    raw = np.column_stack([z**j for j in range(1, 5)])
    raw_mean = p @ raw
    centered = raw - raw_mean
    # Whiten the four constraints to make the baseline dual Hessian the identity.
    chol = np.linalg.cholesky(centered.T @ (p[:, None] * centered))
    features = np.linalg.solve(chol, centered.T).T
    return dict(support=support, inverse=inverse, counts=counts, p=p, n=v.size,
                cumulants=k, raw=raw, raw_mean=raw_mean, chol=chol, features=features)


def _fit(ref, target_shape, mean):
    target_shape = np.asarray(target_shape, dtype=float)
    if target_shape.shape != (3,) or not np.all(np.isfinite(target_shape)):
        raise ValueError("target_shape must be finite [std, skewness, excess_kurtosis]")
    std, skew, excess = target_shape
    if std <= 0 or not np.isfinite(mean):
        raise ValueError("Target standard deviation must be positive and mean finite")
    delta = (mean - ref["cumulants"][0]) / np.sqrt(ref["cumulants"][1])
    scale = std / np.sqrt(ref["cumulants"][1])
    target_raw = np.array([
        delta,
        delta**2 + scale**2,
        delta**3 + 3 * delta * scale**2 + skew * scale**3,
        delta**4 + 6 * delta**2 * scale**2 + 4 * delta * skew * scale**3
        + (excess + 3) * scale**4,
    ])
    target = np.linalg.solve(ref["chol"], target_raw - ref["raw_mean"])
    features, p = ref["features"], ref["p"]
    logp = np.log(p)

    def objective(lam):
        logits = logp + features @ lam
        norm = logsumexp(logits)
        q = np.exp(logits - norm)
        return norm - lam @ target, q @ features - target

    def hessian(lam):
        logits = logp + features @ lam
        q = np.exp(logits - logsumexp(logits))
        centered = features - q @ features
        return centered.T @ (q[:, None] * centered)

    impossible = (excess < skew**2 - 2 or mean <= ref["support"][0]
                  or mean >= ref["support"][-1])
    if impossible:
        q, message = p.copy(), "Target violates a necessary moment/support bound"
    elif np.max(np.abs(target)) < 1e-12:
        q, message = p.copy(), "Baseline distribution"
    else:
        fit = minimize(objective, np.zeros(4), jac=True, hess=hessian,
                       method="trust-exact", options={"gtol": 1e-10, "maxiter": 300})
        logits = logp + features @ fit.x
        q = np.exp(logits - logsumexp(logits))
        message = str(fit.message)
    error = np.max(np.abs(q @ ref["raw"] - target_raw) / np.maximum(1, np.abs(target_raw)))
    k = cumulants(ref["support"], q)
    achieved_shape = _shape(k)
    # Tiny variances can hide large skew/kurtosis errors in absolute raw moments.
    shape_scale = np.array([std, max(1, abs(skew)), max(1, abs(excess))])
    shape_error = np.max(np.abs(achieved_shape - target_shape) / shape_scale)
    fit_ok = bool(not impossible and np.isfinite(error) and error < 1e-7
                  and np.isfinite(shape_error) and shape_error < 1e-6)
    volume_weights = q / p
    ess_fraction = 1 / np.dot(p, volume_weights**2)
    return dict(fit_ok=fit_ok, message=message, target_mean=float(mean),
                target_shape=target_shape.copy(), achieved_shape=achieved_shape,
                volume_cumulants=k, support=ref["support"], baseline_probability=p,
                probability=q, volume_weights=volume_weights, ess=ref["n"] * ess_fraction,
                ess_fraction=float(ess_fraction), max_moment_error=float(error))


def fit_volume_weights(volume, target_shape, mean=None):
    """Fit positive volume weights on observed support without changing events at fixed V.

    Returns target/achieved shapes, volume_cumulants, support, baseline_probability,
    probability, volume_weights=q/p0, event_weights (mean one), fit_ok, message,
    max_moment_error and effective sample size (ess, ess_fraction). Check fit_ok:
    failed fits retain diagnostics but their weights must not be used as a match.
    """
    ref = _reference(volume)
    result = _fit(ref, target_shape, ref["cumulants"][0] if mean is None else mean)
    result["event_weights"] = result["volume_weights"][ref["inverse"]]
    return result


def scan_volume_response(volume, protons, n_design=48, seed=2026, min_ess_fraction=0.5):
    """Baseline + six axis points + LHS around baseline at fixed mean Npart.

    Half widths: std +/-10%, skewness +/-0.15, excess kurtosis +/-0.30.
    Results add label, kind, accepted, proton_cumulants; failed/low-ESS targets
    have NaN proton cumulants. Event weights are omitted to save memory; recover
    them as volume_weights[searchsorted(support, volume)]. No CBWC is applied.
    """
    if not isinstance(n_design, (int, np.integer)) or isinstance(n_design, bool) or n_design < 0:
        raise ValueError("n_design must be a nonnegative integer")
    if not np.isfinite(min_ess_fraction) or not 0 < min_ess_fraction <= 1:
        raise ValueError("min_ess_fraction must be in (0, 1]")
    ref = _reference(volume)
    protons = _vector(protons, "protons")
    if protons.size != ref["n"]:
        raise ValueError("volume and protons must have one entry each for the same events")
    # Cache empirical conditional moments: every event at a given Npart has the
    # same weight. Center on the baseline proton mean for numerical stability.
    origin = protons.mean()
    centered = protons - origin
    conditional = np.column_stack([
        np.bincount(ref["inverse"], weights=centered**j, minlength=ref["support"].size)
        / ref["counts"] for j in range(1, 5)
    ])
    baseline_shape = _shape(ref["cumulants"])
    widths = np.array([0.10 * baseline_shape[0], 0.15, 0.30])
    design = [("baseline", "baseline", baseline_shape)]
    for i, name in enumerate(["std", "skewness", "excess_kurtosis"]):
        for sign, suffix in [(-1, "minus"), (1, "plus")]:
            target = baseline_shape.copy()
            target[i] += sign * widths[i]
            design.append((f"{name}_{suffix}", "axis", target))
    if n_design:
        lhs = qmc.LatinHypercube(d=3, seed=seed).random(n_design)
        for i, target in enumerate(baseline_shape + (2 * lhs - 1) * widths):
            design.append((f"lhs_{i:03d}", "lhs", target))
    results = []
    for label, kind, target in design:
        result = _fit(ref, target, ref["cumulants"][0])
        accepted = result["fit_ok"] and result["ess_fraction"] >= min_ess_fraction - 1e-12
        proton_k = np.full(4, np.nan)
        if accepted:
            r1, r2, r3, r4 = result["probability"] @ conditional
            variance = r2 - r1**2
            proton_k = np.array([origin + r1, variance,
                                 r3 - 3 * r1 * r2 + 2 * r1**3,
                                 r4 - 4 * r1 * r3 + 6 * r1**2 * r2 - 3 * r1**4
                                 - 3 * variance**2])
        elif result["fit_ok"]:
            result["message"] = "Moment fit succeeded but effective sample size is too low"
        result.update(label=label, kind=kind, accepted=bool(accepted), proton_cumulants=proton_k)
        results.append(result)
    return dict(baseline=results[0], results=results, design_half_width=widths,
                seed=seed, n_events=ref["n"], min_ess_fraction=min_ess_fraction)

import numpy as np


def cbwc_errors(residual, fine_score, masks, weights=None):
    """Event-weight fine-bin absolute/squared errors, then take sqrt for RMSE.

    For these additive losses this equals the broad-class MAE and RMSE exactly.
    CBWC does not provide an additional correction to an average absolute error.
    """
    residual = np.asarray(residual, dtype=float)
    fine_score = np.asarray(fine_score, dtype=float)
    if residual.ndim != 1 or residual.shape != fine_score.shape:
        raise ValueError('Residuals and scores must be aligned vectors.')
    if weights is None:
        weights = np.ones(residual.size)
    weights = np.asarray(weights, dtype=float)
    if weights.shape != residual.shape or np.any(weights < 0):
        raise ValueError('Weights must be aligned and nonnegative.')
    if not all(np.isfinite(x).all() for x in [residual, fine_score, weights]):
        raise ValueError('Inputs must be finite.')
    output = []
    for mask in masks:
        _, inverse = np.unique(np.floor(fine_score[mask]), return_inverse=True)
        count = np.bincount(inverse, weights=weights[mask])
        if count.sum() == 0:
            output.append([np.nan, np.nan, np.nan])
            continue
        values = []
        for loss in [abs(residual[mask]), residual[mask]**2, residual[mask]]:
            total = np.bincount(inverse, weights=weights[mask]*loss)
            means = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
            values.append(np.average(means, weights=count))
        values[1] = np.sqrt(values[1])
        output.append(values)
    return np.array(output)

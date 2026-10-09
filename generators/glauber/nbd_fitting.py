import pathlib as path
import numpy as np
from scipy.optimize import minimize
from scipy.stats import nbinom


def load_glauber_events(output_dir):
    files = sorted(path.Path(output_dir).glob("worker_*.npz"))

    npart = []
    ncoll = []
    b = []

    for file in files:
        with np.load(file) as data:
            npart.append(data["Npart"])
            ncoll.append(data["Ncoll"])
            b.append(data["b"])

    return np.concatenate(npart), np.concatenate(ncoll), np.concatenate(b)


def generate_nbd_multiplicity(npart, ncoll, alpha, mu, k, seed=12345):
    nsource = (1 - alpha) * npart / 2 + alpha * ncoll
    shape = k * nsource
    probability = k / (k + mu)

    rng = np.random.default_rng(seed)
    return rng.negative_binomial(shape, probability)


def fit_nbd(refmult3, npart, ncoll):
    """Fit a deterministic mixture of NBD source distributions, including overflow.

    A histogram of random draws gives a discontinuous loss: finite-difference
    optimizers can stop at the initial guess. Expected probabilities are smooth.
    """
    refmult3 = np.asarray(refmult3)
    npart, ncoll = np.asarray(npart), np.asarray(ncoll)
    if (refmult3.ndim != 1 or not refmult3.size or
            not np.isfinite(refmult3).all() or np.any(refmult3 < 0) or
            np.any(refmult3 != np.floor(refmult3))):
        raise ValueError('refmult3 must contain nonnegative integer counts.')
    if (npart.ndim != 1 or npart.shape != ncoll.shape or not npart.size or
            not np.isfinite(npart).all() or not np.isfinite(ncoll).all() or
            np.any(npart <= 0) or np.any(ncoll <= 0)):
        raise ValueError('Geometry must contain aligned inelastic Npart/Ncoll values.')
    geometry, counts = np.unique(np.column_stack([npart, ncoll]), axis=0, return_counts=True)
    weights = counts / counts.sum()
    support = np.arange(int(refmult3.max()) + 1)
    data = np.r_[np.bincount(refmult3.astype(int), minlength=len(support)) / len(refmult3), 0.0]

    def loss(x):
        alpha, mu, k = x

        shape = k * ((1-alpha) * geometry[:, 0] / 2 + alpha * geometry[:, 1])
        probability = k / (k + mu)
        model = np.zeros(len(support) + 1)
        for start in range(0, len(shape), 256):
            shapes = shape[start:start+256]
            w = weights[start:start+256]
            model[:-1] += w @ nbinom.pmf(support[None, :], shapes[:, None], probability)
            model[-1] += np.dot(w, nbinom.sf(support[-1], shapes, probability))
        return np.sum((data - model) ** 2)

    return minimize(
        loss,
        [0.1, 1.5, 1.0],
        bounds=[(0, 1), (0.05, 10), (0.05, 20)],
    )

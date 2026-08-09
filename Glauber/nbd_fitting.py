import pathlib as path
import numpy as np
from scipy.optimize import minimize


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
    bins = np.arange(refmult3.max() + 2)
    data, _ = np.histogram(refmult3, bins=bins, density=True)

    def loss(x):
        alpha, mu, k = x

        sim = generate_nbd_multiplicity(
            npart, ncoll, alpha, mu, k, seed=123
        )

        model, _ = np.histogram(sim, bins=bins, density=True)

        return np.sum((data - model) ** 2)

    return minimize(
        loss,
        [0.1, 1.5, 1.0],
        bounds=[(0, 1), (0.05, 10), (0.05, 20)],
    )
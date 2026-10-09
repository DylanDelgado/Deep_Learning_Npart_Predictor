import numpy as np


def predict(refmult):
    """Use the accepted reference multiplicity directly as the centrality score."""
    return np.asarray(refmult).copy()

from sklearn.ensemble import HistGradientBoostingRegressor


def train(features, npart, max_iter=300, max_leaf_nodes=15, seed=12345):
    """Fit a boosted decision tree to event-level Npart."""
    model = HistGradientBoostingRegressor(
        max_iter=max_iter, max_leaf_nodes=max_leaf_nodes, random_state=seed,
    )
    model.fit(features, npart)
    return model


def predict(model, features):
    return model.predict(features)

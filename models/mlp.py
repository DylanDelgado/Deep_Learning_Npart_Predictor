from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def train(features, npart, hidden_layers=(64, 32), max_iter=300, seed=12345):
    """Fit the scaler and MLP on training events only."""
    model = make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=hidden_layers, max_iter=max_iter,
                     early_stopping=True, random_state=seed),
    )
    model.fit(features, npart)
    return model


def predict(model, features):
    return model.predict(features)

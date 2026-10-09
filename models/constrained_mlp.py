import numpy as np
import torch
from torch import nn
from models.distribution import soft_cdf


class Network(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(n_features, 64), nn.ReLU(),
                                    nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, values):
        return self.layers(values).squeeze(-1)


def train(features, npart, histogram_weight=0.2, epochs=60, batch_size=2048, seed=12345,
          verbose=False):
    """Train with MSE plus a differentiable soft-histogram distribution penalty."""
    torch.manual_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    x = np.asarray(features, dtype=np.float32)
    raw_y = np.asarray(npart, dtype=np.float32)
    target_mean = raw_y.mean()
    target_scale = raw_y.std()
    if target_scale == 0: target_scale = 1
    y = (raw_y - target_mean) / target_scale
    mean, scale = x.mean(0), x.std(0)
    scale[scale == 0] = 1
    x = (x - mean) / scale
    model = Network(x.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    target = torch.tensor(y, device=device)
    generator = torch.Generator().manual_seed(seed)
    centers = torch.linspace(-4, 4, 161, dtype=torch.float32, device=device)
    target_cdf = soft_cdf(target, centers, chunk_size=8192) if histogram_weight else None
    model.training_history = []
    for epoch in range(epochs):
        mse_total = 0.0
        order = torch.randperm(len(x), generator=generator)
        for start in range(0, len(x), batch_size):
            index = order[start:start + batch_size]
            prediction = model(torch.tensor(x[index], device=device))
            mse = torch.mean((prediction - target[index]) ** 2)
            loss = mse
            if histogram_weight:
                # The prediction minibatch estimates the predicted global CDF;
                # compare it with one fixed CDF from all training targets.
                predicted_cdf = soft_cdf(prediction, centers)
                histogram_penalty = torch.mean((predicted_cdf - target_cdf) ** 2)
                loss = mse + histogram_weight * histogram_penalty * 20
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            mse_total += float(mse.detach()) * len(index)
        training_mse = mse_total / len(x)
        model.training_history.append(dict(epoch=epoch+1, batch_averaged_mse=training_mse))
        if verbose and ((epoch+1) % 10 == 0 or epoch == 0):
            print(f'MLP epoch {epoch+1}/{epochs}: normalized training MSE={training_mse:.5f}', flush=True)
    model.register_buffer('input_mean', torch.tensor(mean, dtype=torch.float32))
    model.register_buffer('input_scale', torch.tensor(scale, dtype=torch.float32))
    model.register_buffer('target_mean', torch.tensor(target_mean, dtype=torch.float32))
    model.register_buffer('target_scale', torch.tensor(target_scale, dtype=torch.float32))
    return model


def predict(model, features):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    x = torch.tensor((np.asarray(features, dtype=np.float32) - model.input_mean.cpu().numpy()) /
                     model.input_scale.cpu().numpy(), device=device)
    model.eval()
    with torch.no_grad():
        return (model(x) * model.target_scale + model.target_mean).cpu().numpy()

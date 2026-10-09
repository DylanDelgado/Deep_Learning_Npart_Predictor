import numpy as np
import torch
from torch import nn


class Network(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(n_features, 64), nn.ReLU(),
                                    nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, values):
        return self.layers(values).squeeze(-1)


def train(features, npart, histogram_weight=0.2, epochs=60, batch_size=2048, seed=12345):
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
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=generator)
        for start in range(0, len(x), batch_size):
            index = order[start:start + batch_size]
            prediction = model(torch.tensor(x[index], device=device))
            mse = torch.mean((prediction - target[index]) ** 2)
            # Soft histogram moments over each batch approximate the global shape.
            predicted_cdf = torch.sigmoid((centers[None, :] - prediction[:, None]) / 0.08).mean(0)
            target_cdf = torch.sigmoid((centers[None, :] - target[index, None]) / 0.08).mean(0)
            histogram_penalty = torch.mean((predicted_cdf - target_cdf) ** 2)
            loss = mse + histogram_weight * histogram_penalty * 20
            optimizer.zero_grad(); loss.backward(); optimizer.step()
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

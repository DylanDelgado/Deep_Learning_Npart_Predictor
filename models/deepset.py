import numpy as np
import torch
from torch import nn
from models.distribution import soft_cdf


class DeepSet(nn.Module):
    def __init__(self, n_features, width=64):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(n_features, width), nn.ReLU(),
                                 nn.Linear(width, width), nn.ReLU())
        self.rho = nn.Sequential(nn.Linear(width + 1, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, particles, mask, event_count):
        embeddings = self.phi(particles)
        embeddings = embeddings * mask[..., None]
        pooled = embeddings.sum(1) / mask.sum(1).clamp_min(1)[:, None].sqrt()
        return self.rho(torch.cat([pooled, event_count[:, None]], dim=1)).squeeze(-1)


def train(events, targets, event_counts=None, histogram_weight=0.0, epochs=30,
          batch_size=2048, seed=12345, verbose=False):
    """Train on a list of variable-length particle arrays.

    ``events`` contains accepted pion/kaon features only. The optional penalty
    compares representative random minibatches with the full training soft CDF.
    """
    torch.manual_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    features = np.concatenate(events)
    mean, scale = features.mean(0), features.std(0)
    scale[scale == 0] = 1
    normalized = [(event - mean) / scale for event in events]
    model = DeepSet(features.shape[1]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    rng = np.random.default_rng(seed)
    centers = torch.linspace(-4, 4, 161, dtype=torch.float32, device=device)
    target_values = np.asarray(targets, dtype=np.float32)
    target_mean, target_scale = target_values.mean(), target_values.std()
    if target_scale == 0: target_scale = 1
    target_values = (target_values-target_mean)/target_scale
    global_target = torch.tensor(target_values, dtype=torch.float32, device=device)
    target_cdf = soft_cdf(global_target, centers, chunk_size=8192) if histogram_weight else None
    event_counts = np.asarray([len(event) for event in events] if event_counts is None else event_counts,
                              dtype=np.float32)
    count_mean, count_scale = event_counts.mean(), event_counts.std()
    if count_scale == 0: count_scale = 1
    event_counts = (event_counts - count_mean) / count_scale
    model.training_history = []
    for epoch in range(epochs):
        mse_total = 0.0
        # Every batch must represent the full event population for a global CDF
        # penalty. Multiplicity-sorted batches instead constrain narrow classes
        # toward the global distribution and conflict with the regression loss.
        order = rng.permutation(len(events))
        batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
        rng.shuffle(batches)
        for indices in batches:
            longest = max(len(normalized[i]) for i in indices)
            values = np.zeros((len(indices), longest, features.shape[1]), dtype=np.float32)
            mask = np.zeros((len(indices), longest), dtype=np.float32)
            for row, index in enumerate(indices):
                values[row, :len(normalized[index])] = normalized[index]
                mask[row, :len(normalized[index])] = 1
            x = torch.tensor(values, device=device); m = torch.tensor(mask, device=device)
            y = torch.tensor(target_values[indices], dtype=torch.float32, device=device)
            count = torch.tensor(event_counts[indices], device=device)
            prediction = model(x, m, count)
            mse = torch.mean((prediction - y) ** 2)
            loss = mse
            if histogram_weight:
                # Each prediction batch is compared with the fixed full-training
                # target CDF, not the target distribution in that same batch.
                predicted_cdf = soft_cdf(prediction, centers)
                loss = mse + histogram_weight * torch.mean((predicted_cdf-target_cdf)**2) * 20
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            mse_total += float(mse.detach()) * len(indices)
        training_mse = mse_total / len(events)
        model.training_history.append(dict(epoch=epoch+1, batch_averaged_mse=training_mse))
        if verbose:
            print(f'DeepSets epoch {epoch+1}/{epochs}: normalized training MSE={training_mse:.5f}', flush=True)
    model.register_buffer('input_mean', torch.tensor(mean, dtype=torch.float32))
    model.register_buffer('input_scale', torch.tensor(scale, dtype=torch.float32))
    model.register_buffer('count_mean', torch.tensor(count_mean, dtype=torch.float32))
    model.register_buffer('count_scale', torch.tensor(count_scale, dtype=torch.float32))
    model.register_buffer('target_mean', torch.tensor(target_mean, dtype=torch.float32))
    model.register_buffer('target_scale', torch.tensor(target_scale, dtype=torch.float32))
    return model


def predict(model, events, event_counts=None, batch_size=2048):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()
    output = []
    for start in range(0, len(events), batch_size):
        subset = events[start:start+batch_size]
        longest = max(len(event) for event in subset)
        values = np.zeros((len(subset), longest, len(model.input_mean)), dtype=np.float32)
        mask = np.zeros((len(subset), longest), dtype=np.float32)
        for row,event in enumerate(subset):
            normalized = (event-model.input_mean.cpu().numpy())/model.input_scale.cpu().numpy()
            values[row,:len(event)] = normalized; mask[row,:len(event)] = 1
        raw_count = np.asarray([len(event) for event in subset] if event_counts is None else
                               event_counts[start:start+len(subset)], dtype=np.float32)
        count = (torch.tensor(raw_count,device=device) - model.count_mean) / model.count_scale
        with torch.no_grad(): output.extend(model(torch.tensor(values,device=device),torch.tensor(mask,device=device),count).cpu().numpy())
    return np.asarray(output)*model.target_scale.cpu().numpy()+model.target_mean.cpu().numpy()

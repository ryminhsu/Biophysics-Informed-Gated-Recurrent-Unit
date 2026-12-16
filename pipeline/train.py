"""Training loop and evaluation."""
import copy
import random

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, TensorDataset

from biogru.loss import biophysics_loss
from biogru.models import BioGRU

from .data import minmax_inverse


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _epoch(model, loader, paddocks, alpha, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for X, y, bp in loader:
            y_pred, latent = model(X, bp[:, 0, -1].long())
            if isinstance(model, BioGRU):
                loss, _ = biophysics_loss(y_pred, y, X, bp, latent, paddocks, alpha)
            else:
                loss = nn.MSELoss()(y_pred, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += loss.item()
    return total / len(loader)


def fit(model, train_data, val_data, paddocks, epochs, batch_size, eta, eta_bio=0.0, alpha=0.0):
    """Train for a fixed number of epochs and restore the weights with the lowest validation loss.

    Bio-GRU uses two learning rates: eta for the network and eta_bio for the look-up table.
    Batches are not shuffled.
    """
    if isinstance(model, BioGRU):
        network = [p for n, p in model.named_parameters() if not n.startswith('lookup.')]
        optimizer = torch.optim.AdamW([
            {'params': network, 'lr': eta, 'weight_decay': 0.0},
            {'params': list(model.lookup.parameters()), 'lr': eta_bio, 'weight_decay': 0.0},
        ])
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=eta, weight_decay=0.0)

    train_loader = DataLoader(TensorDataset(*train_data), batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(TensorDataset(*val_data), batch_size=batch_size, shuffle=False)

    best_loss, best_weights = float('inf'), None
    for _ in range(epochs):
        _epoch(model, train_loader, paddocks, alpha, optimizer)
        val_loss = _epoch(model, val_loader, paddocks, alpha)
        if val_loss < best_loss:
            best_loss, best_weights = val_loss, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_weights)
    return model


def smape(y_true, y_pred):
    return 100 * np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred)))


def predict(model, X, label_range, paddock_ids=None):
    """Forecasts in kg DM/ha for a torch model or a scikit-learn style regressor."""
    if isinstance(model, nn.Module):
        model.eval()
        with torch.no_grad():
            y = model(X, paddock_ids)[0].cpu().numpy()
    else:
        y = model.predict(np.asarray(X))
    return minmax_inverse(np.asarray(y).reshape(-1, 1), *label_range)


def metrics(y_true, y_pred):
    return (r2_score(y_true, y_pred), np.sqrt(mean_squared_error(y_true, y_pred)),
            mean_absolute_error(y_true, y_pred), smape(y_true, y_pred))


def evaluate(model, X, y, label_range, paddock_ids=None):
    """R2, RMSE, MAE and SMAPE on the original scale."""
    y_pred = predict(model, X, label_range, paddock_ids)
    y_true = minmax_inverse(np.asarray(y).reshape(-1, 1), *label_range)
    return metrics(y_true, y_pred)

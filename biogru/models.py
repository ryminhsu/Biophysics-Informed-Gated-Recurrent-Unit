"""Bio-GRU and the plain GRU it is built on."""
import numpy as np
import torch
import torch.nn as nn

# Bounds of the look-up table parameters, named by the subscript of theta in the paper (K is theta_K, ...).
# A value is stored as u and decoded as lo + (hi - lo) * sigmoid(u).
BOUNDS = {
    'RUEmax': (1.0, 3.5),
    'alpha_PAR': (0.035, 0.055),
    'T0': (2.0, 5.0),
    'T1': (8.0, 15.0),
    'T2': (18.0, 28.0),
    'SLA': (0.019, 0.033),
    'K': (0.001, 0.004),
    'gamma': (0.2, 0.6),
    'percentLAM': (0.58, 0.78),   # theta_%LAM
    'ST1': (600.0, 1000.0),
    'ST2': (1200.0, 1850.0),
    'maxSEA': (1.0, 1.5),         # minSEA = 2 - maxSEA
    'NI': (0.35, 1.2),
    'AGE': (1.0, 3.0),
    'W': (0.0, 1.0),
    'beta': (0.5, 1.5),           # growth modifier
}

DEFAULT_INIT = {
    'RUEmax': 3.0, 'alpha_PAR': 0.045, 'T0': 4.0, 'T1': 10.0, 'T2': 20.0,
    'SLA': 0.025, 'K': 0.002, 'gamma': 0.4, 'percentLAM': 0.68,
    'ST1': 700.0, 'ST2': 1350.0, 'maxSEA': 1.3, 'NI': 0.85,
    'AGE': 2.0, 'W': 0.8, 'beta': 1.5,
}


def to_latent(value, lo, hi):
    p = (value - lo) / (hi - lo)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


class GRU(nn.Module):
    def __init__(self, input_size, hidden_size=24, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers=2, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x, paddock_ids=None):
        out, _ = self.gru(x)
        return self.fc(self.dropout(out[:, -1, :])), None


class BioGRU(nn.Module):
    """Two-layer GRU plus a look-up table of paddock-specific biophysical parameters.

    init: one starting value per parameter, shared by all paddocks.
    paddock_init: optional per-paddock arrays (Bio-GRU-C: Modvege calibration); they take precedence over init.
    The look-up table is only used by the training loss; forecasts come from the GRU.
    """

    def __init__(self, input_size, num_paddocks, hidden_size=24, dropout=0.1, init=None, paddock_init=None):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers=2, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

        start = {**DEFAULT_INIT, **(init or {})}
        self.lookup = nn.ModuleDict()
        for name, (lo, hi) in BOUNDS.items():
            table = nn.Embedding(num_paddocks, 1)
            with torch.no_grad():
                if paddock_init and name in paddock_init:
                    u = to_latent(paddock_init[name], lo, hi)
                    table.weight.copy_(torch.from_numpy(u).float().view(-1, 1))
                else:
                    table.weight.fill_(float(to_latent(start[name], lo, hi)))
            self.lookup[name] = table

    def forward(self, x, paddock_ids):
        out, _ = self.gru(x)
        y = self.fc(self.dropout(out[:, -1, :]))
        latent = {name: table(paddock_ids.long()) for name, table in self.lookup.items()}
        return y, latent

    def parameters_by_paddock(self):
        """Decoded look-up table, one array of length num_paddocks per parameter."""
        out = {}
        for name, table in self.lookup.items():
            lo, hi = BOUNDS[name]
            out[name] = (lo + (hi - lo) * torch.sigmoid(table.weight.detach())).squeeze(1).numpy()
        out['minSEA'] = 2.0 - out['maxSEA']
        return out

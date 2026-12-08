"""Biophysics-informed loss: L = L_data + L_biop + alpha * L_match."""
import numpy as np
import torch
import torch.nn as nn

from pipeline.data import minmax_inverse, minmax_scale

from .equations import fclai, fPARi, fT, fsea
from .models import BOUNDS

DT = 15  # days between observations


def unscale_inputs(X, bp, paddocks):
    """Back-transform the columns the equations need (AGB, temperature, PARi) to physical units."""
    lo, hi = [], []
    for i in range(X.size(0)):
        scaler = paddocks[bp[i, 0, -1].item()]['scaler']
        lo.append(scaler.data_min_)
        hi.append(scaler.data_max_)
    lo = torch.tensor(np.array(lo), dtype=torch.float32, device=X.device).unsqueeze(1)
    hi = torch.tensor(np.array(hi), dtype=torch.float32, device=X.device).unsqueeze(1)

    # column order: GREEN, DAILY_RAIN, MAX_TEMP, MIN_TEMP, RADIATION, ...
    agb = minmax_inverse(X[:, :, 0], lo[:, :, 0], hi[:, :, 0])
    tmax = minmax_inverse(X[:, :, 2], lo[:, :, 2], hi[:, :, 2])
    tmin = minmax_inverse(X[:, :, 3], lo[:, :, 3], hi[:, :, 3])
    pari = minmax_inverse(X[:, :, 4], lo[:, :, 4], hi[:, :, 4])
    return agb, (tmax + tmin) / 2, pari, lo, hi


def biophysics_loss(y_pred, y, X, bp, latent, paddocks, alpha):
    """Returns the total loss and the biophysics-driven prediction (in scaled units)."""
    p = {k: BOUNDS[k][0] + (BOUNDS[k][1] - BOUNDS[k][0]) * torch.sigmoid(u) for k, u in latent.items()}
    minSEA = 2.0 - p['maxSEA']

    AGB, TEMP, PARi, lo, hi = unscale_inputs(X, bp, paddocks)
    SumT = bp[:, :, -2]

    # growth
    LAI = fclai(p['SLA'], AGB, p['percentLAM'])
    ENV = p['NI'] * fPARi(PARi, p['alpha_PAR']) * fT(TEMP, p['T0'], p['T1'], p['T2']) * p['W']
    PGRO = PARi * p['RUEmax'] * (1 - torch.exp(-0.6 * LAI)) * 10
    GRO = PGRO * fsea(p['maxSEA'], minSEA, SumT, p['ST2'], p['ST1']) * ENV

    # senescence: ageing above T0, frost loss below 0, none in between
    base = (1 - p['gamma']) * p['K'] * AGB
    SEN = torch.where(TEMP > p['T0'], base * TEMP * p['AGE'],
                      torch.where(TEMP < 0, base * torch.abs(TEMP), torch.zeros_like(TEMP)))

    # mean daily net growth over the window, projected over the next interval from the last observation
    y_biop = AGB[:, -1] + (GRO - SEN).mean(-1) * DT * p['beta'].squeeze(1)
    y_biop = minmax_scale(y_biop, lo[:, 0, 0], hi[:, 0, 0]).view(-1, 1)

    mse = nn.MSELoss()
    data_loss = mse(y_pred, y)
    biop_loss = mse(y_biop, y)                  # updates the look-up table
    match_loss = mse(y_pred, y_biop.detach())   # updates the GRU only
    return data_loss + biop_loss + alpha * match_loss, y_biop

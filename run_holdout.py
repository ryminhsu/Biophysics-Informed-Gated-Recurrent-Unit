"""Forecasts for paddocks that were left out of training and validation (grouped k-fold over farms).

The periods of the dataset are kept: a model is trained and validated on the training paddocks and
forecasts the test year of the held-out paddocks. Settings are those of the main experiment (no re-tuning).
GC-LSTM and Bio-GRU-C are not run because they need a Modvege calibration of every paddock.
"""
import argparse

import pandas as pd

import configs
from biogru.experiment import run_holdout, summary

MODELS = ['Bio-GRU', 'GRU', 'RNN-TCN', '1D-CNN', 'BI-LSTM', 'Linear Regression', 'Random Forest', 'XGBoost',
          'Bootstrapped Bagging']

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', choices=configs.DATASETS, default='D3')
parser.add_argument('--models', nargs='*', default=MODELS)
parser.add_argument('--scaling', choices=['paddock', 'global'], default='paddock')
parser.add_argument('--folds', type=int, default=5)
args = parser.parse_args()
cfg = configs.DATASETS[args.dataset]

rows = []
for name in args.models:
    mean, sd = summary(run_holdout(name, cfg, args.folds, args.scaling))
    row = {'Model': name}
    for metric, m, s in zip(['R2', 'RMSE', 'MAE', 'SMAPE'], mean, sd):
        row[metric] = f'{m:.3f} ± {s:.3f}'
    rows.append(row)
    print(row, flush=True)

pd.DataFrame(rows).to_csv(f'results/holdout_{args.dataset}_{args.scaling}.csv', index=False)

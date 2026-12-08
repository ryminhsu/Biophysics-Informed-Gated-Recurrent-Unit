"""Forecasts for paddocks that were left out of training and validation (grouped k-fold over farms).

The periods of the dataset are kept: a model is trained and validated on the training paddocks and
forecasts the test year of the held-out paddocks. Settings are those of the main experiment (no re-tuning).
Models that are fitted to each paddock (Modvege, GC-LSTM, Bio-GRU-C, ARIMA, ARIMAX) are not run.
'GRU only' is Bio-GRU without the biophysical constraints (the ablation variant of Tables 9-11), not a baseline.
Writes results/holdout_<dataset>.csv (mean and SD over runs), _runs.csv (every run) and _forecasts.csv
(pooled forecasts, mean over runs).
"""
import argparse

import pandas as pd

import configs
from pipeline.experiment import run_holdout, summary

BASELINES = ['RNN-TCN', '1D-CNN', 'BI-LSTM', 'Linear Regression', 'Random Forest', 'XGBoost', 'Bootstrapped Bagging']
MODELS = ['Bio-GRU'] + BASELINES + ['GRU']
LABEL = {'GRU': 'GRU only'}
METRICS = ['R2', 'RMSE', 'MAE', 'SMAPE']

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', choices=configs.DATASETS, default='D3')
parser.add_argument('--models', nargs='*', default=MODELS)
parser.add_argument('--scaling', choices=['paddock', 'global'], default='paddock')
parser.add_argument('--folds', type=int, default=5)
parser.add_argument('--save-runs', help='npz file for the forecasts of every run')
args = parser.parse_args()
cfg = configs.DATASETS[args.dataset]

rows, runs, frame, every = [], [], None, {}
for name in args.models:
    scores, index, pooled = run_holdout(name, cfg, args.folds, args.scaling, forecasts=True)
    mean, sd = summary(scores)
    label = LABEL.get(name, name)
    row = {'Model': label}
    for metric, m, s in zip(METRICS, mean, sd):
        row[metric] = f'{m:.3f} ± {s:.3f}'
    rows.append(row)
    runs += [{'Model': label, 'Seed': 42 + k, **dict(zip(METRICS, r))} for k, r in enumerate(scores)]
    frame = index if frame is None else frame
    assert (index['Observed'].round(2) == frame['Observed'].round(2)).all()
    frame[label] = pooled.mean(0)
    every[label] = pooled
    print(row, flush=True)

tag = args.dataset if args.scaling == 'paddock' else f'{args.dataset}_{args.scaling}'
pd.DataFrame(rows).to_csv(f'results/holdout_{tag}.csv', index=False)
pd.DataFrame(runs).round(4).to_csv(f'results/holdout_{tag}_runs.csv', index=False)
frame.round(2).to_csv(f'results/holdout_{tag}_forecasts.csv', index=False)
if args.save_runs:
    import numpy as np
    np.savez_compressed(args.save_runs, **{k.replace(' ', '_'): v for k, v in every.items()})

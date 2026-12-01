"""Forecasts for the temporal curves (Figures 3-5): Bio-GRU, GC-LSTM, the best traditional ML baseline of the
dataset (by test R2 in results/comparison_<dataset>.csv) and Modvege. Deep and ML models: run with seed 42."""
import argparse

import pandas as pd

import configs
from biogru.experiment import CLASSIC, forecasts, modvege_agb

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', choices=configs.DATASETS, default='D3')
args = parser.parse_args()
cfg = configs.DATASETS[args.dataset]

table = pd.read_csv(f'results/comparison_{args.dataset}.csv').set_index('Model')
best_ml = table.loc[list(CLASSIC), 'R2'].str.split().str[0].astype(float).idxmax()

keys = ['PADDOCK_ID', 'OBSERVATION_DATE', 'Period', 'Observed']
out = None
for name in ['Bio-GRU', 'GC-LSTM', best_ml]:
    f = forecasts(name, cfg)
    out = f if out is None else out.merge(f, on=keys)
    print(name, len(f), flush=True)
out = out.merge(modvege_agb(cfg), how='left', on=keys[:2])
out.to_csv(f'results/forecasts_{args.dataset}.csv', index=False, float_format='%.2f')

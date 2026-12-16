"""Forecasts for the temporal curves (Figures 6-8): Bio-GRU, Modvege, GC-LSTM (Modvege-calibrated inputs) and the
most accurate of the remaining baselines in the test year (by test R2 in results/comparison_<dataset>.csv and
results/arimax_<dataset>.csv). Deep and ML models: run with seed 42. ARIMA / ARIMAX: coefficients fitted on the
training period with the selected order, one-step forecasts in all three periods (baselines/arima.py)."""
import argparse
import json

import pandas as pd

import configs
from baselines.arima import forecast_all
from pipeline.data import load_data
from pipeline.experiment import forecasts, modvege_agb, tables

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', choices=configs.DATASETS, default='D3')
parser.add_argument('--jobs', type=int, default=8)
args = parser.parse_args()
cfg = configs.DATASETS[args.dataset]

r2 = pd.read_csv(f'results/comparison_{args.dataset}.csv').set_index('Model')['R2'].str.split().str[0].astype(float)
r2 = pd.concat([r2, pd.read_csv(f'results/arimax_{args.dataset}.csv').set_index('Model')['R2'].astype(float)])
best = r2.drop(['Bio-GRU', 'GC-LSTM', 'Modvege']).idxmax()
print('most accurate remaining baseline:', best, r2[best], flush=True)

keys = ['PADDOCK_ID', 'OBSERVATION_DATE', 'Period', 'Observed']
out = None
for name in ['Bio-GRU', 'GC-LSTM'] + ([] if best in ('ARIMA', 'ARIMAX') else [best]):
    f = forecasts(name, cfg)
    out = f if out is None else out.merge(f, on=keys)
    print(name, len(f), flush=True)
out['OBSERVATION_DATE'] = pd.to_datetime(out['OBSERVATION_DATE'])

if best in ('ARIMA', 'ARIMAX'):
    order = tuple(json.load(open(f'results/tuning/{args.dataset}_{best}.json'))['selected'])
    df, _, _ = load_data(*tables(), cfg['test'][0][0], configs.N_PADDOCKS)
    parts = forecast_all(df, cfg, order, best == 'ARIMAX', args.jobs)
    f = pd.concat([pd.DataFrame({'PADDOCK_ID': p['paddock'], 'OBSERVATION_DATE': p[s][2], best: p[s][1]})
                   for p in parts for s in ('train', 'val', 'test')])
    f['OBSERVATION_DATE'] = pd.to_datetime(f['OBSERVATION_DATE'])
    out = out.merge(f, how='left', on=keys[:2])
    print(best, order, len(f), flush=True)

m = modvege_agb(cfg)
m['OBSERVATION_DATE'] = pd.to_datetime(m['OBSERVATION_DATE'])
out = out.merge(m, how='left', on=keys[:2])
out.to_csv(f'results/forecasts_{args.dataset}.csv', index=False, float_format='%.2f')

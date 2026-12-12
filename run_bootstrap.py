"""Paired bootstrap across paddocks for the difference in test R2 between Bio-GRU and each baseline.

Step 1 (run once, or with --prepare): every model of Tables 6-8 is trained with its 10 seeds and the squared
error of its test forecasts is summed per paddock (results/paddock_errors_<dataset>.csv). ARIMA / ARIMAX and
Modvege are read from their forecast files.
Step 2: paddocks are drawn with replacement and a drawn paddock brings all its test observations. In every
resample, R2 of a model is the mean over its runs and the difference Bio-GRU - baseline is recorded. The same
resamples are used for all models. Farms can be drawn instead of paddocks (columns marked "farm"; the
paper reports the paddock resampling).
Writes results/bootstrap_<dataset>.csv: difference in the full sample, 95 % percentile interval and share of
resamples with a positive difference.
"""
import argparse
import os

import numpy as np
import pandas as pd

import configs
from pipeline.data import date_mask
from pipeline.experiment import modvege_agb, run, tables

TRAINED = ['Bio-GRU', 'GC-LSTM', 'RNN-TCN', '1D-CNN', 'BI-LSTM', 'Linear Regression', 'Random Forest', 'XGBoost',
           'Bootstrapped Bagging']
FIXED = ['ARIMA', 'ARIMAX', 'Modvege']


def paddock_errors(dataset):
    """Per paddock: number of test observations, sum and sum of squares of the observed values, and the summed
    squared error of every model and run (columns "<model>|<seed>")."""
    cfg = configs.DATASETS[dataset]
    reported = pd.read_csv(f'results/comparison_{dataset}.csv').set_index('Model')['R2'].str.split(' ').str[0].astype(float)
    out = None
    for name in TRAINED:
        scores, index, pooled = run(name, cfg, forecasts=True)
        assert abs(scores[:, 0].mean() - reported[name]) < 6e-4, (name, scores[:, 0].mean(), reported[name])
        if out is None:
            y = index['Observed']
            out = pd.DataFrame({'n': y.groupby(index['PADDOCK_ID']).size(),
                                'sum_y': y.groupby(index['PADDOCK_ID']).sum(),
                                'sum_y2': (y ** 2).groupby(index['PADDOCK_ID']).sum()})
            keys = index[['PADDOCK_ID', 'OBSERVATION_DATE', 'Observed']].copy()
        for k, forecast in enumerate(pooled):
            out[f'{name}|{42 + k}'] = ((forecast - index['Observed']) ** 2).groupby(index['PADDOCK_ID']).sum()
        print(name, round(scores[:, 0].mean(), 4), flush=True)

    fixed = pd.read_csv(f'results/arimax_{dataset}_forecasts.csv', parse_dates=['OBSERVATION_DATE'])
    fixed = fixed.merge(modvege_agb(cfg), on=['PADDOCK_ID', 'OBSERVATION_DATE'])
    fixed = keys.merge(fixed.drop(columns='Observed'), on=['PADDOCK_ID', 'OBSERVATION_DATE'], how='left')
    assert fixed[FIXED].notna().all().all()
    for name in FIXED:
        out[f'{name}|-'] = ((fixed[name] - fixed['Observed']) ** 2).groupby(fixed['PADDOCK_ID']).sum()
    return out.reset_index()


def r2(counts, base, sse):
    """R2 of every column of `sse` in every resample; counts[b, i] is how often unit i is drawn in resample b."""
    n, sum_y, sum_y2 = (counts @ base[c].values for c in ('n', 'sum_y', 'sum_y2'))
    return 1 - (counts @ sse.values) / (sum_y2 - sum_y ** 2 / n)[:, None]


def differences(errors, counts, decimals=None):
    """Bio-GRU minus each baseline (mean R2 over runs) for the resamples given by `counts`.
    With `decimals`, the mean R2 of every model is rounded first (difference of the reported values)."""
    cols = [c for c in errors.columns if '|' in c]
    scores = pd.DataFrame(r2(counts, errors, errors[cols]), columns=cols)
    by_model = scores.T.groupby(lambda c: c.split('|')[0]).mean().T
    if decimals is not None:
        by_model = by_model.round(decimals)
    return by_model[TRAINED[1:] + FIXED].rsub(by_model['Bio-GRU'], axis=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=configs.DATASETS, default='D3')
    parser.add_argument('--resamples', type=int, default=10000)
    parser.add_argument('--prepare', action='store_true', help='train the models again')
    args = parser.parse_args()

    path = f'results/paddock_errors_{args.dataset}.csv'
    if args.prepare or not os.path.exists(path):
        paddock_errors(args.dataset).to_csv(path, index=False, float_format='%.2f')
    errors = pd.read_csv(path)
    farms = pd.read_csv(f"{configs.DATA_DIR}/{configs.FILES['farms']}")
    by_farm = errors.merge(farms, on='PADDOCK_ID').drop(columns='PADDOCK_ID').groupby('FARM_ID').sum().reset_index()

    rng = np.random.default_rng(42)
    table = pd.DataFrame({'Delta R2': differences(errors, np.ones((1, len(errors))), decimals=3).iloc[0]})
    for unit, frame in (('', errors), (' (farm)', by_farm)):
        k = len(frame)
        d = differences(frame, rng.multinomial(k, np.full(k, 1 / k), size=args.resamples).astype(float))
        table[f'CI low{unit}'], table[f'CI high{unit}'] = d.quantile(0.025), d.quantile(0.975)
        table[f'Share > 0{unit}'] = (d > 0).mean()
    table.index.name = 'Baseline'
    table.round(4).to_csv(f'results/bootstrap_{args.dataset}.csv')
    print(table.round(3).to_string())

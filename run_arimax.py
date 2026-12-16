"""ARIMA and ARIMAX rows of Tables 6-8 (models in baselines/arima.py).

Selects the order of each model on the validation year and scores the test year.
Writes results/arimax_<dataset>.csv (test scores and the t-test of Bio-GRU's runs against the fixed R2),
results/arimax_<dataset>_forecasts.csv (test period) and results/tuning/<dataset>_ARIMA.json / _ARIMAX.json.
Run after run_comparison.py, which provides the Bio-GRU runs for the t-test.
"""
import argparse
import json
import os
import time

import numpy as np
import optuna
import pandas as pd

import configs
from baselines.arima import SPACE, forecast_all, score, tune
from pipeline.data import load_data
from pipeline.experiment import tables


def p_value(dataset, r2):
    """One-sample t-test of the Bio-GRU runs (results/comparison_<dataset>_runs.csv) against a fixed R2."""
    from scipy.stats import ttest_1samp
    runs = pd.read_csv(f'results/comparison_{dataset}_runs.csv')
    return ttest_1samp(runs.loc[runs['Model'] == 'Bio-GRU', 'R2'], r2).pvalue


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=configs.DATASETS, default='D3')
    parser.add_argument('--trials', type=int, default=120)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    cfg = configs.DATASETS[args.dataset]
    df, _, _ = load_data(*tables(), cfg['test'][0][0], configs.N_PADDOCKS)
    os.makedirs('results/tuning', exist_ok=True)

    rows, frame = [], None
    for name, exogenous in (('ARIMA', False), ('ARIMAX', True)):
        t0 = time.time()
        order, history = tune(df, cfg, exogenous, args.jobs, args.trials)
        parts = forecast_all(df, cfg, order, exogenous, args.jobs)
        json.dump({'dataset': args.dataset, 'model': name, 'trials': args.trials, 'sampler_seed': 42,
                   'optuna': optuna.__version__, 'space': SPACE, 'stage1': history, 'selected': list(order),
                   'val_r2': float(score(parts, 'val')[0]), 'seconds': time.time() - t0},
                  open(f'results/tuning/{args.dataset}_{name}.json', 'w'), indent=1)
        row = {'Model': name, 'Order': str(order)}
        test = score(parts, 'test')
        row.update({k: f'{v:.3f}' for k, v in zip(['R2', 'RMSE', 'MAE', 'SMAPE'], test)})
        row['p (R2)'] = f'{p_value(args.dataset, test[0]):.4f}'
        rows.append(row)
        print(row, flush=True)
        if frame is None:
            frame = pd.DataFrame({'PADDOCK_ID': np.concatenate([[p['paddock']] * len(p['test'][0]) for p in parts]),
                                  'OBSERVATION_DATE': np.concatenate([p['test'][2] for p in parts]),
                                  'Observed': np.concatenate([p['test'][0] for p in parts])})
        frame[name] = np.concatenate([p['test'][1] for p in parts])

    pd.DataFrame(rows).to_csv(f'results/arimax_{args.dataset}.csv', index=False)
    frame.to_csv(f'results/arimax_{args.dataset}_forecasts.csv', index=False, float_format='%.2f')

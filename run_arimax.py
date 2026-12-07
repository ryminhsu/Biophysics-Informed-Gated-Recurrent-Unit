"""ARIMA and ARIMAX baselines: one model per paddock, one-step (15-day) forecasts.

Coefficients are estimated on the training period and kept fixed afterwards; every forecast uses the
observations up to its origin. ARIMAX adds the 15-day climate means of the period that ends at the
origin, which is the latest climate the other models see. The order (p, d, q) is shared by all paddocks
and selected on validation R2 with the rule of the other baselines (TPE, seed 42, 120 trials).
Writes results/arimax_<dataset>.csv (test scores and the t-test of Bio-GRU's runs against the fixed R2),
results/arimax_<dataset>_forecasts.csv (test period) and results/tuning/<dataset>_ARIMA.json / _ARIMAX.json.
Needs statsmodels.
"""
import argparse
import json
import os
import time
import warnings

import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.arima.model import ARIMA

import configs
from biogru.data import AVG15, date_mask, load_data, minmax_inverse
from biogru.experiment import tables
from biogru.train import metrics

SPACE = {'p': (0, 5), 'd': (0, 1), 'q': (0, 5)}   # (0, 1, 0) is the last observed value


def paddock_forecasts(group, cfg, order, exogenous):
    """One-step forecasts of one paddock for the training, validation and test periods, in kg DM/ha."""
    group = group.sort_values('OBSERVATION_DATE').reset_index(drop=True)
    dates = group['OBSERVATION_DATE']
    in_train = date_mask(dates, *cfg['train']).values
    cols = ['GREEN'] + AVG15
    scaler = MinMaxScaler(feature_range=(-1, 1)).fit(group.loc[in_train, cols])
    scaled = scaler.transform(group[cols])

    # row t pairs the target at t with the climate of the 15 days before the origin t - 1
    y, X = scaled[1:, 0], (scaled[:-1, 1:] if exogenous else None)
    dates, in_train = dates.iloc[1:], in_train[1:]
    n = in_train.sum()

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fitted = ARIMA(y[:n], exog=None if X is None else X[:n], order=order,
                       trend='c' if order[1] == 0 else 'n').fit()
        pred = np.asarray(fitted.apply(y, exog=X).predict())

    lo, hi = scaler.data_min_[0], scaler.data_max_[0]
    out = {'paddock': group['PADDOCK_ID'].iloc[0]}
    for split in ('train', 'val', 'test'):
        m = date_mask(dates, *cfg[split]).values
        out[split] = (minmax_inverse(y[m], lo, hi), minmax_inverse(pred[m], lo, hi), dates[m].values)
    return out


def forecast_all(df, cfg, order, exogenous, jobs):
    return Parallel(n_jobs=jobs)(delayed(paddock_forecasts)(g, cfg, order, exogenous)
                                 for _, g in df.groupby('PADDOCK_ID_ENCODED'))


def score(parts, split):
    return metrics(np.concatenate([p[split][0] for p in parts]), np.concatenate([p[split][1] for p in parts]))


def p_value(dataset, r2):
    """One-sample t-test of the Bio-GRU runs (results/comparison_<dataset>_runs.csv) against a fixed R2."""
    from scipy.stats import ttest_1samp
    runs = pd.read_csv(f'results/comparison_{dataset}_runs.csv')
    return ttest_1samp(runs.loc[runs['Model'] == 'Bio-GRU', 'R2'], r2).pvalue


def tune(df, cfg, exogenous, jobs, trials=120, sampler_seed=42):
    """Order with the highest validation R2 among the sampled ones; returns it with the trial history."""
    seen, history = {}, []

    def objective(trial):
        order = tuple(trial.suggest_int(k, *SPACE[k]) for k in ('p', 'd', 'q'))
        if order not in seen:
            try:
                seen[order] = float(score(forecast_all(df, cfg, order, exogenous, jobs), 'val')[0])
            except Exception as e:   # an order that cannot be estimated for some paddock
                seen[order] = None
                print(order, 'not estimated:', type(e).__name__, flush=True)
        history.append({'trial': trial.number, 'order': list(order), 'val_r2': seen[order]})
        if seen[order] is None:
            raise optuna.TrialPruned()
        return seen[order]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=sampler_seed))
    study.optimize(objective, n_trials=trials)
    best = max((o for o in seen if seen[o] is not None), key=lambda o: seen[o])
    return best, history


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

"""ARIMA and ARIMAX baselines: one model per paddock, one-step (15-day) forecasts.

Coefficients are estimated on the training period and kept fixed afterwards; every forecast uses the
observations up to its origin. ARIMAX adds the 15-day climate means of the period that ends at the
origin, which is the latest climate the other models see. The order (p, d, q) is shared by all paddocks
and chosen by R2 on the validation period. Needs statsmodels.
"""
import argparse
import itertools
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.arima.model import ARIMA

import configs
from biogru.data import AVG15, date_mask, load_data, minmax_inverse
from biogru.experiment import tables
from biogru.train import metrics

ORDERS = list(itertools.product(range(4), range(2), range(3)))   # (0, 1, 0) is the last observed value


def paddock_forecasts(group, cfg, order, exogenous):
    """One-step forecasts of one paddock for the validation and test periods, in kg DM/ha."""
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
    out = {}
    for split in ('val', 'test'):
        m = date_mask(dates, *cfg[split]).values
        out[split] = (minmax_inverse(y[m], lo, hi), minmax_inverse(pred[m], lo, hi))
    return out


def score(df, cfg, order, exogenous, jobs):
    parts = Parallel(n_jobs=jobs)(delayed(paddock_forecasts)(g, cfg, order, exogenous)
                                  for _, g in df.groupby('PADDOCK_ID_ENCODED'))
    return {split: metrics(np.concatenate([p[split][0] for p in parts]),
                           np.concatenate([p[split][1] for p in parts])) for split in ('val', 'test')}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=configs.DATASETS, default='D3')
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    cfg = configs.DATASETS[args.dataset]
    df, _, _ = load_data(*tables(), cfg['test'][0][0], configs.N_PADDOCKS)

    rows = []
    for name, exogenous in (('ARIMA', False), ('ARIMAX', True)):
        best = None
        for order in ORDERS:
            try:
                s = score(df, cfg, order, exogenous, args.jobs)
            except Exception as e:   # an order that cannot be estimated for some paddock is skipped
                print(name, order, 'skipped:', type(e).__name__, flush=True)
                continue
            if best is None or s['val'][0] > best[1]['val'][0]:
                best = (order, s)
        order, s = best
        row = {'Model': name, 'Order': str(order)}
        row.update({k: f'{v:.3f}' for k, v in zip(['R2', 'RMSE', 'MAE', 'SMAPE'], s['test'])})
        rows.append(row)
        print(row, flush=True)

    pd.DataFrame(rows).to_csv(f'results/arimax_{args.dataset}.csv', index=False)

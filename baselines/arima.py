"""ARIMA and ARIMAX baselines: one model per paddock, one-step (15-day) forecasts.

Coefficients are estimated on the training period and kept fixed afterwards; every forecast uses the
observations up to its origin. ARIMAX adds the 15-day climate means of the period that ends at the
origin, which is the latest climate the other models see. The order (p, d, q) is shared by all paddocks
and selected on validation R2 with the rule of the other baselines (TPE, seed 42, 120 trials).
Needs statsmodels.
"""
import warnings

import numpy as np
import optuna
from joblib import Parallel, delayed
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.arima.model import ARIMA

from pipeline.data import AVG15, date_mask, minmax_inverse
from pipeline.train import metrics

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

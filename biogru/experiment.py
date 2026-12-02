"""Repeated runs of one model on one dataset."""
import copy

import numpy as np
import pandas as pd
from sklearn.ensemble import BaggingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

import configs
from .baselines import GC_LSTM, RNN_TCN, BiLSTM, MultiChannelClimateCNN
from .data import (AVG15, MODVEGE_VARS, create_datasets, date_mask, get_eval_data, load_data, minmax_inverse,
                   read_tables)
from .models import GRU, BioGRU
from .train import evaluate, fit, metrics, predict, set_seed

DEEP = ('Bio-GRU', 'Bio-GRU-C', 'GRU', 'GC-LSTM', 'RNN-TCN', '1D-CNN', 'BI-LSTM')
CLASSIC = ('Linear Regression', 'Random Forest', 'XGBoost', 'Bootstrapped Bagging')

_tables = None


def tables():
    global _tables
    if _tables is None:
        _tables = read_tables(configs.DATA_DIR, configs.FILES)
    return _tables


def build(name, cfg, input_dim, n_paddocks, calibrated):
    if name == 'Bio-GRU':
        b = cfg['biogru']
        return BioGRU(input_dim, n_paddocks, b['hidden_size'], b['dropout'], init=cfg['init'])
    if name == 'Bio-GRU-C':
        b = cfg['biogru']
        return BioGRU(input_dim, n_paddocks, b['hidden_size'], b['dropout'], init=cfg['init'], paddock_init=calibrated)
    if name == 'GRU':
        return GRU(input_dim, cfg['biogru']['hidden_size'], cfg['biogru']['dropout'])
    if name == 'BI-LSTM':
        return BiLSTM(input_size=input_dim, forecast=1, **cfg['bilstm'])
    if name == 'GC-LSTM':
        return GC_LSTM(input_size=input_dim, forecast=1, **cfg['gc_lstm'])
    if name == '1D-CNN':
        return MultiChannelClimateCNN(in_channels=input_dim, forecast=1, **cfg['cnn'])
    if name == 'RNN-TCN':
        return RNN_TCN(in_features=input_dim, **cfg['rnn_tcn'])
    if name == 'Linear Regression':
        return LinearRegression()
    if name == 'Random Forest':
        return RandomForestRegressor(**cfg['rf'])
    if name == 'XGBoost':
        return XGBRegressor(**cfg['xgb'])
    if name == 'Bootstrapped Bagging':
        kw = dict(cfg['bagging'])
        return BaggingRegressor(estimator=DecisionTreeRegressor(**kw.pop('tree')), **kw)
    raise ValueError(name)


def run(name, cfg, runs=None, split='test', scaling='paddock', par_conversion=True, aggregated=True, forecasts=False,
        **overrides):
    """Train `name` on dataset `cfg` with seeds 42, 43, ... and score each run on `split`.

    overrides: lookback, eta, alpha, eta_bio, or init (dict of look-up table starting values).
    Returns an array with one row (R2, RMSE, MAE, SMAPE) per run; with forecasts=True also a frame
    (paddock, date, observed) and one row of forecasts per run.
    """
    cfg = copy.deepcopy(cfg)
    cfg['init'].update(overrides.pop('init', {}))
    lookback = overrides.get('lookback', cfg['lookback'])
    eta = overrides.get('eta', cfg['eta'])
    alpha = overrides.get('alpha', cfg['biogru']['alpha'])
    eta_bio = overrides.get('eta_bio', cfg['biogru']['eta_bio'])

    year = cfg['test'][0][0]
    df, calibrated, n_paddocks = load_data(*tables(), year, configs.N_PADDOCKS, par_conversion)
    extra = (AVG15 if aggregated else []) + (MODVEGE_VARS if name == 'GC-LSTM' else [])

    scores, pooled, index = [], [], None
    for k in range(runs or configs.RUNS):
        model, paddocks = train_one(name, cfg, df, calibrated, n_paddocks, 42 + k, lookback, eta, eta_bio, alpha,
                                    extra, scaling)
        X, y, label_range, ids = get_eval_data(paddocks, split)
        scores.append(evaluate(model, X, y, label_range, ids))
        if forecasts:
            pooled.append(predict(model, X, label_range, ids).ravel())
            if index is None:
                names = df.groupby('PADDOCK_ID_ENCODED')['PADDOCK_ID'].first()
                index = pd.DataFrame({
                    'PADDOCK_ID': names.loc[ids.numpy()].values,
                    'OBSERVATION_DATE': np.concatenate([d[split]['date'].values for d in paddocks.values()]),
                    'Observed': minmax_inverse(np.asarray(y).reshape(-1, 1), *label_range).ravel()})
    return (np.array(scores), index, np.array(pooled)) if forecasts else np.array(scores)


def train_one(name, cfg, df, calibrated, n_paddocks, seed, lookback, eta, eta_bio, alpha, extra, scaling='paddock'):
    """One training run; returns the model and the windows of every paddock."""
    set_seed(seed)
    train, val, _, paddocks = create_datasets(df, lookback, cfg['train'], cfg['val'], cfg['test'],
                                              extra=extra, scaling=scaling, sequence=name in DEEP)
    model = build(name, cfg, train[0].size(-1), n_paddocks, calibrated)
    if name in DEEP:
        fit(model, train, val, paddocks, configs.EPOCHS, configs.BATCH_SIZE, eta, eta_bio, alpha)
    else:
        model.fit(train[0].numpy(), train[1].numpy())
    return model, paddocks


def forecasts(name, cfg, seed=42):
    """Forecasts of one run (kg DM/ha) for every paddock and target date of the three periods."""
    df, calibrated, n_paddocks = load_data(*tables(), cfg['test'][0][0], configs.N_PADDOCKS)
    extra = AVG15 + (MODVEGE_VARS if name == 'GC-LSTM' else [])
    b = cfg['biogru']
    model, paddocks = train_one(name, cfg, df, calibrated, n_paddocks, seed, cfg['lookback'], cfg['eta'],
                                b['eta_bio'], b['alpha'], extra)
    ids = df.groupby('PADDOCK_ID_ENCODED')['PADDOCK_ID'].first()
    parts = []
    for period in ('train', 'val', 'test'):
        X, y, label_range, pid = get_eval_data(paddocks, period)
        parts.append(pd.DataFrame({
            'PADDOCK_ID': ids.loc[pid.numpy()].values,
            'OBSERVATION_DATE': np.concatenate([d[period]['date'].values for d in paddocks.values()]),
            'Period': period,
            'Observed': minmax_inverse(np.asarray(y).reshape(-1, 1), *label_range).ravel(),
            name: predict(model, X, label_range, pid).ravel()}))
    return pd.concat(parts, ignore_index=True)


def modvege_agb(cfg):
    """15-day Modvege forecasts for the dataset (parameters calibrated per paddock on its training period)."""
    sim = pd.read_csv(f"{configs.DATA_DIR}/{configs.FILES['modvege_agb']}", parse_dates=['OBSERVATION_DATE'])
    return sim[['PADDOCK_ID', 'OBSERVATION_DATE', cfg['name']]].rename(columns={cfg['name']: 'Modvege'}).dropna()


def modvege_scores(cfg, period='test'):
    """R2, RMSE, MAE and SMAPE of the Modvege forecasts in one period."""
    d = tables()[0][['PADDOCK_ID', 'OBSERVATION_DATE', 'GREEN']].merge(modvege_agb(cfg))
    d = d[date_mask(d['OBSERVATION_DATE'], *cfg[period])]
    return metrics(d['GREEN'].values, d['Modvege'].values)


def paddock_folds(df, n_folds=5):
    """Folds of paddock indices; paddocks of one farm always fall in the same fold."""
    from sklearn.model_selection import GroupKFold
    farms = pd.read_csv(f"{configs.DATA_DIR}/{configs.FILES['farms']}")
    pads = df[['PADDOCK_ID', 'PADDOCK_ID_ENCODED']].drop_duplicates().merge(farms, on='PADDOCK_ID')
    return [set(pads['PADDOCK_ID_ENCODED'].values[idx])
            for _, idx in GroupKFold(n_folds).split(pads, groups=pads['FARM_ID'])]


def run_holdout(name, cfg, n_folds=5, scaling='paddock', runs=None, forecasts=False):
    """Spatial hold-out: each fold of paddocks is left out of training and validation and forecast in the
    test period by a model trained on the other paddocks. Test forecasts of all folds are pooled per seed.

    scaling='paddock': a held-out paddock is scaled with its own records from the training period (inputs only);
    scaling='global': one scaler fitted on the training paddocks.
    forecasts=True also returns the pooled forecasts: a frame (paddock, date, fold, observed) and one row of
    forecasts per run.
    """
    year = cfg['test'][0][0]
    df, _, n_paddocks = load_data(*tables(), year, configs.N_PADDOCKS)
    folds = paddock_folds(df, n_folds)
    names = df.groupby('PADDOCK_ID_ENCODED')['PADDOCK_ID'].first()
    bio = cfg['biogru']

    scores, pooled, index = [], [], None
    for k in range(runs or configs.RUNS):
        y_true, y_pred, rows = [], [], []
        for f, held in enumerate(folds):
            set_seed(42 + k)
            train, val, _, paddocks = create_datasets(df, cfg['lookback'], cfg['train'], cfg['val'], cfg['test'],
                                                      scaling=scaling, sequence=name in DEEP, holdout=held)
            model = build(name, cfg, train[0].size(-1), n_paddocks, None)
            if name in DEEP:
                fit(model, train, val, paddocks, configs.EPOCHS, configs.BATCH_SIZE, cfg['eta'], bio['eta_bio'], bio['alpha'])
            else:
                model.fit(train[0].numpy(), train[1].numpy())
            X, y, label_range, ids = get_eval_data(paddocks, 'test', only=held)
            y_pred.append(predict(model, X, label_range, ids))
            y_true.append(minmax_inverse(np.asarray(y).reshape(-1, 1), *label_range))
            if index is None:
                rows.append(pd.DataFrame({
                    'PADDOCK_ID': names.loc[ids.numpy()].values,
                    'OBSERVATION_DATE': np.concatenate([d['test']['date'].values
                                                        for pid, d in paddocks.items() if pid in held]),
                    'Fold': f + 1, 'Observed': y_true[-1].ravel()}))
        if index is None:
            index = pd.concat(rows, ignore_index=True)
        scores.append(metrics(np.concatenate(y_true), np.concatenate(y_pred)))
        pooled.append(np.concatenate(y_pred).ravel())
    return (np.array(scores), index, np.array(pooled)) if forecasts else np.array(scores)


def summary(scores):
    """Mean and sample standard deviation over runs for each metric."""
    return scores.mean(0), scores.std(0, ddof=1)

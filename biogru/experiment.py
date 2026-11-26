"""Repeated runs of one model on one dataset."""
import copy

import numpy as np
from sklearn.ensemble import BaggingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

import configs
from .baselines import GC_LSTM, RNN_TCN, BiLSTM, MultiChannelClimateCNN
from .data import AVG15, MODVEGE_VARS, create_datasets, get_eval_data, load_data, read_tables
from .models import GRU, BioGRU
from .train import evaluate, fit, set_seed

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
        return BioGRU(input_dim, n_paddocks, b['hidden_size'], b['dropout'],
                      init=cfg['biogru_c']['init'], paddock_init=calibrated)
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


def run(name, cfg, runs=None, split='test', scaling='paddock', par_conversion=True, aggregated=True, **overrides):
    """Train `name` on dataset `cfg` with seeds 42, 43, ... and score each run on `split`.

    overrides: lookback, lr, alpha, lr_bio, or init (dict of look-up table starting values).
    Returns an array with one row (R2, RMSE, MAE, SMAPE) per run.
    """
    cfg = copy.deepcopy(cfg)
    cfg['init'].update(overrides.pop('init', {}))
    lookback = overrides.get('lookback', cfg['lookback'])
    lr = overrides.get('lr', cfg['lr'])
    bio = cfg['biogru_c'] if name == 'Bio-GRU-C' else cfg['biogru']
    alpha = overrides.get('alpha', bio['alpha'])
    lr_bio = overrides.get('lr_bio', bio['lr_bio'])

    year = cfg['test'][0][0]
    df, calibrated, n_paddocks = load_data(*tables(), year, configs.N_PADDOCKS, par_conversion)
    extra = (AVG15 if aggregated else []) + (MODVEGE_VARS if name == 'GC-LSTM' else [])

    scores = []
    for k in range(runs or configs.RUNS):
        set_seed(42 + k)
        train, val, _, paddocks = create_datasets(df, lookback, cfg['train'], cfg['val'], cfg['test'],
                                                  extra=extra, scaling=scaling, sequence=name in DEEP)
        model = build(name, cfg, train[0].size(-1), n_paddocks, calibrated)
        if name in DEEP:
            fit(model, train, val, paddocks, configs.EPOCHS, configs.BATCH_SIZE, lr, lr_bio, alpha)
        else:
            model.fit(train[0].numpy(), train[1].numpy())
        X, y, label_range, ids = get_eval_data(paddocks, split)
        scores.append(evaluate(model, X, y, label_range, ids))
    return np.array(scores)


def summary(scores):
    """Mean and sample standard deviation over runs for each metric."""
    return scores.mean(0), scores.std(0, ddof=1)

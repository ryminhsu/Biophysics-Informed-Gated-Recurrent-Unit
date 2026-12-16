"""Generalisation experiment (Section 2.3.8, Figure 11, Table S5): the models trained on the 94 NSW paddocks forecast
the test year of the paddocks in Victoria (VIC) and Tasmania (TAS) in data/transfer_paddocks.csv without retraining.

For each model, one trained model is used: of the runs of the main experiment (results/comparison_<dataset>_runs.csv,
seeds 42-51), the run whose NSW test R2 is closest to the mean. These trained models are stored in
models/<dataset>/ and loaded by default; with --train they are trained again with that seed and the settings of
configs.py (their NSW test R2 equals that run) and saved. Each new paddock is scaled with its own records of the
training period. Bio-GRU forecasts with the trained GRU; the look-up table is used only in training.
Writes results/transfer_<dataset>.csv (state, model, seed, R2, RMSE, MAE, SMAPE); rows of models not run are kept.
"""
import argparse
import os

import joblib

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder

import configs
import pipeline.experiment as ex
from pipeline.data import AVG15, DAILY, LABEL, MODVEGE_VARS, PAR_FRACTION, create_datasets, get_eval_data, load_data
from pipeline.train import evaluate

MODELS = ['Bio-GRU', 'RNN-TCN', '1D-CNN', 'BI-LSTM', 'Linear Regression', 'Random Forest', 'XGBoost', 'Bootstrapped Bagging']
METRICS = ['R2', 'RMSE', 'MAE', 'SMAPE']

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', choices=configs.DATASETS, default='D3')
parser.add_argument('--models', nargs='*', default=MODELS)
parser.add_argument('--train', action='store_true', help='train the models again and save them to models/<dataset>/')
args = parser.parse_args()
cfg = configs.DATASETS[args.dataset]
b = cfg['biogru']


def state_frame(obs):
    """15-day records of one state in the format of pipeline.data.load_data (first 2018 date dropped, PAR conversion)."""
    obs = obs[obs['OBSERVATION_DATE'].dt.year >= 2018].sort_values(['PADDOCK_ID', 'OBSERVATION_DATE']).reset_index(drop=True)
    obs = obs.drop(obs.groupby('PADDOCK_ID')['OBSERVATION_DATE'].idxmin().values).reset_index(drop=True)
    obs['PADDOCK_ID_ENCODED'] = LabelEncoder().fit_transform(obs['PADDOCK_ID'])
    obs['RADIATION'] *= PAR_FRACTION
    obs['15D_AVG_RADIATION'] *= PAR_FRACTION
    for c in MODVEGE_VARS:                  # not used by the eight models; the column layout needs them
        obs[c] = 0.0
    return obs[LABEL + DAILY + AVG15 + MODVEGE_VARS + ['OBSERVATION_DATE', 'PADDOCK_ID', 'PADDOCK_ID_ENCODED', 'SumT']].copy()


new = pd.read_csv(f'{configs.DATA_DIR}/transfer_paddocks.csv', parse_dates=['OBSERVATION_DATE'])
states = {s: state_frame(g.drop(columns=['STATE', 'FARM_ID'])) for s, g in new.groupby('STATE', sort=False)}
windows = {}
for seq in (True, False):
    for s, f in states.items():
        _, _, _, pads = create_datasets(f, cfg['lookback'], cfg['train'], cfg['val'], cfg['test'], sequence=seq)
        windows[seq, s] = get_eval_data(pads, 'test')

df, calibrated, n = load_data(*ex.tables(), cfg['test'][0][0], configs.N_PADDOCKS)
runs = pd.read_csv(f'results/comparison_{args.dataset}_runs.csv')
model_dir = f'models/{args.dataset}'
os.makedirs(model_dir, exist_ok=True)
nsw_windows = {}
rows = []
for name in args.models:
    r = runs[runs['Model'] == name]
    seed = int(r['Seed'].values[np.argmin(np.abs(r['R2'].values - r['R2'].mean()))])
    path = f"{model_dir}/{name.replace(' ', '_')}" + ('.pt' if name in ex.DEEP else '.joblib')
    if args.train:
        model, paddocks = ex.train_one(name, cfg, df, calibrated, n, seed, cfg['lookback'], cfg['eta'], b['eta_bio'],
                                       b['alpha'], AVG15)
        torch.save(model, path) if name in ex.DEEP else joblib.dump(model, path, compress=3)
        nsw_windows[name in ex.DEEP] = get_eval_data(paddocks, 'test')
    else:
        model = torch.load(path, weights_only=False) if name in ex.DEEP else joblib.load(path)
    if name in ex.DEEP:
        model.eval()
    seq = name in ex.DEEP
    if seq not in nsw_windows:
        nsw_windows[seq] = get_eval_data(create_datasets(df, cfg['lookback'], cfg['train'], cfg['val'], cfg['test'],
                                                         extra=AVG15, sequence=seq)[3], 'test')
    nsw = evaluate(model, *nsw_windows[seq])[0]
    for s in states:
        X, y, rng, _ = windows[seq, s]
        scores = evaluate(model, X, y, rng, torch.zeros(len(X), dtype=torch.long))
        rows.append({'State': s, 'Model': name, 'Seed': seed, **dict(zip(METRICS, scores))})
        print(args.dataset, name, 'seed', seed, 'NSW R2 %.4f' % nsw, s, 'R2 %.4f' % scores[0], flush=True)
out = pd.DataFrame(rows).round(6)
path = f'results/transfer_{args.dataset}.csv'
try:                                    # keep the rows of models not run this time
    old = pd.read_csv(path)
    out = pd.concat([old[~old['Model'].isin(args.models)], out])
except FileNotFoundError:
    pass
out['Model'] = pd.Categorical(out['Model'], MODELS)
out.sort_values(['State', 'Model'], ascending=[False, True]).to_csv(path, index=False)

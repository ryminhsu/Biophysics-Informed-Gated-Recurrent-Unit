"""Tune one model on one dataset with Optuna. Only the validation year is used.

Stage 1: 120 TPE trials, one training run each (seed 42), scored by validation R2.
Stage 2: the five best settings are re-run with seeds 42-51; the highest mean validation R2 is selected.
Lookback and learning rate are fixed per dataset (configs.py); the search spaces are in search_spaces.json.
Writes results/tuning/<dataset>_<model>.json with every trial, the stage-2 candidates and the selected setting.
"""
import argparse
import copy
import json
import os
import time

import optuna

import configs
from biogru.models import DEFAULT_INIT
from pipeline.experiment import run

SPACES = json.load(open('search_spaces.json'))
KEY = {'GC-LSTM': 'gc_lstm', 'BI-LSTM': 'bilstm', '1D-CNN': 'cnn', 'XGBoost': 'xgb', 'Random Forest': 'rf'}


def sample(trial, space):
    p = {}
    for name, (kind, *a) in space.items():
        if kind == 'int':
            p[name] = trial.suggest_int(name, a[0], a[1], step=a[2])
        elif kind == 'float':
            p[name] = round(trial.suggest_float(name, a[0], a[1], step=a[2]), 6)
        elif kind == 'log':
            p[name] = float(f'{trial.suggest_float(name, a[0], a[1], log=True):.4g}')
        else:
            p[name] = trial.suggest_categorical(name, a[0])
    return p


def settings(model, p):
    """Sampled values in the form used in configs.py."""
    if model == 'Bio-GRU':
        return {'biogru': {k: p[k] for k in ('hidden_size', 'dropout', 'alpha', 'eta_bio')},
                'init': {k: p.get(k, v) for k, v in DEFAULT_INIT.items()}}
    if model == 'RNN-TCN':
        return {'rnn_tcn': {'lstm_hidden': p['lstm_hidden'], 'tcn_channels': [p['tcn_width']] * 2,
                            'kernel_size': p['kernel_size'], 'fc_hidden': p['fc_hidden'], 'dropout': p['dropout']}}
    if model == 'Bootstrapped Bagging':
        tree = {k[5:]: p[k] for k in ('base_max_depth', 'base_min_samples_split', 'base_min_samples_leaf')}
        return {'bagging': {'tree': tree, 'n_estimators': p['n_estimators'], 'max_samples': p['max_samples'],
                            'max_features': p['max_features']}}
    return {KEY[model]: dict(p)}


def tune(dataset, model, trials=120, top=5, sampler_seed=42, n_paddocks=None):
    if n_paddocks:
        configs.N_PADDOCKS = n_paddocks
    cfg = configs.DATASETS[dataset]
    space = SPACES[dataset][model]

    def val_r2(p, runs=None):
        c = copy.deepcopy(cfg)
        c.update(settings(model, p))
        return run(model, c, runs=runs, split='val')[:, 0]

    t0 = time.time()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=sampler_seed))
    history = []

    def objective(trial):
        p = sample(trial, space)
        score = float(val_r2(p, runs=1)[0])
        history.append({'trial': trial.number, 'params': p, 'val_r2': score})
        return score

    study.optimize(objective, n_trials=trials)
    t1 = time.time()

    candidates = []
    for h in sorted(history, key=lambda h: -h['val_r2']):
        if h['params'] not in [c['params'] for c in candidates]:
            candidates.append({'params': h['params'], 'val_r2_seed42': h['val_r2']})
        if len(candidates) == top:
            break
    for c in candidates:
        scores = val_r2(c['params'])
        c['val_r2_runs'], c['val_r2_mean'] = scores.tolist(), float(scores.mean())
    best = max(candidates, key=lambda c: c['val_r2_mean'])
    t2 = time.time()

    return {'dataset': dataset, 'model': model, 'trials': trials, 'sampler_seed': sampler_seed,
            'paddocks': configs.N_PADDOCKS, 'lookback': cfg['lookback'], 'eta': cfg['eta'], 'space': space,
            'stage1': history, 'stage2': candidates, 'selected': best['params'],
            'config': settings(model, best['params']), 'val_r2_mean': best['val_r2_mean'],
            'seconds': {'stage1': t1 - t0, 'stage2': t2 - t1}}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=configs.DATASETS, default='D3')
    parser.add_argument('--model', choices=SPACES['D3'], default='Bio-GRU')
    parser.add_argument('--trials', type=int, default=120)
    parser.add_argument('--seed', type=int, default=42, help='seed of the TPE sampler')
    args = parser.parse_args()

    result = tune(args.dataset, args.model, args.trials, sampler_seed=args.seed)
    os.makedirs('results/tuning', exist_ok=True)
    name = f"{args.dataset}_{args.model.replace(' ', '_')}"
    json.dump(result, open(f'results/tuning/{name}.json', 'w'), indent=1)
    print(name, 'validation R2 %.4f' % result['val_r2_mean'], result['config'],
          '%.1f min' % (sum(result['seconds'].values()) / 60), flush=True)

"""Search for the Bio-GRU settings of one dataset with Optuna.

A trial trains one model (seed 42) and is scored by R2 on the validation period; the test period is not
evaluated here. The look-up table starting values are searched inside the bounds used by the model.
--select best    takes the trial with the highest validation R2
--select median  takes, for each parameter, the median over the k trials with the highest validation R2
The result is printed in the form used in configs.py and written to results/tuning_<dataset>.json.
"""
import argparse
import copy
import json
import statistics

import optuna

import configs
from biogru.experiment import run
from biogru.models import BOUNDS

STEP = {'RUEmax': 0.01, 'alpha_PAR': 0.001, 'T0': 0.1, 'T1': 0.1, 'T2': 0.1, 'SLA': 0.001, 'K_DV': 0.0001,
        'gammaGV': 0.01, 'percentLAM': 0.01, 'ST1': 1.0, 'ST2': 1.0, 'maxSEA': 0.01, 'NI': 0.01,
        'age': 0.01, 'wr': 0.01, 'gt': 0.01}
SPACE = {name: (lo, hi, STEP[name]) for name, (lo, hi) in BOUNDS.items()}
SPACE.update({'alpha': (0.0, 1.0, 0.01), 'lr_bio': (0.003, 0.02, 0.001),
              'hidden_size': (12, 32, 4), 'dropout': (0.05, 0.1, 0.01)})

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', choices=configs.DATASETS, default='D3')
parser.add_argument('--trials', type=int, default=120)
parser.add_argument('--seed', type=int, default=42, help='seed of the TPE sampler')
parser.add_argument('--select', choices=['best', 'median'], default='median')
parser.add_argument('--k', type=int, default=10)
args = parser.parse_args()
cfg = configs.DATASETS[args.dataset]


def with_params(p):
    c = copy.deepcopy(cfg)
    c['biogru'] = {k: p[k] for k in ('hidden_size', 'dropout', 'alpha', 'lr_bio')}
    c['init'] = {k: p[k] for k in BOUNDS}
    return c


def objective(trial):
    p = {}
    for name, (lo, hi, step) in SPACE.items():
        p[name] = trial.suggest_int(name, lo, hi, step=step) if name == 'hidden_size' \
            else trial.suggest_float(name, lo, hi, step=step)
    return run('Bio-GRU', with_params(p), runs=1, split='val')[0, 0]


def on_grid(value, lo, step):
    return round(lo + round((value - lo) / step) * step, 6)


optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(
    study_name=f'biogru_{args.dataset}_seed{args.seed}', storage=f'sqlite:///results/tuning_{args.dataset}.db',
    direction='maximize', load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=args.seed))
study.optimize(objective, n_trials=max(0, args.trials - len(study.trials)))

ranked = sorted(study.trials, key=lambda t: -t.value)
if args.select == 'best':
    chosen = dict(ranked[0].params)
else:
    chosen = {name: on_grid(statistics.median(t.params[name] for t in ranked[:args.k]), lo, step)
              for name, (lo, hi, step) in SPACE.items()}
    chosen['hidden_size'] = int(chosen['hidden_size'])

c = with_params(chosen)
print("'biogru':", c['biogru'])
print("'init':", c['init'])
print('validation R2 of the selected setting (seed 42): %.4f' % run('Bio-GRU', c, runs=1, split='val')[0, 0])
json.dump({'select': args.select, 'k': args.k, 'sampler_seed': args.seed, 'trials': len(study.trials),
           'biogru': c['biogru'], 'init': c['init']}, open(f'results/tuning_{args.dataset}.json', 'w'), indent=1)

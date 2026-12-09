"""Per-paddock Modvege calibration on the training period of one dataset.

Optuna (TPE, seed 42) searches the parameters that maximise R2 between the continuous simulation and GREEN.
The best parameters after each number of trials in BUDGETS are kept, with the time used up to that trial, so
one study gives the calibration for every budget. Results per paddock are written to baselines/modvege/out/<dataset>/
and collected in results/modvege_calibration_<dataset>.csv.

    python -m baselines.modvege.calibrate D1 --max-trials 1200    # the budget used in the paper
    python -m baselines.modvege.calibrate D3                      # 3,600 trials, records at 170 / 1,200 / 2,400 / 3,600
"""
import argparse
import json
import time
from pathlib import Path

import optuna
import pandas as pd
from joblib import Parallel, delayed

from .model import model_eval, param_names
from .simulate import TEST_YEAR, TRAIN_END, load_daily, simulate

BUDGETS = (170, 1200, 2400, 3600)


def sample(trial):
    whc = trial.suggest_int('WHC', 200, 600, step=1)
    maxsea = trial.suggest_float('maxSEA', 1.0, 1.5, step=0.01)
    return {
        'ST1': trial.suggest_float('ST1', 600, 1000, step=0.1),
        'ST2': trial.suggest_float('ST2', 1200, 1850, step=0.1),
        'NI': trial.suggest_float('NI', 0.35, 1.2, step=0.01),
        'WHC': whc,
        'WR': trial.suggest_float('WR', 0, whc, step=1),
        'minSEA': 2 - round(maxsea, 2),
        'maxSEA': maxsea,
        'alpha_PAR': trial.suggest_float('alpha_PAR', 0.035, 0.055, step=0.001),
        'T0': trial.suggest_float('T0', 2, 5, step=0.1),
        'T1': trial.suggest_float('T1', 8, 15, step=0.1),
        'T2': trial.suggest_float('T2', 18, 28, step=0.1),
        'SLA': trial.suggest_float('SLA', 0.019, 0.033, step=0.001),
        'LLS': trial.suggest_float('LLS', 500, 2100, step=1),
        'percentLAM': trial.suggest_float('percentLAM', 0.58, 0.78, step=0.01),
        'K_DV': trial.suggest_float('K_DV', 0.001, 0.004, step=0.0001),
        'KI_DV': trial.suggest_float('KI_DV', 0.0005, 0.004, step=0.0001),
        'RUEmax': trial.suggest_float('RUEmax', 1.0, 3.5, step=0.01),
        'gammaGV': trial.suggest_float('gammaGV', 0.2, 0.6, step=0.01),
    }


def as_list(p):
    """Parameters in the order of modvege(); the ones that are not calibrated are zero."""
    return [p.get(k, 0.0) for k in param_names]


def calibrate(pid, group, dataset, out_dir, budgets, seed=42):
    path = out_dir / f'{pid}.json'
    if path.exists():
        return json.load(open(path))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    train = group[group['DATE'].dt.year <= TRAIN_END[dataset]].reset_index(drop=True)
    tried, marks = {}, {}
    t0 = time.time()

    def objective(trial):
        p = sample(trial)
        tried[trial.number] = p
        d = simulate(train, as_list(p))
        return -model_eval(d['GREEN'].values, d['biomass'].values)[0]

    def mark(study, trial):
        if trial.number + 1 in budgets:
            marks[trial.number + 1] = (study.best_trial.number, time.time() - t0)

    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=max(budgets), callbacks=[mark])
    rows = [{'PADDOCK_ID': pid, 'Trials': b, 'Best trial': best, 'Seconds': round(seconds, 2), **tried[best]}
            for b, (best, seconds) in marks.items()]
    json.dump(rows, open(path, 'w'), indent=1)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=TEST_YEAR)
    parser.add_argument('--max-trials', type=int, default=max(BUDGETS))
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    budgets = tuple(b for b in BUDGETS if b <= args.max_trials)

    data = load_daily()
    data = data[data['DATE'].dt.year <= TEST_YEAR[args.dataset]]
    out_dir = Path('baselines/modvege/out') / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = {pid: g.reset_index(drop=True) for pid, g in data.groupby('PADDOCK_ID')}
    rows = Parallel(n_jobs=args.jobs)(delayed(calibrate)(pid, g, args.dataset, out_dir, budgets)
                                      for pid, g in groups.items())
    pd.DataFrame([r for paddock in rows for r in paddock]).to_csv(
        f'results/modvege_calibration_{args.dataset}.csv', index=False)

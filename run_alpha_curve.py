"""Validation and test R2 of Bio-GRU against the biophysical loss weight (alpha).

Every run is scored on both periods; the other settings are those of configs.py. The GRU backbone
(no biophysical terms) is the reference.
Writes results/alpha_curve_<dataset>.csv (one row per alpha) and _runs.csv (one row per run).
"""
import argparse

import pandas as pd

import configs
from pipeline.data import AVG15, get_eval_data, load_data
from pipeline.experiment import tables, train_one
from pipeline.train import evaluate

ALPHAS = [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]


def summarise(runs):
    g = runs.groupby(['Model', 'alpha'], dropna=False, sort=False)[['R2 val', 'R2 test']].agg(['mean', 'std'])
    g.columns = ['R2 val', 'SD val', 'R2 test', 'SD test']
    return g.round(4).reset_index()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=configs.DATASETS, default='D2')
    args = parser.parse_args()
    cfg = configs.DATASETS[args.dataset]
    b = cfg['biogru']
    df, calibrated, n = load_data(*tables(), cfg['test'][0][0], configs.N_PADDOCKS)

    rows = []
    for name, alpha in [('GRU', None)] + [('Bio-GRU', a) for a in sorted(set(ALPHAS + [b['alpha']]))]:
        for k in range(configs.RUNS):
            model, paddocks = train_one(name, cfg, df, calibrated, n, 42 + k, cfg['lookback'], cfg['eta'],
                                        b['eta_bio'], b['alpha'] if alpha is None else alpha, AVG15)
            row = {'Model': name, 'alpha': alpha, 'Seed': 42 + k}
            for split in ('val', 'test'):
                X, y, label_range, ids = get_eval_data(paddocks, split)
                row[f'R2 {split}'] = evaluate(model, X, y, label_range, ids)[0]
            rows.append(row)
        print(name, alpha, flush=True)

    runs = pd.DataFrame(rows)
    runs.round(6).to_csv(f'results/alpha_curve_{args.dataset}_runs.csv', index=False)
    summarise(runs).to_csv(f'results/alpha_curve_{args.dataset}.csv', index=False)

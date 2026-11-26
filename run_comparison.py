"""Bio-GRU against the baselines on one dataset (Tables 4-6): mean and SD over runs, paired t-test on R2."""
import argparse

import pandas as pd
from scipy.stats import ttest_rel

import configs
from biogru.experiment import run, summary

BASELINES = ['GC-LSTM', 'RNN-TCN', '1D-CNN', 'BI-LSTM', 'Linear Regression', 'Random Forest', 'XGBoost',
             'Bootstrapped Bagging']

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', choices=configs.DATASETS, default='D3')
parser.add_argument('--models', nargs='*', default=BASELINES)
args = parser.parse_args()
cfg = configs.DATASETS[args.dataset]

reference = run('Bio-GRU', cfg)
rows = []
for name in ['Bio-GRU'] + args.models:
    scores = reference if name == 'Bio-GRU' else run(name, cfg)
    mean, sd = summary(scores)
    row = {'Model': name}
    for metric, m, s in zip(['R2', 'RMSE', 'MAE', 'SMAPE'], mean, sd):
        row[metric] = f'{m:.3f} ± {s:.3f}'
    # runs are paired by seed; for a model with identical runs this is a one-sample test against its score
    row['p (R2)'] = '-' if name == 'Bio-GRU' else f'{ttest_rel(reference[:, 0], scores[:, 0]).pvalue:.4f}'
    rows.append(row)
    print(row, flush=True)

pd.DataFrame(rows).to_csv(f'results/comparison_{args.dataset}.csv', index=False)

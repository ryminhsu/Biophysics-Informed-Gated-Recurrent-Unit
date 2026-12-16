"""Bio-GRU against the baselines on one dataset (Tables 6-8): mean and SD over runs, paired t-test on R2.
A model whose runs are identical (Linear Regression, XGBoost) is given as a single value.
The scores of every run are also written (results/comparison_<dataset>_runs.csv)."""
import argparse

import pandas as pd
from scipy.stats import ttest_1samp, ttest_rel

import configs
from pipeline.experiment import cells, modvege_scores, run

BASELINES = ['GC-LSTM', 'RNN-TCN', '1D-CNN', 'BI-LSTM', 'Linear Regression', 'Random Forest', 'XGBoost',
             'Bootstrapped Bagging']

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', choices=configs.DATASETS, default='D3')
parser.add_argument('--models', nargs='*', default=BASELINES)
args = parser.parse_args()
cfg = configs.DATASETS[args.dataset]

reference = run('Bio-GRU', cfg)
rows, runs = [], []
for name in ['Bio-GRU'] + args.models:
    scores = reference if name == 'Bio-GRU' else run(name, cfg)
    row = {'Model': name, **dict(zip(['R2', 'RMSE', 'MAE', 'SMAPE'], cells(scores)))}
    # runs are paired by seed; for a model with identical runs this is a one-sample test against its score
    row['p (R2)'] = '-' if name == 'Bio-GRU' else f'{ttest_rel(reference[:, 0], scores[:, 0]).pvalue:.4f}'
    rows.append(row)
    runs += [{'Model': name, 'Seed': 42 + k, 'R2': r[0], 'RMSE': r[1], 'MAE': r[2], 'SMAPE': r[3]}
             for k, r in enumerate(scores)]
    print(row, flush=True)

# Modvege has one score: 15-day forecasts with the parameters calibrated per paddock on the training period.
# Its p-value is the one-sample t-test of the Bio-GRU runs against that score.
modvege = modvege_scores(cfg)
rows.append({'Model': 'Modvege', **{m: f'{v:.3f}' for m, v in zip(['R2', 'RMSE', 'MAE', 'SMAPE'], modvege)},
             'p (R2)': f'{ttest_1samp(reference[:, 0], modvege[0]).pvalue:.4f}'})
print(rows[-1], flush=True)

pd.DataFrame(rows).to_csv(f'results/comparison_{args.dataset}.csv', index=False)
pd.DataFrame(runs).round(4).to_csv(f'results/comparison_{args.dataset}_runs.csv', index=False)

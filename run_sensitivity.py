"""One-factor-at-a-time sensitivity of Bio-GRU (Appendix B): hyperparameters and +-20 % changes of the
look-up table starting values. A value outside its bounds is clipped when it is encoded."""
import argparse

import pandas as pd

import configs
from biogru.experiment import run, summary

HYPER = {
    'lookback': [2, 4, 6, 8, 10, 12],
    'alpha': [0.1, 0.3, 0.5, 0.6, 0.7, 0.9, 1.0],
    'lr_bio': [0.003, 0.005, 0.01, 0.012, 0.015, 0.02],
    'lr': [0.002, 0.004, 0.006, 0.008, 0.01, 0.015],
}

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', choices=configs.DATASETS, default='D3')
args = parser.parse_args()
cfg = configs.DATASETS[args.dataset]

base = round(summary(run('Bio-GRU', cfg))[0][0], 3)
rows = []


def record(group, name, value, **options):
    r2 = round(summary(run('Bio-GRU', cfg, **options))[0][0], 3)
    rows.append({'Group': group, 'Parameter': name, 'Value': value, 'R2': f'{r2:.3f}',
                 'Delta R2': f'{r2 - base:.3f}', 'Impact (%)': f'{100 * (r2 - base) / base:.1f}'})
    print(rows[-1], flush=True)


for name, values in HYPER.items():
    for v in values:
        record('hyperparameter', name, v, **{name: v})

for name, start in cfg['init'].items():
    for factor in (0.8, 1.2):
        v = round(start * factor, 4)
        record('look-up table', name, v, init={name: v})

pd.DataFrame(rows).to_csv(f'results/sensitivity_{args.dataset}.csv', index=False)

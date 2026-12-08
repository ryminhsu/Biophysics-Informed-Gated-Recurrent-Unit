"""One-factor-at-a-time sensitivity of Bio-GRU (Figure 9, Tables S2 and S3 of the Supplementary Material):
hyperparameters and +-20 % changes of the look-up table starting values. A changed starting value stays inside
its search range (tuned values) or 5 % of the range away from its bounds (other values)."""
import argparse
import json

import numpy as np
import pandas as pd

import configs
from biogru.models import BOUNDS
from pipeline.experiment import run, summary

HYPER = {
    'lookback': [2, 4, 6, 8, 10, 12],
    'alpha': [0.1, 0.3, 0.5, 0.6, 0.7, 0.9, 1.0],
    'eta_bio': [0.003, 0.005, 0.01, 0.012, 0.015, 0.02],
    'eta': [0.002, 0.004, 0.006, 0.008, 0.01, 0.015],
}

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', choices=configs.DATASETS, default='D3')
parser.add_argument('--split', choices=['test', 'val'], default='test')
args = parser.parse_args()
cfg = configs.DATASETS[args.dataset]
space = json.load(open('search_spaces.json'))[args.dataset]['Bio-GRU']


def r2(**options):
    mean, sd = summary(run('Bio-GRU', cfg, split=args.split, **options))
    return mean[0], sd[0]


base, base_sd = r2()
rows = [{'Group': 'base', 'Parameter': '-', 'Value': '-', 'R2': f'{base:.3f}', 'SD': f'{base_sd:.3f}',
         'Delta R2': '0.000', 'Impact (%)': '0.0'}]


def record(group, name, value, **options):
    mean, sd = r2(**options)
    rows.append({'Group': group, 'Parameter': name, 'Value': value, 'R2': f'{mean:.3f}', 'SD': f'{sd:.3f}',
                 'Delta R2': f'{mean - base:.3f}', 'Impact (%)': f'{100 * (mean - base) / base:.1f}'})
    print(rows[-1], flush=True)


for name, values in HYPER.items():
    for v in values:
        record('hyperparameter', name, v, **{name: v})

for name, start in cfg['init'].items():
    lo, hi = BOUNDS[name]
    lo, hi = space[name][1:3] if name in space else (lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo))
    for factor in (0.8, 1.2):
        v = round(float(np.clip(start * factor, lo, hi)), 6)
        record('look-up table', name, v, init={name: v})

suffix = '' if args.split == 'test' else '_val'
pd.DataFrame(rows).to_csv(f'results/sensitivity_{args.dataset}{suffix}.csv', index=False)

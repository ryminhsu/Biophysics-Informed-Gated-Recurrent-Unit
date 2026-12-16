"""Ablation of Bio-GRU components on one dataset (Tables 9-11)."""
import argparse

import pandas as pd

import configs
from pipeline.experiment import run, summary

VARIANTS = [
    ('Bio-GRU (complete)', 'Bio-GRU', {}),
    ('w/o biophysical constraints (GRU only)', 'GRU', {}),
    ('paddock-wise scaling -> global scaling', 'Bio-GRU', {'scaling': 'global'}),
    ('w/o radiation conversion', 'Bio-GRU', {'par_conversion': False}),
    ('w/o 15-day climate aggregation', 'Bio-GRU', {'aggregated': False}),
    ('look-up table started from Modvege calibration (Bio-GRU-C)', 'Bio-GRU-C', {}),
]

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', choices=configs.DATASETS, default='D3')
args = parser.parse_args()
cfg = configs.DATASETS[args.dataset]

rows, full = [], None
for label, model, options in VARIANTS:
    mean, sd = summary(run(model, cfg, **options))
    r2 = round(mean[0], 3)
    full = r2 if full is None else full
    rows.append({'Variant': label, 'R2': f'{mean[0]:.3f} ± {sd[0]:.3f}',
                 'Delta R2': f'{full - r2:.3f}', 'Contribution (%)': f'{100 * (full - r2) / full:.2f}'})
    print(rows[-1], flush=True)

pd.DataFrame(rows).to_csv(f'results/ablation_{args.dataset}.csv', index=False)

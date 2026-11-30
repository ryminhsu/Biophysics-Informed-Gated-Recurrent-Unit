"""Fine-tuning time of Bio-GRU for subsets of 15 to 94 paddocks (scalability figure), D3.

The time covers the whole selection: 120 Optuna trials and the 10-seed re-run of the five best settings.
The ten runs of the selected setting are the final model, so no further training is timed.
Run on an idle machine. Modvege calibration times (2,400 trials per paddock) were measured separately.
"""
import pandas as pd

from tune import tune

MODVEGE_MINUTES = {15: 192.44, 30: 378.56, 45: 559.46, 60: 729.00, 75: 896.11, 94: 1094.42}

rows = []
for n, modvege in MODVEGE_MINUTES.items():
    s = tune('D3', 'Bio-GRU', n_paddocks=n)['seconds']
    total = (s['stage1'] + s['stage2']) / 60
    rows.append({'Paddocks': n, 'Stage 1 (min)': round(s['stage1'] / 60, 2), 'Stage 2 (min)': round(s['stage2'] / 60, 2),
                 'Bio-GRU (min)': round(total, 2), 'Modvege (min)': modvege, 'Speed-up': round(modvege / total)})
    print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv('results/scalability_D3.csv', index=False)

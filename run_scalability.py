"""Fine-tuning time of Bio-GRU for subsets of 15 to 94 paddocks (scalability figure), D3.

The time covers the whole selection: 120 Optuna trials and the 10-seed re-run of the five best settings.
The ten runs of the selected setting are the final model, so no further training is timed.
Run on an idle machine. The Modvege calibration times were measured separately (sum of the per-paddock times
of the first n paddocks, 2,400 and 170 trials per paddock).
"""
import pandas as pd

from tune import tune

MODVEGE_MINUTES = {15: 145.98, 30: 293.27, 45: 441.60, 60: 588.37, 75: 733.11, 94: 926.97}
MODVEGE_MINUTES_170 = {15: 7.43, 30: 14.95, 45: 24.06, 60: 31.60, 75: 39.25, 94: 48.98}

rows = []
for n, modvege in MODVEGE_MINUTES.items():
    s = tune('D3', 'Bio-GRU', n_paddocks=n)['seconds']
    total = (s['stage1'] + s['stage2']) / 60
    rows.append({'Paddocks': n, 'Stage 1 (min)': round(s['stage1'] / 60, 2), 'Stage 2 (min)': round(s['stage2'] / 60, 2),
                 'Bio-GRU (min)': round(total, 2), 'Modvege (min)': modvege, 'Speed-up': round(modvege / total),
                 'Modvege, 170 trials (min)': MODVEGE_MINUTES_170[n],
                 'Ratio, 170 trials': round(MODVEGE_MINUTES_170[n] / total, 1)})
    print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv('results/scalability_D3.csv', index=False)

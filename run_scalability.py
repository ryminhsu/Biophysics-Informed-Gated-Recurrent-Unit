"""Fine-tuning time of Bio-GRU for subsets of 15 to 94 paddocks (scalability figure), D3.

The time covers the whole selection: 120 Optuna trials and the 10-seed re-run of the five best settings.
The ten runs of the selected setting are the final model, so no further training is timed.
Run on an idle machine. The Modvege time is the sum of the per-paddock calibration times of the first n paddocks
(sorted by PADDOCK_ID) in results/modvege_calibration_D3.csv, with the selected number of trials
(baselines.modvege.export.TRIALS) and with 170 trials.
"""
import pandas as pd

from baselines.modvege.export import TRIALS
from tune import tune

PADDOCKS = [15, 30, 45, 60, 75, 94]


def modvege_minutes(trials):
    c = pd.read_csv('results/modvege_calibration_D3.csv')
    x = c[c['Trials'] == trials].sort_values('PADDOCK_ID')['Seconds'].values
    return {n: round(x[:n].sum() / 60, 2) for n in PADDOCKS}


if __name__ == '__main__':
    selected, short = modvege_minutes(TRIALS), modvege_minutes(170)
    rows = []
    for n in PADDOCKS:
        s = tune('D3', 'Bio-GRU', n_paddocks=n)['seconds']
        total = (s['stage1'] + s['stage2']) / 60
        rows.append({'Paddocks': n, 'Stage 1 (min)': round(s['stage1'] / 60, 2),
                     'Stage 2 (min)': round(s['stage2'] / 60, 2), 'Bio-GRU (min)': round(total, 2),
                     'Modvege (min)': selected[n], 'Speed-up': round(selected[n] / total),
                     'Modvege, 170 trials (min)': short[n], 'Ratio, 170 trials': round(short[n] / total, 1)})
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv('results/scalability_D3.csv', index=False)

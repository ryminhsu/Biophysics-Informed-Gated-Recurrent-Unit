"""Modvege forecasts and variables from the calibrated parameters (results/modvege_calibration_<dataset>.csv).

Writes, for the calibration with TRIALS trials per paddock:
data/modvege_parameters.csv   calibrated parameters per paddock and dataset (YEAR = test year)
data/modvege_variables.csv    Modvege variables of the re-initialised simulation (inputs of GC-LSTM)
data/modvege_agb.csv          15-day forecasts, one column per dataset (Modvege row of Tables 6-8)
and results/modvege_budgets_D3.csv: calibration time and R2 of the forecasts for every budget on D3 (Table 12).

    python -m baselines.modvege.export
"""
import pandas as pd
from joblib import Parallel, delayed

from .calibrate import as_list
from .model import model_eval
from .simulate import TEST_YEAR, TRAIN_END, VARS, forecast, load_daily

TRIALS = 1200          # highest validation R2 of the forecasts on D3
SETUP = ['PADDOCK_ID', 'Trials', 'Best trial', 'Seconds']


def forecasts(dataset, calib, daily):
    """Forecasts of all paddocks for one dataset and one row of the calibration per paddock."""
    daily = daily[daily['DATE'].dt.year <= TEST_YEAR[dataset]]
    groups = {pid: g.reset_index(drop=True) for pid, g in daily.groupby('PADDOCK_ID')}
    frames = Parallel(n_jobs=8)(
        delayed(forecast)(groups[r['PADDOCK_ID']], as_list(r.drop(SETUP).to_dict())) for _, r in calib.iterrows())
    return pd.concat([f.assign(PADDOCK_ID=pid) for f, pid in zip(frames, calib['PADDOCK_ID'])], ignore_index=True)


def r2_by_period(dataset, f):
    year = f['DATE'].dt.year
    periods = {'train': year <= TRAIN_END[dataset], 'validation': year == TEST_YEAR[dataset] - 1,
               'test': year == TEST_YEAR[dataset]}
    return {f'R2 {p}': round(model_eval(f.loc[m, 'GREEN'], f.loc[m, 'forecast'])[0], 3) for p, m in periods.items()}


if __name__ == '__main__':
    daily = load_daily()
    params, variables, agb = [], [], None
    for dataset, year in TEST_YEAR.items():
        calib = pd.read_csv(f'results/modvege_calibration_{dataset}.csv')
        selected = calib[calib['Trials'] == TRIALS]
        f = forecasts(dataset, selected, daily)
        out = f.rename(columns={'DATE': 'OBSERVATION_DATE'})
        params.append(selected.drop(columns=['Trials', 'Best trial', 'Seconds']))
        params[-1].insert(1, 'YEAR', year)
        variables.append(out[['PADDOCK_ID', 'OBSERVATION_DATE'] + sorted(VARS)])
        variables[-1].insert(1, 'YEAR', year)
        column = out[['PADDOCK_ID', 'OBSERVATION_DATE', 'forecast']].rename(columns={'forecast': dataset})
        agb = column if agb is None else agb.merge(column, on=['PADDOCK_ID', 'OBSERVATION_DATE'], how='outer')

        if dataset == 'D3':
            rows = []
            for trials, c in calib.groupby('Trials'):
                seconds = c['Seconds'][c['Seconds'] < 3 * c['Seconds'].median()]     # drops interrupted timings
                rows.append({'Trials': trials, 'Minutes per paddock': round(seconds.mean() / 60, 2),
                             'Minutes, 94 paddocks': round(seconds.mean() / 60 * len(c), 1),
                             **r2_by_period('D3', f if trials == TRIALS else forecasts('D3', c, daily))})
            pd.DataFrame(rows).to_csv('results/modvege_budgets_D3.csv', index=False)

    pd.concat(params).to_csv('data/modvege_parameters.csv', index=False)
    pd.concat(variables).to_csv('data/modvege_variables.csv', index=False, float_format='%.6g')
    agb.sort_values(['PADDOCK_ID', 'OBSERVATION_DATE']).to_csv('data/modvege_agb.csv', index=False, float_format='%.2f')

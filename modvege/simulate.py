"""Modvege runs for one paddock, from the first GREEN observation of 2018 to the end of the data.

Each year is one call of model.modvege. GV, DV and their ages are carried over at 1 January, and the simulated
biomass of the green vegetative compartment (GV) is compared with GREEN.

simulate(): continuous simulation, used for calibration.
forecast(): 15-day forecasts. At every observation date t, GV is replaced by GREEN(t) and the simulated GV at the
            next observation date is the forecast. DV, ages, water reserve and temperature sum are not reset.
"""
import numpy as np
import pandas as pd

from .model import columns, modvege, param_names

I_WGV, I_WDV = param_names.index('W_GV'), param_names.index('W_DV')
I_AGV, I_ADV = param_names.index('init_AGE_GV'), param_names.index('init_AGE_DV')
# positions of the Modvege variables in the output of modvege()
VARS = {'GRO': 6, 'GV_AGE': 9, 'SEA': 13, 'TEMP': 14, 'ENV': 15, 'PGRO': 16, 'SEN': 18}
TRAIN_END = {'D1': 2020, 'D2': 2021, 'D3': 2022}
TEST_YEAR = {'D1': 2022, 'D2': 2023, 'D3': 2024}


def load_daily(path='data/daily.csv'):
    df = pd.read_csv(path, parse_dates=['DATE'])
    return df.sort_values(['PADDOCK_ID', 'DATE']).reset_index(drop=True)


def weather_matrix(daily):
    w = pd.DataFrame(columns=columns)
    w['DOY'] = daily['DOY']
    w['TEMPERATURE'] = (daily['MAX_TEMP'] + daily['MIN_TEMP']) / 2
    w[['PARi', 'PP', 'PET']] = daily[['RADIATION', 'DAILY_RAIN', 'ET_TALL_CROP']]
    w['PARi'] = w['PARi'] * 0.45
    w[['eta', 'lai', 'gcut_height', 'grazing_animal_count', 'grazing_avg_animal_weight']] = 0
    return w.values.astype(float)


def _years(group, params, reinitialise):
    """One modvege() call per year; yields the observation rows of the year and the outputs of the model."""
    group = group.copy()
    group['YEAR'] = group['DATE'].dt.year
    group['DOY'] = group['DATE'].dt.dayofyear
    p = list(params)
    sumT_offset = 0
    for year, g in group.groupby('YEAR'):
        enddoy = 367 if year % 4 == 0 else 366
        g = g.reset_index(drop=True)
        obs = g[g['GREEN'].notna()]
        if year == 2018:
            first = obs.index[0]
            p[I_WGV] = g.iloc[first]['GREEN']
            sub = g.iloc[:first + 1]
            sumT_offset = ((sub['MAX_TEMP'] + sub['MIN_TEMP']) / 2 - 0.55).sum()
            obs = obs[1:]
            g = g.iloc[first + 1:].reset_index(drop=True)
            enddoy -= first + 1
            offset = first + 2
        else:
            offset = 1
        idx = (obs['DOY'] - offset + 1).values           # loop index of each observation day
        reset = dict(zip(idx.tolist(), obs['GREEN'].tolist())) if reinitialise else None
        o = modvege(p, weather_matrix(g), 1, enddoy, sumT_offset, reset)
        yield obs, idx, o
        p[I_WGV], p[I_WDV], p[I_AGV], p[I_ADV] = o[0][-1], o[1][-1], o[9][-1], o[11][-1]


def simulate(group, params):
    """DATE, GREEN and the simulated GV biomass at every observation date after the first."""
    out = []
    for obs, idx, o in _years(group, params, False):
        gv = np.asarray(o[0], dtype=float) + np.asarray(o[2], dtype=float)
        out.append(pd.DataFrame({'DATE': obs['DATE'].values, 'GREEN': obs['GREEN'].values, 'biomass': gv[idx - 1]}))
    return pd.concat(out, ignore_index=True)


def forecast(group, params):
    """DATE, GREEN, the 15-day forecast and the Modvege variables at every observation date after the first.
    The values of a date are stored before GV is replaced on that date, so they use GREEN up to the previous
    observation only."""
    out = []
    for obs, idx, o in _years(group, params, True):
        out.append(pd.DataFrame({'DATE': obs['DATE'].values, 'GREEN': obs['GREEN'].values,
                                 'forecast': np.asarray(o[0], dtype=float)[idx - 1],
                                 **{k: np.asarray(o[i], dtype=float)[idx - 1] for k, i in VARS.items()}}))
    return pd.concat(out, ignore_index=True)

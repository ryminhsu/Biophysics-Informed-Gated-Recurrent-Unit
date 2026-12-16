"""Data loading, scaling and window construction."""
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

LABEL = ['GREEN']
DAILY = ['DAILY_RAIN', 'MAX_TEMP', 'MIN_TEMP', 'RADIATION', 'ET_TALL_CROP', 'RH_TMAX', 'RH_TMIN']
AVG15 = ['15D_AVG_DAILY_RAIN', '15D_AVG_MAX_TEMP', '15D_AVG_MIN_TEMP', '15D_AVG_RADIATION',
         '15D_AVG_ET_TALL_CROP', '15D_AVG_RH_TMAX', '15D_AVG_RH_TMIN']
MODVEGE_VARS = ['GRO', 'PGRO', 'SEN', 'GV_AGE', 'ENV']   # simulated by the calibrated Modvege, inputs of GC-LSTM
# calibrated Modvege parameters: column in the file -> name in the look-up table
MODVEGE_PARAMS = {'RUEmax': 'RUEmax', 'alpha_PAR': 'alpha_PAR', 'T0': 'T0', 'T1': 'T1', 'T2': 'T2', 'SLA': 'SLA',
                  'K_DV': 'K', 'gammaGV': 'gamma', 'percentLAM': 'percentLAM', 'ST1': 'ST1', 'ST2': 'ST2',
                  'maxSEA': 'maxSEA', 'NI': 'NI'}
PAR_FRACTION = 0.45   # share of solar radiation that is photosynthetically active


def read_tables(data_dir, files):
    obs = pd.read_csv(f"{data_dir}/{files['observations']}", parse_dates=['OBSERVATION_DATE'])
    calib = pd.read_csv(f"{data_dir}/{files['modvege_params']}")
    sim = pd.read_csv(f"{data_dir}/{files['modvege_vars']}", parse_dates=['OBSERVATION_DATE'])
    return obs, calib, sim


def load_data(obs, calib, sim, year, n_paddocks=None, par_conversion=True):
    """Merge the tables for one dataset.

    obs: 15-day records per paddock (GREEN, climate, SumT); calib: Modvege parameters calibrated per paddock
    and sim: Modvege variables per paddock and date, both for the dataset whose test year is `year`.
    Returns the merged frame, the calibrated parameters per paddock and the number of paddocks.
    """
    obs = obs[obs['OBSERVATION_DATE'].dt.year >= 2018].reset_index(drop=True)
    first_2018 = obs[obs['OBSERVATION_DATE'].dt.year == 2018].groupby('PADDOCK_ID')['OBSERVATION_DATE'].idxmin().values
    obs = obs.drop(first_2018).reset_index(drop=True)

    if n_paddocks is not None:
        keep = obs['PADDOCK_ID'].unique()[:n_paddocks]
        obs = obs[obs['PADDOCK_ID'].isin(keep)].reset_index(drop=True)

    df = obs.merge(calib[calib['YEAR'] == year], how='inner', on='PADDOCK_ID')
    df = df.merge(sim, how='inner', on=['PADDOCK_ID', 'YEAR', 'OBSERVATION_DATE'])
    df['PADDOCK_ID_ENCODED'] = LabelEncoder().fit_transform(df['PADDOCK_ID'])
    n = df['PADDOCK_ID_ENCODED'].nunique()

    if par_conversion:
        df['RADIATION'] *= PAR_FRACTION
        df['15D_AVG_RADIATION'] *= PAR_FRACTION

    calibrated = df[['PADDOCK_ID_ENCODED'] + list(MODVEGE_PARAMS)].groupby('PADDOCK_ID_ENCODED').first().sort_index()
    calibrated = {name: calibrated[c].values.astype(np.float32) for c, name in MODVEGE_PARAMS.items()}

    cols = LABEL + DAILY + AVG15 + MODVEGE_VARS + ['OBSERVATION_DATE', 'PADDOCK_ID', 'PADDOCK_ID_ENCODED', 'SumT']
    return df[cols].copy(), calibrated, n


def date_mask(dates, start, end):
    """start and end are (year, month); both months are included."""
    lo = pd.Timestamp(year=start[0], month=start[1], day=1)
    hi = pd.Timestamp(year=end[0], month=end[1], day=1) + pd.offsets.MonthEnd(0)
    return (dates >= lo) & (dates <= hi)


def make_windows(features, aux, lookback):
    X, y, bp = [], [], []
    for i in range(len(features) - lookback):
        X.append(features[i: i + lookback])
        y.append(features[i + lookback: i + lookback + 1, 0])
        bp.append(aux[i: i + lookback])
    return np.array(X), np.array(y), np.array(bp)


def create_datasets(df, lookback, train, val, test, extra=AVG15, scaling='paddock', sequence=True, holdout=None):
    """Scaled windows for the three periods.

    Scalers are fitted on the training period only (per paddock, or over all paddocks with scaling='global').
    A window belongs to the period of its target date, so the first test forecast uses the last `lookback`
    observations of the validation period as inputs.
    holdout: paddock indices kept out of training and validation; the test tensors then hold only these
    paddocks, and a global scaler is fitted on the remaining ones.
    Returns (X, y, bp) tensors for train / val / test and a dict with the windows and scaler of each paddock;
    bp holds SumT and the paddock index for every step of the window.
    """
    df = df.copy()
    features = LABEL + DAILY + list(extra)
    holdout = set() if holdout is None else set(holdout)

    shared = None
    if scaling == 'global':
        rows = date_mask(df['OBSERVATION_DATE'], *train) & ~df['PADDOCK_ID_ENCODED'].isin(holdout)
        shared = MinMaxScaler(feature_range=(-1, 1))
        shared.fit(df.loc[rows, features])

    parts = {'train': [], 'val': [], 'test': []}
    paddocks = {}
    for pid, group in df.groupby('PADDOCK_ID_ENCODED'):
        group = group.reset_index(drop=True)
        if shared is None:
            scaler = MinMaxScaler(feature_range=(-1, 1))
            scaler.fit(group.loc[date_mask(group['OBSERVATION_DATE'], *train), features])
        else:
            scaler = shared
        group[features] = scaler.transform(group[features])
        group = group.sort_values('OBSERVATION_DATE')

        X, y, bp = make_windows(group[features].values, group[['SumT', 'PADDOCK_ID_ENCODED']].values, lookback)
        target_dates = group['OBSERVATION_DATE'].iloc[lookback: lookback + len(X)]
        if not sequence:
            X = X.reshape(X.shape[0], -1)

        paddocks[pid] = {'scaler': scaler}
        for name, period in (('train', train), ('val', val), ('test', test)):
            m = date_mask(target_dates, *period)
            paddocks[pid][name] = {'X': torch.tensor(X[m], dtype=torch.float32),
                                   'y': torch.tensor(y[m], dtype=torch.float32),
                                   'date': target_dates[m]}
            wanted = (pid in holdout) == (name == 'test') if holdout else True
            if any(m) and wanted:
                parts[name].append((X[m], y[m], bp[m]))

    def stack(chunks):
        return tuple(torch.tensor(np.concatenate(a), dtype=torch.float32) for a in zip(*chunks))

    return stack(parts['train']), stack(parts['val']), stack(parts['test']), paddocks


def get_eval_data(paddocks, split, only=None):
    """All windows of one split (optionally of the paddocks in `only`) with the label range of each sample
    (for back-scaling) and its paddock index."""
    X, y, ids, lo, hi = [], [], [], [], []
    for pid, d in paddocks.items():
        if only is not None and pid not in only:
            continue
        n = d[split]['y'].shape[0]
        X.append(d[split]['X'])
        y.append(d[split]['y'])
        ids.extend(np.repeat(pid, n))
        lo.extend(np.repeat(d['scaler'].data_min_[0], n))
        hi.extend(np.repeat(d['scaler'].data_max_[0], n))
    return torch.cat(X), torch.cat(y), (np.array(lo)[:, None], np.array(hi)[:, None]), torch.tensor(ids)


def minmax_scale(v, vmin, vmax):
    return 2 * (v - vmin) / (vmax - vmin) - 1


def minmax_inverse(v, vmin, vmax):
    return (v + 1) / 2 * (vmax - vmin) + vmin

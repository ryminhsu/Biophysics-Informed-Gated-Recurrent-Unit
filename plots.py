"""Figures of the paper, drawn from the files in results/."""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

import configs

MODEL_STYLES = {
    'Bio-GRU': {'color': '#2E86C1', 'linewidth': 1.8, 'linestyle': '-', 'alpha': 1.0},
    'Modvege': {'color': '#EAB308', 'linewidth': 1.6, 'linestyle': '--', 'alpha': 0.95},
    'GC-LSTM': {'color': '#10B981', 'linewidth': 1.3, 'linestyle': '-', 'alpha': 0.85},
    'BI-LSTM': {'color': '#10B981', 'linewidth': 1.3, 'linestyle': '-', 'alpha': 0.85},
    'RNN-TCN': {'color': '#10B981', 'linewidth': 1.3, 'linestyle': '-', 'alpha': 0.85},
    '1D-CNN': {'color': '#10B981', 'linewidth': 1.3, 'linestyle': '-', 'alpha': 0.85},
    'ARIMA': {'color': '#7C3AED', 'linewidth': 1.2, 'linestyle': '-.', 'alpha': 0.9},
    'ARIMAX': {'color': '#7C3AED', 'linewidth': 1.2, 'linestyle': '-.', 'alpha': 0.9},
    'XGBoost': {'color': '#B91C1C', 'linewidth': 1.0, 'linestyle': '-', 'alpha': 0.85},
    'Linear Regression': {'color': '#B91C1C', 'linewidth': 1.1, 'linestyle': '-', 'alpha': 0.7},
    'Random Forest': {'color': '#B91C1C', 'linewidth': 1.0, 'linestyle': '-', 'alpha': 0.85},
    'Bootstrapped Bagging': {'color': '#B91C1C', 'linewidth': 1.0, 'linestyle': '-', 'alpha': 0.85},
}
PERIODS = {'train': ('Training', '#F1F5F9', '#475569'), 'val': ('Validation', '#E0F2FE', '#0369A1'),
           'test': ('Test', '#FEF3C7', '#B45309')}
PARAM_LABELS = {
    'lookback': r'$W$', 'alpha': r'$\alpha$', 'eta': r'$\eta$', 'eta_bio': r'$\eta_{\mathrm{bio}}$',
    'RUEmax': r'$\theta_{\mathrm{RUE}_{\max}}$', 'alpha_PAR': r'$\theta_{\alpha_{\mathrm{PAR}}}$',
    'T0': r'$\theta_{T_0}$', 'T1': r'$\theta_{T_1}$', 'T2': r'$\theta_{T_2}$', 'SLA': r'$\theta_{\mathrm{SLA}}$',
    'K': r'$\theta_K$', 'gamma': r'$\theta_{\gamma}$', 'percentLAM': r'$\theta_{\%\mathrm{LAM}}$',
    'ST1': r'$\theta_{\mathrm{ST}_1}$', 'ST2': r'$\theta_{\mathrm{ST}_2}$',
    'maxSEA': r'$\theta_{\mathrm{maxSEA}}$ (Coupled $\theta_{\mathrm{minSEA}}$)',
    'NI': r'$\theta_{\mathrm{NI}}$', 'AGE': r'$\theta_{\mathrm{AGE}}$', 'W': r'$\theta_W$', 'beta': r'$\beta$',
}


def paddock_distribution(dpi=100, save=None):
    """Figure 1: paddocks per farm, and mean annual rainfall and temperature of every paddock (2018-2024).
    Colours are the five folds of run_holdout.py; the folds are formed from the farms only."""
    daily = pd.read_csv('data/daily.csv', usecols=['PADDOCK_ID', 'DATE', 'DAILY_RAIN', 'MAX_TEMP', 'MIN_TEMP'],
                        parse_dates=['DATE'])
    daily = daily[(daily['DATE'] >= '2018-01-01') & (daily['DATE'] <= '2024-12-31')]
    rain = daily.groupby(['PADDOCK_ID', daily['DATE'].dt.year])['DAILY_RAIN'].sum().groupby('PADDOCK_ID').mean()
    temp = ((daily['MAX_TEMP'] + daily['MIN_TEMP']) / 2).groupby(daily['PADDOCK_ID']).mean()
    fold = pd.read_csv('results/holdout_D3_forecasts.csv', usecols=['PADDOCK_ID', 'Fold']).drop_duplicates()
    farm = pd.read_csv('data/paddock_farm.csv').set_index('PADDOCK_ID')['FARM_ID']
    p = pd.DataFrame({'rain': rain, 'temp': temp, 'fold': fold.set_index('PADDOCK_ID')['Fold'], 'farm': farm}).dropna()
    colours = ['#2E86C1', '#B45309', '#10B981', '#7C3AED', '#64748B']
    markers = ['o', 's', '^', 'D', 'v']

    with plt.style.context('seaborn-v0_8-whitegrid'), plt.rc_context({'font.sans-serif': ['Arial', 'Helvetica'],
                                                                      'axes.edgecolor': '#D3D3D3'}):
        fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.9), dpi=dpi, gridspec_kw={'width_ratios': [1.15, 1]})
        sizes = p.groupby('farm').agg(n=('rain', 'size'), fold=('fold', 'first')).sort_values('n', ascending=False,
                                                                                              kind='stable')
        a.bar(np.arange(len(sizes)) + 1, sizes['n'], color=[colours[int(f) - 1] for f in sizes['fold']], width=0.75)
        a.set_xlabel('Farm (ordered by number of paddocks)', fontsize=13)
        a.set_ylabel('Number of paddocks', fontsize=13)
        a.set_xticks([1, 5, 10, 15, 20, 25, len(sizes)])
        a.set_title('(A) Paddocks per farm', fontsize=14, fontweight='bold', pad=8)
        a.grid(axis='x', visible=False)
        handles = []
        for k in range(5):
            g = p[p['fold'] == k + 1]
            b.scatter(g['rain'], g['temp'], s=52, color=colours[k], marker=markers[k], alpha=0.85, edgecolor='white',
                      linewidth=0.6)
            handles.append(plt.Line2D([], [], marker=markers[k], linestyle='', markersize=9, color=colours[k],
                                      label=f'Fold {k + 1}: {g["farm"].nunique()} farms, {len(g)} paddocks'))
        b.set_xlabel('Mean annual rainfall (mm)', fontsize=13)
        b.set_ylabel('Mean temperature (°C)', fontsize=13)
        b.set_title('(B) Climate of the paddocks', fontsize=14, fontweight='bold', pad=8)
        for ax in (a, b):
            ax.tick_params(labelsize=12)
        fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=12, frameon=False, bbox_to_anchor=(0.5, -0.01))
        plt.tight_layout(rect=(0, 0.13, 1, 1))
        _finish(fig, save)
    return p


def annual_climate(dpi=100, save=None):
    """Figure 2: annual climate and AGB of the 94 paddocks, 2018-2024. Climate: daily values per paddock summed
    (rainfall, ET) or averaged over each year; markers show the mean over paddocks and lines the 10th-90th
    percentiles. AGB: all 15-day observations of a year (box: median and quartiles, whiskers: 5th-95th
    percentiles, diamond and number: mean)."""
    BLUE, ORANGE = '#2a78d6', '#eb6834'
    INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
    YEARS = list(range(2018, 2025))
    d = pd.read_csv('data/daily.csv', parse_dates=['DATE'])
    d = d[(d.DATE >= '2018-01-01') & (d.DATE <= '2024-12-31')].assign(Y=lambda x: x.DATE.dt.year)
    per = d.groupby(['PADDOCK_ID', 'Y']).agg(
        rain=('DAILY_RAIN', 'sum'), et=('ET_TALL_CROP', 'sum'), tmax=('MAX_TEMP', 'mean'), tmin=('MIN_TEMP', 'mean'),
        rhmax=('RH_TMAX', 'mean'), rhmin=('RH_TMIN', 'mean'), rad=('RADIATION', 'mean')).reset_index()
    obs = d[d.GREEN.notna()]
    x = np.arange(len(YEARS))

    with plt.rc_context({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                         'xtick.color': INK2, 'ytick.color': INK2, 'axes.linewidth': 0.6}):
        fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.9), dpi=1.6 * dpi, constrained_layout=True)

        def style(ax, title, ylabel):
            ax.set_title(title, loc='left', fontsize=8.5, color=INK, fontweight='bold')
            ax.set_ylabel(ylabel)
            ax.set_xticks(x, [str(y) for y in YEARS], rotation=45)
            ax.set_xlim(-0.65, len(YEARS) - 0.35)
            ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
            for s in ('top', 'right'):
                ax.spines[s].set_visible(False)


        def series(ax, col, color, label=None, fmt='{:.0f}', offset=0.0, annotate=True, above=True):
            g = per.groupby('Y')[col]
            m, lo, hi = g.mean().reindex(YEARS), g.quantile(0.1).reindex(YEARS), g.quantile(0.9).reindex(YEARS)
            xs = x + offset
            ax.vlines(xs, lo, hi, color=color, lw=1.2, alpha=0.55)
            ax.plot(xs, m, '-o', color=color, lw=1.4, ms=4, label=label, markeredgecolor='white', markeredgewidth=0.6)
            if annotate:
                for xi, mi, l, h in zip(xs, m, lo, hi):
                    ax.annotate(fmt.format(mi), (xi, h if above else l), xytext=(0, 3 if above else -3),
                                textcoords='offset points', ha='center', va='bottom' if above else 'top',
                                fontsize=5.7, color=INK2)
            return m


        # (a) rainfall
        ax = axes[0, 0]
        g = per.groupby('Y').rain
        m, lo, hi = g.mean().reindex(YEARS), g.quantile(0.1).reindex(YEARS), g.quantile(0.9).reindex(YEARS)
        ax.bar(x, m, width=0.62, color=BLUE, edgecolor='white', linewidth=1)
        ax.vlines(x, lo, hi, color=INK2, lw=0.9)
        for xi, mi, h in zip(x, m, hi):
            ax.annotate(f'{mi:.0f}', (xi, h), xytext=(0, 2), textcoords='offset points', ha='center', va='bottom',
                        fontsize=5.7, color=INK2)
        ax.set_ylim(0, hi.max() * 1.15)
        style(ax, '(a) Rainfall', 'Annual total (mm)')

        # (b) temperature
        ax = axes[0, 1]
        series(ax, 'tmax', ORANGE, 'Maximum Temperature', '{:.1f}')
        series(ax, 'tmin', BLUE, 'Minimum Temperature', '{:.1f}', above=False)
        ax.margins(y=0.18)
        style(ax, '(b) Temperature', 'Annual mean (°C)')
        ax.legend(frameon=False, fontsize=7, loc='center right', handlelength=1.2)

        # (c) relative humidity
        ax = axes[0, 2]
        series(ax, 'rhmax', ORANGE, 'At max. temperature', '{:.0f}', above=False)
        series(ax, 'rhmin', BLUE, 'At min. temperature', '{:.0f}')
        ax.margins(y=0.18)
        style(ax, '(c) Relative Humidity', 'Annual mean (%)')
        ax.legend(frameon=False, fontsize=7, loc='center right', handlelength=1.2)

        # (d) radiation
        ax = axes[1, 0]
        series(ax, 'rad', BLUE, fmt='{:.1f}')
        ax.margins(y=0.15)
        style(ax, '(d) Solar Radiation', 'Mean daily total (MJ/m$^2$)')

        # (e) ET
        ax = axes[1, 1]
        series(ax, 'et', BLUE)
        ax.margins(y=0.15)
        style(ax, '(e) Tall Crop ET', 'Annual total (mm)')

        # (f) AGB
        ax = axes[1, 2]
        data = [obs.loc[obs.Y == y, 'GREEN'].values for y in YEARS]
        bp = ax.boxplot(data, positions=x, widths=0.55, patch_artist=True, whis=(5, 95), showfliers=False,
                        medianprops=dict(color='white', lw=1.4), whiskerprops=dict(color=INK2, lw=0.8),
                        capprops=dict(color=INK2, lw=0.8), flierprops=dict(marker='o', ms=2, mfc=INK2, mec='none', alpha=0.5))
        for b in bp['boxes']:
            b.set(facecolor=BLUE, edgecolor=BLUE)
        ystats = obs.groupby('Y').GREEN.agg(['mean', 'std']).reindex(YEARS)
        tops = [np.percentile(v, 95) for v in data]
        ax.plot(x, ystats['mean'], 'D', color=ORANGE, ms=3.2, mec='white', mew=0.5, zorder=3)
        for xi, mu, t in zip(x, ystats['mean'], tops):
            ax.annotate(f'{mu:.0f}', (xi, t), xytext=(0, 2), textcoords='offset points', ha='center',
                        va='bottom', fontsize=5.7, color=INK2)
        ax.set_ylim(0, max(tops) * 1.12)
        style(ax, '(f) AGB', 'AGB (kg DM ha$^{-1}$)')
        if save:
            fig.savefig(save, dpi=300, facecolor='white')
            plt.close(fig)
        else:
            plt.show()
    return per.groupby('Y')[['rain']].mean().join(obs.groupby('Y')['GREEN'].mean())


def forecast_windows(dataset='D3', dpi=100, save=None):
    """Figure 4: temporal windows and targets of the forecasts around the start of the test period (one paddock)."""
    from matplotlib.patches import FancyBboxPatch
    from biogru.data import date_mask
    cfg = configs.DATASETS[dataset]
    w = cfg['lookback']
    obs = pd.read_csv('data/observations.csv', usecols=['PADDOCK_ID', 'OBSERVATION_DATE'], parse_dates=['OBSERVATION_DATE'])
    dates = obs.loc[obs['PADDOCK_ID'] == obs['PADDOCK_ID'].iloc[0], 'OBSERVATION_DATE'].drop_duplicates().sort_values()
    first = int(date_mask(dates, *cfg['test']).values.argmax())      # first observation of the test period
    dates = dates.iloc[first - w - 1: first + 4].reset_index(drop=True)
    in_test = date_mask(dates, *cfg['test']).values
    boundary = in_test.argmax() - 0.5
    targets = range(w, len(dates))
    labels = ['Last validation forecast', 'First test forecast', 'Second test forecast', 'Third test forecast',
              'Fourth test forecast']

    with plt.rc_context({'font.sans-serif': ['Arial', 'Helvetica'], 'font.family': 'sans-serif'}):
        fig, ax = plt.subplots(figsize=(11, 4.6), dpi=dpi)
        rows = len(targets)
        ax.axvspan(-0.6, boundary, color=PERIODS['val'][1], zorder=0)
        ax.axvspan(boundary, len(dates) - 0.4, color=PERIODS['test'][1], zorder=0)
        ax.axvline(boundary, color='#94A3B8', linestyle='--', linewidth=1.0, zorder=1)
        ax.text((boundary - 0.6) / 2, rows + 0.05, f"Validation period ({cfg['val'][0][0]})", ha='center', va='center',
                fontsize=13, fontweight='bold', color=PERIODS['val'][2])
        ax.text((boundary + len(dates) - 0.4) / 2, rows + 0.05, f"Test period ({cfg['test'][0][0]})", ha='center',
                va='center', fontsize=13, fontweight='bold', color=PERIODS['test'][2])

        def cell(x, y, colour, text):
            ax.add_patch(FancyBboxPatch((x - 0.38, y - 0.3), 0.76, 0.6, boxstyle='round,pad=0.02,rounding_size=0.08',
                                        facecolor=colour, edgecolor='white', linewidth=1.5, zorder=3))
            ax.text(x, y, text, ha='center', va='center', fontsize=11, color='white', fontweight='bold', zorder=4)

        for r, t in enumerate(targets):
            y = rows - 1 - r
            for k, x in enumerate(range(t - w, t)):
                cell(x, y, '#64748B', f'$t-{w - 1 - k}$' if k < w - 1 else '$t$')
            cell(t, y, '#2E86C1', '$t+1$')
            if r == 1:
                ax.add_patch(FancyBboxPatch((t - w - 0.47, y - 0.4), w + 0.94, 0.8, boxstyle='round,pad=0.02,rounding_size=0.1',
                                            facecolor='none', edgecolor='#B91C1C', linewidth=1.8, zorder=5))
        ax.set_yticks(range(rows))
        ax.set_yticklabels(labels[:rows][::-1], fontsize=12)
        ax.get_yticklabels()[rows - 2].set_fontweight('bold')
        ax.set_xticks(range(len(dates)))
        ax.set_xticklabels([d.strftime('%d %b') + '\n' + d.strftime('%Y') for d in dates], fontsize=11)
        ax.set_xlabel('Observation date (15-day interval)', fontsize=12, labelpad=8)
        ax.set_xlim(-0.6, len(dates) - 0.4)
        ax.set_ylim(-0.6, rows + 0.45)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        handles = [plt.Line2D([], [], marker='s', linestyle='', markersize=12, color='#64748B',
                              label=f'Temporal window (size $W$ = {w}: AGB and climate)'),
                   plt.Line2D([], [], marker='s', linestyle='', markersize=12, color='#2E86C1',
                              label='Target: AGB at the next observation date')]
        fig.legend(handles=handles, loc='lower center', ncol=2, fontsize=12, frameon=False, bbox_to_anchor=(0.5, -0.02))
        plt.tight_layout(rect=(0, 0.06, 1, 1))
        _finish(fig, save)


def bootstrap_forest(dpi=100, save=None):
    """Figure 5: difference in test R2 between Bio-GRU and each baseline with its 95 % bootstrap interval
    (thick line: paddocks resampled; thin line: farms resampled)."""
    order = ['GC-LSTM', 'RNN-TCN', '1D-CNN', 'BI-LSTM', 'Linear Regression', 'Random Forest', 'XGBoost',
             'Bootstrapped Bagging', 'ARIMA', 'ARIMAX', 'Modvege']
    above, around, below = '#2E86C1', '#64748B', '#B45309'
    with plt.style.context('seaborn-v0_8-whitegrid'), plt.rc_context({'font.sans-serif': ['Arial', 'Helvetica'],
                                                                      'axes.edgecolor': '#D3D3D3'}):
        fig, axes = plt.subplots(1, 3, figsize=(11, 5.2), dpi=dpi, sharey=True)
        y = np.arange(len(order))[::-1]
        for ax, (name, cfg), tag in zip(axes, configs.DATASETS.items(), 'ABC'):
            b = pd.read_csv(f'results/bootstrap_{name}.csv').set_index('Baseline').loc[order]
            highs = np.sort(b[['CI high', 'CI high (farm)']].max(axis=1).values)
            right = 1.2 * highs[-2] if highs[-1] > 1.35 * highs[-2] else 1.08 * highs[-1]   # one very wide interval is cut
            left = min(b[['CI low', 'CI low (farm)']].min().min(), 0) - 0.06 * right
            ax.axvline(0, color='#1D3557', linewidth=1.4, zorder=2)
            for yi, (_, r) in zip(y, b.iterrows()):
                colour = above if r['CI low'] > 0 else below if r['CI high'] < 0 else around
                ax.plot([r['CI low (farm)'], min(r['CI high (farm)'], right)], [yi, yi], color=colour, linewidth=1.3,
                        alpha=0.55, zorder=3, solid_capstyle='butt')
                ax.plot([r['CI low'], min(r['CI high'], right)], [yi, yi], color=colour, linewidth=4, zorder=4,
                        solid_capstyle='butt')
                ax.scatter(min(r['Delta R2'], right), yi, s=46, color='white', edgecolor=colour, linewidth=2, zorder=5)
                if max(r['CI high'], r['CI high (farm)']) > right:
                    ax.annotate('', (right, yi), (right - 0.07 * (right - left), yi), zorder=6,
                                arrowprops=dict(arrowstyle='->', color=colour, linewidth=1.6))
            for edge in (6.5, 2.5, 0.5):   # deep learning | traditional ML | statistical | biophysical
                ax.axhline(edge, color='#CBD5E1', linewidth=0.8, zorder=1)
            ax.set_xlim(left, right)
            ax.set_ylim(-0.6, len(order) - 0.4)
            ax.set_title(f"({tag}) {name} (Test {cfg['test'][0][0]})", fontsize=14, fontweight='bold', pad=8)
            ax.set_xlabel(r'$\Delta R^2$ (Bio-GRU $-$ baseline)', fontsize=13, labelpad=6)
            ax.tick_params(labelsize=12)
            ax.xaxis.set_major_locator(plt.MaxNLocator(5))
            ax.grid(axis='y', visible=False)
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(order, fontsize=13)
        handles = [plt.Line2D([], [], color=above, linewidth=4, label='Interval above 0 (Bio-GRU more accurate)'),
                   plt.Line2D([], [], color=around, linewidth=4, label='Interval includes 0'),
                   plt.Line2D([], [], color=below, linewidth=4, label='Interval below 0 (baseline more accurate)'),
                   plt.Line2D([], [], color='#475569', linewidth=4, label='95% interval, paddocks resampled'),
                   plt.Line2D([], [], color='#475569', linewidth=1.3, alpha=0.6, label='95% interval, farms resampled')]
        fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=11.5, frameon=False, bbox_to_anchor=(0.5, -0.01))
        plt.tight_layout(rect=(0, 0.11, 1, 1))
        _finish(fig, save)


def bootstrap_box(resamples=10000, dpi=100, save=None):
    """Figure 5: boxplots of the difference in test R2 between Bio-GRU and each baseline over the paddock
    resamples of run_bootstrap.py (same seed); box: quartiles, line: median, whiskers: 95 % interval."""
    import run_bootstrap
    order = ['GC-LSTM', 'RNN-TCN', '1D-CNN', 'BI-LSTM', 'Linear Regression', 'Random Forest', 'XGBoost',
             'Bootstrapped Bagging', 'ARIMA', 'ARIMAX', 'Modvege']
    above, around, below = '#2E86C1', '#64748B', '#B45309'
    with plt.style.context('seaborn-v0_8-whitegrid'), plt.rc_context({'font.sans-serif': ['Arial', 'Helvetica'],
                                                                      'axes.edgecolor': '#D3D3D3'}):
        fig, axes = plt.subplots(1, 3, figsize=(11, 5.0), dpi=dpi, sharey=True)
        y = np.arange(len(order))[::-1]
        for ax, (name, cfg), tag in zip(axes, configs.DATASETS.items(), 'ABC'):
            errors = pd.read_csv(f'results/paddock_errors_{name}.csv')
            k = len(errors)
            counts = np.random.default_rng(42).multinomial(k, np.full(k, 1 / k), size=resamples).astype(float)
            d = run_bootstrap.differences(errors, counts)[order]
            lo, hi = d.quantile(0.025), d.quantile(0.975)
            colours = [above if lo[m] > 0 else below if hi[m] < 0 else around for m in order]
            bp = ax.boxplot([d[m].values for m in order], positions=y, vert=False, whis=(2.5, 97.5),
                            showfliers=False, widths=0.55, patch_artist=True, zorder=4)
            for i, c in enumerate(colours):
                bp['boxes'][i].set(facecolor=c, edgecolor=c, alpha=0.85)
                bp['medians'][i].set(color='white', linewidth=1.6)
                for part in ('whiskers', 'caps'):
                    for line in bp[part][2 * i:2 * i + 2]:
                        line.set(color=c, linewidth=1.4)
            highs = np.sort(hi.values)
            right = 1.2 * highs[-2] if highs[-1] > 1.35 * highs[-2] else 1.08 * highs[-1]   # one very wide box is cut
            left = min(lo.min(), 0) - 0.06 * right
            for yi, m, c in zip(y, order, colours):
                if hi[m] > right:
                    ax.annotate('', (right, yi), (right - 0.07 * (right - left), yi), zorder=6,
                                arrowprops=dict(arrowstyle='->', color=c, linewidth=1.6))
            ax.axvline(0, color='#1D3557', linewidth=1.4, zorder=2)
            for edge in (6.5, 2.5, 0.5):   # deep learning | traditional ML | statistical | biophysical
                ax.axhline(edge, color='#CBD5E1', linewidth=0.8, zorder=1)
            ax.set_xlim(left, right)
            ax.set_ylim(-0.6, len(order) - 0.4)
            ax.set_title(f"({tag}) {name} (Test {cfg['test'][0][0]})", fontsize=14, fontweight='bold', pad=8)
            ax.set_xlabel(r'$\Delta R^2$ (Bio-GRU $-$ baseline)', fontsize=13, labelpad=6)
            ax.tick_params(labelsize=12)
            ax.xaxis.set_major_locator(plt.MaxNLocator(5))
            ax.grid(axis='y', visible=False)
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(order, fontsize=13)
        handles = [plt.Rectangle((0, 0), 1, 1, color=above, label='Bio-GRU more accurate'),
                   plt.Rectangle((0, 0), 1, 1, color=around, label='Interval includes 0'),
                   plt.Rectangle((0, 0), 1, 1, color=below, label='Baseline more accurate')]
        fig.legend(handles=handles, loc='lower center', ncol=3, fontsize=11.5, frameon=False, bbox_to_anchor=(0.5, -0.01))
        plt.tight_layout(rect=(0, 0.07, 1, 1))
        _finish(fig, save)


def temporal_curves(dataset, dpi=100, save=None, path=None, scores=True):
    """Figures 6-8: forecasts for the best, median and worst paddock (test R2 of Bio-GRU).
    path: forecast file (default results/forecasts_<dataset>.csv); scores=False leaves the R2 out of the titles."""
    f = pd.read_csv(path or f'results/forecasts_{dataset}.csv', parse_dates=['OBSERVATION_DATE'])
    models = ['Modvege'] + [m for m in f.columns[4:] if m != 'Modvege']
    cutoff = pd.Timestamp(configs.DATASETS[dataset]['test'][0][0] + 1, 2, 1)

    test = f[f['Period'] == 'test']
    r2 = test.groupby('PADDOCK_ID')[['Observed', 'Bio-GRU']].apply(lambda g: r2_score(g['Observed'], g['Bio-GRU']))
    r2 = r2.sort_values()
    paddocks = [r2.index[-1], (r2 - r2.median()).abs().idxmin(), r2.index[0]]
    titles = ['(A) Best Performing Paddock', '(B) Median Performing Paddock', '(C) Worst Performing Paddock']

    fig, axes = plt.subplots(3, 1, figsize=(12, 16), dpi=dpi, sharex=False)
    for ax, pid, title in zip(axes, paddocks, titles):
        g = f[f['PADDOCK_ID'] == pid].sort_values('OBSERVATION_DATE')
        t = g[g['Period'] == 'test']
        ax.plot(g['OBSERVATION_DATE'], g['Observed'], label='Satellite-estimated AGB', color='grey', linestyle='-',
                alpha=0.7, zorder=2)
        for m in models:
            ax.plot(g['OBSERVATION_DATE'], g[m], label=m, zorder=4, **MODEL_STYLES[m])

        for period, (label, fill, text) in PERIODS.items():
            dates = g.loc[g['Period'] == period, 'OBSERVATION_DATE']
            start, end = dates.min(), dates.max()
            ax.axvspan(start, end, color=fill, alpha=0.80, zorder=1)
            if period != 'test':
                ax.axvline(x=end, color='#94A3B8', linestyle='--', linewidth=0.5, zorder=3)
            ax.text(start + (end - start) / 2, 0.92, label, transform=ax.get_xaxis_transform(),
                    horizontalalignment='center', fontweight='bold', fontsize=11, color=text, zorder=5)
        ax.set_xlim(g['OBSERVATION_DATE'].min(), cutoff)

        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
        ax.tick_params(axis='x', rotation=90, labelsize=10, colors='#4A4A4A')
        ax.tick_params(axis='y', labelsize=11, colors='#4A4A4A')
        if scores:
            text = ', '.join(f"{m}: {r2_score(t['Observed'], t[m]):.3f}" for m in models)
            title = f'{title}: [Test $R^2$] {text}'
        ax.set_title(title, fontsize=11 if scores else 13, fontweight='bold', color='#1D3557', pad=10)
        ax.set_ylabel('AGB Value', fontsize=11, fontweight='bold', color='#1D3557', labelpad=8)
        ax.grid(True, linestyle=':', alpha=0.6, color='#CCCCCC')
        for spine in ['top', 'right']:
            ax.spines[spine].set_visible(False)
        for spine in ['left', 'bottom']:
            ax.spines[spine].set_color('#CCCCCC')

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.03), ncol=len(handles), fontsize=11,
               frameon=True, edgecolor='#E2E8F0')
    plt.tight_layout()
    fig.subplots_adjust(bottom=0.12, hspace=0.55)
    _finish(fig, save)


def sensitivity(dataset='D3', dpi=100, save=None):
    """Figure 9: (A) largest drop of R2 over the tested values of each hyperparameter;
    (B) change of R2 after a -20 % / +20 % change of each look-up table starting value."""
    s = pd.read_csv(f'results/sensitivity_{dataset}.csv').iloc[1:]
    hyper = s[s['Group'] == 'hyperparameter'].groupby('Parameter')['Impact (%)'].min().sort_values(ascending=False)
    by_parameter = s[s['Group'] == 'look-up table'].groupby('Parameter', sort=False)['Impact (%)']
    lookup = pd.DataFrame({'low': by_parameter.first(), 'high': by_parameter.last()})
    lookup = lookup.loc[lookup.abs().max(axis=1).sort_values(kind='stable').index]

    with plt.style.context('seaborn-v0_8-whitegrid'):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(22, 9), dpi=dpi)

        y = np.arange(len(hyper))
        ax1.barh(y, hyper, align='center', color='#E63946', alpha=0.9, label='Negative Performance Drop', height=0.55)
        for i, v in enumerate(hyper):
            if v < -0.01:
                ax1.text(v - 0.08, i, f'{v:+.1f}%', va='center', ha='right', fontsize=14, color='#444444',
                         fontweight='bold')
        ax1.set_yticks(y)
        ax1.set_yticklabels([PARAM_LABELS[p] for p in hyper.index], fontsize=17, color='#2B2D42')
        ax1.set_xlim(1.15 * hyper.min(), 0.5)
        ax1.legend(loc='lower left', frameon=True, fontsize=14)

        y = np.arange(len(lookup))
        ax2.barh(y - 0.15, lookup['low'], align='center', color='#F4A261', alpha=0.9,
                 label='Parameter Decreased (-20%)', height=0.28)
        ax2.barh(y + 0.15, lookup['high'], align='center', color='#2A9D8F', alpha=0.9,
                 label='Parameter Increased (+20%)', height=0.28)
        for i, (low, high) in enumerate(zip(lookup['low'], lookup['high'])):
            for v, dy, colour in ((low, -0.15, '#D96B27'), (high, 0.15, '#1B6B61')):
                if abs(v) >= 0.05:
                    ax2.annotate(f'{v:+.2f}%', xy=(v, i + dy), xytext=(-6 if v < 0 else 6, 0),
                                 textcoords='offset points', va='center', ha='right' if v < 0 else 'left',
                                 fontsize=14, color=colour, fontweight='bold')
        ax2.set_yticks(y)
        ax2.set_yticklabels([PARAM_LABELS[p] for p in lookup.index], fontsize=17, color='#2B2D42')
        ax2.set_xlim(1.3 * lookup.min().min(), max(0.3, lookup.max().max() + 0.45))
        ax2.legend(loc='lower left', frameon=True, fontsize=15)

        for ax, title in [(ax1, '(A) Hyperparameter Sensitivity Map'),
                          (ax2, r'(B) Biophysical Parameter Perturbation Sensitivity Map ($\pm$20%)')]:
            ax.axvline(x=0.0, color='#1D3557', linestyle='-', linewidth=1.8, zorder=3)
            ax.axvspan(-0.02, 0.02, color='#F1FAEE', alpha=0.7, zorder=1)
            ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:+.1f}%' if x != 0 else '0%'))
            ax.tick_params(axis='x', labelsize=14, colors='#4A4A4A')
            ax.set_xlabel('Performance Change on Mean $R^2$ (%)', fontsize=16, fontweight='bold', color='#1D3557',
                          labelpad=12)
            ax.set_title(title, fontsize=17, fontweight='bold', color='#1D3557', pad=18)
            ax.grid(axis='x', linestyle=':', color='#CCCCCC', alpha=0.7, zorder=0)
            ax.grid(axis='y', visible=False)
            for spine in ['top', 'right', 'left', 'bottom']:
                ax.spines[spine].set_visible(False)
        fig.subplots_adjust(left=0.08, right=0.96, top=0.88, bottom=0.12, wspace=0.38)
        _finish(fig, save)


def alpha_curve(dpi=100, save=None):
    """Figure 10: R2 of Bio-GRU minus R2 of the GRU backbone against the biophysical loss weight, on the validation
    and the test year of each dataset (runs paired by seed; band: one SD)."""
    with plt.style.context('seaborn-v0_8-whitegrid'), plt.rc_context({'font.sans-serif': ['Arial', 'Helvetica'],
                                                                      'axes.edgecolor': '#D3D3D3'}):
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), dpi=dpi, sharey=True)
        for ax, (name, cfg), tag in zip(axes, configs.DATASETS.items(), 'ABC'):
            runs = pd.read_csv(f'results/alpha_curve_{name}_runs.csv')
            gru = runs[runs['Model'] == 'GRU'].set_index('Seed')
            bio = runs[runs['Model'] == 'Bio-GRU']
            selected = cfg['biogru']['alpha']
            ax.axhline(0, color='#1D3557', linewidth=1.3, zorder=2)
            ax.axvline(selected, color='#94A3B8', linestyle='--', linewidth=1.0, zorder=1)
            for split, year, colour, marker in (('val', cfg['val'][0][0], '#0369A1', 'o'),
                                                ('test', cfg['test'][0][0], '#B45309', 's')):
                d = bio.assign(diff=bio[f'R2 {split}'].values - gru.loc[bio['Seed'], f'R2 {split}'].values)
                g = d.groupby('alpha')['diff'].agg(['mean', 'std'])
                ax.fill_between(g.index, g['mean'] - g['std'], g['mean'] + g['std'], color=colour, alpha=0.13, zorder=2)
                ax.plot(g.index, g['mean'], color=colour, marker=marker, linewidth=2.2, markersize=6.5, zorder=3,
                        label='Validation year' if split == 'val' else 'Test year')
                ax.annotate(str(year), (1.0, g['mean'].iloc[-1]), textcoords='offset points', xytext=(7, 0),
                            va='center', fontsize=12, color=colour, fontweight='bold')
            ax.annotate(rf'selected $\alpha$ = {selected:g}', (selected, 1.0), xycoords=('data', 'axes fraction'),
                        textcoords='offset points', xytext=(-5, -5) if selected > 0.6 else (5, -5),
                        ha='right' if selected > 0.6 else 'left', va='top', fontsize=11.5,
                        color='#475569')
            ax.set_title(f'({tag}) {name}', fontsize=14, fontweight='bold', pad=8)
            ax.set_xlabel(r'Biophysical loss weight ($\alpha$)', fontsize=13, labelpad=6)
            ax.set_xlim(0.05, 1.2)
            ax.set_xticks([0.1, 0.3, 0.5, 0.7, 1.0])
            ax.tick_params(labelsize=12)
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:+.2f}' if abs(v) > 1e-9 else '0'))
        axes[0].set_ylabel('$R^2$ of Bio-GRU $-$ $R^2$ of GRU only', fontsize=13, labelpad=6)
        axes[0].legend(loc='lower left', fontsize=12, frameon=True, facecolor='white', edgecolor='#D3D3D3')
        plt.tight_layout()
        _finish(fig, save)


def scalability(dataset='D3', dpi=100, save=None):
    """Figure 11: Bio-GRU fine-tuning time and Modvege calibration time for 15 to 94 paddocks."""
    scal = pd.read_csv(f'results/scalability_{dataset}.csv')
    biogru, modvege = scal['Bio-GRU (min)'].values, scal['Modvege (min)'].values
    labels = [f'Sub-{i + 1}\n({n})' for i, n in enumerate(scal['Paddocks'])]
    labels[-1] = f"All\n({scal['Paddocks'].iloc[-1]})"
    x = np.arange(len(scal))

    with plt.style.context('seaborn-v0_8-whitegrid'), plt.rc_context({'font.sans-serif': ['Arial', 'Helvetica'],
                                                                      'axes.edgecolor': '#D3D3D3'}):
        fig, ax = plt.subplots(figsize=(11, 6.5), dpi=dpi)
        ax.grid(True, which='major', ls='-', color='#E6EBF0', zorder=0)
        ax.grid(True, which='minor', ls='--', color='#F2F5F8', alpha=0.7, zorder=0)
        ax.plot(x, biogru * 60, color='#2E86C1', marker='o', linewidth=2.5, markersize=9,
                label='Our Bio-GRU (Fine-tuning)', zorder=3)
        ax.plot(x, modvege * 60, color='#7F8C8D', marker='s', linewidth=2.5, markersize=9,
                label='Modvege (Calibration)', zorder=3)
        ax.set_yscale('log')
        ax.set_yticks([60, 600, 3600, 36000, 216000])
        ax.set_yticklabels(['1 Min', '10 Mins', '1 Hour', '10 Hours', '60 Hours'], fontsize=12)

        for i in x:
            ax.annotate(f'{biogru[i]:.1f} mins', (i, biogru[i] * 60), textcoords='offset points', xytext=(0, -22),
                        ha='center', va='top', color='#1F618D', fontweight='bold', fontsize=12)
            ax.annotate(f'{modvege[i] / 60:.1f} hours', (i, modvege[i] * 60), textcoords='offset points',
                        xytext=(0, 14), ha='center', va='bottom', color='#4A5568', fontweight='bold', fontsize=12)
            ax.vlines(i, biogru[i] * 60, modvege[i] * 60, colors='#E74C3C', linestyles=':', alpha=0.4, linewidth=1.2)
            ax.text(i, np.sqrt(biogru[i] * modvege[i]) * 60, f"{scal['Speed-up'].iloc[i]:.0f}x Faster",
                    color='#E74C3C', fontweight='bold', fontsize=12, va='center', ha='center',
                    bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=1.5))

        ax.set_title('Computational Scalability Comparison: Bio-GRU vs Modvege', fontsize=14, fontweight='bold', pad=20)
        ax.set_xlabel('Spatial Scale (Number of Paddocks)', fontsize=13, labelpad=10)
        ax.set_ylabel('Computation Cost', fontsize=13, labelpad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=12)
        ax.set_xmargin(0.12)
        ax.set_ylim(20, 500000)
        ax.legend(loc='upper left', fontsize=12, frameon=True, facecolor='white', edgecolor='#D3D3D3')
        plt.tight_layout()
        _finish(fig, save)


def holdout(dpi=100, save=None):
    """Figure 12: test R2 of Bio-GRU, the baselines and the GRU-only ablation variant when all paddocks are in training
    (main experiment) and when the forecast paddocks are held out (5 folds over farms)."""
    order = ['Bio-GRU', 'RNN-TCN', '1D-CNN', 'BI-LSTM', 'Linear Regression', 'Random Forest', 'XGBoost',
             'Bootstrapped Bagging', 'GRU only']   # last row: ablation variant, not a baseline
    mean = lambda cell: float(str(cell).split(' ')[0])
    with plt.style.context('seaborn-v0_8-whitegrid'), plt.rc_context({'font.sans-serif': ['Arial', 'Helvetica'],
                                                                      'axes.edgecolor': '#D3D3D3'}):
        fig, axes = plt.subplots(1, 3, figsize=(11, 4.9), dpi=dpi, sharey=True)
        y = np.arange(len(order))[::-1]
        for ax, (name, cfg), tag in zip(axes, configs.DATASETS.items(), 'ABC'):
            seen = pd.read_csv(f'results/comparison_{name}.csv').set_index('Model')['R2'].map(mean)
            seen['GRU only'] = mean(pd.read_csv(f'results/ablation_{name}.csv')['R2'].iloc[1])
            held = pd.read_csv(f'results/holdout_{name}.csv').set_index('Model')['R2'].map(mean)
            for yi, m in zip(y, order):
                colour = '#2E86C1' if m == 'Bio-GRU' else '#64748B'
                ax.plot([seen[m], held[m]], [yi, yi], color=colour, linewidth=2.2, alpha=0.6, zorder=2)
                ax.scatter(seen[m], yi, s=70, facecolor='white', edgecolor=colour, linewidth=2, zorder=3)
                ax.scatter(held[m], yi, s=70, color=colour, zorder=4)
                ax.annotate(f'{held[m] - seen[m]:+.3f}', (max(seen[m], held[m]), yi), textcoords='offset points',
                            xytext=(8, 0), va='center', fontsize=12, color=colour,
                            fontweight='bold' if m == 'Bio-GRU' else 'normal')
            lo, hi = min(seen[order].min(), held[order].min()), max(seen[order].max(), held[order].max())
            ax.set_xlim(lo - 0.06 * (hi - lo), hi + 0.38 * (hi - lo))
            ax.set_title(f"({tag}) {name} (Test {cfg['test'][0][0]})", fontsize=14, fontweight='bold', pad=8)
            ax.set_xlabel('$R^2$', fontsize=13, labelpad=6)
            ax.tick_params(labelsize=12)
            ax.xaxis.set_major_locator(plt.MaxNLocator(5))
            ax.grid(axis='y', visible=False)
            ax.axhline(0.5, color='#94A3B8', linestyle='--', linewidth=1.0, zorder=1)
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(order[:-1] + ['GRU only (ablation)'], fontsize=13)
        axes[0].get_yticklabels()[0].set_fontweight('bold')
        handles = [plt.Line2D([], [], marker='o', linestyle='', markersize=8.5, markerfacecolor='white',
                              markeredgecolor='#64748B', markeredgewidth=2, label='Paddock included in training (main experiment)'),
                   plt.Line2D([], [], marker='o', linestyle='', markersize=8.5, color='#64748B',
                              label='Paddock held out')]
        fig.legend(handles=handles, loc='lower center', ncol=2, fontsize=12.5, frameon=False,
                   bbox_to_anchor=(0.5, 0.0))
        plt.tight_layout(rect=(0, 0.06, 1, 1))
        _finish(fig, save)


def _finish(fig, save):
    if save:
        fig.savefig(save, bbox_inches='tight', dpi=300)
        plt.close(fig)
    else:
        plt.show()

"""Figures of the paper in their order, drawn from the files in data/ and results/ (Figure 3, a diagram, is not drawn here)."""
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


def study_area(poa_dir, ste_dir, dpi=100, save=None):
    """Figure 1: postal areas of the paddocks (data/farm_postcode.csv, data/paddock_farm.csv; no coordinates).
    poa_dir and ste_dir are the folders of the public ABS boundary files (ASGS Edition 3, 2021):
    POA_2021_AUST_GDA2020.shp (postal areas) and STE_2021_AUST_GDA2020.shp (states). Needs cartopy."""
    import math
    import os
    import cartopy.crs as ccrs
    import cartopy.io.shapereader as shpreader
    import matplotlib.patheffects as pe
    from matplotlib.patches import Patch, Rectangle

    farms = pd.read_csv(f'{configs.DATA_DIR}/farm_postcode.csv', dtype={'POSTCODE': str})
    per_farm = pd.read_csv(f'{configs.DATA_DIR}/paddock_farm.csv').groupby('FARM_ID').size()
    nsw_farms = farms[farms['STATE'] == 'NSW'].assign(paddocks=lambda d: d['FARM_ID'].map(per_farm))
    counts = nsw_farms.groupby('POSTCODE')['paddocks'].sum().to_dict()
    tcodes = farms[farms['STATE'] != 'NSW'].set_index('POSTCODE')['STATE'].to_dict()
    label_at = {'2800': (148.90, -33.43), '2795': (149.50, -33.78), '2580': (149.80, -34.35)}

    states = {r.attributes['STE_NAME21']: r.geometry.simplify(0.02) for r in
              shpreader.Reader(os.path.join(ste_dir, 'STE_2021_AUST_GDA2020.shp')).records() if r.geometry is not None}
    records = [r for r in shpreader.Reader(os.path.join(poa_dir, 'POA_2021_AUST_GDA2020.shp')).records()
               if r.geometry is not None]
    poa = {r.attributes['POA_CODE21']: r.geometry for r in records if r.attributes['POA_CODE21'] in counts}
    tpoa = {r.attributes['POA_CODE21']: r.geometry for r in records if r.attributes['POA_CODE21'] in tcodes}
    x0 = min(g.bounds[0] for g in poa.values()) - 0.45
    x1 = max(g.bounds[2] for g in poa.values()) + 0.45
    y0 = min(g.bounds[1] for g in poa.values()) - 0.3
    y1 = max(g.bounds[3] for g in poa.values()) + 0.3

    ink, muted, land, edge, grey = '#1f2933', '#52606d', '#f3f4f6', '#9aa5b1', '#3d4852'
    # district of a postal area = the nearest of these towns
    town = {'Orange': (149.10, -33.28), 'Cowra': (148.69, -33.83), 'Mudgee': (149.59, -32.59),
            'Bathurst': (149.58, -33.42), 'Goulburn': (149.72, -34.75)}
    colour = {'Orange': '#257de0', 'Cowra': '#f2a600', 'Mudgee': '#008a17', 'Bathurst': '#00b894',
              'Goulburn': '#ec4647'}
    district = {}
    for code, g in poa.items():
        c = g.centroid
        district[code] = min(town, key=lambda t: math.hypot((c.x - town[t][0]) * math.cos(math.radians(c.y)),
                                                            c.y - town[t][1]))
    pc = ccrs.PlateCarree()
    title = dict(fontweight='bold', fontsize=14, color=ink)
    with plt.rc_context({'font.family': 'Arial', 'font.size': 13}):
        fig = plt.figure(figsize=(11, 6.6), dpi=dpi)
        ax_a = fig.add_axes([0.045, 0.50, 0.40, 0.43], projection=pc)
        ax_b = fig.add_axes([0.50, 0.055, 0.49, 0.875], projection=pc)
        ax_c = fig.add_axes([0.075, 0.095, 0.36, 0.245])

        # (C) paddocks per farm, coloured by district
        bars = [(district[p], n) for p, n in zip(nsw_farms['POSTCODE'], nsw_farms['paddocks'])]
        order = sorted(town, key=lambda t: -sum(n for d, n in bars if d == t))
        bars.sort(key=lambda f: (order.index(f[0]), -f[1]))
        ax_c.bar(range(1, len(bars) + 1), [n for _, n in bars], color=[colour[d] for d, _ in bars], width=0.75)
        ax_c.legend(handles=[Patch(facecolor=colour[t], label=t) for t in order], loc='lower center',
                    bbox_to_anchor=(0.5, 1.0), ncol=len(order), fontsize=10.5, frameon=False, labelcolor=ink,
                    handlelength=1.0, handleheight=0.9, columnspacing=1.1, handletextpad=0.4, borderaxespad=0.2)
        ax_c.set_xticks([1, 5, 10, 15, 20, 25, len(bars)])
        ax_c.set_yticks([0, 4, 8, 12, 16])
        ax_c.set_xlabel('Farm', color=ink, fontsize=12)
        ax_c.set_ylabel('Number of paddocks', color=ink, fontsize=12)
        ax_c.tick_params(labelsize=11, colors=muted, length=3)
        ax_c.grid(axis='y', color=edge, linewidth=0.4, alpha=0.6)
        ax_c.set_axisbelow(True)
        for side in ('top', 'right'):
            ax_c.spines[side].set_visible(False)
        for side in ('left', 'bottom'):
            ax_c.spines[side].set_edgecolor(edge)
        ax_c.set_title('(C) Paddocks per farm, by nearest town', pad=26, **title)

        def gridlines(ax):
            gl = ax.gridlines(draw_labels=True, linewidth=0.4, color=edge, alpha=0.6)
            gl.top_labels = gl.right_labels = False
            gl.xlabel_style = gl.ylabel_style = {'size': 10.5, 'color': muted}
            ax.spines['geo'].set_edgecolor(edge)

        # (A) south-eastern Australia: NSW postal areas in colour, VIC and TAS postal areas in grey
        ax_a.set_extent([140.2, 154.2, -43.9, -28.0], pc)
        for nm in ('New South Wales', 'Victoria', 'Tasmania', 'Australian Capital Territory', 'South Australia',
                   'Queensland'):
            main = nm in ('New South Wales', 'Victoria', 'Tasmania')
            ax_a.add_geometries([states[nm]], pc, facecolor=land if main else 'white', edgecolor=edge, linewidth=0.8)
        for nm, (x, y) in {'NSW': (146.0, -32.2), 'VIC': (144.0, -36.2), 'TAS': (145.7, -41.9)}.items():
            ax_a.text(x, y, nm, transform=pc, fontsize=11.5, color=muted, fontweight='bold', ha='center',
                      va='center', zorder=4)
        for code, g in poa.items():
            ax_a.add_geometries([g], pc, facecolor=colour[district[code]], edgecolor=colour[district[code]],
                                linewidth=0.3, zorder=2)
        for g in tpoa.values():
            ax_a.add_geometries([g], pc, facecolor=grey, edgecolor=grey, linewidth=0.6, zorder=2)
        gridlines(ax_a)
        ax_a.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, transform=pc, fill=False, edgecolor=ink,
                                 linewidth=1.1, zorder=3))
        n_pad = {'NSW': int(nsw_farms['paddocks'].sum())}
        n_pad.update(pd.read_csv(f'{configs.DATA_DIR}/transfer_paddocks.csv', usecols=['STATE', 'PADDOCK_ID'])
                     .drop_duplicates().groupby('STATE').size().to_dict())
        ax_a.set_title(f"(A) Paddocks in NSW ({n_pad['NSW']}), VIC ({n_pad['VIC']}) and TAS ({n_pad['TAS']})", **title)

        # (B) NSW postal areas with the number of paddocks
        ax_b.set_extent([x0, x1, y0, y1], pc)
        ax_b.add_geometries([states['New South Wales']], pc, facecolor=land, edgecolor=edge, linewidth=0.8)
        towns = {'Orange': (149.10, -33.28, 0.0, 0.075, 'center'), 'Bathurst': (149.58, -33.42, 0.06, 0.0, 'left'),
                 'Cowra': (148.69, -33.83, 0.0, 0.075, 'center'), 'Mudgee': (149.59, -32.59, -0.06, 0.0, 'right'),
                 'Goulburn': (149.72, -34.75, 0.06, 0.0, 'left'), 'Dubbo': (148.60, -32.25, 0.06, 0.0, 'left'),
                 'Parkes': (148.17, -33.14, 0.0, -0.075, 'center'), 'Canberra': (149.13, -35.28, 0.06, 0.0, 'left')}
        for t, (x, y, dx, dy, ha) in towns.items():
            ax_b.plot(x, y, 'o', ms=3.5, color=ink, transform=pc, zorder=4)
            ax_b.text(x + dx, y + dy, t, transform=pc, color=ink, fontsize=11, zorder=4, ha=ha, va='center',
                      path_effects=[pe.withStroke(linewidth=2.2, foreground='white')])
        gridlines(ax_b)
        for code, g in poa.items():
            ax_b.add_geometries([g], pc, facecolor=colour[district[code]], edgecolor='white', linewidth=1.2, zorder=2)
        for code, g in poa.items():
            part = max(getattr(g, 'geoms', [g]), key=lambda q: q.area)
            x, y = label_at.get(code) or (part.representative_point().x, part.representative_point().y)
            ax_b.text(x, y, str(counts[code]), transform=pc, ha='center', va='center', fontsize=13, fontweight='bold',
                      zorder=5, color=ink, path_effects=[pe.withStroke(linewidth=2.4, foreground='white')])
        ax_b.set_title('(B) Number of paddocks in each postal area', **title)
        if save:
            fig.savefig(save, dpi=300, facecolor='white')
            plt.close(fig)
        else:
            plt.show()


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
    from pipeline.data import date_mask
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


def scalability(dataset='D3', dpi=100, save=None):
    """Figure 10: computation time of Bio-GRU parameter estimation and Modvege calibration for 15 to 94 paddocks."""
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
                label='Bio-GRU (parameter estimation)', zorder=3)
        ax.plot(x, modvege * 60, color='#7F8C8D', marker='s', linewidth=2.5, markersize=9,
                label='Modvege (calibration)', zorder=3)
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
        ax.set_xlabel('Number of Paddocks', fontsize=13, labelpad=10)
        ax.set_ylabel('Computation Time', fontsize=13, labelpad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=12)
        ax.set_xmargin(0.12)
        ax.set_ylim(20, 500000)
        ax.legend(loc='upper left', fontsize=12, frameon=True, facecolor='white', edgecolor='#D3D3D3')
        plt.tight_layout()
        _finish(fig, save)


def transfer(dpi=100, save=None):
    """Figure 11: test R2 of Bio-GRU and the baselines in VIC and TAS, forecast without retraining by the models
    trained on the NSW paddocks (one trained model per method, results/transfer_<dataset>.csv)."""
    order = ['Bio-GRU', 'RNN-TCN', '1D-CNN', 'BI-LSTM', 'Linear Regression', 'Random Forest', 'XGBoost',
             'Bootstrapped Bagging']
    with plt.style.context('seaborn-v0_8-whitegrid'), plt.rc_context({'font.sans-serif': ['Arial', 'Helvetica'],
                                                                      'axes.edgecolor': '#D3D3D3'}):
        fig, axes = plt.subplots(2, 3, figsize=(11, 9.4), dpi=dpi, sharey=True)
        y = np.arange(len(order))[::-1]
        tags = iter('ABCDEF')
        for r, state in enumerate(['VIC', 'TAS']):
            for c, (name, cfg) in enumerate(configs.DATASETS.items()):
                ax = axes[r, c]
                res = pd.read_csv(f'results/transfer_{name}.csv')
                r2 = res[res['State'] == state].set_index('Model')['R2']
                for yi, m in zip(y, order):
                    colour = '#2E86C1' if m == 'Bio-GRU' else '#64748B'
                    ax.scatter(r2[m], yi, s=70, color=colour, zorder=4)
                    ax.annotate(f'{r2[m]:.3f}', (r2[m], yi), textcoords='offset points', xytext=(8, 0), va='center',
                                fontsize=12, color=colour, fontweight='bold' if m == 'Bio-GRU' else 'normal')
                lo, hi = r2[order].min(), r2[order].max()
                ax.set_xlim(lo - 0.06 * (hi - lo), hi + 0.38 * (hi - lo))
                ax.set_title(f"({next(tags)}) {state}, {name} (Test {cfg['test'][0][0]})", fontsize=14,
                             fontweight='bold', pad=8)
                ax.set_xlabel('$R^2$', fontsize=13, labelpad=6)
                ax.tick_params(labelsize=12)
                ax.xaxis.set_major_locator(plt.MaxNLocator(5))
                ax.grid(axis='y', visible=False)
            axes[r, 0].set_yticks(y)
            axes[r, 0].set_yticklabels(order, fontsize=13)
            axes[r, 0].get_yticklabels()[0].set_fontweight('bold')
        plt.tight_layout()
        _finish(fig, save)


def _finish(fig, save):
    if save:
        fig.savefig(save, bbox_inches='tight', dpi=300)
        plt.close(fig)
    else:
        plt.show()

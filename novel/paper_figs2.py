"""Remaining paper figures (PAPER_PLAN.md section 2.3): F1 protocol and timeline, F2 zero-shot ceiling, F3 one energy reading,
F6 decision guide. JRSE format: 6.69 in (two columns) wide, labels at least 8 pt.
Inputs: paper/tables/zero_shot.csv, learning_curve_{loso,lodo}.csv, novel/results/study3/*, study9/9_1_models.csv,
e2_ifs/per_plant.csv, data/_split.json, sites/_site_meta.json.
Palette: dataviz reference categorical slots 1-4 (validated, light mode), as in novel/paper_figs.py.
usage: python novel/paper_figs2.py   -> paper/figures/fig_{protocol,zero_shot,energy_reading,decision_guide}.{png,pdf}
"""
import os, json, textwrap
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); R = f'{ROOT}/novel/results'
FIG, TAB = f'{ROOT}/paper/figures', f'{ROOT}/paper/tables'; os.makedirs(FIG, exist_ok=True)
INK, INK2, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df', '#fcfcfb'
BLUE, ORANGE, GREEN, GOLD = '#2a78d6', '#eb6834', '#1baf7a', '#eda100'
W = 6.69
plt.rcParams.update({'font.size': 8.5, 'font.family': 'DejaVu Sans', 'axes.edgecolor': MUTED, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'xtick.labelsize': 8, 'ytick.labelsize': 8,
                     'axes.titlesize': 9, 'axes.titleweight': 'bold', 'axes.titlecolor': INK, 'legend.frameon': False,
                     'legend.fontsize': 8, 'figure.facecolor': SURF, 'axes.facecolor': SURF, 'savefig.facecolor': SURF})

def clean(ax, grid='x'):
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    if grid: ax.grid(axis=grid, color=GRID, lw=0.6); ax.set_axisbelow(True)

def save(fig, name):
    for ext in ('png', 'pdf'): fig.savefig(f'{FIG}/{name}.{ext}', dpi=300)
    plt.close(fig)

# ───────────────────────────────────────── F1: plants, protocols and the learning-curve timeline
def fig_protocol():
    split = json.load(open(f'{ROOT}/novel/data/_split.json')); dev = set(split['DEV'])
    meta = [m for m in json.load(open(f'{ROOT}/sites/_site_meta.json')) if m['group'] == 'CORE']
    ds = lambda m: m['dataset'].replace('-2013', '').replace('-2019', '')
    order = ['DKASC', 'PVDAQ', 'PVOD', 'SOLETE', 'StateGrid', 'Yulin']
    rows = {d: sorted([m['site'] for m in meta if ds(m) == d]) for d in order}
    fig = plt.figure(figsize=(W, 3.5))
    # (a) plants: one square per plant; hollow = development, filled = confirmation
    ax = fig.add_axes([0.005, 0.02, 0.47, 0.84]); ax.set_xlim(-5.6, 10.4); ax.set_ylim(-6.2, 5.8)
    ax.set_aspect('equal', adjustable='datalim'); ax.set_anchor('N'); ax.axis('off')
    fig.text(0.012, 0.93, '(a) 30 plants, 6 datasets', fontsize=9, weight='bold', color=INK, va='center')
    sq = 0.8
    def box(x, y, filled, cross=False):
        ax.add_patch(Rectangle((x - sq/2, y - sq/2), sq, sq, facecolor=BLUE if filled else SURF, edgecolor=BLUE, lw=1.2))
        if cross:
            for dy in (1, -1): ax.plot([x - 0.22, x + 0.22], [y - 0.22*dy, y + 0.22*dy], color=SURF, lw=1.3)
    for i, d in enumerate(order):
        y = 5 - i
        ax.text(-0.7, y, f'{d} ({len(rows[d])})', ha='right', va='center', fontsize=8, color=INK2)
        for j, s_ in enumerate(rows[d]):
            box(j, y, s_ not in dev, s_ == 'PVOD05')
            if s_ == 'SG7': ax.add_patch(Rectangle((j - 0.5, y - 0.5), 1.0, 1.0, fill=False, edgecolor=ORANGE, lw=1.8))
    yl = 5 - order.index('Yulin')
    ax.add_patch(Rectangle((-0.58, yl - 0.58), len(rows['Yulin']) + 0.16, 1.16, fill=False, edgecolor=ORANGE, lw=1.4, ls=(0, (3, 2))))
    keys = [(-1.5, lambda x, y: ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1.0, 1.0, fill=False, edgecolor=ORANGE, lw=1.8)),
             'LOSO fold: test one plant, train on the other 29'),
            (-2.85, lambda x, y: ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1.0, 1.0, fill=False, edgecolor=ORANGE, lw=1.4, ls=(0, (3, 2)))),
             'LODO fold: test one dataset, train on the other 5'),
            (-4.1, lambda x, y: box(x, y, False), 'development plant (10): used for design work'),
            (-5.3, lambda x, y: box(x, y, True), 'confirmation plant (20): scored once'),
            (-6.6, lambda x, y: box(x, y, True, True), 'no scorable month in the learning curve')]
    for y, draw, lab in keys:
        draw(-4.6, y); ax.text(-3.6, y, lab, va='center', fontsize=8, color=INK2)
    # (b) timeline: context windows on a log axis of days before T, target month on its own linear axis
    fig.text(0.515, 0.93, '(b) Learning-curve protocol', fontsize=9, weight='bold', color=INK, va='center')
    axc = fig.add_axes([0.515, 0.27, 0.33, 0.56]); axt = fig.add_axes([0.86, 0.27, 0.105, 0.56], sharey=axc)
    Ls = [1, 3, 7, 14, 30, 90]; ys = np.arange(len(Ls) + 1)[::-1]
    for y, Lv in zip(ys, Ls + ['all']):
        left = 420 if Lv == 'all' else Lv
        axc.barh(y, left - 0.55, left=0.55, height=0.58, color=GREEN, alpha=0.9 if Lv != 'all' else 0.45, lw=0)
        if Lv == 'all': axc.text(300, y, 'L = all history', ha='left', va='center', fontsize=8, color=INK)
        else: axc.text(Lv*1.18, y, f'L = {Lv} d', ha='right', va='center', fontsize=8, color=INK2)
    axc.set_xscale('log'); axc.set_xlim(500, 0.55); axc.set_ylim(-0.6, len(Ls) + 0.6); axc.set_yticks([])
    axc.set_xticks([300, 90, 30, 7, 1]); axc.set_xticklabels(['300', '90', '30', '7', '1']); axc.minorticks_off()
    axc.set_xlabel('Days before the cut-off T (log scale)')
    axc.axvline(0.55, color=INK, lw=1.2)
    for s_ in ('top', 'right', 'left'): axc.spines[s_].set_visible(False)
    axt.barh(ys, 31, height=0.58, color=ORANGE, lw=0); axt.set_xlim(0, 31); axt.set_xticks([0, 31]); axt.set_xticklabels(['T', '1 mo'])
    for s_ in ('top', 'right', 'left'): axt.spines[s_].set_visible(False)
    axt.tick_params(axis='y', left=False, labelleft=False)
    fig.text(0.68, 0.865, 'context: own hours in [T − L, T)', ha='center', fontsize=8, color=INK)
    fig.text(0.912, 0.865, 'target month', ha='center', fontsize=8, color=INK)
    fig.text(0.515, 0.035, 'Every L is scored on the same target month. T steps\nmonth by month from the first month with 90 days\n'
             'of data. Nothing from another test plant is used.', fontsize=8, color=INK2, va='bottom', linespacing=1.25)
    save(fig, 'fig_protocol')

# ───────────────────────────────────────── F2: the zero-shot ceiling
def fig_zero_shot():
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    Z = pd.read_csv(f'{TAB}/zero_shot.csv')
    keep = {'PHOEBUS': 'PHOEBUS (seed 0)', 'XGBoost': 'XGBoost (tuned)', 'CatBoost': 'CatBoost', 'LightGBM': 'LightGBM',
            'Mean(trees)': 'Mean of the trees', 'Learned physics': 'Learned physics', 'Physical, 2-parameter': 'Physical, 2 parameters',
            'Physical, untrained': 'Physical, untrained'}
    seeds = {'LOSO': [8.78, 9.05, 8.99], 'LODO': [9.72, 9.52, 9.72]}
    order = Z[(Z.protocol == 'LOSO') & Z.model.isin(keep)].sort_values('mean').model.tolist()[::-1]
    fig, axs = plt.subplots(1, 3, figsize=(W, 3.25), constrained_layout=True, gridspec_kw=dict(width_ratios=[1, 1, 0.95]))
    for ax, proto in zip(axs[:2], ('LOSO', 'LODO')):
        g = Z[(Z.protocol == proto) & Z.model.isin(keep)].set_index('model').reindex(order); y = np.arange(len(order))
        best = g['mean'].min()
        ax.axvspan(best, best + 0.4, color=BLUE, alpha=0.10, lw=0, zorder=0)
        for yi, (a_, b_) in enumerate(zip(g['mean'], g['mean_available_days'])): ax.plot([b_, a_], [yi, yi], color=BLUE, lw=0.8, alpha=0.5, zorder=2)
        ax.plot(g['mean'], y, 'o', color=BLUE, ms=6, mec=SURF, mew=1.0, zorder=3)
        ax.plot(g['mean_available_days'], y, 'o', mfc=SURF, mec=BLUE, mew=1.4, ms=6, zorder=3)
        yp = order.index('PHOEBUS'); ax.plot([min(seeds[proto]), max(seeds[proto])], [yp + 0.35] * 2, color=INK2, lw=1.4, solid_capstyle='butt')
        for v in (min(seeds[proto]), max(seeds[proto])): ax.plot([v, v], [yp + 0.25, yp + 0.45], color=INK2, lw=1.0)
        ax.set_yticks(y); ax.set_yticklabels([keep[m] for m in order] if proto == 'LOSO' else [])
        ax.set_ylim(-0.6, len(order) - 0.4)
        ax.set_xlim(7.6, 12.4); ax.set_xlabel('nRMSE (% of capacity)'); ax.set_title(f'({"ab"[proto == "LODO"]}) Zero-shot, {proto}', loc='left')
        clean(ax)
    M = pd.read_csv(f'{R}/study9/9_1_models.csv'); M = M[(M.protocol == 'LODO') & (M.set == 'IFS')]
    mods = ['PHOEBUS', 'XGBoost', 'Mean(trees)', 'Physical, untrained']
    inp = [('measured', 'on-site sensors', BLUE, 'o'), ('era5', 'ERA5 reanalysis', ORANGE, 's'), ('ifs', 'IFS forecast', GREEN, '^')]
    ax = axs[2]; y = np.arange(len(mods))[::-1]
    for k, (src, lab, c, mk) in enumerate(inp):
        v = [M[(M.model == m) & (M.input == src)].nRMSE_mean.iat[0] for m in mods]
        ax.plot(v, y + (1 - k) * 0.22, mk, color=c, ms=6, mec=SURF, mew=0.8, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(['PHOEBUS', 'XGBoost', 'Mean of\nthe trees', 'Physical,\nuntrained'])
    ax.set_xlim(8, 20); ax.set_ylim(-0.6, len(mods) - 0.4); ax.set_xlabel('nRMSE (% of capacity)')
    ax.set_title('(c) Weather source', loc='left'); clean(ax)
    ax.text(0.98, 0.985, 'LODO, 26 plants\nwith IFS archive', transform=ax.transAxes, ha='right', va='top', fontsize=8, color=INK2)
    h = [Line2D([], [], marker='o', ls='', color=BLUE, mec=SURF, ms=6, label='all hours'),
         Line2D([], [], marker='o', ls='', mfc=SURF, mec=BLUE, mew=1.4, ms=6, label='available days only'),
         Patch(color=BLUE, alpha=0.10, label='within 0.4 points of the best'),
         Line2D([], [], color=INK2, lw=1.4, label='PHOEBUS, range of 3 seeds'),
         Line2D([], [], marker='o', ls='', color=BLUE, mec=SURF, ms=6, label='on-site sensors'),
         Line2D([], [], marker='s', ls='', color=ORANGE, mec=SURF, ms=6, label='ERA5 reanalysis'),
         Line2D([], [], marker='^', ls='', color=GREEN, mec=SURF, ms=6, label='IFS forecast')]
    fig.legend(handles=h, loc='outside lower center', ncol=4, handletextpad=0.4, columnspacing=1.2)
    save(fig, 'fig_zero_shot')

# ───────────────────────────────────────── F3: one energy reading
def fig_energy_reading():
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.75), constrained_layout=True, gridspec_kw=dict(width_ratios=[1.25, 0.9, 1]))
    ax = axs[0]
    rows = {}
    for proto in ('LOSO', 'LODO'):
        P = pd.read_csv(f'{R}/study3/phoebus_{proto}_summary.csv') if os.path.exists(f'{R}/study3/phoebus_{proto}_summary.csv') else None
        r = P[(P.rung == 'week') & (P.lag == 1)].iloc[0]; rows[('PHOEBUS', proto)] = (r.zero_shot, r.anchored_oob_w)
        Mo = pd.read_csv(f'{R}/study3/models_{proto}.csv')
        for m in ('XGBoost', 'Mean(trees)', 'Physical, untrained'):
            r = Mo[(Mo.model == m) & (Mo.rung == 'week')].iloc[0]; rows[(m, proto)] = (r.zero_shot, r.anchored)
    mods = ['PHOEBUS', 'XGBoost', 'Mean(trees)', 'Physical, untrained']; y = np.arange(len(mods))[::-1]
    for k, (proto, c) in enumerate((('LOSO', BLUE), ('LODO', ORANGE))):
        for yi, m in zip(y, mods):
            zs, an = rows[(m, proto)]; yy = yi + (0.17 if k == 0 else -0.17)
            ax.annotate('', xy=(an, yy), xytext=(zs, yy), arrowprops=dict(arrowstyle='-|>', color=c, lw=1.4, mutation_scale=9))
            ax.plot(zs, yy, 'o', mfc=SURF, mec=c, mew=1.3, ms=5.5)
        ax.plot([], [], color=c, lw=1.6, label=proto)
    ax.set_yticks(y); ax.set_yticklabels(['PHOEBUS', 'XGBoost', 'Mean of\nthe trees', 'Physical,\nuntrained'])
    ax.set_xlabel('nRMSE (% of capacity)'); ax.set_xlim(6.8, 12.2)
    ax.set_title('(a) Add last week\'s energy', loc='left'); ax.legend(loc='upper right', borderaxespad=0.1); clean(ax)
    # (b) anchor age
    ax = axs[1]
    for proto, c, mk in (('LOSO', BLUE, 'o'), ('LODO', ORANGE, 's')):
        P = pd.read_csv(f'{R}/study3/phoebus_{proto}_summary.csv'); g = P[P.rung == 'month'].sort_values('lag')
        gain = g.zero_shot - g.anchored_oob_w
        ax.plot(g.lag, gain, color=c, marker=mk, ms=5.5, mec=SURF, lw=1.8, label=proto)
        for lg, gv, p in zip(g.lag, gain, g.p): ax.text(lg + 0.07, gv + 0.06, 'n.s.' if p > 0.05 else '', fontsize=8, color=INK2)
    ax.axhline(0.3, color=MUTED, lw=1.0, ls=(0, (4, 3))); ax.text(0.95, 0.25, 'minimum effect', ha='left', va='top', fontsize=8, color=INK2)
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(['1', '2', '3']); ax.set_xlim(0.75, 3.4); ax.set_ylim(0, 2.1); ax.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    ax.set_xlabel('Age of a monthly reading (months)'); ax.set_ylabel('Error reduction (points)')
    ax.set_title('(b) Reading age', loc='left'); clean(ax, 'y')
    # (c) per plant, LODO, week
    ax = axs[2]
    S = pd.read_csv(f'{R}/study3/phoebus_LODO_per_site.csv'); S = S[(S.rung == 'week') & (S.lag == 1)]
    lim = (2, 22); ax.plot(lim, lim, color=MUTED, lw=1.0, ls=(0, (4, 3)))
    ax.scatter(S.base, S.oob, s=22, color=ORANGE, lw=0, zorder=3)
    w = S.loc[S.base.idxmax()]; ax.annotate(f'{w.site}:\n{w.base:.1f} → {w.oob:.1f} %', xy=(w.base, w.oob), xytext=(lim[1] - 0.4, lim[0] + 0.6), ha='right', va='bottom', fontsize=8,
                                              color=INK, arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8))
    ax.text(0.04, 0.96, f'better at {int((S.oob < S.base).sum())}/{len(S)} plants', transform=ax.transAxes, va='top', fontsize=8, color=INK)
    ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_aspect('equal')
    ax.set_xlabel('Zero-shot PHOEBUS (%)'); ax.set_ylabel('With the reading (%)')
    ax.set_title('(c) Per plant (LODO)', loc='left'); ax.set_anchor('N'); clean(ax, 'both')
    save(fig, 'fig_energy_reading')

# ───────────────────────────────────────── F6: decision guide
def fig_decision_guide():
    lo = pd.read_csv(f'{TAB}/learning_curve_loso.csv').set_index('L'); lo.index = lo.index.astype(str)
    I = pd.read_csv(f'{R}/e2_ifs/per_plant.csv'); I['L'] = I.L.astype(str)
    ifs7 = I[I.L == '7']; base_cols = ['A1_scalar', 'A1_shape', 'A1_lgbm_local', 'A1_lgbm_resid', 'A1_xgb_ft']
    b7 = ifs7[base_cols].mean().idxmin(); ifs_gain = (ifs7.E2 - ifs7[b7]).mean(); ifs_rel = ifs_gain / ifs7[b7].mean()
    S3 = pd.read_csv(f'{R}/study3/phoebus_LOSO_summary.csv'); wk = S3[(S3.rung == 'week') & (S3.lag == 1)].iloc[0]
    best7 = lo.loc["7", lo.loc["7", "best_baseline"]]; rel7 = 100*-lo.loc["7", "CSE_minus_best"]/best7
    mn = lambda v, f: format(v, f).replace('-', '−')
    fig = plt.figure(figsize=(W, 3.6)); ax = fig.add_axes([0.01, 0.01, 0.98, 0.98]); ax.set_xlim(0, 100); ax.set_ylim(-7, 62); ax.axis('off')
    ax.annotate('', xy=(99, 23), xytext=(1, 23), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=1.4, mutation_scale=12))
    ax.text(50, 18.8, "History of the new plant's own power", ha='center', fontsize=8.5, color=INK2)
    stages = [(1, 'Day 0', 'metadata and weather', 'Zero-shot model',
               f'PHOEBUS or tuned XGBoost'.replace(' tuned', '\n'+'tuned') + f'\nabout {lo.loc["0", "phoebus"]:.0f} % (the two tie)', BLUE),
              (26, 'One energy total', "a meter reading,\ne.g. last week's", 'Energy anchor',
               f'one scalar correction\n{wk.zero_shot:.1f} → {wk.anchored_oob_w:.1f} % (−{100*(1-wk.anchored_oob_w/wk.zero_shot):.0f} %)', ORANGE),
              (51, '3 days to 1 month', 'hourly power', 'Cold-start ensemble',
               f'7 days: {lo.loc["7", "CSE"]:.2f} %\nbest baseline {best7:.2f} %\n(−{rel7:.0f} %)', GREEN),
              (76, '3 months or more', 'hourly power', 'Residual LightGBM',
               f'90 days: {lo.loc["90", "lgbm_resid"]:.2f} %\nCSE {lo.loc["90", "CSE"]:.2f} %\n(gap below 0.3)', GOLD)]
    for x, when, what, name, num, c in stages:
        ax.add_patch(FancyBboxPatch((x + 0.6, 28), 22.3, 31, boxstyle='round,pad=0.25,rounding_size=1.2', facecolor=SURF, edgecolor=c, lw=1.6))
        ax.add_patch(Rectangle((x + 0.35, 54.6), 22.8, 4.65, facecolor=c, edgecolor='none', alpha=0.16))
        ax.text(x + 11.75, 56.9, when, ha='center', va='center', fontsize=8.5, weight='bold', color=INK)
        ax.text(x + 11.75, 50.2, what, ha='center', va='center', fontsize=8, color=INK2, linespacing=1.2)
        ax.text(x + 11.75, 43.6, name, ha='center', va='center', fontsize=8.5, weight='bold', color=INK)
        ax.text(x + 11.75, 34.6, num, ha='center', va='center', fontsize=8, color=INK2, linespacing=1.3)
        ax.plot([x + 11.75], [23], 'o', color=c, ms=7, mec=SURF, mew=1.2, zorder=3)
    ax.add_patch(FancyBboxPatch((1.6, 1.0), 96.8, 13.6, boxstyle='round,pad=0.25,rounding_size=1.2', facecolor=SURF, edgecolor=MUTED, lw=1.0, ls=(0, (3, 2))))
    ax.text(3.5, 11.6, 'No on-site irradiance sensor (archived weather forecasts instead)', fontsize=8.5, weight='bold', color=INK, va='center')
    ax.text(3.5, 5.6, f'Error is ~5 points higher at zero-shot (~6 points with history). The same order holds; at 7 days\nCSE is {abs(ifs_gain):.2f} points '
            f'({abs(100*ifs_rel):.1f} %) better, lasting beyond 90 days. Conformal 90 % intervals apply throughout.',
            fontsize=8, color=INK2, va='center', linespacing=1.3)
    ax.text(1, -4.0, 'Mean nRMSE (% of capacity) over plants, LOSO, next-month targets (29 plants);\n'
            'the anchor numbers come from the energy-anchor test (30 plants).', fontsize=8, color=MUTED, va='center', linespacing=1.3)
    save(fig, 'fig_decision_guide')

if __name__ == '__main__':
    fig_protocol(); fig_zero_shot(); fig_energy_reading(); fig_decision_guide(); print('written to', FIG)

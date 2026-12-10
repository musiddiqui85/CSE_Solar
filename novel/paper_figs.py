"""Paper figures and tables for the cold-start results (PAPER_PLAN.md, section 2.3 items 1-2).

Inputs: novel/results/robust_loso_seed{0,1,2}/per_plant.csv, robust_lodo/per_plant.csv, e2_intervals/per_plant.csv, data/_split.json,
        chronos_gapfree/<variant>/per_plant.csv (Chronos-2, main text) and chronos_gpu/<variant>/per_plant.csv (hourly-grid run, SI).
Outputs: paper/figures/fig_learning_curve.{png,pdf}, fig_per_plant.{png,pdf}; paper/tables/*.md and *.csv.
Palette: dataviz reference categorical slots 1-4 (validated light mode; slots 3-4 below 3:1 contrast, so every series also has a
legend entry, its own marker, and the numbers are in the tables).
usage: python novel/paper_figs.py
"""
import os, re, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import wilcoxon
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); R = f'{ROOT}/novel/results'
FIG, TAB = f'{ROOT}/paper/figures', f'{ROOT}/paper/tables'; os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
LS = ['0', '1', '3', '7', '14', '30', '90', 'all']; XL = ['0', '1 d', '3 d', '7 d', '14 d', '30 d', '90 d', 'all']
DEV = set(json.load(open(f'{ROOT}/novel/data/_split.json'))['DEV'])
INK, INK2, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df', '#fcfcfb'
C = dict(E2='#2a78d6', A1_scalar='#eb6834', A1_shape='#1baf7a', A1_lgbm_resid='#eda100')
NAME = dict(E2='Cold-start ensemble, CSE (this work)', A1_scalar='Energy anchor (scalar)', A1_shape='Shape correction',
            A1_lgbm_resid='Residual LightGBM', A1_phoebus='Zero-shot PHOEBUS', A1_xgb='Zero-shot XGBoost', chronos2='Chronos-2')
MK = dict(E2='o', A1_scalar='s', A1_shape='^', A1_lgbm_resid='D')
def pub(df):
    """Paper names: E2 is the cold-start ensemble (CSE); E1 is CSE without the shape term. Internal results keep E1 / E2."""
    ren = lambda c: re.sub(r'^E1(?=_|$)', 'CSE_no_shape', re.sub(r'^E2(?=_|$)', 'CSE', c))
    df = df.rename(columns=ren)
    if 'method' in df: df['method'] = df.method.map(ren)
    return df

BASE = ['A1_scalar', 'A1_shape', 'A1_lgbm_local', 'A1_lgbm_resid', 'A1_xgb_ft']
plt.rcParams.update({'font.size': 8.5, 'font.family': 'DejaVu Sans', 'axes.edgecolor': MUTED, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.titlesize': 9.5, 'axes.titleweight': 'bold',
                     'axes.titlecolor': INK, 'legend.frameon': False, 'figure.facecolor': SURF, 'axes.facecolor': SURF,
                     'savefig.facecolor': SURF})

def load(tag, chronos=None):
    M = pd.read_csv(f'{R}/{tag}/per_plant.csv'); M['L'] = M.L.astype(str)
    if chronos:      # ARCHITECTURE_PLAN.md 21.3-21.4: gap-free format in the main text, hourly grid in the SI
        for root, col in (('chronos_gapfree', 'chronos2'), ('chronos_gpu', 'chronos2_grid')):
            G = pd.read_csv(f'{R}/{root}/{chronos}/per_plant.csv'); G['L'] = G.L.astype(str)
            M = M.merge(G[['site', 'L', 'chronos2']].rename(columns={'chronos2': col}), on=['site', 'L'], how='left'); assert M[col].notna().all()
    return M

def best_col(g, Lv):
    cand = ['A1_phoebus', 'A1_xgb'] if Lv == '0' else BASE
    return g[cand].mean().idxmin()

def curve_table(M):
    rows = []
    for Lv in LS:
        g = M[M.L == Lv]; b = best_col(g, Lv); r = dict(L=Lv, plants=len(g))
        for c in ['A1_phoebus', 'A1_xgb'] + BASE + ['chronos2', 'chronos2_grid', 'tabpfn_mixc', 'icl', 'E1', 'E2']: r[c.replace('A1_', '')] = g[c].mean()
        r['best_baseline'] = b.replace('A1_', ''); r['E2_minus_best'] = (g.E2 - g[b]).mean(); r['E2_better'] = int((g.E2 < g[b]).sum())
        r['E2_p'] = wilcoxon(g.E2, g[b], alternative='less').pvalue if Lv != '0' else np.nan
        r['best_incl_chronos2'] = g[[b, 'chronos2']].mean().idxmin().replace('A1_', '')
        rows.append(r)
    return pd.DataFrame(rows)

def fig_curve(loso, lodo):
    fig, axs = plt.subplots(1, 2, figsize=(6.69, 3.4), sharey=True, constrained_layout=True)
    x = np.arange(len(LS))
    for ax, M, title, zs in ((axs[0], loso, 'Leave one site out (29 plants)', 'A1_phoebus'),
                             (axs[1], lodo, 'Leave one dataset out (29 plants)', 'A1_xgb')):
        m = M.groupby('L')[list(C) + [zs, 'chronos2']].mean().reindex(LS)
        ax.plot(x, m['chronos2'], color=MUTED, lw=1.4, ls=(0, (5, 1.5, 1, 1.5)), marker='v', ms=4.5, mec=SURF, mew=1.0,
                label=NAME['chronos2'], zorder=2)
        ax.axhline(m[zs].iat[0], color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1)
        ax.text(len(LS) - 1, m[zs].iat[0] + 0.08, NAME[zs], ha='right', va='bottom', color=INK2, fontsize=8)
        for c in ['A1_scalar', 'A1_shape', 'A1_lgbm_resid', 'E2']:
            ax.plot(x, m[c], color=C[c], lw=2.4 if c == 'E2' else 1.6, marker=MK[c], ms=5.5 if c == 'E2' else 4.5,
                    mec=SURF, mew=1.0, label=NAME[c], zorder=4 if c == 'E2' else 3, solid_capstyle='round')
        ax.set_title(title, loc='left'); ax.set_xticks(x, XL); ax.set_xlabel("History of the new plant's power")
        ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
        ax.axvspan(1.6, 5.4, color='#2a78d6', alpha=0.06, lw=0, zorder=0)
    axs[0].set_ylabel('nRMSE (% of capacity)')
    axs[0].set_ylim(6.45, 10.75)
    for ax in axs: ax.text(3.5, ax.get_ylim()[1] - 0.08, 'largest CSE gain (3 days to 1 month)', ha='center', va='top', color=INK2, fontsize=8)
    h, l = axs[0].get_legend_handles_labels()
    order = [l.index(NAME[c]) for c in ('E2', 'A1_lgbm_resid', 'A1_shape', 'A1_scalar', 'chronos2')]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc='outside lower center', ncol=3, fontsize=8, handlelength=1.8, columnspacing=1.0, handletextpad=0.5)
    for ext in ('png', 'pdf'): fig.savefig(f'{FIG}/fig_learning_curve.{ext}', dpi=300)
    plt.close(fig)

def fig_per_plant(loso, lodo):
    fig, axs = plt.subplots(2, 2, figsize=(6.4, 6.0), constrained_layout=True)
    for i, (M, proto) in enumerate(((loso, 'LOSO'), (lodo, 'LODO'))):
        for j, Lv in enumerate(('7', '30')):
            ax = axs[i, j]; g = M[M.L == Lv]; b = best_col(g, Lv)
            lo, hi = min(g[b].min(), g.E2.min()) - 0.5, max(g[b].max(), g.E2.max()) + 0.5
            ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
            conf = ~g.site.isin(DEV)
            ax.scatter(g[b][conf], g.E2[conf], s=30, color=C['E2'], linewidth=0, zorder=3, label='confirmation plant')
            ax.scatter(g[b][~conf], g.E2[~conf], s=34, facecolor=SURF, edgecolor=C['E2'], linewidth=1.4, zorder=3, label='development plant')
            better = int((g.E2 < g[b]).sum())
            ax.text(0.04, 0.96, f'CSE better at {better}/{len(g)} plants\nmean {(g.E2 - g[b]).mean():+.2f} points'.replace('-', '−'),
                    transform=ax.transAxes, va='top', color=INK, fontsize=8)
            ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect('equal')
            ax.set_title(f'{proto}, {Lv} days of history', loc='left')
            ax.set_xlabel(f'Best baseline: {NAME.get(b, b.replace("A1_", ""))} (nRMSE %)', fontsize=8); ax.set_ylabel('Cold-start ensemble, CSE (nRMSE %)')
            ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
            for s in ('top', 'right'): ax.spines[s].set_visible(False)
    h, l = axs[0, 0].get_legend_handles_labels(); fig.legend(h, l, loc='outside lower center', ncol=2)
    for ext in ('png', 'pdf'): fig.savefig(f'{FIG}/fig_per_plant.{ext}', dpi=300)
    plt.close(fig)

def main():
    loso, lodo = load('robust_loso_seed0', 'sensor_loso'), load('robust_lodo', 'sensor_lodo')
    lines = ['# Learning-curve tables (mean nRMSE over plants, % of capacity; A1 targets; CSE seed 0; CSE = cold-start ensemble, internally E2)\n']
    for M, proto in ((loso, 'LOSO'), (lodo, 'LODO')):
        T = pub(curve_table(M)); T.to_csv(f'{TAB}/learning_curve_{proto.lower()}.csv', index=False)
        lines += [f'\n## {proto}\n', T.to_markdown(index=False, floatfmt='.2f')]
    # seeds
    S = []
    for k in range(3):
        M = load(f'robust_loso_seed{k}')
        for Lv in ('7', '30'):
            g = M[M.L == Lv]; b = best_col(g, Lv)
            S.append(dict(seed=k, L=Lv, best_baseline=b[3:], best=g[b].mean(), E2=g.E2.mean(), E2_minus_best=(g.E2 - g[b]).mean(),
                          better=int((g.E2 < g[b]).sum()), p=wilcoxon(g.E2, g[b], alternative='less').pvalue,
                          E1_minus_best=(g.E1 - g[b]).mean()))
    S = pub(pd.DataFrame(S)); S.to_csv(f'{TAB}/seeds_loso.csv', index=False)
    lines += ['\n## LOSO, three seeds (7 and 30 days)\n', S.to_markdown(index=False, floatfmt='.4g')]
    # intervals
    I = pd.read_csv(f'{R}/e2_intervals/per_plant.csv'); I['L'] = I.L.astype(str)
    I = I[(I.rule == 'q_plant') | (I.rule == 'raw quantiles')]
    J = (I.groupby(['protocol', 'method', 'rule', 'L']).agg(cov_mean=('coverage', 'mean'), cov_worst=('coverage', 'min'),
         plants_ge85=('coverage', lambda c: int((c >= .85).sum())), width=('width', 'mean')).reset_index())
    J['L'] = pd.Categorical(J.L, LS, ordered=True); J = J.sort_values(['protocol', 'rule', 'method', 'L'], ascending=[False, True, True, True])
    J = pub(J); J.to_csv(f'{TAB}/intervals.csv', index=False)
    lines += ['\n## 90 % intervals (q_plant = plant-level conformal; raw quantiles = TabPFN\'s own)\n', J.to_markdown(index=False, floatfmt='.3f')]
    open(f'{TAB}/learning_curve.md', 'w', encoding='utf-8').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
    fig_curve(loso, lodo); fig_per_plant(loso, lodo); print('figures written to', FIG)

if __name__ == '__main__': main()

"""Main-text tables T2, T4, T5, T6 (PAPER_PLAN.md section 2.3).  CSE = cold-start ensemble (internally E2); CSE without the shape
term = E1.  nRMSE in % of the plant's capacity, mean over plants, scored on the A1 target months.

T2  plants: dataset, location, capacity, orientation, irradiance sensor, period, hours, split, scored months.
T4  CSE against the best baseline at 7 and 30 days of history: development (selection), confirmation (primary, pre-registered),
    all 29 plants LOSO seeds 0-2, LODO, A5 (no synthetic pretraining).  Mean difference, relative change, plants better, worst
    plant, one-sided Wilcoxon p with Holm over the two history lengths; CSE without the shape term as a secondary column.
T5  (a) 90 % intervals: plant-level conformal for CSE, LOSO and LODO, with PHOEBUS (L = 0) and TabPFN's own quantiles as
    references; (b) CSE on downloaded weather (IFS where archived, ERA5 before), 29 and 24 plants, next to the sensor-input gain.
T6  what did not work: numbers copied from the study summaries named in the source column.
usage: python novel/paper_tables_main.py   -> paper/tables/T{2,4,5,6}_*.{md,csv}
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
sys.stdout.reconfigure(encoding='utf-8')
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); R = f'{ROOT}/novel/results'
TAB = f'{ROOT}/paper/tables'; os.makedirs(TAB, exist_ok=True)
SPLIT = json.load(open(f'{ROOT}/novel/data/_split.json')); DEV, CONF = set(SPLIT['DEV']), set(SPLIT['CONF'])
BASE = ['A1_scalar', 'A1_shape', 'A1_lgbm_local', 'A1_lgbm_resid', 'A1_xgb_ft']; ZS = ['A1_phoebus', 'A1_xgb']
BNAME = dict(scalar='energy anchor', shape='shape correction', lgbm_local='local LightGBM', lgbm_resid='residual LightGBM',
             xgb_ft='fine-tuned XGBoost', phoebus='PHOEBUS', xgb='XGBoost')
LS = ['0', '1', '3', '7', '14', '30', '90', 'all']

def load(tag, sites=None):
    M = pd.read_csv(f'{R}/{tag}/per_plant.csv'); M['L'] = M.L.astype(str)
    return M[M.site.isin(sites)] if sites is not None else M

def holm(ps):
    o = np.argsort(ps); out = np.empty(len(ps)); run = 0.0
    for k, i in enumerate(o): run = max(run, min(1.0, (len(ps) - k)*ps[i])); out[i] = run
    return out

def write(name, title, notes, blocks):
    md = [f'# {title}\n', notes + '\n']
    for head, df, fmt in blocks:
        if head: md.append(f'\n## {head}\n')
        txt = df.copy()
        for c in txt.columns:
            if pd.api.types.is_float_dtype(txt[c]): txt[c] = txt[c].map(lambda v: '' if pd.isna(v) else format(v, fmt))
        md.append(txt.astype(str).to_markdown(index=False, disable_numparse=True))
    open(f'{TAB}/{name}.md', 'w', encoding='utf-8').write('\n'.join(md) + '\n')
    pd.concat([d.assign(block=h or '') for h, d, _ in blocks]).to_csv(f'{TAB}/{name}.csv', index=False)
    print('\n'.join(md), '\n')

# ---------------------------------------------------------------- T2
def t2():
    meta = pd.DataFrame(json.load(open(f'{ROOT}/sites/_site_meta.json'))); meta = meta[meta.group == 'CORE']
    sse = pd.read_csv(f'{R}/robust_loso_seed0/sse.csv'); months = sse[(sse.method == 'E2') & (sse.L.astype(str) == '7')].groupby('site').T.nunique()
    ds = lambda d: d.replace('-2013', ' (2013)').replace('-2019', ' (2019)')
    rows = []
    for m in meta.itertuples():
        yr = lambda t: t[:7]
        rows.append({'plant': m.site, 'dataset': ds(m.dataset), 'country': m.country, 'lat': f'{m.lat:.2f}', 'lon': f'{m.lon:.2f}',
                     'capacity (kW)': f'{m.capacity_kw:,.1f}' if m.capacity_kw < 100 else f'{m.capacity_kw:,.0f}',
                     'tilt / azimuth (deg)': f'{m.tilt:g} / {m.azimuth:g}', 'irradiance on site': m.irradiance.replace(' (weather station)', ''),
                     'period': f'{yr(m.start)} to {yr(m.end)}', 'hours': int(m.n_hours),
                     'split': 'development' if m.site in DEV else 'confirmation', 'scored months': int(months.get(m.site, 0))})
    T = pd.DataFrame(rows)
    order = ['DKASC (2013)', 'DKASC (2019)', 'PVDAQ', 'PVOD', 'SOLETE', 'StateGrid', 'Yulin']
    T['o'] = T.dataset.map(order.index); T = T.sort_values(['o', 'plant']).drop(columns='o')
    S = T.groupby('dataset', sort=False).agg(plants=('plant', 'size'), development=('split', lambda s: int((s == 'development').sum())),
                                             hours=('hours', 'sum'), scored_months=('scored months', 'sum')).reset_index()
    notes = ('Hourly daytime data after harmonisation and quality control. Capacity: the normalising capacity used for nRMSE (from the '
             'harmoniser). Azimuth 180 = facing south, 0 = facing north (DKASC, southern hemisphere). Yulin periods are as stated by '
             'the dataset; the data are from 2019 (errata table). SOLETE times are as published (labelled UTC+1, in fact UTC; errata '
             'table, sensitivity check in the SI). DKA1A is listed by DKASC as a dual-axis tracker but behaves as a fixed 20 deg panel '
             '(errata). Scored months: A1 target months in the learning curve (PVOD05 has none, so 29 plants are scored). Split: '
             f'pre-registered, {SPLIT["rule"]}.')
    write('T2_plants', 'T2. The 30 plants', notes, [('', T, '.2f'), ('By dataset', S, '.0f')])

# ---------------------------------------------------------------- T4
def gain(M, label, protocol):
    out = {'setting': label, 'protocol': protocol, 'plants': M.site.nunique()}; ps = []
    for Lv in ('7', '30'):
        g = M[M.L == Lv]; b = g[BASE].mean().idxmin(); d = g.E2 - g[b]
        out.update({f'{Lv} d: best baseline': f'{BNAME[b[3:]]} {g[b].mean():.2f}', f'{Lv} d: CSE': g.E2.mean(),
                    f'{Lv} d: CSE - best': d.mean(), f'{Lv} d: relative (%)': 100*d.mean()/g[b].mean(),
                    f'{Lv} d: better': f'{int((d < 0).sum())}/{len(d)}', f'{Lv} d: worst plant': d.max(),
                    f'{Lv} d: CSE w/o shape - best': (g.E1 - g[b]).mean()})
        ps.append(wilcoxon(g.E2, g[b], alternative='less').pvalue)
    for Lv, p, q in zip(('7', '30'), ps, holm(np.array(ps))): out[f'{Lv} d: p (Holm)'] = q
    return out

def t4():
    rows = [gain(load('posthoc_p1'), 'Development (selection of CSE)', 'LOSO'),
            gain(load('confirmation'), 'Confirmation (primary, run once)', 'LOSO'),
            *[gain(load(f'robust_loso_seed{k}'), f'All plants, seed {k}', 'LOSO') for k in range(3)],
            gain(load('robust_lodo'), 'All plants, seed 0', 'LODO'),
            gain(load('a5_nosyn'), 'A5: confirmation plants, no synthetic pretraining', 'LOSO')]
    T = pd.DataFrame(rows)
    cols = lambda Lv: [c for c in T.columns if c.startswith(f'{Lv} d:')]
    A = T[['setting', 'protocol', 'plants'] + cols('7')].copy(); B = T[['setting', 'protocol', 'plants'] + cols('30')].copy()
    for X in (A, B):
        for c in X.columns:
            if c.endswith('p (Holm)'): X[c] = X[c].map(lambda v: f'{v:.1e}')
    notes = ('CSE = cold-start ensemble, the equal-weight mean of TabPFN with correction features, the in-context model and the shape '
             'correction; selected on the 10 development plants and run once on the 19 scorable confirmation plants (pre-registered). '
             'Best baseline: lowest mean among energy anchor, shape correction, local LightGBM, residual LightGBM and fine-tuned '
             'XGBoost on the same plants and months. Worst plant: largest per-plant CSE - best (positive = CSE worse there). '
             'p: one-sided Wilcoxon signed-rank over plants, Holm over the two history lengths within each row. CSE w/o shape - best: '
             'the secondary ensemble (TabPFN and in-context model only), reported, not selected. Gate: CSE - best <= -0.3 at 7 or 30 days. '
             'Development p values are over 10 plants and the selection was made on them (post-hoc, declared).')
    write('T4_cse', 'T4. Cold-start ensemble against the best baseline at 7 and 30 days of history (nRMSE %)', notes,
          [('7 days of history', A, '.2f'), ('30 days of history', B, '.2f')])

# ---------------------------------------------------------------- T5
def t5():
    I = pd.read_csv(f'{R}/e2_intervals/per_plant.csv'); I['L'] = I.L.astype(str)
    I = I[(I.rule == 'q_plant') | (I.rule == 'raw quantiles')]
    I['method'] = I.method.map(lambda m: 'CSE, plant-level conformal' if m == 'E2' else 'PHOEBUS zero-shot, plant-level conformal' if m == 'phoebus'
                               else "TabPFN's own 5-95 % quantiles" + (' (seed 1)' if 'seed 1' in m else ''))
    I = I[I.L.isin(['0', '7', '30', 'all'])]
    A = (I.groupby(['protocol', 'method', 'L']).agg(plants=('site', 'size'), coverage_mean=('coverage', 'mean'), coverage_worst=('coverage', 'min'),
         plants_ge_85=('coverage', lambda c: int((c >= .85).sum())), width=('width', 'mean')).reset_index())
    A['L'] = pd.Categorical(A.L, LS, ordered=True)
    A['m'] = A.method.map(lambda m: 0 if m.startswith('PHOEBUS') else 1 if m.startswith('CSE') else 2)
    A = A.sort_values(['protocol', 'm', 'L'], ascending=[False, True, True]).drop(columns='m')
    A['L'] = A.L.astype(str).map(lambda v: v if v in ('0', 'all') else f'{v} d')
    sens = load('robust_loso_seed0'); rows = []
    for tag, label in (('e2_ifs', 'all 29 (IFS where archived, ERA5 before)'), ('e2_ifs_24', '24 with IFS on every hour')):
        M = load(tag); ps = {}
        for Lv in LS:
            g = M[M.L == Lv]; b = g[ZS if Lv == '0' else BASE].mean().idxmin(); d = g.E2 - g[b]
            s = sens[sens.site.isin(g.site) & (sens.L == Lv)]; bs = s[ZS if Lv == '0' else BASE].mean().idxmin()
            r = {'plants': label, 'L': Lv if Lv in ('0', 'all') else f'{Lv} d', 'best baseline': f'{BNAME[b[3:]]} {g[b].mean():.2f}',
                 'CSE': g.E2.mean(), 'CSE - best': d.mean(), 'relative (%)': 100*d.mean()/g[b].mean(), 'better': f'{int((d < 0).sum())}/{len(d)}',
                 'worst plant': d.max(), 'sensor inputs: CSE - best': (s.E2 - s[bs]).mean(),
                 'sensor inputs: relative (%)': 100*(s.E2 - s[bs]).mean()/s[bs].mean(), 'p': np.nan}
            if Lv in ('7', '30'): ps[len(rows)] = wilcoxon(g.E2, g[b], alternative='less').pvalue
            rows.append(r)
        for (i, p), q in zip(ps.items(), holm(np.array(list(ps.values())))): rows[i]['p'] = q
    B = pd.DataFrame(rows); B['p'] = B.p.map(lambda v: '' if np.isnan(v) else f'{v:.1e}')
    notes = ('(a) Coverage per plant over its A1 target hours, then mean and worst plant over plants; width = mean interval width in % of '
             'capacity. Plant-level conformal: scale and quantile fitted on the other plants (LOSO) or the other datasets\' plants '
             '(LODO) at the same history length, 90 % nominal. TabPFN quantiles: under LOSO the seed-0 per-month files were not kept, '
             'so seed 1 is shown. (b) Downloaded weather instead of on-site sensors: every component and every baseline rebuilt on '
             'these inputs; LOSO, seed 0. At L = 0 the reference is the best zero-shot model. p: one-sided Wilcoxon, Holm over 7 and 30 '
             'days. Sensor-input columns: the same quantity on sensor inputs for the same plants.')
    write('T5_intervals_ifs', 'T5. Intervals for the cold-start ensemble, and the ensemble on downloaded weather', notes,
          [('(a) 90 % intervals', A, '.3f'), ('(b) Downloaded weather (IFS), LOSO (nRMSE %)', B, '.2f')])

# ---------------------------------------------------------------- T6
T6 = [
    ('Zero-shot', 'Physics-structured network (PHOEBUS) instead of tuned XGBoost',
     'LOSO 8.78 vs 8.98 at seed 0 (p = 0.04), but 8.94 as the mean of 3 seeds (p = 0.48); LODO 9.65 (3 seeds) vs 9.35',
     'no reliable gain', 'paper/tables/zero_shot.md; study8'),
    ('Zero-shot', 'Fusion of the PHOEBUS experts: equal weights, shrinkage, sky-conditioned gate, neural stacking (vs constant gate)',
     'LOSO 8.78-8.98 vs 8.78; LODO 9.53-9.76 vs 9.72; no variant significantly better (two-sided p >= 0.05); sky gate worse under LODO (10/30 better, p = 0.02)',
     'no gain', 'study45 (Study 4)'),
    ('Zero-shot', 'PHOEBUS hyper-parameter search, 16 configurations on the development plants',
     'the frozen design ranked first (9.84); rerun on all plants identical (8.78)', 'no gain', 'study8 (8c)'),
    ('Zero-shot', 'XGBoost tuned with 48 trials instead of 8',
     'LOSO 8.99 vs 8.98 (p = 0.82); LODO 9.58 vs 9.35 (p = 0.005), robust objective 9.58 (p = 0.001)',
     'worse under LODO (inner-loop overfitting)', 'study8 (8a)'),
    ('Zero-shot', 'Training without availability- and curtailment-flagged days',
     'PHOEBUS LOSO 8.78 -> 9.04 (8/30 plants better); XGBoost, tree mean and PHOEBUS LODO change by <= 0.07 (one-sided p >= 0.28)',
     'no gain', 'study2 (2d)'),
    ('Zero-shot', 'Sensor-modality randomisation (GHI-only training copies), XGBoost LODO',
     '9.35 -> 9.47 (augmented), 9.30 (augmented + flag, two-sided p = 0.08)', 'no significant gain', 'study7 (7c)'),
    ('Intervals', 'Conformal variants: CQR, conditional, weighted (vs plant-level conformal, 39.3 % wide, LOSO)',
     'width 37.2-42.3 (LOSO), 40.8-49.0 (LODO, plant-level conformal 43.4); the narrower conditional variant loses worst-plant coverage (0.79 LOSO, 0.72 LODO)',
     'none 25 % narrower at equal coverage', 'study45 (Study 5)'),
    ('Energy reading', 'Energy anchor 3 months old',
     '8.69 -> 8.56, 14/30 plants better, p = 0.50 (1-month-old anchor: 7.40, 23/30, p < 0.001)', 'stale after 2-3 months', 'study3 (3d)'),
    ('History', 'In-context model alone (development plants)', '+0.07 / +0.30 against the best baseline at 7 / 30 days',
     'gate fails', 'ARCHITECTURE_PLAN.md 11'),
    ('History', 'TabPFN alone (development plants)', '-0.18 / -0.17 at 7 / 30 days; with the correction features -0.10 / -0.08',
     'gate fails; features do not help it alone', 'ARCHITECTURE_PLAN.md 12-13'),
    ('History', 'TabPFN with the plant\'s own history only (no other plants in context)', '14.69 at 1 day and 10.28 at 7 days, vs 8.98 and 7.95',
     'much worse', 'ARCHITECTURE_PLAN.md 12'),
    ('History', 'Any ensemble with no history', 'CSE +0.11 (LOSO) and +0.04 (LODO) against the best zero-shot model',
     'zero-shot stays best at L = 0', 'paper/tables/T4_cse.md; ARCHITECTURE_PLAN.md 16'),
    ('History', 'Chronos-2 with the declared hourly-grid input', '11.59 at 7 days, worse than zero-shot PHOEBUS (8.99) at every history length; gap-free input 8.30 (CSE 7.02)',
     'never the best baseline', 'ARCHITECTURE_PLAN.md 21'),
    ('Inputs', 'Satellite cloud-motion features', 'not run: accounts and hundreds of GB per region needed; DKASC 2013-16 and PVDAQ1433 predate Himawari-8 / GOES-16',
     'not feasible', 'study9 (notes)'),
]

def t6():
    T = pd.DataFrame(T6, columns=['stage', 'what was tried', 'result (nRMSE %, mean over plants)', 'verdict', 'source'])
    notes = ('Zero-shot rows: 30 plants, all hours. History rows: A1 learning-curve targets (development plants: 10; all plants: 29). '
             'p: Wilcoxon signed-rank over plants. Details in Appendix C; sources are under novel/results/ unless a path is given.')
    write('T6_negative', 'T6. What did not work', notes, [('', T, '.2f')])

if __name__ == '__main__':
    t2(); t4(); t5(); t6()

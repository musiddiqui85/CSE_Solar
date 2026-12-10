"""Study 2: target definition and availability (STUDY_PLAN_improvements.md).

2a  every model scored on all hours and on available days (detector: untrained physical model, daily, lo = 0.5)
2b  detector sensitivity: lo in {0.4, 0.5, 0.6}; daily vs hourly; physical vs learned-physics reference
2c  capacity proxy recomputed on available days; C / nameplate
2d  training-side cleaning: the same model trained with and without flagged days in the training plants' labels,
    scored on all hours and on available days of the unseen plant
usage: python novel/study2.py   -> novel/results/study2/*.csv and summary.md   (uses whatever runs have finished)
"""
import os, sys, glob, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, spearmanr
ROOT = os.environ.get('LOSO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
sys.path.insert(0, f'{ROOT}/novel')
from availability import flags, FI
R = f'{ROOT}/novel/results'; OUT = f'{R}/study2'; os.makedirs(OUT, exist_ok=True)
IDX = json.load(open(f'{ROOT}/novel/data/_index.json')); CORE = IDX['CORE']
META = {m['site']: m for m in json.load(open(f'{ROOT}/sites/_site_meta.json'))}
DS = {s: META[s]['dataset'].replace('-2013', '').replace('-2019', '') for s in CORE}
DATA = {s: dict(np.load(f'{ROOT}/novel/data/{s}.npz')) for s in CORE}
nrmse = lambda y, p: 100*np.sqrt(np.mean((p - y)**2))
nmbe = lambda y, p: 100*np.mean(p - y)
lines = []
def say(s=''): print(s); lines.append(s)
def md(df, f='.2f'): return df.to_markdown(index=False, floatfmt=f)

# ───────── prediction sets: (protocol, label) -> {site: array}
def fusedset(tag, key):
    fs = glob.glob(f'{R}/{tag}/fusedpred_*.npz')
    return {os.path.basename(f)[10:-4]: np.load(f)[key].astype(float) for f in fs} if len(fs) >= 30 else None
def predset(tag, key):
    fs = glob.glob(f'{R}/{tag}/pred_*.npz')
    return {os.path.basename(f)[5:-4]: np.clip(np.load(f)[key].astype(float), 0, 1) for f in fs} if len(fs) >= 30 else None
SETS = {}
for proto, ph, tr in [('LOSO', 'repro_loso', 'trees_loso'), ('LODO', 'repro_lodo3', 'trees_lodo')]:
    for lab, key in [('PHOEBUS', 'gate_const4'), ('PSN-ctx', 'expert_ctx'), ('PSN-free', 'expert_free'), ('GBDT expert', 'expert_gbdt'), ('Learned physics', 'expert_phys')]:
        v = fusedset(ph, key)
        if v: SETS[(proto, lab)] = v
    for lab, key in [('XGBoost', 'xgb'), ('LightGBM', 'lgbm'), ('CatBoost', 'cat'), ('Mean(trees)', 'mean_trees'), ('Mean(trees+physical)', 'mean_trees_phys'),
                     ('Physical, 2-parameter', 'physical_cal'), ('Physical, untrained', 'physical')]:
        v = predset(tr, key)
        if v: SETS[(proto, lab)] = v
say(f'# Study 2 results\n\nPrediction sets found: {len(SETS)} ' + str(sorted({p for p, _ in SETS})))

# ───────── detectors
FL = {}
for s in CORE:
    d = DATA[s]
    for lo in (0.4, 0.5, 0.6): FL[(s, f'day{lo}')] = flags(d['X'], d['y'], d['day'], lo=lo)
    FL[(s, 'hour0.5')] = flags(d['X'], d['y'], d['day'], lo=0.5, mode='hour')
lp = fusedset('repro_loso', 'expert_phys')
if lp:
    for s in CORE: FL[(s, 'learnedphys_day0.5')] = flags(DATA[s]['X'], DATA[s]['y'], DATA[s]['day'], lo=0.5, ref=lp[s])
DET = sorted({k for _, k in FL})

# ───────── 2a  ceiling for every model
rows = []
for (proto, lab), P in SETS.items():
    for s in CORE:
        y, p = DATA[s]['y'].astype(float), P[s]; k = ~FL[(s, 'day0.5')]
        rows.append(dict(protocol=proto, model=lab, site=s, dataset=DS[s], nRMSE_all=nrmse(y, p), nRMSE_avail=nrmse(y[k], p[k]),
                         nMBE_all=nmbe(y, p), nMBE_avail=nmbe(y[k], p[k])))
A = pd.DataFrame(rows); A.to_csv(f'{OUT}/2a_per_site.csv', index=False)
if len(A):
    S = A.groupby(['protocol', 'model']).agg(all_mean=('nRMSE_all', 'mean'), avail_mean=('nRMSE_avail', 'mean'), all_worst=('nRMSE_all', 'max'),
                                             avail_worst=('nRMSE_avail', 'max'), absMBE_all=('nMBE_all', lambda x: x.abs().mean()),
                                             absMBE_avail=('nMBE_avail', lambda x: x.abs().mean())).reset_index()
    S['drop'] = S.all_mean - S.avail_mean
    S = S.sort_values(['protocol', 'avail_mean']); S.to_csv(f'{OUT}/2a_summary.csv', index=False)
    say('\n## 2a. Every model on all hours and on available days (untrained-physics daily detector, lo = 0.5)\n'); say(md(S))
    for proto, g in S.groupby('protocol'):
        if len(g) > 3:
            rho = spearmanr(g.all_mean, g.avail_mean).correlation
            say(f'\n{proto}: Spearman rank correlation of model ranking, all hours vs available days = {rho:.3f}')

# ───────── 2b  detector sensitivity
rows = []
for s in CORE:
    y = DATA[s]['y'].astype(float); ref = FL[(s, 'day0.5')]
    for det in DET:
        f = FL[(s, det)]; inter = (f & ref).sum(); uni = (f | ref).sum()
        rows.append(dict(site=s, dataset=DS[s], detector=det, flag_hours=f.mean(), flag_energy=y[f].sum()/y.sum(), jaccard_vs_day0_5=inter/uni if uni else 1.0))
B = pd.DataFrame(rows); B.to_csv(f'{OUT}/2b_detector_per_site.csv', index=False)
Bs = B.groupby('detector').agg(flag_hours=('flag_hours', 'mean'), flag_energy=('flag_energy', 'mean'), jaccard=('jaccard_vs_day0_5', 'mean'),
                               plants_flagged=('flag_hours', lambda x: int((x > 0).sum()))).reset_index()
say('\n## 2b. Detector sensitivity (mean over 30 plants)\n'); say(md(Bs, '.3f'))
Bd = B[B.detector == 'day0.5'].groupby('dataset')[['flag_hours', 'flag_energy']].mean().reset_index()
say('\nFlagged share by dataset (daily, lo = 0.5)\n'); say(md(Bd, '.3f'))
# score sensitivity for PHOEBUS
rows = []
for (proto, lab), P in SETS.items():
    if lab not in ('PHOEBUS', 'XGBoost'): continue
    for det in DET:
        e = []
        for s in CORE:
            k = ~FL[(s, det)]; e.append(nrmse(DATA[s]['y'][k].astype(float), P[s][k]))
        rows.append(dict(protocol=proto, model=lab, detector=det, nRMSE_avail_mean=np.mean(e), worst=np.max(e)))
if rows:
    Bt = pd.DataFrame(rows); Bt.to_csv(f'{OUT}/2b_scores.csv', index=False)
    say('\nAvailable-day score of PHOEBUS and XGBoost under each detector\n'); say(md(Bt))

# ───────── 2c  capacity proxy
rows = []
for s in CORE:
    y = DATA[s]['y'].astype(float); k = ~FL[(s, 'day0.5')]
    c_ratio = float(np.quantile(y[k], 0.999)) if k.sum() > 50 else np.nan     # C_avail / C, since y = P / C
    npl = META[s].get('nameplate_kw')
    rows.append(dict(site=s, dataset=DS[s], C_over_nameplate=META[s]['capacity_kw']/npl if npl else np.nan, Cavail_over_C=c_ratio,
                     flagged_hours=1 - k.mean(), flagged_energy=1 - y[k].sum()/y.sum()))
C = pd.DataFrame(rows).sort_values('C_over_nameplate'); C.to_csv(f'{OUT}/2c_capacity.csv', index=False)
say('\n## 2c. Capacity proxy (C = 99.9th percentile of daytime power)\n')
say(md(C, '.3f'))
say(f"\nPlants whose proxy moves by more than 2 % when recomputed on available days: {int((np.abs(C.Cavail_over_C - 1) > 0.02).sum())}")

# ───────── 2d  training-side cleaning
PAIRS = [('LOSO', 'PHOEBUS', ('repro_loso', 'clean_loso', 'gate_const4', 'fused')),
         ('LOSO', 'XGBoost', ('trees_loso', 'trees_loso_clean0.5', 'xgb', 'pred')), ('LOSO', 'Mean(trees)', ('trees_loso', 'trees_loso_clean0.5', 'mean_trees', 'pred')),
         ('LODO', 'PHOEBUS', ('repro_lodo3', 'clean_lodo3', 'gate_const4', 'fused')),
         ('LODO', 'XGBoost', ('trees_lodo', 'trees_lodo_clean0.5', 'xgb', 'pred')), ('LODO', 'Mean(trees)', ('trees_lodo', 'trees_lodo_clean0.5', 'mean_trees', 'pred'))]
rows, per = [], []
for proto, lab, (a, b, key, kind) in PAIRS:
    get = fusedset if kind == 'fused' else predset
    P0, P1 = get(a, key), get(b, key)
    if not (P0 and P1): rows.append(dict(protocol=proto, model=lab, status='not yet run')); continue
    for s in CORE:
        y = DATA[s]['y'].astype(float); k = ~FL[(s, 'day0.5')]
        per.append(dict(protocol=proto, model=lab, site=s, all_base=nrmse(y, P0[s]), all_clean=nrmse(y, P1[s]), avail_base=nrmse(y[k], P0[s][k]), avail_clean=nrmse(y[k], P1[s][k])))
    g = pd.DataFrame([r for r in per if r['protocol'] == proto and r['model'] == lab])
    rows.append(dict(protocol=proto, model=lab, status='done', all_base=g.all_base.mean(), all_clean=g.all_clean.mean(), avail_base=g.avail_base.mean(),
                     avail_clean=g.avail_clean.mean(), better_all=int((g.all_clean < g.all_base).sum()), better_avail=int((g.avail_clean < g.avail_base).sum()),
                     p_all=wilcoxon(g.all_clean, g.all_base, alternative='less').pvalue, p_avail=wilcoxon(g.avail_clean, g.avail_base, alternative='less').pvalue))
pd.DataFrame(per).to_csv(f'{OUT}/2d_per_site.csv', index=False)
Dd = pd.DataFrame(rows); Dd.to_csv(f'{OUT}/2d_summary.csv', index=False)
say('\n## 2d. Training without flagged days (one-sided Wilcoxon: cleaned better)\n'); say(md(Dd, '.3f'))
open(f'{OUT}/summary.md', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')

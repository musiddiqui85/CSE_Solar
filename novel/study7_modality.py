"""Study 7: sensor-modality domain randomisation (STUDY_PLAN_improvements.md, Stage 7).

Every plant gets a second, "GHI-only" feature copy built with the earlier study's own builder (code/features32.py)
from measured GHI, air temperature and wind only: diffuse/direct/POA channels are withheld, so GHI is decomposed
with Erbs and transposed with Hay-Davies, exactly as at the paper's GHI-only plants.  Same rows, same power.
Native modality code: 2 = POA measured (PVDAQ, SOLETE), 1 = measured diffuse/direct used, 0 = GHI-only already.

7a  diagnostic: LODO bias by dataset against modality; how much the GHI-only copy moves POA at each plant
7c  XGBoost under LODO with the paper's LODO-tuned settings, trained on
      base      native features (the paper)
      aug       native + GHI-only copies of the training plants (each copy at half the hours, so balance is unchanged)
      aug_flag  aug + a modality-flag feature
      flag      native + modality flag, no augmentation
    each scored on the held-out plants' native features and on their GHI-only copy (robustness)
usage: python novel/study7_modality.py          -> novel/results/study7/*.csv, summary.md
"""
import os, sys, json, glob
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
ROOT = os.environ.get('LOSO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
OUT = f'{ROOT}/novel/results/study7'; os.makedirs(OUT, exist_ok=True)
os.environ['PV_FEAT'] = f'{OUT}/_feat_unused'                       # features32 creates its output folders on import
sys.path.insert(0, f'{ROOT}/code')
import features32 as F32
import loso32 as L
from sklearn.preprocessing import StandardScaler
CORE = L.CORE; META = L.META
DS = {s: META[s]['dataset'].replace('-2013', '').replace('-2019', '') for s in CORE}
lines = []
def say(s=''): print(s, flush=True); lines.append(s)
def md(df, f='.3f'): return df.to_markdown(index=False, floatfmt=f)
nrmse = lambda y, p: 100*np.sqrt(np.mean((p - y)**2)); nmbe = lambda y, p: 100*np.mean(p - y)
FI = {f: i for i, f in enumerate(L.FEATURES)}

# ───────── GHI-only copies
def ghi_only(s):
    f = f'{OUT}/ghionly_{s}.npz'
    if os.path.exists(f): return np.load(f)['X']
    z = np.load(f'{ROOT}/novel/data/{s}.npz'); X = z['X']; m = dict(META[s]); t = pd.to_datetime(z['ts'], unit='s', utc=True)
    m['tilt'], m['azimuth'] = float(z['meta'][0]), float(z['meta'][1]); m['mount'] = 'fixed'       # mounting as used in the arrays
    d = pd.DataFrame(dict(p_norm=z['y'], capacity_kw=m['capacity_kw']), index=t)
    nan = np.full(len(t), np.nan)
    fr = F32.build_frame(d, m, X[:, FI['ghi']], nan, nan, nan, X[:, FI['temp_air']], X[:, FI['wind']])
    fr = fr.reindex(t)
    Xg = fr[L.FEATURES].values.astype(np.float32)
    Xg = np.where(np.isfinite(Xg), Xg, X)                                  # rows the builder dropped keep native values
    np.savez_compressed(f, X=Xg); return Xg

D = {s: L.load_site(s) for s in CORE}
G = {s: ghi_only(s) for s in CORE}
rows = []
for s in CORE:
    Xn, Xg = D[s]['X'], G[s]; up = Xn[:, FI['elev']] > 20
    dpoa = np.mean(Xg[up, FI['poa_global']])/np.mean(Xn[up, FI['poa_global']]) - 1
    dbf = np.mean(Xg[up, FI['beam_frac']] - Xn[up, FI['beam_frac']])
    mod = 2 if 'POA' in META[s]['irradiance'] else (0 if abs(dpoa) < 0.002 and abs(dbf) < 0.002 else 1)
    rows.append(dict(site=s, dataset=DS[s], irradiance=META[s]['irradiance'], modality=mod, poa_change_ghionly=dpoa, beamfrac_change=dbf))
M = pd.DataFrame(rows); M.to_csv(f'{OUT}/7a_modality.csv', index=False); MOD = dict(zip(M.site, M.modality))
say('# Study 7: sensor-modality randomisation\n\n## 7a. What the GHI-only copy changes (elevation > 20 deg)\n'); say(md(M))

# LODO bias by dataset vs modality, from the paper's tuned XGBoost (lodo_tuned) and the physical model
B = []
for s in CORE:
    f = f'{ROOT}/novel/results/lodo_tuned/pred_{s}.npz'
    if os.path.exists(f):
        z = np.load(f); B.append(dict(site=s, dataset=DS[s], modality=MOD[s], nMBE_xgb=nmbe(z['y'], z['xgb']), nMBE_physical=nmbe(z['y'], z['physical'])))
if B:
    B = pd.DataFrame(B).groupby(['dataset']).agg(modality=('modality', lambda x: sorted(set(x))), nMBE_xgb=('nMBE_xgb', 'mean'), nMBE_physical=('nMBE_physical', 'mean')).reset_index()
    say('\nLODO mean bias by held-out dataset (tuned XGBoost and untrained physical model)\n'); say(md(B))

# ───────── 7c  XGBoost under LODO
def stack(sites, variant, seed=0):
    X, y = [], []
    for s in sites:
        if variant in ('base', 'flag'):
            m = L.day_mask(D[s], L.TRAIN_CAP, seed); Xs = D[s]['X'][m]; fl = np.full(m.sum(), MOD[s])
            X.append(np.column_stack([Xs, fl]) if variant == 'flag' else Xs); y.append(D[s]['y'][m])
        else:
            m1 = L.day_mask(D[s], L.TRAIN_CAP//2, seed); m2 = L.day_mask(D[s], L.TRAIN_CAP//2, seed + 1)
            Xa = np.vstack([D[s]['X'][m1], G[s][m2]]); fl = np.r_[np.full(m1.sum(), MOD[s]), np.zeros(m2.sum())]
            X.append(np.column_stack([Xa, fl]) if variant == 'aug_flag' else Xa); y.append(np.r_[D[s]['y'][m1], D[s]['y'][m2]])
    return np.vstack(X), np.concatenate(y)

res = []
for g in sorted(set(DS.values())):
    tests = [s for s in CORE if DS[s] == g]; tr = [s for s in CORE if DS[s] != g]
    prm = json.load(open(f'{ROOT}/novel/results/lodo_tuned/done_{g}.json'))['xgb']
    for v in ('base', 'aug', 'aug_flag', 'flag'):
        X, y = stack(tr, v); sc = StandardScaler().fit(X); m = L.fit_tree('xgb', prm, sc.transform(X), y)
        for S in tests:
            for test_feat, Xt in (('native', D[S]['X']), ('ghi_only', G[S])):
                Xt2 = np.column_stack([Xt, np.full(len(Xt), MOD[S] if test_feat == 'native' else 0)]) if v in ('flag', 'aug_flag') else Xt
                p = np.clip(m.predict(sc.transform(Xt2)), 0, 1)
                res.append(dict(site=S, dataset=g, variant=v, test_features=test_feat, nRMSE=nrmse(D[S]['y'], p), nMBE=nmbe(D[S]['y'], p)))
    say(f'{g} done')
R = pd.DataFrame(res); R.to_csv(f'{OUT}/7c_per_site.csv', index=False)
rows = []
for (v, tf), gg in R.groupby(['variant', 'test_features']):
    base = R[(R.variant == 'base') & (R.test_features == tf)].set_index('site'); gg = gg.set_index('site')
    r = dict(variant=v, test_features=tf, nRMSE_mean=gg.nRMSE.mean(), worst=gg.nRMSE.max(), abs_nMBE=gg.nMBE.abs().mean(),
             dataset_abs_bias=gg.groupby('dataset').nMBE.mean().abs().mean())
    if v != 'base': r.update(better_than_base=int((gg.nRMSE < base.nRMSE).sum()), p=wilcoxon(gg.nRMSE, base.nRMSE.reindex(gg.index)).pvalue)
    rows.append(r)
T = pd.DataFrame(rows).sort_values(['test_features', 'nRMSE_mean']); T.to_csv(f'{OUT}/7c_summary.csv', index=False)
say('\n## 7c. XGBoost under LODO (paper settings), trained with and without GHI-only copies (two-sided Wilcoxon vs base)\n'); say(md(T))
Bd = R[R.test_features == 'native'].pivot_table(index='dataset', columns='variant', values='nMBE'); say('\nMean bias by held-out dataset, native test features\n'); say(md(Bd.reset_index()))
open(f'{OUT}/summary.md', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')

"""Causal version of the headroom check: corrections fitted on the plant's PREVIOUS month(s) only and applied to the
next month (the Study 3 setting), on top of saved zero-shot predictions.
  scalar   k = sum y / sum p over the previous month (Study 3 'month' rung, w = 1, r clipped to [0.5, 1.5])
  shape    y ~ p (k + a ha_sin + b ha_cos + d dT + e kt_poa + f cos_aoi), ridge-shrunk towards (1, 0, ...), fitted on the
           previous month, applied to the next (lam chosen leave-one-plant-out from a small grid)
  shape3   as shape, fitted on the previous three months
  local    LightGBM fitted on all earlier months of the plant (no zero-shot input), applied to the next month
  local+zs LightGBM on all earlier months with the zero-shot prediction as an input
usage: python novel/arch_causal.py     -> novel/results/arch/causal.csv, causal.md
"""
import os, sys
import numpy as np, pandas as pd
ROOT = os.environ.get('LOSO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
sys.path.insert(0, f'{ROOT}/code'); import loso32 as L
import lightgbm as lgb
R = f'{ROOT}/novel/results'; OUT = f'{R}/arch'; os.makedirs(OUT, exist_ok=True)
FI = {f: i for i, f in enumerate(L.FEATURES)}
LAMS = [1e-3, 1e-2, 1e-1, 1.0]

def basis(X, p):
    dT = (X[:, FI['temp_cell']] - 25)/25
    return p[:, None]*np.column_stack([np.ones_like(p), X[:, FI['ha_sin']], X[:, FI['ha_cos']], dT, X[:, FI['kt_poa']], X[:, FI['cos_aoi']]])

def ridge(B, y, p, lam):
    # minimise |B c - y|^2 + lam n |c - c0|^2 with c0 = (1, 0, ...): shrink towards the zero-shot prediction
    n = len(y); c0 = np.r_[1.0, np.zeros(B.shape[1] - 1)]
    A = B.T @ B + lam*n*np.eye(B.shape[1]); return np.linalg.solve(A, B.T @ y + lam*n*c0)

def site(s, p):
    z = np.load(f'{ROOT}/novel/data/{s}.npz'); y = z['y'].astype(float); X = z['X']
    mon = pd.to_datetime(z['ts'], unit='s').to_period('M').asi8; months = np.unique(mon)
    out = {k: [] for k in ['y', 'zs', 'scalar', 'local', 'local_zs'] + [f'shape_{l}' for l in LAMS] + [f'shape3_{l}' for l in LAMS]}
    B = basis(X, p)
    for m in months:
        cur, prev = mon == m, mon == m - 1
        if prev.sum() < 48 or cur.sum() < 48: continue
        prev3 = np.isin(mon, [m - 3, m - 2, m - 1]); past = mon < m
        out['y'].append(y[cur]); out['zs'].append(p[cur])
        r = np.clip(y[prev].sum()/max(p[prev].sum(), 1e-6), 0.5, 1.5); out['scalar'].append(np.clip(r*p[cur], 0, 1.2))
        for l in LAMS:
            out[f'shape_{l}'].append(np.clip(B[cur] @ ridge(B[prev], y[prev], p[prev], l), 0, 1.2))
            out[f'shape3_{l}'].append(np.clip(B[cur] @ ridge(B[prev3], y[prev3], p[prev3], l), 0, 1.2))
        for key, XX in (('local', X), ('local_zs', np.column_stack([X, p]))):
            mdl = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20, verbose=-1)
            mdl.fit(XX[past], y[past]); out[key].append(np.clip(mdl.predict(XX[cur]), 0, 1.2))
    if not out['y']: return None
    Y = np.concatenate(out['y']); e = lambda q: 100*np.sqrt(np.mean((np.concatenate(q) - Y)**2))
    return {k: e(v) for k, v in out.items() if k != 'y'}

rows = []
for proto, tag in [('LOSO', 'repro_loso'), ('LODO', 'repro_lodo3')]:
    for s in L.CORE:
        p = np.clip(np.load(f'{R}/{tag}/fusedpred_{s}.npz')['gate_const4'].astype(float), 0, 1.2)
        r = site(s, p)
        if r: rows.append(dict(protocol=proto, site=s, **r))
    print(proto, 'done', flush=True)
D = pd.DataFrame(rows); D.to_csv(f'{OUT}/causal_per_site.csv', index=False)
res = []
for proto, g in D.groupby('protocol'):
    r = dict(protocol=proto, plants=len(g), zero_shot=g.zs.mean(), scalar_month=g.scalar.mean())
    for fam in ('shape', 'shape3'):
        cols = [f'{fam}_{l}' for l in LAMS]; piv = g[cols].values
        lopo = np.array([piv[i, np.argmin(np.delete(piv, i, 0).mean(0))] for i in range(len(g))])
        r[f'{fam}_lopo'] = lopo.mean(); r[f'{fam}_better_than_scalar'] = int((lopo < g.scalar.values).sum())
    r.update(local=g.local.mean(), local_zs=g.local_zs.mean(), local_zs_better_than_scalar=int((g.local_zs < g.scalar).sum()))
    res.append(r)
T = pd.DataFrame(res); T.to_csv(f'{OUT}/causal.csv', index=False)
txt = T.to_markdown(index=False, floatfmt='.2f'); print(txt)
open(f'{OUT}/causal.md', 'w', encoding='utf-8').write(__doc__ + '\n' + txt + '\n')

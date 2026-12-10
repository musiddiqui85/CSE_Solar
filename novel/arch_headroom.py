"""Where does the remaining zero-shot error live?  Oracle headroom of plant-specific corrections on top of the
saved PHOEBUS and XGBoost predictions (repro runs).  Each correction is fitted IN-SAMPLE on the plant's own power, so
every number is an upper bound on what an architecture that infers that correction could remove.
  O0 none                     zero-shot as published
  O1 scale                    y ~ k p                                   (1 parameter per plant)
  O2 scale + clip             y ~ min(k p, c)                           (2)
  O3 physical shape           y ~ p (k + a ha_sin + b ha_cos + d dT + e kt + f cos_aoi) clipped at c   (7)
  O4 monthly scale            y ~ k_month p                             (1 per month)
  O5 daily scale              y ~ k_day p                               (1 per day: availability/soiling/outage ceiling)
  O6 local model              LightGBM on the plant's own data, alternate weeks train/test (site-specific ceiling)
  O7 local model + zero-shot  as O6 with the zero-shot prediction as an extra input
usage: python novel/arch_headroom.py   -> novel/results/arch/headroom.csv, headroom.md
"""
import os, sys, glob, json
import numpy as np, pandas as pd
from scipy.optimize import least_squares
ROOT = os.environ.get('LOSO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
sys.path.insert(0, f'{ROOT}/code'); import loso32 as L
import lightgbm as lgb
R = f'{ROOT}/novel/results'; OUT = f'{R}/arch'; os.makedirs(OUT, exist_ok=True)
FI = {f: i for i, f in enumerate(L.FEATURES)}
nrmse = lambda y, p: 100*np.sqrt(np.mean((p - y)**2))

def oracles(s, p):
    z = np.load(f'{ROOT}/novel/data/{s}.npz'); y = z['y'].astype(float); X = z['X']; t = pd.to_datetime(z['ts'], unit='s')
    r = dict(O0=nrmse(y, p))
    k = (p @ y)/max(p @ p, 1e-9); r['O1'] = nrmse(y, k*p)
    f2 = least_squares(lambda q: np.minimum(q[0]*p, q[1]) - y, [k, 1.0], bounds=([0, 0.05], [3, 1.5])); r['O2'] = nrmse(y, np.minimum(f2.x[0]*p, f2.x[1]))
    dT = (X[:, FI['temp_cell']] - 25)/25
    B = np.column_stack([np.ones_like(p), X[:, FI['ha_sin']], X[:, FI['ha_cos']], dT, X[:, FI['kt_poa']], X[:, FI['cos_aoi']]])
    def f3(q): return np.minimum(p*(B @ q[:6]), q[6]) - y
    g = least_squares(f3, np.r_[k, 0, 0, 0, 0, 0, 1.0]); r['O3'] = nrmse(y, np.minimum(p*(B @ g.x[:6]), g.x[6]))
    for name, key in (('O4', t.to_period('M')), ('O5', t.normalize())):
        q = pd.DataFrame(dict(y=y, p=p, py=p*y, pp=p*p, key=key)); kk = q.groupby('key').py.transform('sum')/q.groupby('key').pp.transform('sum').clip(1e-9)
        r[name] = nrmse(y, kk.values*p)
    wk = (t.isocalendar().week.values.astype(int) + 52*t.year.values) % 2 == 0
    for name, XX in (('O6', X), ('O7', np.column_stack([X, p]))):
        e = []
        for a, b in ((wk, ~wk), (~wk, wk)):
            m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
            m.fit(XX[a], y[a]); e.append((m.predict(XX[b]) - y[b])**2)
        r[name] = 100*np.sqrt(np.mean(np.concatenate(e)))
    return r

rows = []
for proto, tag, kind in [('LOSO', 'repro_loso', 'phoebus'), ('LODO', 'repro_lodo3', 'phoebus'), ('LOSO', 'trees_loso', 'xgb'), ('LODO', 'lodo_tuned', 'xgb')]:
    for s in L.CORE:
        f = f'{R}/{tag}/fusedpred_{s}.npz' if kind == 'phoebus' else f'{R}/{tag}/pred_{s}.npz'
        p = np.clip(np.load(f)['gate_const4' if kind == 'phoebus' else 'xgb'].astype(float), 0, 1.2)
        rows.append(dict(protocol=proto, model=kind, site=s, dataset=L.META[s]['dataset'], **oracles(s, p)))
    print(proto, kind, 'done', flush=True)
D = pd.DataFrame(rows); D.to_csv(f'{OUT}/headroom_per_site.csv', index=False)
cols = ['O0', 'O1', 'O2', 'O3', 'O4', 'O5', 'O6', 'O7']
T = D.groupby(['protocol', 'model'])[cols].mean().reset_index(); T.to_csv(f'{OUT}/headroom.csv', index=False)
txt = T.to_markdown(index=False, floatfmt='.2f'); print(txt)
open(f'{OUT}/headroom.md', 'w', encoding='utf-8').write(__doc__ + '\n' + txt + '\n')

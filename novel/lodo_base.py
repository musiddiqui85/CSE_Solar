import os as _os; _R = _os.environ.get('LOSO_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
"""Baselines under leave-one-DATASET-out (all plants of one dataset are held out together; models never see a sibling
plant of the same operator / region / sensor setup). Hyper-parameters are generic (not tuned on any plant) so that
no information from the held-out dataset leaks through tuning."""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, f'{_R}/novel'); sys.path.insert(0, f'{_R}/code')
from zsnet import load, metrics, day_mask, CORE, FI, dataset_of, GENERIC_XGB
from loso32 import fit_tree, fit_phys_cal, phys_cal
GENERIC_LGBM = dict(n_estimators=800, learning_rate=0.05, num_leaves=31, max_depth=-1, min_child_samples=50, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0)
GENERIC_CAT = dict(iterations=800, learning_rate=0.05, depth=6, border_count=64)
D = {s: load(s) for s in CORE}; out = f'{_R}/novel/results/lodo_base'; import os; os.makedirs(out, exist_ok=True)
rows = []
for g in sorted({dataset_of(s) for s in CORE}):
    tests = [s for s in CORE if dataset_of(s) == g]; tr = [s for s in CORE if dataset_of(s) != g]
    ks = {s: day_mask(D[s]['day'], 3000) for s in tr}
    X = np.concatenate([D[s]['X'][ks[s]] for s in tr]); y = np.concatenate([D[s]['y'][ks[s]] for s in tr])
    poa = X[:, FI['poa_global']]; tc = X[:, FI['temp_cell']]; cf = fit_phys_cal(poa, tc, y)
    models = {'lgbm': fit_tree('lgbm', GENERIC_LGBM, X, y), 'xgb': fit_tree('xgb', GENERIC_XGB, X, y), 'cat': fit_tree('cat', GENERIC_CAT, X, y)}
    for s in tests:
        Xs = D[s]['X']; pr = {k: np.clip(m.predict(Xs), 0, 1) for k, m in models.items()}
        pr['physical'] = np.clip(Xs[:, FI['poa_global']]/1000*(1 - 0.004*(Xs[:, FI['temp_cell']] - 25)), 0, 1)
        pr['physical_cal'] = phys_cal(Xs[:, FI['poa_global']], Xs[:, FI['temp_cell']], cf)
        pr['mean_trees'] = (pr['lgbm'] + pr['xgb'] + pr['cat'])/3
        pr['mean_trees_phys'] = (pr['lgbm'] + pr['xgb'] + pr['cat'] + pr['physical'])/4
        np.savez_compressed(f'{out}/pred_{s}.npz', y=D[s]['y'], **pr)
        for k, v in pr.items(): rows.append(dict(site=s, dataset=g, model=k, **metrics(D[s]['y'], v)))
    print(g, 'done', flush=True)
t = pd.DataFrame(rows); t.to_csv(f'{out}/metrics_long.csv', index=False)
print(t.groupby('model')[['R2', 'nRMSE']].mean().sort_values('nRMSE').round(3))

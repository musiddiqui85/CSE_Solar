import os as _os; _R = _os.environ.get('LOSO_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
"""Nested-tuned direct XGBoost forecaster (h = 1..3 h), the strongest forecasting baseline, and the tuned settings
reused by PHOEBUS-FC's gradient-boosted expert.
  --protocol loso : inner = 3 deterministic site groups of the 29 training plants (as in the main study)
  --protocol lodo : inner = leave-one-training-dataset-out
Objective: plant-averaged R2 over all horizons on the inner held-out plants (400 issue times per plant)."""
import os, sys, json, argparse, numpy as np
sys.path.insert(0, f'{_R}/novel'); sys.path.insert(0, f'{_R}/code')
import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
from zsnet import load, day_mask, CORE, dataset_of, metrics
from fcbase import pairs, direct_X
from loso32 import fit_tree, space, full_params, site_groups
from sklearn.metrics import r2_score
ap = argparse.ArgumentParser(); ap.add_argument('--protocol', default='loso'); ap.add_argument('--worker', type=int, default=0)
ap.add_argument('--n-workers', type=int, default=1); a = ap.parse_args()
OUT = f'{_R}/novel/results/fc_tuned_{a.protocol}'; os.makedirs(OUT, exist_ok=True)
D = {s: load(s) for s in CORE}
def stack(sites, cap, seed=0):
    XX, YY = [], []
    for s in sites:
        ts, hs, js = pairs(D[s], day_mask(D[s]['day'], cap, seed)); XX.append(direct_X(D[s], ts, hs)); YY.append(D[s]['y'][js])
    return np.concatenate(XX), np.concatenate(YY)
folds = ([(g, [s for s in CORE if dataset_of(s) == g]) for g in sorted({dataset_of(s) for s in CORE})] if a.protocol == 'lodo'
         else [(s, [s]) for s in CORE])
for i, (key, tests) in enumerate(folds):
    if i % a.n_workers != a.worker or os.path.exists(f'{OUT}/params_{key}.json'): continue
    tr = [s for s in CORE if s not in tests]
    groups = ([[s for s in tr if dataset_of(s) == h] for h in sorted({dataset_of(s) for s in tr})] if a.protocol == 'lodo' else site_groups(tr, key))
    def obj(t):
        p = space('xgb', t); sc = []
        for hold in groups:
            X, y = stack([s for s in tr if s not in hold], 400); m = fit_tree('xgb', p, X, y)
            for s in hold:
                Xh, yh = stack([s], 400); sc.append(r2_score(yh, np.clip(m.predict(Xh), 0, 1.2)))
        return float(np.mean(sc))
    st = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42)); st.optimize(obj, n_trials=8)
    bp = full_params('xgb', st.best_params)
    X, y = stack(tr, 2000); m = fit_tree('xgb', bp, X, y)
    for S in tests:
        ts, hs, js = pairs(D[S]); p = np.clip(m.predict(direct_X(D[S], ts, hs)), 0, 1.2)
        np.savez_compressed(f'{OUT}/fc_{S}.npz', y=D[S]['y'][js], h=hs, direct_xgb_tuned=p)
    json.dump(bp, open(f'{OUT}/params_{key}.json', 'w'), indent=1, default=float)
    print(key, round(st.best_value, 3), flush=True)

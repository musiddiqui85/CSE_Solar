import os as _os; _R = _os.environ.get('LOSO_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
"""Nested-tuned tree baselines under leave-one-DATASET-out (fair counterpart to the LOSO study's tuned trees).
Outer: each dataset held out. Inner: Optuna TPE (8 trials) with leave-one-training-dataset-out groups (site-averaged R2).
No plant of the held-out dataset is used for tuning, training or early stopping."""
import os, sys, json, argparse, numpy as np, pandas as pd
sys.path.insert(0, f'{_R}/code'); sys.path.insert(0, f'{_R}/novel')
import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
from loso32 import (load_site, stack_sites, fit_tree, inner_oof, oof_score, space, full_params, physical, TRAIN_CAP, TUNE_CAP, FAMILIES, CORE)
from sklearn.preprocessing import StandardScaler
from zsnet import dataset_of, metrics
ap = argparse.ArgumentParser(); ap.add_argument('--worker', type=int, default=0); ap.add_argument('--n-workers', type=int, default=1); a = ap.parse_args()
OUT = f'{_R}/novel/results/lodo_tuned'; os.makedirs(OUT, exist_ok=True)
D = {s: load_site(s) for s in CORE}
groups_all = sorted({dataset_of(s) for s in CORE})
for gi, g in enumerate(groups_all):
    if gi % a.n_workers != a.worker or os.path.exists(f'{OUT}/done_{g}.json'): continue
    tests = [s for s in CORE if dataset_of(s) == g]; tr = [s for s in CORE if dataset_of(s) != g]
    inner_groups = [[s for s in tr if dataset_of(s) == h] for h in sorted({dataset_of(s) for s in tr})]
    X, y, _ = stack_sites(D, tr, TRAIN_CAP); sc = StandardScaler().fit(X); preds = {s: {} for s in tests}; chosen = {}
    for kind in FAMILIES:
        st = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
        st.optimize(lambda t: oof_score(inner_oof(kind, space(kind, t), D, inner_groups, TUNE_CAP)), n_trials=8)
        bp = full_params(kind, st.best_params); chosen[kind] = bp
        m = fit_tree(kind, bp, sc.transform(X), y)
        for s in tests: preds[s][kind] = np.clip(m.predict(sc.transform(D[s]['X'])), 0, 1)
        print(g, kind, round(st.best_value, 3), flush=True)
    rows = []
    for s in tests:
        p = preds[s]; p['physical'] = physical(D[s]['poa'], D[s]['tcell'])
        p['mean_trees'] = np.mean([p[k] for k in FAMILIES], 0); p['mean_trees_phys'] = np.mean([p[k] for k in FAMILIES + ['physical']], 0)
        np.savez_compressed(f'{OUT}/pred_{s}.npz', y=D[s]['y'], **p)
        for k, v in p.items(): rows.append(dict(site=s, model=k, **metrics(D[s]['y'], v)))
    pd.DataFrame(rows).to_csv(f'{OUT}/metrics_{g}.csv', index=False); json.dump(chosen, open(f'{OUT}/done_{g}.json', 'w'), indent=1, default=float)

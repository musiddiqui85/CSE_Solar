"""Study 8a: wider nested tuning of XGBoost for dataset shift.
Same inner loops as the paper (LOSO: 3 deterministic site groups; LODO: leave-one-training-dataset-out), but
  --trials N      (paper: 8, i.e. random search inside TPE's start-up phase)
  --objective     mean   : plant-averaged inner R2 (paper)
                  robust : mean over inner groups of the group-mean R2, minus 0.5 x their standard deviation
Final fit and prediction exactly as code/loso32.py.
usage: python novel/tune_wide.py --protocol lodo --trials 48 --objective robust [--worker i --n-workers k]
output: novel/results/xgbwide_<protocol>_<objective>_<trials>/{pred_<site>.npz (key xgb), params_<fold>.json}
"""
import os, sys, json, argparse
import numpy as np
ROOT = os.environ.get('LOSO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
sys.path.insert(0, f'{ROOT}/code')
import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import loso32 as L
ap = argparse.ArgumentParser(); ap.add_argument('--protocol', default='lodo'); ap.add_argument('--trials', type=int, default=48)
ap.add_argument('--objective', default='mean'); ap.add_argument('--worker', type=int, default=0); ap.add_argument('--n-workers', type=int, default=1)
a = ap.parse_args()
OUT = f'{ROOT}/novel/results/xgbwide_{a.protocol}_{a.objective}_{a.trials}'; os.makedirs(OUT, exist_ok=True)
D = {s: L.load_site(s) for s in L.CORE}
ds = lambda s: L.META[s]['dataset'].replace('-2013', '').replace('-2019', '')
if a.protocol == 'lodo':
    folds = [(g, [s for s in L.CORE if ds(s) == g]) for g in sorted({ds(s) for s in L.CORE})]
else:
    folds = [(s, [s]) for s in L.CORE]
for i, (key, tests) in enumerate(folds):
    if i % a.n_workers != a.worker or os.path.exists(f'{OUT}/params_{key}.json'): continue
    tr = [s for s in L.CORE if s not in tests]
    groups = ([[s for s in tr if ds(s) == h] for h in sorted({ds(s) for s in tr})] if a.protocol == 'lodo' else L.site_groups(tr, key))
    def objective(t):
        oof = L.inner_oof('xgb', L.space('xgb', t), D, groups, L.TUNE_CAP)
        if a.objective == 'mean': return L.oof_score(oof)
        gm = [np.mean([r2_score(oof[s][1], oof[s][0]) for s in g]) for g in groups]
        return float(np.mean(gm) - 0.5*np.std(gm))
    st = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42)); st.optimize(objective, n_trials=a.trials)
    bp = L.full_params('xgb', st.best_params)
    X, y, _ = L.stack_sites(D, tr, L.TRAIN_CAP); sc = StandardScaler().fit(X); m = L.fit_tree('xgb', bp, sc.transform(X), y)
    for S in tests:
        np.savez_compressed(f'{OUT}/pred_{S}.npz', y=D[S]['y'], xgb=np.clip(m.predict(sc.transform(D[S]['X'])), 0, 1).astype(np.float32))
    json.dump(dict(params=bp, best_value=st.best_value), open(f'{OUT}/params_{key}.json', 'w'), indent=1, default=float)
    print(key, round(st.best_value, 4), flush=True)

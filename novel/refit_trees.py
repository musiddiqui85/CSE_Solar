"""Refit the nested-tuned tree baselines with their STORED settings (no re-tuning) to get hourly predictions,
optionally with flagged (unavailable) days removed from the training plants' labels (Study 2d).

  LOSO : settings from results/main/fold_<site>.json (earlier study)
  LODO : settings from novel/results/lodo_tuned/done_<dataset>.json
Training follows code/loso32.py exactly: day-balanced TRAIN_CAP rows per plant, StandardScaler on the training rows,
fit_tree with 15 % early-stopping split.  The physical models and the tree means are added.

usage: python novel/refit_trees.py --protocol loso|lodo [--avail-lo 0.5] [--tag NAME] [--worker i --n-workers k]
output: novel/results/<tag>/pred_<site>.npz  (y + one array per model, same row order as novel/data/<site>.npz)
"""
import os, sys, json, argparse
import numpy as np
ROOT = os.environ.get('LOSO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
sys.path.insert(0, f'{ROOT}/code'); sys.path.insert(0, f'{ROOT}/novel')
from sklearn.preprocessing import StandardScaler
import loso32 as L
from availability import flags

ap = argparse.ArgumentParser(); ap.add_argument('--protocol', default='loso'); ap.add_argument('--avail-lo', type=float, default=0.0)
ap.add_argument('--tag', default=None); ap.add_argument('--worker', type=int, default=0); ap.add_argument('--n-workers', type=int, default=1)
a = ap.parse_args()
tag = a.tag or f'trees_{a.protocol}' + (f'_clean{a.avail_lo}' if a.avail_lo > 0 else '')
OUT = f'{ROOT}/novel/results/{tag}'; os.makedirs(OUT, exist_ok=True)
D = {s: L.load_site(s) for s in L.CORE}
OK = {s: ~flags(D[s]['X'], D[s]['y'], D[s]['day'], lo=a.avail_lo) for s in L.CORE}   # all True when avail-lo = 0
ds = lambda s: L.META[s]['dataset'].replace('-2013', '').replace('-2019', '')

def stack(sites, cap):
    X, y, P = [], [], []
    for s in sites:
        m = L.day_mask(D[s], cap) & OK[s]
        X.append(D[s]['X'][m]); y.append(D[s]['y'][m]); P.append(np.column_stack([D[s]['poa'][m], D[s]['tcell'][m]]))
    return np.vstack(X), np.concatenate(y), np.vstack(P)

if a.protocol == 'loso':
    folds = [(s, [s], lambda S: json.load(open(f'{ROOT}/results/main/fold_{S}.json'))['chosen']) for s in L.CORE]
else:
    folds = [(g, [s for s in L.CORE if ds(s) == g], lambda g: json.load(open(f'{ROOT}/novel/results/lodo_tuned/done_{g}.json')))
             for g in sorted({ds(s) for s in L.CORE})]
for i, (key, tests, getp) in enumerate(folds):
    if i % a.n_workers != a.worker or all(os.path.exists(f'{OUT}/pred_{S}.npz') for S in tests): continue
    tr = [s for s in L.CORE if s not in tests]
    chosen = getp(key)
    X, y, P = stack(tr, L.TRAIN_CAP); sc = StandardScaler().fit(X)
    preds = {S: {} for S in tests}
    for kind in L.FAMILIES:
        prm = chosen[kind]['params'] if 'params' in chosen[kind] else chosen[kind]
        m = L.fit_tree(kind, prm, sc.transform(X), y)
        for S in tests: preds[S][kind] = np.clip(m.predict(sc.transform(D[S]['X'])), 0, 1)
    cf = L.fit_phys_cal(P[:, 0], P[:, 1], y)
    for S in tests:
        p = preds[S]; p['physical'] = L.physical(D[S]['poa'], D[S]['tcell']); p['physical_cal'] = L.phys_cal(D[S]['poa'], D[S]['tcell'], cf)
        p['mean_trees'] = np.mean([p[k] for k in L.FAMILIES], 0); p['mean_trees_phys'] = np.mean([p[k] for k in L.FAMILIES + ['physical']], 0)
        np.savez_compressed(f'{OUT}/pred_{S}.npz', y=D[S]['y'], **{k: v.astype(np.float32) for k, v in p.items()})
        print(key, S, ' '.join(f"{k}={L.metrics(D[S]['y'], v)['nRMSE']:.2f}" for k, v in p.items()), flush=True)

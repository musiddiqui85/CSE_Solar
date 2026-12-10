import os as _os; _R = _os.environ.get('LOSO_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
"""Re-train only the gradient-boosted experts of an existing PHOEBUS run with nested-tuned XGBoost settings
(same bags, same fitting plants), keep the neural experts unchanged, and write a new run directory.

usage: regbdt.py SRC_TAG DST_TAG MODE PARAMS
  MODE   = nowcast | forecast
  PARAMS = lodo_nowcast  -> novel/results/lodo_tuned/done_{dataset}.json (xgb)
           fc_tuned_lodo -> novel/results/fc_tuned_lodo/params_{dataset}.json
           fc_tuned_loso -> novel/results/fc_tuned_loso/params_{site}.json
"""
import os, sys, json, glob, pickle, numpy as np
sys.path.insert(0, f'{_R}/novel'); sys.path.insert(0, f'{_R}/code')
from zsnet import load, day_mask, xin, novelty, Scaler, CORE, dataset_of, metrics
from loso32 import fit_tree
src, dst, mode, psrc = sys.argv[1:5]
worker, nw = (int(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (0, 1)
R = f'{_R}/novel/results'; os.makedirs(f'{R}/{dst}', exist_ok=True)
cfg = json.load(open(f'{R}/{src}/cfg.json')); D = {s: load(s) for s in CORE}
if mode == 'forecast':
    from fcbase import pairs, direct_X

def params_for(S):
    if psrc == 'lodo_nowcast': return json.load(open(f'{R}/lodo_tuned/done_{dataset_of(S)}.json'))['xgb']
    if psrc == 'fc_tuned_lodo': return json.load(open(f'{R}/fc_tuned_lodo/params_{dataset_of(S)}.json'))
    return json.load(open(f'{R}/fc_tuned_loso/params_{S}.json'))

files = sorted(glob.glob(f'{R}/{src}/members_*.pkl'))
# group test sites that share a fold (LODO: same dataset) so each GBDT bag is trained once
keyf = (lambda S: dataset_of(S)) if cfg.get('protocol') == 'lodo' else (lambda S: S)
folds = {}
for f in files:
    S = os.path.basename(f)[8:-4]; folds.setdefault(keyf(S), []).append(S)
for i, (key, sites) in enumerate(sorted(folds.items())):
    if i % nw != worker or all(os.path.exists(f'{R}/{dst}/members_{S}.pkl') for S in sites): continue
    pks = {S: pickle.load(open(f'{R}/{src}/members_{S}.pkl', 'rb')) for S in sites}
    tr = [s for s in CORE if (dataset_of(s) != key if cfg.get('protocol') == 'lodo' else s != key)]
    sc = Scaler().fit(np.concatenate([D[s]['X'][day_mask(D[s]['day'], cfg['cap'])] for s in tr]))
    prm = params_for(sites[0])
    nb = len(pks[sites[0]]['members'])
    for b in range(nb):
        m0 = pks[sites[0]]['members'][b]
        if m0['kind'] != 'gbdt': continue
        fit, oob = m0['fit'], m0['oob']
        if mode == 'nowcast':
            ks = {s_: day_mask(D[s_]['day'], cfg['cap'], b) & D[s_]['ok'] for s_ in fit}
            Xf = np.concatenate([xin(D[s_], ks[s_], sc, cfg) for s_ in fit]); yf = np.concatenate([D[s_]['y'][ks[s_]] for s_ in fit])
            gm = fit_tree('xgb', prm, Xf, yf, seed=b)
            gp = lambda s_: np.clip(gm.predict(xin(D[s_], slice(None), sc, cfg)), 0, 1.2).astype(np.float32)
        else:
            XX, YY = [], []
            for s_ in fit:
                ts, hs, js = pairs(D[s_], day_mask(D[s_]['day'], cfg['cap'], b)); XX.append(direct_X(D[s_], ts, hs)); YY.append(D[s_]['y'][js])
            gm = fit_tree('xgb', prm, np.concatenate(XX), np.concatenate(YY), seed=b)
            def gp(s_):
                ts, hs, js = pairs(D[s_]); return np.clip(gm.predict(direct_X(D[s_], ts, hs)), 0, 1.2).astype(np.float32)
        oobp = {o: (gp(o), None, m0['oob_pred'][o][2]) for o in oob}
        for S in sites:
            mm = pks[S]['members'][b]; mm['p'] = gp(S); mm['oob_pred'] = oobp; mm['info'] = dict(params='nested-tuned')
    for S in sites:
        pickle.dump(pks[S], open(f'{R}/{dst}/members_{S}.pkl', 'wb'))
    print(key, 'done', flush=True)
json.dump(dict(cfg, gbdt_params=psrc), open(f'{R}/{dst}/cfg.json', 'w'), indent=1)

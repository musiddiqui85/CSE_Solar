"""Stage A3 inputs: the zero-shot base prediction b that the in-context model corrects, for every plant it touches.

b is the paper's tuned XGBoost (fold settings from results/main), because it can be applied to synthetic plants (PHOEBUS
member weights are not stored).  Leakage rules:
  test plant S (fold S)          the fold's model trained on the 29 other real plants (= novel/results/a1/base_loso_S)
  real training plant j          CROSS-FITTED: model trained on the real plants minus S minus j's group (5 groups), so
                                 neither j's nor S's power ever shaped b_j
  synthetic plant, fold S        the fold's model (its power is never seen); plants whose weather source is S are dropped
  synthetic plant, pretraining   one model trained on the 20 confirmation plants only (no development plant's power);
                                 plants whose weather source is a development plant are dropped
usage: python novel/icl_prep.py [--folds DEV|CONF|ALL|A,B] [--workers 7]
       python novel/icl_prep.py --protocol lodo      -> novel/results/a3/b_lodo_<dataset>.npz (6 folds)   (CONF also builds the mirrored pretraining base)
output: novel/results/a3/b_pre_syn.npz (b_pre_syn_conf.npz for CONF), novel/results/a3/b_fold_<S>.npz
"""
import os, sys, json, argparse
import numpy as np, pandas as pd
ROOT = os.environ.get('LOSO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import variant as V   # before loso32: sets ZS_DATA for other inputs
sys.path.insert(0, f'{ROOT}/code')
import loso32 as L
OUT = V.A3; os.makedirs(OUT, exist_ok=True)
SPLIT = json.load(open(f'{ROOT}/novel/data/_split.json')); DEV, CONF = SPLIT['DEV'], SPLIT['CONF']
SYN = f'{ROOT}/novel/data_syn'
CONF_EVAL = [s for s in CONF if s != 'PVOD05']          # PVOD05 has under 90 days of data: no A1 target month
DS = {s: L.META[s]['dataset'].replace('-2013', '').replace('-2019', '') for s in L.CORE}

def syn_index():
    I = pd.read_csv(f'{SYN}/index.csv').fillna('')
    I['sources'] = [set(filter(None, str(a).split(','))) | ({b} if b else set()) for a, b in zip(I.shared_sites, I.src_site)]
    return I

def fit(train_sites, params, D):
    from sklearn.preprocessing import StandardScaler
    X = np.vstack([D[s]['X'][L.day_mask(D[s], L.TRAIN_CAP)] for s in train_sites])
    y = np.concatenate([D[s]['y'][L.day_mask(D[s], L.TRAIN_CAP)] for s in train_sites])
    sc = StandardScaler().fit(X); m = L.fit_tree('xgb', params, sc.transform(X), y)
    return lambda Z: np.clip(m.predict(sc.transform(Z)), 0, 1.2).astype(np.float32)

def fold_params(S): return json.load(open(f'{ROOT}/results/main/fold_{S}.json'))['chosen']['xgb']['params']
def median_params():
    P = [fold_params(s) for s in L.CORE]
    return {k: (int(np.median([p[k] for p in P])) if isinstance(P[0][k], int) else float(np.median([p[k] for p in P]))) for k in P[0]}

def groups(sites, k=5):
    order = sorted(sites, key=lambda s: (DS[s], s)); return {s: i % k for i, s in enumerate(order)}

def pretrain_base(split):
    """split = the plants being evaluated.  DEV: base fitted on CONF, synthetic plants sourced from DEV dropped (development run).
    CONF: the mirror image for the confirmation run (base fitted on DEV, synthetic plants sourced from CONF dropped)."""
    f = f'{OUT}/b_pre_syn.npz' if split == 'DEV' else f'{OUT}/b_pre_syn_conf.npz'
    if os.path.exists(f): return 'pre (exists)'
    test, train = (DEV, CONF) if split == 'DEV' else (CONF, DEV)
    D = {s: L.load_site(s) for s in train}; pred = fit(train, median_params(), D)
    I = syn_index(); keep = I[[not (src & set(test)) for src in I.sources]]
    np.savez_compressed(f, **{i: pred(np.load(f'{SYN}/{i}.npz')['X']) for i in keep.id})
    return f'pre: {len(keep)} synthetic plants'

def fold_base(S):
    f = f'{OUT}/b_fold_{S}.npz'
    if os.path.exists(f): return f'{S} (exists)'
    import xgboost as xgb
    tr = [s for s in L.CORE if s != S]; D = {s: L.load_site(s) for s in L.CORE}; prm = fold_params(S)
    out = {}
    g = groups(tr)
    for k in range(5):
        members = [s for s in tr if g[s] == k]; pred = fit([s for s in tr if g[s] != k], prm, D)
        for j in members: out[f'real_{j}'] = pred(D[j]['X'])
    bst = xgb.Booster(); bst.load_model(f'{V.A1}/base_loso_{S}.json')        # the A1 fold model (29 plants)
    sc = np.load(f'{V.A1}/base_loso_{S}_scaler.npz')
    full = lambda Z: np.clip(bst.predict(xgb.DMatrix((Z - sc['mean'])/sc['scale'])), 0, 1.2).astype(np.float32)
    out['test'] = full(D[S]['X'])
    I = syn_index()
    for i, src in zip(I.id, I.sources):
        if S not in src: out[f'syn_{i}'] = full(np.load(f'{SYN}/{i}.npz')['X'])
    np.savez_compressed(f, **out)
    return f'{S}: {sum(k.startswith("syn_") for k in out)} synthetic, {sum(k.startswith("real_") for k in out)} real'

def lodo_base(ds):
    """LODO fold = one whole dataset held out.  test plants: the A1 LODO fold model (novel/results/a1/base_lodo_<ds>); real training
    plants (other datasets only): cross-fitted in 5 groups with the fold's LODO-tuned settings; synthetic plants not built from any
    test plant's weather: the fold model.  The same synthetic set and base serve the fold's pretraining and fine-tuning."""
    f = f'{OUT}/b_lodo_{ds}.npz'
    if os.path.exists(f): return f'{ds} (exists)'
    import xgboost as xgb
    tests = [s for s in L.CORE if DS[s] == ds]; tr = [s for s in L.CORE if DS[s] != ds]
    D = {s: L.load_site(s) for s in L.CORE}; prm = json.load(open(f'{ROOT}/novel/results/lodo_tuned/done_{ds}.json'))['xgb']
    out = {}; g = groups(tr)
    for k in range(5):
        members = [s for s in tr if g[s] == k]; pred = fit([s for s in tr if g[s] != k], prm, D)
        for j in members: out[f'real_{j}'] = pred(D[j]['X'])
    bst = xgb.Booster(); bst.load_model(f'{V.A1}/base_lodo_{ds}.json')
    sc = np.load(f'{V.A1}/base_lodo_{ds}_scaler.npz')
    full = lambda Z: np.clip(bst.predict(xgb.DMatrix((Z - sc['mean'])/sc['scale'])), 0, 1.2).astype(np.float32)
    for S in tests: out[f'test_{S}'] = full(D[S]['X'])
    I = syn_index()
    for i, src in zip(I.id, I.sources):
        if not (src & set(tests)): out[f'syn_{i}'] = full(np.load(f'{SYN}/{i}.npz')['X'])
    np.savez_compressed(f, **out)
    return f'{ds}: {len(tests)} test, {sum(k.startswith("real_") for k in out)} real, {sum(k.startswith("syn_") for k in out)} synthetic'

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--folds', default='DEV'); ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--protocol', default='loso'); a = ap.parse_args()
    if a.protocol == 'lodo':
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            for r in pool.imap_unordered(lodo_base, sorted(set(DS.values()))): print(r, flush=True)
        sys.exit()
    folds = DEV if a.folds == 'DEV' else (CONF_EVAL if a.folds == 'CONF' else (L.CORE if a.folds == 'ALL' else a.folds.split(',')))
    from multiprocessing import Pool
    with Pool(a.workers) as pool:
        pre = pool.apply_async(pretrain_base, ('CONF' if a.folds == 'CONF' else 'DEV',))
        for r in pool.imap_unordered(fold_base, folds): print(r, flush=True)
        print(pre.get(), flush=True)

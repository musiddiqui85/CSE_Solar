"""Stage A1 of ARCHITECTURE_PLAN.md: the learning curve of a new plant with standard baselines.

For each test plant, at every month start T that has at least 90 days of the plant's data before it, the next calendar
month is predicted using only the plant's hours in [T - L days, T) as context, L = 0, 1, 3, 7, 14, 30, 90 days and all
history.  Every L is scored on exactly the same target hours (the common set).  Strictly causal; no other test plant used.
Methods (p0 = the fold's PHOEBUS prediction, xz = the fold's tuned XGBoost trained on the other plants):
  phoebus       p0                                  xgb           xz
  scalar        p0 (1 + w (r - 1)), r = clip(sum y / sum p0 over the context, 0.5, 1.5)        w by leave-one-plant-out
  shape         p0 (c . phi), phi = (1, ha_sin, ha_cos, dT, kt_poa, cos_aoi), ridge towards (1, 0..)  lam by leave-one-plant-out
  lgbm_local    LightGBM on the context only (zero-shot p0 when the context has < 50 hours)
  lgbm_resid    LightGBM on the context for y - p0 from (X, p0), shrunk (zero-shot when < 50 hours)
  xgb_ft        xz's booster continued for k rounds (eta 0.05) on the context                   k by leave-one-plant-out
usage: python novel/a1_curve.py --protocol loso|lodo [--workers 7] [--sites A,B] [--save-preds]
       --save-preds (review runs, 2026-12-11) also writes hourly predictions of every method variant to preds_<protocol>_<S>.npz
       (keys '<T>|<L>|<method>' and 'idx|<T>'); set PV_A1_OUT=<dir> so the saved SSE files of the original run are not touched.
output: novel/results/a1/<protocol>_sse.csv (per plant, L, method variant: sum of squared errors, hours), curve_<protocol>.md
"""
import os, sys, json, argparse
import numpy as np, pandas as pd
ROOT = os.environ.get('LOSO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import variant as V   # before loso32: sets ZS_DATA for other inputs
sys.path.insert(0, f'{ROOT}/code')
import loso32 as L
OUT = V.A1_OUT; os.makedirs(OUT, exist_ok=True)
SAVE = os.environ.get('PV_A1_SAVE', '') == '1'
LS = [0, 1, 3, 7, 14, 30, 90, 'all']
W = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]; LAMS = [1e-3, 1e-2, 1e-1, 1.0]; KS = [0, 20, 50, 100]
FI = {f: i for i, f in enumerate(L.FEATURES)}
DS = {s: L.META[s]['dataset'].replace('-2013', '').replace('-2019', '') for s in L.CORE}
MIN_LOCAL = 50

def fold_of(s, proto): return s if proto == 'loso' else DS[s]
def fold_params(key, proto):
    if proto == 'loso': return json.load(open(f'{ROOT}/results/main/fold_{key}.json'))['chosen']['xgb']['params']
    return json.load(open(f'{ROOT}/novel/results/lodo_tuned/done_{key}.json'))['xgb']

def base_model(args):
    """fit the fold's tuned XGBoost on the training plants (as code/loso32.py and novel/refit_trees.py do); save booster + scaler"""
    key, proto = args
    f = f'{V.A1_BASE}/base_{proto}_{key}'
    if os.path.exists(f + '.json'): return key
    from sklearn.preprocessing import StandardScaler
    tests = [s for s in L.CORE if fold_of(s, proto) == key]; tr = [s for s in L.CORE if s not in tests]
    D = {s: L.load_site(s) for s in tr}
    X = np.vstack([D[s]['X'][L.day_mask(D[s], L.TRAIN_CAP)] for s in tr]); y = np.concatenate([D[s]['y'][L.day_mask(D[s], L.TRAIN_CAP)] for s in tr])
    sc = StandardScaler().fit(X); m = L.fit_tree('xgb', fold_params(key, proto), sc.transform(X), y)
    np.savez(f + '_scaler.npz', mean=sc.mean_, scale=sc.scale_); m.get_booster().save_model(f + '.json')
    return key

def phi(X, p):
    dT = (X[:, FI['temp_cell']] - 25)/25
    return p[:, None]*np.column_stack([np.ones_like(p), X[:, FI['ha_sin']], X[:, FI['ha_cos']], dT, X[:, FI['kt_poa']], X[:, FI['cos_aoi']]])

def ridge(B, y, lam):
    n = len(y); c0 = np.r_[1.0, np.zeros(B.shape[1] - 1)]
    return np.linalg.solve(B.T @ B + lam*n*np.eye(B.shape[1]), B.T @ y + lam*n*c0)

def plant(args):
    s, proto = args
    import xgboost as xgb, lightgbm as lgb
    ky, kp = V.tscale(s, proto)                               # PV_TSCALE=nameplate (variant.py); (1, 1) otherwise
    z = np.load(f'{V.DATA}/{s}.npz'); y = z['y'].astype(float)*ky; X = z['X']; t = pd.to_datetime(z['ts'], unit='s')
    tag = V.PHOEBUS[proto]
    p0 = np.clip(kp*np.load(f'{ROOT}/novel/results/{tag}/fusedpred_{s}.npz')['gate_const4'].astype(float), 0, 1.2)
    key = fold_of(s, proto); bst = xgb.Booster(); bst.load_model(f'{V.A1_BASE}/base_{proto}_{key}.json')
    sc = np.load(f'{V.A1_BASE}/base_{proto}_{key}_scaler.npz'); Xs = (X - sc['mean'])/sc['scale']
    xz = np.clip(kp*bst.predict(xgb.DMatrix(Xs)), 0, 1.2)
    prm = fold_params(key, proto)
    ftp = dict(objective='reg:squarederror', eta=0.05, max_depth=int(prm['max_depth']), min_child_weight=prm['min_child_weight'],
               subsample=prm['subsample'], colsample_bytree=prm['colsample_bytree'], reg_lambda=prm['reg_lambda'], reg_alpha=prm['reg_alpha'],
               gamma=prm['gamma'], tree_method='hist', nthread=1, seed=0)
    B = phi(X, p0); rows = []; preds = {}
    start = t.min()
    cut = [T for T in pd.date_range(start.normalize() + pd.offsets.MonthBegin(1), t.max(), freq='MS') if (T - start).days >= 90]
    for T in cut:
        tgt = (t >= T) & (t < T + pd.offsets.MonthBegin(1))
        if tgt.sum() < 48: continue
        yt = y[tgt]
        if SAVE: preds[f'idx|{T.date()}'] = np.flatnonzero(tgt).astype(np.int32)
        def add(Lv, meth, pred):
            rows.append(dict(site=s, T=str(T.date()), L=str(Lv), method=meth, sse=float(np.sum((np.clip(pred, 0, 1.2) - yt)**2)), n=int(tgt.sum())))
            if SAVE: preds[f'{T.date()}|{Lv}|{meth}'] = np.clip(np.asarray(pred, float), 0, 1.2).astype(np.float32)
        for Lv in LS:
            ctx = (t < T) if Lv == 'all' else ((t < T) & (t >= T - pd.Timedelta(days=Lv)))
            nc = int(ctx.sum())
            add(Lv, 'phoebus', p0[tgt]); add(Lv, 'xgb', xz[tgt]); rows[-1]['nctx'] = nc
            ok = nc >= 4 and p0[ctx].sum() >= 0.5
            r = float(np.clip(y[ctx].sum()/p0[ctx].sum(), 0.5, 1.5)) if ok else 1.0
            for w in W: add(Lv, f'scalar_w{w}', (1 + w*(r - 1))*p0[tgt])
            for lam in LAMS: add(Lv, f'shape_lam{lam}', B[tgt] @ ridge(B[ctx], y[ctx], lam) if nc >= 4 else p0[tgt])
            if nc >= MIN_LOCAL:
                m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20, n_jobs=1, verbose=-1).fit(X[ctx], y[ctx])
                add(Lv, 'lgbm_local', m.predict(X[tgt]))
                XR = np.column_stack([X, p0])
                m = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=7, min_child_samples=30, reg_lambda=5.0, n_jobs=1, verbose=-1).fit(XR[ctx], y[ctx] - p0[ctx])
                add(Lv, 'lgbm_resid', p0[tgt] + m.predict(XR[tgt]))
            else:
                add(Lv, 'lgbm_local', p0[tgt]); add(Lv, 'lgbm_resid', p0[tgt])
            add(Lv, 'xgb_ft_k0', xz[tgt])
            if nc >= 4:
                dc = xgb.DMatrix(Xs[ctx], label=y[ctx]/kp); dt = xgb.DMatrix(Xs[tgt]); b, done = bst, 0   # boosted in the base's units
                for k in KS[1:]:
                    b = xgb.train(ftp, dc, num_boost_round=k - done, xgb_model=b); done = k
                    add(Lv, f'xgb_ft_k{k}', kp*b.predict(dt))
            else:
                for k in KS[1:]: add(Lv, f'xgb_ft_k{k}', xz[tgt])
    if SAVE: np.savez_compressed(f'{OUT}/preds_{proto}_{s}.npz', **preds)
    pd.DataFrame(rows).to_csv(f'{OUT}/sse_{proto}_{s}.csv', index=False)
    return s, len(cut)

def summarise(proto):
    from scipy.stats import wilcoxon
    fs = [f'{OUT}/sse_{proto}_{s}.csv' for s in L.CORE if os.path.exists(f'{OUT}/sse_{proto}_{s}.csv')
          and os.path.getsize(f'{OUT}/sse_{proto}_{s}.csv') > 10]          # plants with < 90 days of data have no target month
    D = pd.concat([pd.read_csv(f) for f in fs]); D.to_csv(f'{OUT}/{proto}_sse.csv', index=False)
    D = D[D.n > 0]
    P = D.groupby(['site', 'L', 'method']).agg(sse=('sse', 'sum'), n=('n', 'sum')).reset_index()
    P['nrmse'] = 100*np.sqrt(P.sse/P.n)
    fam = lambda m: m.split('_w')[0].split('_lam')[0].split('_k')[0] if m.startswith(('scalar', 'shape', 'xgb_ft')) else m
    P['family'] = P.method.map(fam)
    out, per = [], []
    for Lv, g in P.groupby('L'):
        piv = g.pivot_table(index='site', columns='method', values='nrmse')
        sites = piv.index.values
        for f in sorted(g.family.unique()):
            cols = [c for c in piv.columns if fam(c) == f]; A = piv[cols].values
            if len(cols) == 1: e = A[:, 0]; ch = [cols[0]]*len(sites)
            else:   # leave the test plant out (LOSO) or its whole dataset (LODO), as the protocol holds it out
                held = (lambda i: [fold_of(o, proto) == fold_of(sites[i], proto) for o in sites])
                pick = [int(np.argmin(A[~np.array(held(i))].mean(0))) for i in range(len(sites))]
                e = np.array([A[i, pick[i]] for i in range(len(sites))]); ch = [cols[j] for j in pick]
            for i, s_ in enumerate(sites): per.append(dict(L=Lv, family=f, site=s_, nrmse=e[i], chosen=ch[i]))
    Q = pd.DataFrame(per); Q.to_csv(f'{OUT}/{proto}_per_plant.csv', index=False)
    order = [str(x) for x in LS]
    T = Q.pivot_table(index='L', columns='family', values='nrmse', aggfunc='mean').reindex(order)
    cols = ['phoebus', 'xgb', 'scalar', 'shape', 'lgbm_local', 'lgbm_resid', 'xgb_ft']
    T = T[[c for c in cols if c in T.columns]]
    best = T.drop(columns=['phoebus', 'xgb']).idxmin(1)
    T['best_baseline'] = best
    lines = [f'# Stage A1 learning curve, {proto.upper()} ({Q.site.nunique()} plants, common target months; mean nRMSE)\n',
             T.reset_index().to_markdown(index=False, floatfmt='.2f'), '',
             'Choices made leaving out the test plant (LOSO) or its dataset (LODO) (most frequent):']
    for f in ('scalar', 'shape', 'xgb_ft'):
        lines.append(f'- {f}: ' + ', '.join(f'L={Lv}: {Q[(Q.family == f) & (Q.L == Lv)].chosen.mode().iat[0]}' for Lv in order if ((Q.family == f) & (Q.L == Lv)).any()))
    txt = '\n'.join(lines); print(txt)
    open(f'{OUT}/curve_{proto}.md', 'w', encoding='utf-8').write(__doc__ + '\n' + txt + '\n')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--protocol', default='loso'); ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--sites', default=None); ap.add_argument('--summary-only', action='store_true'); ap.add_argument('--save-preds', action='store_true'); a = ap.parse_args()
    if a.save_preds: os.environ['PV_A1_SAVE'] = '1'; SAVE = True          # inherited by the worker processes
    from multiprocessing import Pool
    sites = a.sites.split(',') if a.sites else (V.np_sites() if V.TSCALE else L.CORE)
    if not a.summary_only:
        keys = sorted({fold_of(s, a.protocol) for s in sites})
        with Pool(a.workers) as pool:
            for k in pool.imap_unordered(base_model, [(k, a.protocol) for k in keys]): print('base', k, flush=True)   # existing bases are reused
            todo = [(s, a.protocol) for s in sites if not os.path.exists(f'{OUT}/sse_{a.protocol}_{s}.csv')]
            todo.sort(key=lambda x: -len(np.load(f'{V.DATA}/{x[0]}.npz')['y']))     # longest plants first
            for s, n in pool.imap_unordered(plant, todo): print('plant', s, n, 'cutoffs', flush=True)
    summarise(a.protocol)

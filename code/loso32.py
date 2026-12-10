import os as _os; _R = _os.environ.get('LOSO_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
"""Nested leave-one-site-out (LOSO) across 30 measured PV plants — tree models, physics baselines, ensembles.

Outer loop : each of the 30 core plants is held out once and never touched until its final prediction.
Inner loop : hyperparameters are tuned by Optuna (TPE) on the 29 TRAINING plants only, scored by
             leave-site-GROUP-out (3 deterministic groups of training plants), metric = site-averaged R2.
             (The 4-site study used inner LOSO over 3 plants; with 29 plants, 3 site-groups keeps the same
              "unseen plant" logic at a cost that fits a 2-core CPU.)
Training   : site-balanced — each plant contributes at most TRAIN_CAP rows (whole days), tuning uses TUNE_CAP.
Models     : physical (untrained), physical_cal (2 parameters fitted on training plants), linear (ridge),
             LightGBM, XGBoost, CatBoost; ensembles mean(trees), mean(trees+physical), mean(trees+physical_cal),
             NNLS stack on inner out-of-fold predictions, and AUTO = candidate with the best INNER score.
Intervals  : split-conformal 90 % intervals from inner out-of-fold residuals of the training plants,
             evaluated (coverage, width) on the unseen plant.
"""
import os, sys, json, time, argparse, warnings, hashlib
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
os.environ.setdefault('OMP_NUM_THREADS', '1')
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy.optimize import nnls
import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = _R
FEAT = f'{ROOT}/feat'
FEATURES = json.load(open(f'{FEAT}/features.json'))['FEATURES']
META = {m['site']: m for m in json.load(open(f'{ROOT}/sites/_site_meta.json'))}
CORE = sorted([s for s, m in META.items() if m['group'] == 'CORE'])
EXT = sorted([s for s, m in META.items() if m['group'] == 'EXT'])
TRAIN_CAP, TUNE_CAP, N_GROUPS = 3000, 400, 3
FAMILIES = ['lgbm', 'xgb', 'cat']

# ───────────────────────────────────────── data
def _load_site_npz(s):
    """Fallback when feat/<s>.csv is absent: rebuild the same fields from novel/data/<s>.npz (written by prep.py from
    that CSV, same rows and order) and sites/_site_meta.json.  X and y are float32 in both sources; poa and tcell lose
    only float64 -> float32 precision; desc uses the metadata coordinates (used only by the coordinate ablation)."""
    z = np.load(f"{os.environ.get('ZS_DATA', f'{ROOT}/novel/data')}/{s}.npz"); m = META[s]
    idx = pd.to_datetime(z['ts'], unit='s', utc=True); X = z['X'].astype(np.float32)
    fi = {f: i for i, f in enumerate(FEATURES)}
    desc = np.tile(np.array([m['lat'], abs(m['lat']), m['lon'], m['alt'] or 0.0], np.float32), (len(X), 1))
    return dict(X=X, y=z['y'].astype(np.float32), day=idx.normalize().values, idx=idx,
                poa=X[:, fi['poa_global']].astype(float), tcell=X[:, fi['temp_cell']].astype(float),
                cap=float(m['capacity_kw']), desc=desc)

def load_site(s):
    if os.environ.get('ZS_DATA') or not os.path.exists(f'{FEAT}/{s}.csv'): return _load_site_npz(s)   # ZS_DATA: other inputs (Study 9)
    d = pd.read_csv(f'{FEAT}/{s}.csv', index_col=0, parse_dates=True).sort_index()
    day = d.index.normalize()
    return dict(X=d[FEATURES].values.astype(np.float32), y=d['y'].values.astype(np.float32),
                day=day.values, idx=d.index, poa=d['poa_global'].values, tcell=d['temp_cell'].values,
                cap=float(d['capacity_kw'].iloc[0]),
                desc=d[['lat', 'abs_lat', 'lon', 'alt']].values.astype(np.float32))

def day_mask(d, cap, seed=0):
    """Keep whole days (every m-th day) so each plant contributes at most `cap` rows."""
    n = len(d['y'])
    if n <= cap: return np.ones(n, bool)
    days = np.unique(d['day']); m = int(np.ceil(n/cap))
    return np.isin(d['day'], days[(seed % m)::m])

def stack_sites(D, sites, cap, extra=None):
    X, y, g, o = [], [], [], []
    for s in sites:
        msk = day_mask(D[s], cap)
        X.append(D[s]['X'][msk]); y.append(D[s]['y'][msk]); g += [s]*int(msk.sum())
        if extra: o.append(extra(D[s])[msk])
    out = (np.vstack(X), np.concatenate(y), np.array(g))
    return out + ((np.concatenate(o),) if extra else ())

def site_groups(train_sites, key, k=N_GROUPS):
    rs = np.random.RandomState(int(hashlib.md5(key.encode()).hexdigest()[:8], 16))
    s = list(train_sites); rs.shuffle(s)
    return [s[i::k] for i in range(k)]

# ───────────────────────────────────────── metrics
def metrics(y, p):
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 0, 1)
    m = y > 0.10
    return dict(R2=float(r2_score(y, p)), nRMSE=float(np.sqrt(mean_squared_error(y, p))*100),
                nMAE=float(mean_absolute_error(y, p)*100), nMBE=float(np.mean(p - y)*100),
                MAPE=float(np.mean(np.abs((y[m]-p[m])/y[m]))*100) if m.sum() else float('nan'), n=int(len(y)))

def site_avg_r2(y, p, g):
    return float(np.mean([r2_score(y[g == s], p[g == s]) for s in np.unique(g)]))

# ───────────────────────────────────────── physics baselines
def physical(poa, tc):
    return np.clip(poa/1000.0*(1 - 0.004*(tc - 25.0)), 0, 1)

def fit_phys_cal(poa, tc, y):
    """y ~ a*(POA/1000) + b*(POA/1000)*(Tc-25)  (a = derate, b/a = temperature coefficient)."""
    x1 = poa/1000.0; x2 = x1*(tc - 25.0)
    A = np.column_stack([x1, x2]); coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef

def phys_cal(poa, tc, coef):
    x1 = poa/1000.0
    return np.clip(coef[0]*x1 + coef[1]*x1*(tc - 25.0), 0, 1)

# ───────────────────────────────────────── trees
def make_tree(kind, p, mono=None, objective=None):
    if kind == 'lgbm':
        import lightgbm as lgb
        kw = dict(verbose=-1, n_jobs=1, subsample_freq=1, **p)
        if mono is not None: kw['monotone_constraints'] = mono; kw['monotone_constraints_method'] = 'advanced'
        if objective: kw['objective'] = objective
        return lgb.LGBMRegressor(**kw)
    if kind == 'xgb':
        import xgboost as xgb
        kw = dict(n_jobs=1, verbosity=0, tree_method='hist', early_stopping_rounds=50, **p)
        if mono is not None: kw['monotone_constraints'] = '(' + ','.join(str(int(v)) for v in mono) + ')'
        if objective == 'huber': kw['objective'] = 'reg:pseudohubererror'; kw['huber_slope'] = 0.1
        return xgb.XGBRegressor(**kw)
    from catboost import CatBoostRegressor
    kw = dict(verbose=0, allow_writing_files=False, thread_count=1, **p)
    if mono is not None: kw['monotone_constraints'] = [int(v) for v in mono]
    if objective == 'huber': kw['loss_function'] = 'Huber:delta=0.1'
    return CatBoostRegressor(**kw)

def fit_tree(kind, p, X, y, seed=1, mono=None, objective=None):
    rs = np.random.RandomState(seed); idx = rs.permutation(len(y)); k = max(200, int(0.15*len(y)))
    va, tr = idx[:k], idx[k:]
    m = make_tree(kind, p, mono, objective)
    if kind == 'lgbm':
        import lightgbm as lgb
        m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], callbacks=[lgb.early_stopping(50, verbose=False)])
    elif kind == 'xgb':
        m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], verbose=False)
    else:
        m.fit(X[tr], y[tr], eval_set=(X[va], y[va]), early_stopping_rounds=50)
    return m

def space(kind, t):
    if kind == 'lgbm':
        return dict(n_estimators=800, learning_rate=t.suggest_float('learning_rate', 0.03, 0.3, log=True),
                    num_leaves=t.suggest_int('num_leaves', 15, 255, log=True), max_depth=t.suggest_int('max_depth', 3, 12),
                    min_child_samples=t.suggest_int('min_child_samples', 10, 200, log=True),
                    subsample=t.suggest_float('subsample', 0.6, 1.0), colsample_bytree=t.suggest_float('colsample_bytree', 0.5, 1.0),
                    reg_lambda=t.suggest_float('reg_lambda', 1e-3, 30, log=True), reg_alpha=t.suggest_float('reg_alpha', 1e-4, 10, log=True))
    if kind == 'xgb':
        return dict(n_estimators=800, learning_rate=t.suggest_float('learning_rate', 0.03, 0.3, log=True),
                    max_depth=t.suggest_int('max_depth', 3, 10), min_child_weight=t.suggest_float('min_child_weight', 0.5, 50, log=True),
                    subsample=t.suggest_float('subsample', 0.6, 1.0), colsample_bytree=t.suggest_float('colsample_bytree', 0.5, 1.0),
                    reg_lambda=t.suggest_float('reg_lambda', 1e-3, 30, log=True), reg_alpha=t.suggest_float('reg_alpha', 1e-4, 10, log=True),
                    gamma=t.suggest_float('gamma', 1e-4, 1, log=True))
    return dict(iterations=800, learning_rate=t.suggest_float('learning_rate', 0.03, 0.3, log=True),
                depth=t.suggest_int('depth', 4, 8), l2_leaf_reg=t.suggest_float('l2_leaf_reg', 0.5, 30, log=True),
                random_strength=t.suggest_float('random_strength', 0.1, 10, log=True),
                bagging_temperature=t.suggest_float('bagging_temperature', 0.0, 2.0), border_count=64)

def full_params(kind, bp):
    fixed = {'lgbm': dict(n_estimators=800), 'xgb': dict(n_estimators=800), 'cat': dict(iterations=800, border_count=64)}[kind]
    return {**fixed, **bp}

def inner_oof(kind, p, D, groups, cap, transform=None):
    """Leave-site-group-out predictions for every training site (tuning subsample)."""
    oof = {}
    for gi, hold in enumerate(groups):
        fit_sites = [s for gg in groups for s in gg if s not in hold]
        X, y, _ = stack_sites(D, fit_sites, cap)
        sc = StandardScaler().fit(X)
        m = fit_tree(kind, p, sc.transform(X), y)
        for s in hold:
            msk = day_mask(D[s], cap)
            oof[s] = (np.clip(m.predict(sc.transform(D[s]['X'][msk])), 0, 1), D[s]['y'][msk], msk)
    return oof

def oof_score(oof):
    return float(np.mean([r2_score(v[1], v[0]) for v in oof.values()]))

# ───────────────────────────────────────── one outer fold
def run_fold(S, D, n_trials, outdir):
    t0 = time.time()
    tr_sites = [s for s in CORE if s != S]
    groups = site_groups(tr_sites, S)
    te = D[S]; yte = te['y']
    preds, chosen, inner = {}, {}, {}
    oof_all = {}

    # physics baselines
    preds['physical'] = physical(te['poa'], te['tcell'])
    _, ytr, _, extra = stack_sites(D, tr_sites, TRAIN_CAP, extra=lambda d: np.column_stack([d['poa'], d['tcell']]))
    coef = fit_phys_cal(extra[:, 0], extra[:, 1], ytr)
    preds['physical_cal'] = phys_cal(te['poa'], te['tcell'], coef)
    chosen['physical_cal'] = dict(derate=float(coef[0]), temp_coef=float(coef[1]/coef[0]) if coef[0] else None)
    # inner OOF for physics (for stacking / AUTO / conformal)
    for name in ['physical', 'physical_cal']:
        o = {}
        for hold in groups:
            fit_sites = [s for gg in groups for s in gg if s not in hold]
            _, yy, _, ex = stack_sites(D, fit_sites, TUNE_CAP, extra=lambda d: np.column_stack([d['poa'], d['tcell']]))
            cf = fit_phys_cal(ex[:, 0], ex[:, 1], yy)
            for s in hold:
                msk = day_mask(D[s], TUNE_CAP)
                p = physical(D[s]['poa'][msk], D[s]['tcell'][msk]) if name == 'physical' else phys_cal(D[s]['poa'][msk], D[s]['tcell'][msk], cf)
                o[s] = (p, D[s]['y'][msk], msk)
        oof_all[name] = o; inner[name] = oof_score(o)

    # linear
    X, y, _ = stack_sites(D, tr_sites, TRAIN_CAP); sc = StandardScaler().fit(X)
    preds['linear'] = np.clip(Ridge(alpha=1.0).fit(sc.transform(X), y).predict(sc.transform(te['X'])), 0, 1)
    o = {}
    for hold in groups:
        fs = [s for gg in groups for s in gg if s not in hold]
        Xa, ya, _ = stack_sites(D, fs, TUNE_CAP); sa = StandardScaler().fit(Xa); r = Ridge(alpha=1.0).fit(sa.transform(Xa), ya)
        for s in hold:
            msk = day_mask(D[s], TUNE_CAP); o[s] = (np.clip(r.predict(sa.transform(D[s]['X'][msk])), 0, 1), D[s]['y'][msk], msk)
    oof_all['linear'] = o; inner['linear'] = oof_score(o)

    # gradient-boosted trees: Optuna over leave-site-group-out on training plants only
    for kind in FAMILIES:
        tk = time.time()
        def objective(t):
            p = space(kind, t)
            return oof_score(inner_oof(kind, p, D, groups, TUNE_CAP))
        st = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
        st.optimize(objective, n_trials=n_trials, show_progress_bar=False)
        bp = full_params(kind, st.best_params)
        oof_all[kind] = inner_oof(kind, bp, D, groups, TUNE_CAP); inner[kind] = oof_score(oof_all[kind])
        X, y, _ = stack_sites(D, tr_sites, TRAIN_CAP); sc = StandardScaler().fit(X)
        m = fit_tree(kind, bp, sc.transform(X), y)
        preds[kind] = np.clip(m.predict(sc.transform(te['X'])), 0, 1)
        it = getattr(m, 'best_iteration_', None) or getattr(m, 'best_iteration', None)
        chosen[kind] = dict(params=bp, inner_r2=inner[kind], best_iteration=int(it) if it is not None else None,
                            secs=round(time.time() - tk, 1))

    # ensembles (fixed rules) + their inner scores
    def mean_of(names, src): return np.mean([src[n] for n in names], axis=0)
    ens = {'mean_trees': FAMILIES, 'mean_trees_phys': FAMILIES + ['physical'], 'mean_trees_physcal': FAMILIES + ['physical_cal']}
    for e, names in ens.items():
        preds[e] = mean_of(names, preds)
        o = {s: (np.mean([oof_all[n][s][0] for n in names], axis=0), oof_all[names[0]][s][1], oof_all[names[0]][s][2]) for s in tr_sites}
        oof_all[e] = o; inner[e] = oof_score(o)
    # NNLS stack on inner OOF
    members = ['physical', 'physical_cal', 'linear'] + FAMILIES
    Z = np.column_stack([np.concatenate([oof_all[n][s][0] for s in tr_sites]) for n in members] + [np.ones(sum(len(oof_all['lgbm'][s][1]) for s in tr_sites))])
    yz = np.concatenate([oof_all['lgbm'][s][1] for s in tr_sites])
    w, _ = nnls(Z, yz)
    preds['stack_nnls'] = np.clip(np.column_stack([preds[n] for n in members] + [np.ones(len(yte))]) @ w, 0, 1)
    chosen['stack_nnls'] = dict(members=members + ['intercept'], weights=[float(x) for x in w])
    # AUTO: the single candidate with the best inner (training-plants-only) score
    cands = ['physical', 'physical_cal', 'linear'] + FAMILIES + list(ens)
    best = max(cands, key=lambda c: inner[c])
    preds['AUTO'] = preds[best]; chosen['AUTO'] = dict(selected=best, inner=inner)

    # split-conformal 90 % intervals from inner OOF residuals (absolute and kt-binned/Mondrian)
    conf = {}
    for base in ['mean_trees_phys', 'lgbm', 'AUTO']:
        src = oof_all[best] if base == 'AUTO' else oof_all[base]
        res = np.concatenate([np.abs(src[s][1] - src[s][0]) for s in tr_sites])
        q = float(np.quantile(res, 0.90))
        lo, hi = np.clip(preds[base] - q, 0, 1), np.clip(preds[base] + q, 0, 1)
        cov = float(np.mean((yte >= lo) & (yte <= hi)))
        # Mondrian by POA clear-sky index tercile (kt_poa is a feature, known at prediction time)
        ki = FEATURES.index('kt_poa')
        ktr = np.concatenate([D[s]['X'][src[s][2], ki] for s in tr_sites]); edges = np.quantile(ktr, [1/3, 2/3])
        btr = np.digitize(ktr, edges); bte = np.digitize(te['X'][:, ki], edges)
        qb = np.array([np.quantile(res[btr == b], 0.90) for b in range(3)])
        lo2, hi2 = np.clip(preds[base] - qb[bte], 0, 1), np.clip(preds[base] + qb[bte], 0, 1)
        conf[base] = dict(q=q, coverage=cov, width=float(np.mean(hi - lo))*100,
                          coverage_mondrian=float(np.mean((yte >= lo2) & (yte <= hi2))), width_mondrian=float(np.mean(hi2 - lo2))*100)

    res = {k: metrics(yte, v) for k, v in preds.items()}
    out = dict(site=S, metrics=res, chosen=chosen, inner=inner, conformal=conf, n_test=int(len(yte)),
               n_train=int(sum(day_mask(D[s], TRAIN_CAP).sum() for s in tr_sites)), groups=groups, secs=round(time.time() - t0, 1))
    json.dump(out, open(f'{outdir}/fold_{S}.json', 'w'), indent=1, default=float)
    pd.DataFrame({'y': yte, **{k: np.clip(v, 0, 1) for k, v in preds.items()}}, index=te['idx']).to_csv(f'{outdir}/pred_{S}.csv')
    top = sorted(res.items(), key=lambda kv: -kv[1]['R2'])[:4]
    print(f"[{S:9s}] {time.time()-t0:5.0f}s  AUTO->{best:<18s} R2: " + '  '.join(f"{k}={v['R2']:.3f}" for k, v in top)
          + f"  | phys={res['physical']['R2']:.3f}", flush=True)
    return out

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--sites', default='all'); ap.add_argument('--trials', type=int, default=8)
    ap.add_argument('--out', default=f'{ROOT}/results/main'); ap.add_argument('--worker', type=int, default=0)
    ap.add_argument('--n-workers', type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D = {s: load_site(s) for s in CORE}
    sites = CORE if a.sites == 'all' else a.sites.split(',')
    sites = [s for i, s in enumerate(sites) if i % a.n_workers == a.worker]
    for S in sites:
        if os.path.exists(f'{a.out}/fold_{S}.json'): continue
        run_fold(S, D, a.trials, a.out)

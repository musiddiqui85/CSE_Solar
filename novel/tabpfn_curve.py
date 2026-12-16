"""TabPFN v2 (regression, untuned) on the A1 learning-curve targets: does a general-purpose in-context learner beat the
closed-form history corrections?

Same protocol as novel/a1_curve.py and novel/icl_model.py: for each test plant (LOSO), every month start T with at least
90 days of data before it, the next calendar month is predicted from the plant's hours in [T - L days, T),
L = 0, 1, 3, 7, 14, 30, 90 days and all history (most recent OWN_MAX hours kept).  Base b = the fold's tuned XGBoost
(novel/icl_prep.py: fold model for the test plant, cross-fitted predictions for the training plants).
  tabpfn_own   context = the plant's own history; features = X, b, physical model p, b scaled by the history's energy
               ratio, b corrected by the history's ridge shape fit (lambda 0.1, as in novel/icl_model.py).
               Fewer than 10 history hours -> falls back to b.
  tabpfn_mix   context = own history (up to 1,000 hours) + 1,500 hours sampled once per fold from the 29 training plants;
               features = X, b, p and an own-plant flag.  With no history this is a zero-shot TabPFN.
  tabpfn_mixc  (post-hoc P1, ARCHITECTURE_PLAN.md section 13) as tabpfn_mix plus correction features on every row
               (energy-ratio and shape-corrected base, log history size); other plants' rows get theirs from their own history.
  lgbm_mixc_a|b|c  (review control, 2026-12-11) LightGBM fitted on exactly the tabpfn_mixc rows (same features, fleet rows, own-plant
               flag); three fixed settings, one chosen per plant by leaving it out (novel/review_controls.py).  Isolates in-context
               learning from the features and fleet rows.  CPU only.
  --fleet-causal (review control) the fleet rows of tabpfn_mixc / lgbm_mixc are redrawn at every cutoff T from training-plant hours
               before T only (pseudo-cutoffs and their targets end before T), as a fleet database would hold at commissioning.
For each, the 5-95 % predictive interval is scored (coverage, width).  --methods picks variants; --save-preds writes hourly predictions.  One CSV per plant; reruns skip finished plants.
Progress inside a plant is saved after every cutoff month (partial_<S>.npz), so a run cut off mid-plant resumes at that month
with identical results (sampling is drawn before the cutoff loop; TabPFN is seeded per fit).
usage: python novel/tabpfn_curve.py --folds DEV|CONF|ALL|A,B [--protocol loso|lodo] [--seed k] [--out DIR] [--n-estimators 8] [--max-cutoffs 0]
       (seed 0 reproduces the earlier runs: other-plant samples from RandomState(seed) and RandomState(seed + 1), TabPFN random_state = seed)
       python novel/tabpfn_curve.py --folds DEV --summary [--out DIR] [--icl DIR]
"""
import os, sys, json, time, argparse
import numpy as np, pandas as pd
ROOT = os.environ.get('LOSO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import variant as V   # input variant (PV_INPUT)
IDX = json.load(open(f'{ROOT}/novel/data/_index.json')); FEATURES, CORE = IDX['FEATURES'], IDX['CORE']
FI = {f: i for i, f in enumerate(FEATURES)}; SPLIT = json.load(open(f'{ROOT}/novel/data/_split.json'))
LS = [0, 1, 3, 7, 14, 30, 90, 'all']; DAY = 86400; OWN_MAX, OWN_MIX, OTHER_N = 2000, 1000, 1500
DSMAP = {m['site']: m['dataset'].replace('-2013', '').replace('-2019', '') for m in json.load(open(f'{ROOT}/sites/_site_meta.json'))}

def load(s, b):
    z = np.load(f'{V.DATA}/{s}.npz'); o = np.argsort(z['ts'], kind='stable'); X = z['X'][o].astype(np.float32)
    p = np.clip(X[:, FI['poa_global']]/1000*(1 - 0.004*(X[:, FI['temp_cell']] - 25)), 0, 1)
    phi = np.column_stack([np.ones(len(X)), X[:, FI['ha_sin']], X[:, FI['ha_cos']], (X[:, FI['temp_cell']] - 25)/25, X[:, FI['kt_poa']], X[:, FI['cos_aoi']]])
    return dict(X=X, y=z['y'][o].astype(float), ts=z['ts'][o].astype(np.int64), b=np.asarray(b, float)[o], p=p, phi=phi)

def corrections(P, ctx):
    """energy-ratio and ridge-shape corrections fitted on the context (the A1 / A3 closed forms)"""
    y, b = P['y'][ctx], P['b'][ctx]; c0 = np.r_[1.0, np.zeros(5)]
    r = float(np.clip(y.sum()/b.sum(), 0.5, 1.5)) if len(ctx) >= 4 and b.sum() > 0.5 else 1.0
    c = c0
    if len(ctx) >= 4:
        B = b[:, None]*P['phi'][ctx]; lam = 0.1*len(ctx); c = np.linalg.solve(B.T @ B + lam*np.eye(6), B.T @ y + lam*c0)
    return r, c

def feats_own(P, idx, r, c): return np.column_stack([P['X'][idx], P['b'][idx], P['p'][idx], r*P['b'][idx], np.clip(P['b'][idx]*(P['phi'][idx] @ c), 0, 1.5)])
def feats_mix(P, idx, own): return np.column_stack([P['X'][idx], P['b'][idx], P['p'][idx], np.full(len(idx), float(own))])
def feats_mixc(P, idx, own, r, c, nctx):
    return np.column_stack([P['X'][idx], P['b'][idx], P['p'][idx], np.full(len(idx), float(own)), r*P['b'][idx],
                            np.clip(P['b'][idx]*(P['phi'][idx] @ c), 0, 1.5), np.full(len(idx), np.log1p(nctx)/np.log1p(4000))])

LGBM = {'a': dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20),
        'b': dict(n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=20),
        'c': dict(n_estimators=200, learning_rate=0.05, num_leaves=7, min_child_samples=40, reg_lambda=5.0)}
_CACHE = {}
def load_c(j, b):
    if j not in _CACHE: _CACHE[j] = load(j, b)
    return _CACHE[j]

def other_mixc(bf, others, rs, per_ep, tmax=None):
    """post-hoc P1: other plants' hours WITH correction features, each computed from that plant's own history before a random
    cutoff (4 cutoffs per plant; history 0 days with p = 0.1, else log-uniform 1-180 days), mirroring the test plant"""
    OX, OY = [], []
    if tmax is not None:                                    # causal fleet: only plants with >= 40 days before tmax
        others = [j for j in others if (load_c(j, bf[f'real_{j}'])['ts'] < tmax).sum() and load_c(j, bf[f'real_{j}'])['ts'][0] < tmax - 40*DAY]
        if not others: return np.zeros((0, len(FEATURES) + 6), np.float32), np.zeros(0)
        per_ep = OTHER_N//(4*len(others)) + 1
    for j in others:
        Q = load_c(j, bf[f'real_{j}']) if tmax is not None else load(j, bf[f'real_{j}']); ts = Q['ts']
        tend = ts[-1] if tmax is None else min(ts[-1], tmax)
        for _ in range(4):
            T = int(rs.uniform(ts[0] + 2*DAY, tend - 7*DAY)); Lj = 0.0 if rs.rand() < 0.1 else float(np.exp(rs.uniform(0, np.log(180))))
            ctx = np.flatnonzero((ts < T) & (ts >= T - Lj*DAY))[-OWN_MAX:] if Lj > 0 else np.zeros(0, int)
            tg = np.flatnonzero((ts >= T) & (ts < min(T + 30*DAY, tend + 1)))
            if len(tg) == 0: continue
            k = rs.choice(tg, min(per_ep, len(tg)), replace=False)
            r, c = corrections(Q, ctx) if len(ctx) >= 4 else (1.0, np.r_[1.0, np.zeros(5)])
            OX.append(feats_mixc(Q, k, 0, r, c, len(ctx))); OY.append(Q['y'][k])
    return np.vstack(OX)[:OTHER_N], np.concatenate(OY)[:OTHER_N]

def run_plant(S, a, reg):
    if a.protocol == 'lodo':                                # other plants = other datasets only; bases from novel/icl_prep.py --protocol lodo
        bf = np.load(f'{V.A3}/b_lodo_{DSMAP[S]}.npz'); P = load(S, bf[f'test_{S}']*V.tscale(S, 'lodo')[1]); others = [s for s in CORE if DSMAP[s] != DSMAP[S]]
    else:
        bf = np.load(f'{V.A3}/b_fold_{S}.npz'); P = load(S, bf['test']*V.tscale(S)[1]); others = [s for s in CORE if s != S]
    P['y'] = P['y']*V.tscale(S, a.protocol)[0]             # PV_TSCALE=nameplate: evaluated plant in fractions of nameplate
    rs = np.random.RandomState(a.seed); per = OTHER_N//len(others) + 1
    OX, OY = [], []
    for j in others:                                         # fixed sample of training-plant hours for the mix context
        Q = load(j, bf[f'real_{j}']); k = rs.choice(len(Q['y']), min(per, len(Q['y'])), replace=False)
        OX.append(feats_mix(Q, k, 0)); OY.append(Q['y'][k])
    OX, OY = np.vstack(OX)[:OTHER_N], np.concatenate(OY)[:OTHER_N]
    meths = a.methods.split(',')
    lg = [m for m in meths if m.startswith('lgbm_mixc')]
    if 'mixc' in meths or lg: CX, CY = other_mixc(bf, others, np.random.RandomState(a.seed + 1), OTHER_N//(4*len(others)) + 1)
    preds, rows = {}, []
    part = f'{a.out}/partial_{S}.npz'
    if os.path.exists(part):                                 # resume a plant that was cut off part way
        try:
            with np.load(part) as z: rows = json.loads(str(z['__rows__'])); preds = {k: z[k] for k in z.files if k != '__rows__'}
            print(f'{S}: resuming, {sum(k.startswith("idx|") for k in preds)} cutoff months already done', flush=True)
        except Exception: preds, rows = {}, []
    done = {k[4:] for k in preds if k.startswith('idx|')}
    t = pd.to_datetime(P['ts'], unit='s'); start = t.min()
    cut = [T for T in pd.date_range(start.normalize() + pd.offsets.MonthBegin(1), t.max(), freq='MS') if (T - start).days >= 90]
    if a.max_cutoffs: cut = cut[:a.max_cutoffs]
    for T in cut:
        if str(T.date()) in done: continue
        tgt = np.flatnonzero((t >= T) & (t < T + pd.offsets.MonthBegin(1)))
        if len(tgt) < 48: continue
        Ts = int(T.value//10**9); yt = P['y'][tgt]; preds[f'idx|{T.date()}'] = tgt.astype(np.int32)
        if a.fleet_causal:                                   # fleet rows from training-plant hours before T only
            CX, CY = other_mixc(bf, others, np.random.RandomState((a.seed + 1)*100003 + Ts//DAY), None, tmax=Ts)
            preds[f'nfleet|{T.date()}'] = np.array([len(CY)], np.int32)
        def add(Lv, meth, mean, lo=None, hi=None, nctx=0):
            preds[f'{T.date()}|{Lv}|{meth}'] = np.asarray(mean, np.float32)
            r = dict(site=S, T=str(T.date()), L=str(Lv), method=meth, sse=float(np.sum((np.clip(mean, 0, 1.2) - yt)**2)), n=len(tgt), nctx=nctx)
            if lo is not None: r.update(cov90=float(np.mean((yt >= lo) & (yt <= hi))), width90=float(np.mean(hi - lo)))
            rows.append(r)
        for Lv in LS:
            ctx = np.flatnonzero(P['ts'] < Ts) if Lv == 'all' else (np.zeros(0, int) if Lv == 0 else np.flatnonzero((P['ts'] < Ts) & (P['ts'] >= Ts - Lv*DAY)))
            add(Lv, 'base_xgb', P['b'][tgt])
            own = ctx[-OWN_MAX:]
            if 'mixc' in meths:
                mix = ctx[-OWN_MIX:]
                r_, c_ = corrections(P, own) if len(own) >= 4 else (1.0, np.r_[1.0, np.zeros(5)])
                Xc = np.vstack([CX, feats_mixc(P, mix, 1, r_, c_, len(own))]) if len(mix) else CX
                yc = np.concatenate([CY, P['y'][mix]]) if len(mix) else CY
                if len(yc) < 50: add(Lv, 'tabpfn_mixc', P['b'][tgt], nctx=len(own))   # causal fleet empty this early: base forecast
                else:
                  o = reg(); o.fit(Xc, yc); out = o.predict(feats_mixc(P, tgt, 1, r_, c_, len(own)), output_type='main', quantiles=[0.05, 0.95])
                  add(Lv, 'tabpfn_mixc', out['mean'], out['quantiles'][0], out['quantiles'][1], len(own))
            if lg:
                import lightgbm as lgb
                mix = ctx[-OWN_MIX:]
                r_, c_ = corrections(P, own) if len(own) >= 4 else (1.0, np.r_[1.0, np.zeros(5)])
                Xc = np.vstack([CX, feats_mixc(P, mix, 1, r_, c_, len(own))]) if len(mix) else CX
                yc = np.concatenate([CY, P['y'][mix]]) if len(mix) else CY
                Xq = feats_mixc(P, tgt, 1, r_, c_, len(own))
                for m_ in lg:
                    if len(yc) < 50: add(Lv, m_, P['b'][tgt], nctx=len(own)); continue
                    o = lgb.LGBMRegressor(n_jobs=a.lgbm_jobs, verbose=-1, random_state=a.seed, **LGBM[m_[-1]]).fit(Xc, yc)
                    add(Lv, m_, o.predict(Xq), nctx=len(own))
            if 'own' not in meths: pass
            elif len(own) >= 10:
                r_, c_ = corrections(P, own)
                o = reg(); o.fit(feats_own(P, own, r_, c_), P['y'][own]); out = o.predict(feats_own(P, tgt, r_, c_), output_type='main', quantiles=[0.05, 0.95])
                add(Lv, 'tabpfn_own', out['mean'], out['quantiles'][0], out['quantiles'][1], len(own))
            else: add(Lv, 'tabpfn_own', P['b'][tgt], nctx=len(own))
            if 'mix' not in meths: continue
            mix = ctx[-OWN_MIX:]
            Xc = np.vstack([OX, feats_mix(P, mix, 1)]) if len(mix) else OX; yc = np.concatenate([OY, P['y'][mix]]) if len(mix) else OY
            o = reg(); o.fit(Xc, yc); out = o.predict(feats_mix(P, tgt, 1), output_type='main', quantiles=[0.05, 0.95])
            add(Lv, 'tabpfn_mix', out['mean'], out['quantiles'][0], out['quantiles'][1], len(mix))
        tmp = f'{a.out}/partial_{S}.tmp.npz'                 # checkpoint after every cutoff month (atomic replace)
        np.savez_compressed(tmp, __rows__=np.array(json.dumps(rows)), **preds); os.replace(tmp, part)
        print(f'  {S} {T.date()} done ({sum(k.startswith("idx|") for k in preds)} of {len(cut)} months)', flush=True)
    if a.save_preds: np.savez_compressed(f'{a.out}/preds_{S}.npz', **preds)
    return pd.DataFrame(rows)

PROTO = 'loso'
def summary(folds, out, icl_dir):
    E = pd.concat([pd.read_csv(f'{out}/tabpfn_{S}.csv') for S in folds if os.path.exists(f'{out}/tabpfn_{S}.csv')]); E['L'] = E.L.astype(str)
    if 'cov90' not in E: E['cov90'] = np.nan; E['width90'] = np.nan     # LightGBM-only runs have no intervals
    months = set(zip(E.site, E['T']))                       # every method is scored on exactly these plant-months
    keep = lambda D: D[[(s, t) in months for s, t in zip(D.site, D['T'])]]
    if icl_dir and os.path.isdir(icl_dir):
        I = [pd.read_csv(f'{icl_dir}/eval_{S}.csv') for S in folds if os.path.exists(f'{icl_dir}/eval_{S}.csv')]
        if I: I = pd.concat(I); I['L'] = I.L.astype(str); E = pd.concat([E, keep(I[I.method == 'icl'])])
    # A1 baselines: the variant each family chose by leave-one-plant-out (loso_per_plant.csv), rescored on the same months
    ch = pd.read_csv(f'{V.A1}/{PROTO}_per_plant.csv'); ch['L'] = ch.L.astype(str)
    A1 = []
    for S in E.site.unique():
        f = f'{V.A1}/sse_{PROTO}_{S}.csv'
        if os.path.exists(f): A1.append(keep(pd.read_csv(f)))
    A1 = pd.concat(A1); A1['L'] = A1.L.astype(str)
    A1 = A1.merge(ch[['site', 'L', 'family', 'chosen']], left_on=['site', 'L', 'method'], right_on=['site', 'L', 'chosen'])
    A1 = A1.groupby(['site', 'L', 'family'])[['sse', 'n']].sum().reset_index(); A1['nrmse'] = 100*np.sqrt(A1.sse/A1.n)
    A = A1.pivot_table(index=['site', 'L'], columns='family', values='nrmse')
    P = E.groupby(['site', 'L', 'method'])[['sse', 'n']].sum().reset_index(); P['nrmse'] = 100*np.sqrt(P.sse/P.n)
    W = P.pivot_table(index=['site', 'L'], columns='method', values='nrmse')
    M = W.join(A, how='left'); sites = sorted(E.site.unique()); rows = []
    for Lv in [str(x) for x in LS]:
        g = M.xs(Lv, level='L').reindex(sites)
        cand = ['phoebus', 'xgb'] if Lv == '0' else ['scalar', 'shape', 'lgbm_local', 'lgbm_resid', 'xgb_ft']
        best = g[cand].mean().idxmin()
        r = dict(L=Lv, plants=len(sites), best_baseline=best, best=g[best].mean())
        for m in ('tabpfn_own', 'tabpfn_mix', 'tabpfn_mixc', 'icl'):
            if m in g: r[m] = g[m].mean(); r[f'{m}_minus_best'] = g[m].mean() - g[best].mean(); r[f'{m}_better_at'] = int((g[m] < g[best]).sum())
        for m in ('tabpfn_own', 'tabpfn_mix', 'tabpfn_mixc'):
            c = E[(E.method == m) & (E.L == Lv) & E.cov90.notna()]
            if len(c): r[f'{m}_cov90'] = float(np.average(c.cov90, weights=c.n))
        rows.append(r)
    T = pd.DataFrame(rows)
    txt = (f'# TabPFN v2, untuned, on the A1 targets: {len(sites)} plants, LOSO (mean nRMSE)\n\n' + T.to_markdown(index=False, floatfmt='.3f') +
           '\n\nSame gate as stage A3: at least 0.3 better than the best baseline at 7 or 30 days.\n')
    for m in ('tabpfn_own', 'tabpfn_mix', 'tabpfn_mixc'):
        if f'{m}_minus_best' in T:
            d = {Lv: float(T.loc[T.L == Lv, f'{m}_minus_best'].iat[0]) for Lv in ('7', '30')}
            txt += f'- {m}: {"PASS" if min(d.values()) <= -0.3 else "FAIL"} (7 d {d["7"]:+.3f}, 30 d {d["30"]:+.3f})\n'
    print(txt); open(f'{out}/summary.md', 'w', encoding='utf-8').write(txt)
    M.reset_index().to_csv(f'{out}/per_plant.csv', index=False)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--folds', default='DEV'); ap.add_argument('--out', default=f'{ROOT}/novel/results/tabpfn')
    ap.add_argument('--n-estimators', type=int, default=8); ap.add_argument('--max-cutoffs', type=int, default=0)
    ap.add_argument('--summary', action='store_true'); ap.add_argument('--icl', default=f'{ROOT}/novel/results/a3_run1')
    ap.add_argument('--model-path', default=None); ap.add_argument('--methods', default='own,mix')
    ap.add_argument('--save-preds', action='store_true'); ap.add_argument('--protocol', default='loso'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--fleet-causal', action='store_true'); ap.add_argument('--lgbm-jobs', type=int, default=4)
    a = ap.parse_args(); PROTO = a.protocol
    folds = SPLIT['DEV'] if a.folds == 'DEV' else [x for x in SPLIT['CONF'] if x != 'PVOD05'] if a.folds == 'CONF' else ([x for x in CORE if x != 'PVOD05'] if a.folds == 'ALL' else a.folds.split(','))
    os.makedirs(a.out, exist_ok=True)
    if not a.summary:
        if set(a.methods.split(',')) & {'own', 'mix', 'mixc'}:
            import torch
            from tabpfn import TabPFNRegressor
            dev = 'cuda' if torch.cuda.is_available() else 'cpu'
            mp = a.model_path or next((p for p in (f'{ROOT}/weights/tabpfn-v2-regressor.ckpt',) if os.path.exists(p)), 'auto')
            reg = lambda: TabPFNRegressor(n_estimators=a.n_estimators, device=dev, model_path=mp, random_state=a.seed)
            print(f'device {dev}, weights {mp}', flush=True)
        else: reg = None; print('LightGBM controls only (no TabPFN)', flush=True)
        for S in folds:
            f = f'{a.out}/tabpfn_{S}.csv'
            if os.path.exists(f): continue
            t0 = time.time(); D = run_plant(S, a, reg); D.to_csv(f, index=False)
            if os.path.exists(f'{a.out}/partial_{S}.npz'): os.remove(f'{a.out}/partial_{S}.npz')
            g = D.groupby(['L', 'method'])[['sse', 'n']].sum(); e = (100*np.sqrt(g.sse/g.n)).unstack()
            print(f'{S}: {time.time() - t0:.0f} s\n{e.round(2).to_string()}', flush=True)
    try: summary(folds, a.out, a.icl)
    except Exception as e: print('summary skipped (baseline files not in this bundle):', repr(e)[:200])   # review runs: predictions are what is needed

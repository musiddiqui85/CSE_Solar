"""Studies 4 (fusion under dataset shift) and 5 (narrower plant-level intervals), from saved PHOEBUS members.
Everything is fitted on each fold's OUT-OF-BAG training plants only; the target plant is only scored.

Study 4 variants (four experts ctx, free, gbdt, phys):
  const     the published constant softmax gate (gate_const4)
  equal     equal weights
  shrink    softmax logits with an L2 penalty toward equal weights; lambda chosen by leave-one-OOB-dataset-out
  sky       hourly gate  w(x) = softmax(A [1, kt_POA, sin(elev), beam fraction]), fitted on OOB hours (plant-averaged MSE)
  nnstack   non-negative least squares on plant-weighted OOB hours, with intercept
Study 5 (on the published constant-gate prediction):
  linear    published: |res| scale a + b p, plant-level quantile (q_plant)
  cond      conditional scale exp(c . [1, p, kt, sin elev, beam fraction, p kt]) fitted to |res|, q_plant
  cqr       conformalised quantile regression: LightGBM 5 % / 95 % quantiles on (p, kt, sin elev, beam fraction, T_cell),
            cross-fitted leave-one-OOB-plant-out for the scores, q_plant on the CQR scores
  weighted  linear scale, plant quantile weighted by similarity of the plant's weather summary to the target's
usage: python novel/study45.py            -> novel/results/study45/*.csv, summary.md
"""
import os, sys, glob, json, pickle, warnings
import numpy as np, pandas as pd
from scipy.optimize import minimize, nnls
from scipy.stats import wilcoxon
warnings.filterwarnings('ignore')
ROOT = os.environ.get('LOSO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
sys.path.insert(0, f'{ROOT}/novel')
from fuse import experts, fit_gate, gate_w, conformal_fit, conformal_eval
from availability import FI
R = f'{ROOT}/novel/results'; OUT = f'{R}/study45'; os.makedirs(OUT, exist_ok=True)
CORE = json.load(open(f'{ROOT}/novel/data/_index.json'))['CORE']
META = {m['site']: m for m in json.load(open(f'{ROOT}/sites/_site_meta.json'))}
DS = {s: META[s]['dataset'].replace('-2013', '').replace('-2019', '') for s in CORE}
DATA = {s: dict(np.load(f'{ROOT}/novel/data/{s}.npz')) for s in CORE}
NAMES = ['ctx', 'free', 'gbdt', 'phys']; ALPHA = 0.1
lines = []
def say(s=''): print(s, flush=True); lines.append(s)
def md(df, f='.3f'): return df.to_markdown(index=False, floatfmt=f)
nrmse = lambda y, p: 100*np.sqrt(np.mean((p - y)**2))

def sky(s, rows=None):
    X = DATA[s]['X'] if rows is None else DATA[s]['X'][rows]
    return np.column_stack([np.ones(len(X)), X[:, FI['kt_poa']], np.sin(np.deg2rad(np.clip(X[:, FI['elev']], 0, 90))), X[:, FI['beam_frac']]])

def summary_vec(s):
    X = DATA[s]['X']; up = X[:, FI['elev']] > 20
    return np.array([X[up, FI['kt_poa']].mean(), (X[up, FI['kt_poa']] > 0.7).mean(), X[:, FI['temp_air']].mean()/10, X[up, FI['beam_frac']].mean(),
                     X[:, FI['wind']].mean()/3, np.quantile(X[up, FI['poa_global']], 0.99)/1000])

# ───────────────────────── fusion variants
def fit_shrink(cal, lam):
    k = len(NAMES)
    def loss(a):
        w = np.exp(np.r_[a, 0.0] - max(np.r_[a, 0.0])); w /= w.sum()
        return np.mean([np.mean((sum(w[i]*ex[n] for i, n in enumerate(NAMES)) - y)**2) for ex, y, _ in cal]) + lam*np.sum(a**2)
    a = minimize(loss, np.zeros(k - 1), method='Nelder-Mead', options=dict(maxiter=3000, xatol=1e-4, fatol=1e-10)).x
    w = np.exp(np.r_[a, 0.0] - max(np.r_[a, 0.0])); return w/w.sum()

def fit_sky(cal, l2=1e-3):
    import torch
    P = [torch.tensor(np.stack([ex[n] for n in NAMES], 1), dtype=torch.float64) for ex, _, _ in cal]
    Y = [torch.tensor(y, dtype=torch.float64) for _, y, _ in cal]; Z = [torch.tensor(z, dtype=torch.float64) for _, _, z in cal]
    A = torch.zeros(4, len(NAMES), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([A], max_iter=200, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        L = sum(torch.mean((torch.sum(torch.softmax(z @ A, 1)*p, 1) - y)**2) for p, y, z in zip(P, Y, Z))/len(P) + l2*torch.sum(A[1:]**2)
        L.backward(); return L
    opt.step(closure); return A.detach().numpy()

def apply_sky(A, ex, z):
    e = z @ A; e -= e.max(1, keepdims=True); w = np.exp(e); w /= w.sum(1, keepdims=True)
    return np.sum(w*np.stack([ex[n] for n in NAMES], 1), 1)

def fit_nnstack(cal):
    rows, ys, wts = [], [], []
    for ex, y, _ in cal:
        n = len(y); rows.append(np.column_stack([ex[n_] for n_ in NAMES] + [np.ones(n)])); ys.append(y); wts.append(np.full(n, 1/np.sqrt(n)))
    Aa = np.vstack(rows)*np.concatenate(wts)[:, None]; b = np.concatenate(ys)*np.concatenate(wts)
    # nnls with a free intercept: split the intercept into + and - parts
    Aa2 = np.column_stack([Aa, -Aa[:, -1]]); c, _ = nnls(Aa2, b); return np.r_[c[:-2], c[-2] - c[-1]]

def fold(pk, proto):
    ms = pk['members']; S = pk['site']; y = DATA[S]['y'].astype(float)
    ex_t, _ = experts(ms, [(m['kind'], m['p'], m['pp'], m['nu']) for m in ms])
    cal = []
    for j in sorted({o for m in ms for o in m['oob']}):
        ex, _ = experts(ms, [(m['kind'],) + tuple(m['oob_pred'][j]) for m in ms if j in m['oob']])
        if all(n in ex for n in NAMES): cal.append((j, ex))
    if len(cal) < 5: return None
    calc = [(ex, DATA[j]['y'].astype(float), sky(j)) for j, ex in cal]
    preds, oobp = {}, {}
    th = fit_gate([(ex, 0.0, yy) for ex, yy, _ in calc], NAMES, False); w = gate_w(th, 0.0, NAMES)
    preds['const'] = sum(w[i]*ex_t[n] for i, n in enumerate(NAMES)); oobp['const'] = [sum(w[i]*ex[n] for i, n in enumerate(NAMES)) for ex, _, _ in calc]
    preds['equal'] = np.mean([ex_t[n] for n in NAMES], 0)
    # shrink: lambda by leave-one-OOB-dataset-out
    lams = [0.0, 1e-4, 1e-3, 1e-2, 1e-1]; groups = sorted({DS[j] for j, _ in cal}); cv = []
    for lam in lams:
        e = []
        for g in groups:
            tr = [c for (j, _), c in zip(cal, calc) if DS[j] != g]; te = [c for (j, _), c in zip(cal, calc) if DS[j] == g]
            if len(tr) < 3 or not te: continue
            ww = fit_shrink(tr, lam); e += [np.mean((sum(ww[i]*ex[n] for i, n in enumerate(NAMES)) - yy)**2) for ex, yy, _ in te]
        cv.append(np.mean(e) if e else np.inf)
    lam = lams[int(np.argmin(cv))]; ws = fit_shrink(calc, lam); preds['shrink'] = sum(ws[i]*ex_t[n] for i, n in enumerate(NAMES))
    A = fit_sky(calc); preds['sky'] = apply_sky(A, ex_t, sky(S))
    c = fit_nnstack(calc); preds['nnstack'] = np.column_stack([ex_t[n] for n in NAMES] + [np.ones(len(y))]) @ c
    preds = {k: np.clip(v, 0, 1.2) for k, v in preds.items()}
    f4 = dict(protocol=proto, site=S, lam=lam, w_const=np.round(w, 3).tolist(), w_shrink=np.round(ws, 3).tolist(),
              **{k: nrmse(y, v) for k, v in preds.items()})
    # ── Study 5 on the constant-gate prediction
    p = preds['const']; pc = [(yy, pp) for (_, yy, _), pp in zip(calc, oobp['const'])]; f5 = []
    cf = conformal_fit(pc); ce = conformal_eval(y, p, cf)
    f5.append(dict(method='linear', cov=ce['q_plant']['coverage'], width=ce['q_plant']['width'], cov_pool=ce['q_pool']['coverage'], width_pool=ce['q_pool']['width']))
    def feats(s, pp): X = DATA[s]['X']; z = sky(s); return np.column_stack([np.ones(len(pp)), pp, z[:, 1], z[:, 2], z[:, 3], pp*z[:, 1]])
    def plant_q(scores, n_cal):
        qs = np.sort([np.quantile(r, 1 - ALPHA) for r in scores]); k = min(n_cal - 1, int(np.ceil((n_cal + 1)*(1 - ALPHA))) - 1); return qs[k]
    # cond: log|res| regression -> scale
    F = np.vstack([feats(j, pp) for (j, _), pp in zip(cal, oobp['const'])]); res = np.concatenate([np.abs(yy - pp) for yy, pp in pc])
    wt = np.concatenate([np.full(len(yy), 1/len(yy)) for yy, _ in pc])
    cc = np.linalg.lstsq(F*np.sqrt(wt)[:, None], np.log(res + 0.01)*np.sqrt(wt), rcond=None)[0]
    scale = lambda Fm: np.exp(Fm @ cc)
    sc_list = [np.abs(yy - pp)/scale(feats(j, pp)) for (j, _), (yy, pp) in zip(cal, pc)]
    q = plant_q(sc_list, len(sc_list)); st = scale(feats(S, p)); lo, hi = np.clip(p - q*st, 0, None), p + q*st
    f5.append(dict(method='cond', cov=np.mean((y >= lo) & (y <= hi)), width=100*np.mean(hi - lo)))
    # cqr: cross-fitted LightGBM quantiles
    import lightgbm as lgb
    def qfeat(s, pp): X = DATA[s]['X']; return np.column_stack([pp, X[:, FI['kt_poa']], np.sin(np.deg2rad(np.clip(X[:, FI['elev']], 0, 90))), X[:, FI['beam_frac']], X[:, FI['temp_cell']]])
    def sub(s, pp, yy, n=800):
        rs = np.random.RandomState(0); i = rs.choice(len(yy), size=min(n, len(yy)), replace=False); return qfeat(s, pp)[i], yy[i]
    def qfit(idx):
        Xq = np.vstack([sub(cal[i][0], oobp['const'][i], calc[i][1])[0] for i in idx]); yq = np.concatenate([sub(cal[i][0], oobp['const'][i], calc[i][1])[1] for i in idx])
        mk = lambda a: lgb.LGBMRegressor(objective='quantile', alpha=a, n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=40, verbose=-1, n_jobs=1).fit(Xq, yq)
        return mk(ALPHA/2), mk(1 - ALPHA/2)
    scores = []
    for i in range(len(cal)):
        lo_m, hi_m = qfit([k for k in range(len(cal)) if k != i]); Xi = qfeat(cal[i][0], oobp['const'][i])
        scores.append(np.maximum(lo_m.predict(Xi) - calc[i][1], calc[i][1] - hi_m.predict(Xi)))
    q = plant_q(scores, len(scores)); lo_m, hi_m = qfit(list(range(len(cal)))); Xt = qfeat(S, p)
    lo, hi = np.clip(lo_m.predict(Xt) - q, 0, None), np.maximum(hi_m.predict(Xt) + q, lo_m.predict(Xt) - q)
    f5.append(dict(method='cqr', cov=np.mean((y >= lo) & (y <= hi)), width=100*np.mean(hi - lo)))
    # weighted plant quantile, linear scale
    co = cf['coef']; s_ = lambda pp: co[0] + co[1]*pp
    qj = np.array([np.quantile(np.abs(yy - pp)/s_(pp), 1 - ALPHA) for yy, pp in pc])
    V = np.array([summary_vec(j) for j, _ in cal]); vt = summary_vec(S); sd = V.std(0) + 1e-9
    d = np.sqrt((((V - vt)/sd)**2).sum(1)); h = np.median(d) + 1e-9; wj = np.exp(-(d/h)**2)
    o = np.argsort(qj); cw = np.cumsum(wj[o])/(wj.sum() + 1.0)                 # target weight 1 (max) in the normaliser
    k = np.searchsorted(cw, 1 - ALPHA); qw = qj[o][k] if k < len(qj) else qj.max()
    lo, hi = np.clip(p - qw*s_(p), 0, None), p + qw*s_(p)
    f5.append(dict(method='weighted', cov=np.mean((y >= lo) & (y <= hi)), width=100*np.mean(hi - lo)))
    f5 = [dict(protocol=proto, site=S, n_cal=len(cal), **r) for r in f5]
    return f4, f5

def run(tag, proto):
    fs = sorted(glob.glob(f'{R}/{tag}/members_*.pkl'))
    if len(fs) < 30: say(f'\n{proto}: {tag} not complete, skipped'); return [], []
    A, B = [], []
    for f in fs:
        r = fold(pickle.load(open(f, 'rb')), proto)
        if r: A.append(r[0]); B += r[1]
    return A, B

if __name__ == '__main__':
    say('# Studies 4 and 5\n'); A, B = [], []
    for tag, proto in [('repro_loso', 'LOSO'), ('repro_lodo3', 'LODO')]:
        a, b = run(tag, proto); A += a; B += b
    A = pd.DataFrame(A); B = pd.DataFrame(B); A.to_csv(f'{OUT}/study4_per_site.csv', index=False); B.to_csv(f'{OUT}/study5_per_site.csv', index=False)
    V = ['const', 'equal', 'shrink', 'sky', 'nnstack']
    if len(A):
        rows = []
        for proto, g in A.groupby('protocol'):
            for v in V:
                r = dict(protocol=proto, fusion=v, nRMSE_mean=g[v].mean(), worst=g[v].max())
                if v != 'const': r.update(better_than_const=int((g[v] < g['const']).sum()), p_vs_const=wilcoxon(g[v], g['const']).pvalue,
                                          better_than_equal=int((g[v] < g['equal']).sum()) if v != 'equal' else None)
                rows.append(r)
        T = pd.DataFrame(rows); T.to_csv(f'{OUT}/study4_summary.csv', index=False)
        say('## Study 4. Fusion variants (two-sided Wilcoxon against the published constant gate)\n'); say(md(T))
        say('\nShrinkage lambda chosen per fold: ' + A.groupby('protocol').lam.apply(lambda x: x.value_counts().to_dict()).to_string())
    if len(B):
        S5 = B.groupby(['protocol', 'method']).agg(cov_mean=('cov', 'mean'), cov_worst=('cov', 'min'), plants_ge_85=('cov', lambda x: int((x >= .85).sum())),
                                                    plants_ge_90=('cov', lambda x: int((x >= .90).sum())), width=('width', 'mean')).reset_index()
        S5.to_csv(f'{OUT}/study5_summary.csv', index=False)
        say('\n## Study 5. Plant-level 90 % intervals\n'); say(md(S5))
    open(f'{OUT}/summary.md', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')

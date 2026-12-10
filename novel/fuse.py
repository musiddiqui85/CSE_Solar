import os as _os; _R = _os.environ.get('LOSO_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
"""OOB-calibrated, novelty-aware fusion of the context expert, the context-free expert and the learned physics.

For every training plant j that was out-of-bag in some members, those members give honest zero-shot predictions
for j (they never saw j). The gate  w(nu) = softmax(a_k + b_k * nu)  over the experts {ctx, free, physics} is fitted
by minimising the plant-averaged MSE over these OOB plants; nu = input novelty (median 1-NN distance of the
plant's unlabeled hours to the members' fitting plants). The held-out plant's power is never used.
"""
import sys, json, glob, pickle, numpy as np
from scipy.optimize import minimize
sys.path.insert(0, f'{_R}/novel')
from zsnet import load, metrics, CORE, EXT, FI

def experts(members, which):
    """mean prediction of each expert from a list of member predictions; which: list of (kind, p, pp, nu)."""
    out = {}
    for kind in ('ctx', 'free', 'gbdt'):
        ps = [p for k, p, pp, nu in which if k == kind]
        if ps: out[kind] = np.mean(ps, 0)
    pps = [pp for k, p, pp, nu in which if pp is not None]
    if pps: out['phys'] = np.mean(pps, 0)
    nu = float(np.mean([nu for k, p, pp, nu in which]))
    return out, nu

def gate_w(theta, nu, names):
    k = len(names); a = np.r_[theta[:k - 1], 0.0]; b = np.r_[theta[k - 1:2*(k - 1)], 0.0]
    z = a + b*nu; z = z - z.max(); e = np.exp(z); return e/e.sum()

def fit_gate(cal, names, use_nu=True, l2=1e-6):
    k = len(names)
    def loss(th):
        if not use_nu: th = np.r_[th[:k - 1], np.zeros(k - 1)]
        L = 0.0
        for ex, nu, y in cal:
            w = gate_w(th, nu, names)
            pres = [i for i, n in enumerate(names) if n in ex]       # masked renormalisation if an expert is missing
            p = sum(w[i]*ex[names[i]] for i in pres)/max(sum(w[i] for i in pres), 1e-9)
            L += np.mean((p - y)**2)
        return L/len(cal) + l2*np.sum(th**2)
    th0 = np.zeros(2*(k - 1))
    r = minimize(loss, th0, method='Nelder-Mead', options=dict(maxiter=4000, xatol=1e-4, fatol=1e-9))
    th = r.x if use_nu else np.r_[r.x[:k - 1], np.zeros(k - 1)]
    return th

def fuse_fold(pk, D, variants):
    ms = pk['members']; S = pk['site']; y = D[S]['y']
    ex_t, nu_t = experts(ms, [(m['kind'], m['p'], m['pp'], m['nu']) for m in ms])
    # OOB calibration set
    plants = sorted({o for m in ms for o in m['oob']}); cal = []
    for j in plants:
        w = [(m['kind'],) + tuple(m['oob_pred'][j]) for m in ms if j in m['oob']]
        ex, nu = experts(ms, w)
        cal.append((ex, nu, D[j]['y']))
    out = {}
    for name, (names, use_nu) in variants.items():
        c = [(ex, nu, yy) for ex, nu, yy in cal if all(n in ex for n in names)]
        masked = False
        if len(c) < 5:      # pre-specified fallback: every OOB plant with >= 2 of the experts, masked renormalisation
            c = [(ex, nu, yy) for ex, nu, yy in cal if sum(n in ex for n in names) >= 2]; masked = True
        if not all(n in ex_t for n in names) or len(c) < 5: continue
        th = fit_gate(c, names, use_nu) if use_nu is not None else np.zeros(2*(len(names) - 1))
        w = gate_w(th, nu_t, names)
        p = sum(w[i]*ex_t[n] for i, n in enumerate(names))
        pc = []
        for ex, nu, yy in c:
            wv = gate_w(th, nu, names); pres = [i for i, n in enumerate(names) if n in ex]
            pc.append((yy, sum(wv[i]*ex[names[i]] for i in pres)/max(sum(wv[i] for i in pres), 1e-9)))
        cf = conformal_fit(pc)
        out[name] = dict(metrics=metrics(y, p), w=w.tolist(), nu=nu_t, n_cal=len(c), masked=masked, conformal=conformal_eval(y, p, cf), cf=cf, pred=p)
    for n, v in ex_t.items(): out[f'expert_{n}'] = dict(metrics=metrics(y, v), pred=v)
    # post-hoc extension (PHOEBUS-N): untrained physics prior with an OOB-fitted, novelty-dependent weight
    if 'gate_const4' in out:
        names = ['ctx', 'free', 'gbdt', 'phys']; idx = [i for i, x in enumerate(cal) if all(n in x[0] for n in names)]
        c = [cal[i] for i in idx]; th = fit_gate(c, names, False)
        prior = lambda s_: np.clip(D[s_]['X'][:, FI['poa_global']]/1000*(1 - 0.004*(D[s_]['X'][:, FI['temp_cell']] - 25)), 0, 1)
        base_c = [(sum(gate_w(th, nu, names)[i]*ex[n] for i, n in enumerate(names)), prior(plants[k]), nu, yy) for k, (ex, nu, yy) in zip(idx, c)]
        def L(ab):
            return np.mean([np.mean(((1 - np.clip(ab[0] + ab[1]*nu, 0, 1))*b + np.clip(ab[0] + ab[1]*nu, 0, 1)*pr - yy)**2) for b, pr, nu, yy in base_c])
        ab = minimize(L, np.zeros(2), method='Nelder-Mead', options=dict(maxiter=2000, xatol=1e-5, fatol=1e-10)).x
        lam = float(np.clip(ab[0] + ab[1]*nu_t, 0, 1))
        p = (1 - lam)*out['gate_const4']['pred'] + lam*prior(S)
        pc = [(yy, (1 - np.clip(ab[0] + ab[1]*nu, 0, 1))*b + np.clip(ab[0] + ab[1]*nu, 0, 1)*pr) for b, pr, nu, yy in base_c]
        cf = conformal_fit(pc)
        out['phoebus_n'] = dict(metrics=metrics(y, p), lam=lam, ab=ab.tolist(), nu=nu_t, conformal=conformal_eval(y, p, cf), cf=cf, pred=p)
    return out

VARIANTS = {'gate_nu3': (['ctx', 'free', 'phys'], True), 'gate_const3': (['ctx', 'free', 'phys'], False),
            'gate_const4': (['ctx', 'free', 'gbdt', 'phys'], False), 'gate_nu4': (['ctx', 'free', 'gbdt', 'phys'], True),
            'gate_const3g': (['ctx', 'free', 'gbdt'], False), 'mean_cfg': (['ctx', 'free', 'gbdt'], None),
            'gate_nu2cf': (['ctx', 'free'], True), 'gate_nu2fp': (['free', 'phys'], True), 'gate_nu2cp': (['ctx', 'phys'], True)}

# ───────────────────────────────────────── uncertainty: OOB plant-level conformal calibration
def conformal_fit(cal_preds, alpha=0.1):
    """cal_preds: list of (y_j, p_j) for OOB plants. Scale model s(p) = a + b*p fitted on |residuals|;
    returns q_pooled (classic split-conformal over all OOB hours, plants weighted equally) and q_plant
    (the ceil((n+1)(1-alpha))-th smallest per-plant (1-alpha)-quantile -> per-plant coverage guarantee
    under plant exchangeability)."""
    Y = np.concatenate([y for y, p in cal_preds]); P = np.concatenate([p for y, p in cal_preds])
    A = np.column_stack([np.ones_like(P), P]); coef, *_ = np.linalg.lstsq(A, np.abs(Y - P), rcond=None)
    coef = np.maximum(coef, [0.005, 0.0])
    sc = lambda p: coef[0] + coef[1]*p
    per = [np.abs(y - p)/sc(p) for y, p in cal_preds]
    w = np.concatenate([np.full(len(r), 1.0/len(r)) for r in per]); r = np.concatenate(per)
    o = np.argsort(r); cw = np.cumsum(w[o])/w.sum()
    q_pool = float(r[o][np.searchsorted(cw, 1 - alpha)])
    qs = np.sort([np.quantile(x, 1 - alpha) for x in per]); n = len(qs)
    k = min(n - 1, int(np.ceil((n + 1)*(1 - alpha))) - 1)
    return dict(coef=coef.tolist(), q_pool=q_pool, q_plant=float(qs[k]))

def conformal_eval(y, p, cf):
    s = cf['coef'][0] + cf['coef'][1]*p; out = {}
    for name in ('q_pool', 'q_plant'):
        lo, hi = np.clip(p - cf[name]*s, 0, None), p + cf[name]*s
        out[name] = dict(coverage=float(np.mean((y >= lo) & (y <= hi))), width=float(np.mean(hi - lo)*100))
    return out

if __name__ == '__main__':
    tag = sys.argv[1]
    import os
    D = {s: load(s) for s in CORE + ([e for e in EXT if os.path.exists(f'{_R}/novel/results/{tag}/members_{e}.pkl')])}
    rows = []
    for f in sorted(glob.glob(f'{_R}/novel/results/{tag}/members_*.pkl')):
        pk = pickle.load(open(f, 'rb')); r = fuse_fold(pk, D, VARIANTS)
        json.dump({k: {kk: vv for kk, vv in v.items() if kk != 'pred'} for k, v in r.items()},
                  open(f.replace('members_', 'fused_').replace('.pkl', '.json'), 'w'), indent=1, default=float)
        np.savez_compressed(f.replace('members_', 'fusedpred_').replace('.pkl', '.npz'), **{k: v['pred'] for k, v in r.items()})
        print(pk['site'], ' '.join(f"{k}={v['metrics']['nRMSE']:.2f}" + (f"(w={np.round(v['w'],2).tolist()},nu={v['nu']:.2f})" if 'w' in v and k == 'gate_nu3' else '') for k, v in r.items()), flush=True)


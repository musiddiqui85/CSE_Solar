import os as _os; _R = _os.environ.get('LOSO_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
"""OOB-calibrated fusion for the zero-shot forecaster (separate gate per horizon) + comparison with baselines."""
import sys, json, glob, pickle, numpy as np, pandas as pd
sys.path.insert(0, f'{_R}/novel')
from zsnet import load, metrics, CORE
from fuse import experts, fit_gate, gate_w, conformal_fit, conformal_eval
from fcbase import pairs

VARIANTS = {'gate_const3': (['ctx', 'free', 'phys'], False), 'gate_nu3': (['ctx', 'free', 'phys'], True),
            'gate_const2': (['ctx', 'free'], False), 'mean_cf': (['ctx', 'free'], None),
            'gate_const4': (['ctx', 'free', 'gbdt', 'phys'], False), 'gate_const3g': (['ctx', 'free', 'gbdt'], False)}

def fuse_fold(pk, D):
    ms = pk['members']; S = pk['site']; y = pk['y']; hh = pk['h']
    ex_t, nu_t = experts(ms, [(m['kind'], m['p'], m['pp'], m['nu']) for m in ms])
    cal = []
    for j in sorted({o for m in ms for o in m['oob']}):
        w = [(m['kind'],) + tuple(m['oob_pred'][j]) for m in ms if j in m['oob']]
        ex, nu = experts(ms, w); tj, hj, jj = pairs(D[j]); cal.append((ex, nu, D[j]['y'][jj], hj))
    out = {}
    for name, (names, use_nu) in VARIANTS.items():
        c = [x for x in cal if all(n in x[0] for n in names)]
        masked = False
        if len(c) < 5:      # pre-specified fallback: use every OOB plant with >= 2 of the experts, masked renormalisation
            c = [x for x in cal if sum(n in x[0] for n in names) >= 2]; masked = True
        if not all(n in ex_t for n in names) or len(c) < 5: continue
        p = np.zeros_like(y); ws = []; pcal = []
        for h in range(3):
            ch = [({k: v[hj == h] for k, v in ex.items()}, nu, yy[hj == h]) for ex, nu, yy, hj in c]
            th = fit_gate(ch, names, use_nu) if use_nu is not None else np.zeros(2*(len(names) - 1))
            w = gate_w(th, nu_t, names); ws.append(w.tolist()); m = hh == h
            p[m] = sum(w[i]*ex_t[n][m] for i, n in enumerate(names))
            for ex, nu, yy in ch:
                wv = gate_w(th, nu, names); pres = [i for i, n in enumerate(names) if n in ex]
                pcal.append((yy, sum(wv[i]*ex[names[i]] for i in pres)/max(sum(wv[i] for i in pres), 1e-9)))
        cf = conformal_fit(pcal)
        out[name] = dict(metrics={h + 1: metrics(y[hh == h], p[hh == h]) for h in range(3)}, w=ws, pred=p, masked=masked,
                         conformal={h + 1: conformal_eval(y[hh == h], p[hh == h], cf) for h in range(3)})
    for n, v in ex_t.items(): out[f'expert_{n}'] = dict(metrics={h + 1: metrics(y[hh == h], v[hh == h]) for h in range(3)}, pred=v)
    return out

if __name__ == '__main__':
    tag = sys.argv[1]; bdir = sys.argv[2] if len(sys.argv) > 2 else 'fcbase'; D = {s: load(s) for s in CORE}; rows = []
    for f in sorted(glob.glob(f'{_R}/novel/results/{tag}/members_*.pkl')):
        pk = pickle.load(open(f, 'rb')); r = fuse_fold(pk, D); S = pk['site']
        json.dump({k: {kk: vv for kk, vv in v.items() if kk != 'pred'} for k, v in r.items()},
                  open(f.replace('members_', 'fused_').replace('.pkl', '.json'), 'w'), indent=1, default=float)
        np.savez_compressed(f.replace('members_', 'fusedpred_').replace('.pkl', '.npz'), y=pk['y'], h=pk['h'], **{k: v['pred'] for k, v in r.items()})
        for k, v in r.items():
            for h, mm in v['metrics'].items(): rows.append(dict(site=S, model=k, h=h, R2=mm['R2'], nRMSE=mm['nRMSE']))
        z = np.load(f'{_R}/novel/results/{bdir}/fc_{S}.npz')
        for k in ['persist_phys', 'persist_lgbm', 'direct_lgbm']:
            for h in range(3):
                m = z['h'] == h; mm = metrics(z['y'][m], z[k][m]); rows.append(dict(site=S, model=k, h=h + 1, R2=mm['R2'], nRMSE=mm['nRMSE']))
    t = pd.DataFrame(rows)
    print(t.groupby(['model', 'h'])[['R2', 'nRMSE']].mean().unstack('h').sort_values(('nRMSE', 1)).round(3).to_string())
    t.to_csv(f'{_R}/novel/results/{tag}/fused_long.csv', index=False)

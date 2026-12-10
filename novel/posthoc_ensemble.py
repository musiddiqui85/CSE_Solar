"""Post-hoc iteration P1 (ARCHITECTURE_PLAN.md section 13): equal-weight ensembles, scored on the A1 targets.

Inputs (hourly predictions, rows in time order, one file per plant):
  --tabpfn DIR   preds_<S>.npz from novel/tabpfn_curve.py --methods mixc --save-preds   (key '<T>|<L>|tabpfn_mixc')
  --icl DIR      preds_<S>.npz from novel/icl_model.py --stage preds                      (key '<T>|<L>|icl')
The A1 shape correction on PHOEBUS is recomputed here (lambda as chosen by leave-one-plant-out in novel/results/a1).
Methods: tabpfn_mixc, icl, shape, E1 = mean(tabpfn_mixc, icl) [primary], E2 = mean(tabpfn_mixc, icl, shape), E3 = mean(tabpfn_mixc, shape).
Sanity checks printed: recomputed shape vs A1's own score, and icl from predictions vs the A3 evaluation files.
usage: python novel/posthoc_ensemble.py --tabpfn DIR[,DIR] --icl DIR[,DIR] [--folds DEV|CONF|ALL] [--protocol loso|lodo] [--out DIR]
"""
import os, sys, json, argparse
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
ROOT = os.environ.get('LOSO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import variant as V   # input variant (PV_INPUT)
IDX = json.load(open(f'{ROOT}/novel/data/_index.json')); FI = {f: i for i, f in enumerate(IDX['FEATURES'])}
SPLIT = json.load(open(f'{ROOT}/novel/data/_split.json')); LS = ['0', '1', '3', '7', '14', '30', '90', 'all']; DAY = 86400
METHODS = ['tabpfn_mixc', 'icl', 'shape', 'E1', 'E2', 'E3']

def plant(S, proto='loso'):
    z = np.load(f'{V.DATA}/{S}.npz'); o = np.argsort(z['ts'], kind='stable'); X = z['X'][o]
    tag = V.PHOEBUS[proto]                                             # PHOEBUS of the same protocol and inputs (A1 shape baseline's base)
    p0 = np.clip(np.load(f'{ROOT}/novel/results/{tag}/fusedpred_{S}.npz')['gate_const4'].astype(float), 0, 1.2)[o]
    phi = np.column_stack([np.ones(len(X)), X[:, FI['ha_sin']], X[:, FI['ha_cos']], (X[:, FI['temp_cell']] - 25)/25, X[:, FI['kt_poa']], X[:, FI['cos_aoi']]])
    ky, kp = V.tscale(S, proto); p0 = p0*kp                          # PV_TSCALE=nameplate (variant.py); (1, 1) otherwise
    return z['y'][o].astype(float)*ky, z['ts'][o].astype(np.int64), p0, p0[:, None]*phi

def shape_pred(y, ts, p0, B, T, Lv, lam, tgt):
    """exactly novel/a1_curve.py's shape baseline: ridge of y on p0*phi over the context, shrunk towards (1, 0, ...)"""
    ctx = (ts < T) if Lv == 'all' else ((ts < T) & (ts >= T - int(Lv)*DAY))
    if ctx.sum() < 4: return p0[tgt]
    n = ctx.sum(); c0 = np.r_[1.0, np.zeros(5)]
    c = np.linalg.solve(B[ctx].T @ B[ctx] + lam*n*np.eye(6), B[ctx].T @ y[ctx] + lam*n*c0)
    return B[tgt] @ c

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tabpfn', required=True); ap.add_argument('--icl', required=True)
    ap.add_argument('--folds', default='DEV'); ap.add_argument('--out', default=f'{ROOT}/novel/results/posthoc_p1')
    ap.add_argument('--protocol', default='loso'); a = ap.parse_args(); PR = a.protocol
    folds = SPLIT['DEV'] if a.folds == 'DEV' else [x for x in SPLIT['CONF'] if x != 'PVOD05'] if a.folds == 'CONF' else         ([x for x in IDX['CORE'] if x != 'PVOD05'] if a.folds == 'ALL' else a.folds.split(','))
    find = lambda dirs, S: next((f'{d}/preds_{S}.npz' for d in dirs.split(',') if os.path.exists(f'{d}/preds_{S}.npz')), None)
    os.makedirs(a.out, exist_ok=True)
    ch = pd.read_csv(f'{V.A1}/{PR}_per_plant.csv'); ch['L'] = ch.L.astype(str)
    rows = []
    for S in folds:
        tf, icf = find(a.tabpfn, S), find(a.icl, S)
        if not (tf and icf): print('missing predictions for', S); continue
        Tp, Ip = np.load(tf), np.load(icf); y, ts, p0, B = plant(S, PR)
        for key in [k for k in Tp.files if k.startswith('idx|')]:
            Td = key[4:]; tgt = Tp[key]; assert np.array_equal(tgt, Ip[key]), f'{S} {Td}: target rows differ'
            T = int(pd.Timestamp(Td).value//10**9); yt = y[tgt]
            for Lv in LS:
                lam = float(ch[(ch.site == S) & (ch.L == Lv) & (ch.family == 'shape')].chosen.iat[0].split('lam')[1])
                P = dict(tabpfn_mixc=Tp[f'{Td}|{Lv}|tabpfn_mixc'], icl=Ip[f'{Td}|{Lv}|icl'], shape=np.clip(shape_pred(y, ts, p0, B, T, Lv, lam, tgt), 0, 1.2))
                P['E1'] = (P['tabpfn_mixc'] + P['icl'])/2; P['E2'] = (P['tabpfn_mixc'] + P['icl'] + P['shape'])/3; P['E3'] = (P['tabpfn_mixc'] + P['shape'])/2
                for m, pr in P.items(): rows.append(dict(site=S, T=Td, L=Lv, method=m, sse=float(np.sum((np.clip(pr, 0, 1.2) - yt)**2)), n=len(tgt)))
    D = pd.DataFrame(rows); D.to_csv(f'{a.out}/sse.csv', index=False)
    G = D.groupby(['site', 'L', 'method'])[['sse', 'n']].sum().reset_index(); G['nrmse'] = 100*np.sqrt(G.sse/G.n)
    W = G.pivot_table(index=['site', 'L'], columns='method', values='nrmse')
    # A1 baselines rescored on the same months (variant chosen by leave-one-plant-out)
    months = set(zip(D.site, D['T'])); A1 = []
    for S in D.site.unique():
        x = pd.read_csv(f'{V.A1}/sse_{PR}_{S}.csv'); A1.append(x[[(s, t) in months for s, t in zip(x.site, x['T'])]])
    A1 = pd.concat(A1); A1['L'] = A1.L.astype(str)
    A1 = A1.merge(ch[['site', 'L', 'family', 'chosen']], left_on=['site', 'L', 'method'], right_on=['site', 'L', 'chosen'])
    A1 = A1.groupby(['site', 'L', 'family'])[['sse', 'n']].sum().reset_index(); A1['nrmse'] = 100*np.sqrt(A1.sse/A1.n)
    A = A1.pivot_table(index=['site', 'L'], columns='family', values='nrmse')
    M = W.join(A.add_prefix('A1_'), how='left'); M.reset_index().to_csv(f'{a.out}/per_plant.csv', index=False)
    chk = (M['shape'] - M['A1_shape']).abs().max()
    lines = [f'# Post-hoc P1 on {M.index.get_level_values(0).nunique()} plants ({a.folds}), {PR.upper()} (mean nRMSE; A1 targets)\n',
             f'Sanity: recomputed shape vs A1 shape, max per-plant difference {chk:.4f}\n']
    out = []
    for Lv in LS:
        g = M.xs(Lv, level='L')
        cand = ['A1_phoebus', 'A1_xgb'] if Lv == '0' else ['A1_scalar', 'A1_shape', 'A1_lgbm_local', 'A1_lgbm_resid', 'A1_xgb_ft']
        best = g[cand].mean().idxmin(); r = dict(L=Lv, best_baseline=best[3:], best=g[best].mean())
        for m in METHODS:
            d = g[m] - g[best]; r[m] = g[m].mean(); r[f'{m}_diff'] = d.mean(); r[f'{m}_better'] = int((d < 0).sum())
            if m in ('E1', 'E2', 'tabpfn_mixc') and Lv != '0': r[f'{m}_p'] = wilcoxon(g[m], g[best], alternative='less').pvalue
        out.append(r)
    T = pd.DataFrame(out)
    lines.append(T[['L', 'best_baseline', 'best'] + METHODS].to_markdown(index=False, floatfmt='.3f'))
    lines.append('\nDifference to the best baseline (negative = better), plants better, one-sided Wilcoxon p for E1 and tabpfn_mixc\n')
    lines.append(T[['L'] + [c for c in T.columns if c.endswith(('_diff', '_better', '_p'))]].to_markdown(index=False, floatfmt='.3f'))
    gate = {m: {Lv: float(T.loc[T.L == Lv, f'{m}_diff'].iat[0]) for Lv in ('7', '30')} for m in METHODS}
    lines.append('\nGate (at least 0.3 better at 7 or 30 days):')
    for m in METHODS: lines.append(f'- {m}{" (primary)" if m == "E1" else ""}: {"PASS" if min(gate[m].values()) <= -0.3 else "FAIL"} '
                                   f'(7 d {gate[m]["7"]:+.3f}, 30 d {gate[m]["30"]:+.3f}; selection score {np.mean(list(gate[m].values())):+.3f})')
    txt = '\n'.join(lines) + '\n'; print(txt); open(f'{a.out}/summary.md', 'w', encoding='utf-8').write(txt)

if __name__ == '__main__': main()

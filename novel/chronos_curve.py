"""Chronos-2 as a zero-shot foundation-model baseline on the A1 learning curve (ARCHITECTURE_PLAN.md section 20 B).

For each A1 cut-off T and history length L: hourly grid over the 2,048 hours before T (trimmed at the plant's first hour).
Target = real power in [T - L, T), the fold's zero-shot PHOEBUS prediction p0 before T - L (synthetic history, as in
Longarini et al. 2026), NaN where the hour is absent from the data. Covariates (past and known future): poa_global, temp_cell,
kt_poa, cos_zen, p0; 0 where absent. Horizon: the whole target month. Median forecast, clipped to [0, 1.2], scored on the A1
target hours (identical cut-offs and the same 48-hour minimum as novel/a1_curve.py).
Runs in a separate environment (chronos-forecasting 3.0.0):  D:/cenv/Scripts/python novel/chronos_curve.py --variant sensor_loso
  on a GPU (Colab):  --device cuda --out-root <folder>   (writes <folder>/<variant>/sse_<site>.csv)
  --format gapfree: present rows only, as one gap-free sequence (section 21.3; default out-root novel/results/chronos_gapfree)
variants: sensor_loso (p0 repro_loso), sensor_lodo (repro_lodo3), ifs_loso (IFS inputs, wx_ifs_loso)
output: novel/results/chronos/<variant>/sse_<site>.csv (site, T, L, method, sse, n); --summary writes per_plant.csv and summary.md
"""
import os, sys, json, time, argparse
import numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); R = f'{ROOT}/novel/results'
IDX = json.load(open(f'{ROOT}/novel/data/_index.json')); CORE = IDX['CORE']; FI = {f: i for i, f in enumerate(IDX['FEATURES'])}
LS = [0, 1, 3, 7, 14, 30, 90, 'all']; CTX = 2048
COVS = ['poa_global', 'temp_cell', 'kt_poa', 'cos_zen']
VARIANTS = {'sensor_loso': ('novel/data', 'repro_loso'), 'sensor_lodo': ('novel/data', 'repro_lodo3'),
            'ifs_loso': ('novel/data_wx/ifs', 'wx_ifs_loso'),
            'sensor_loso_solfix': ('novel/data_fix', 'solete_fix_loso')}      # SOLETE clock correction (ARCHITECTURE_PLAN.md 22)

def plant(pipe, s, var, out):
    ddir, tag = VARIANTS[var]
    z = np.load(f'{ROOT}/{ddir}/{s}.npz'); y = z['y'].astype(float); X = z['X'].astype(float)
    t = pd.to_datetime(z['ts'], unit='s'); h = t.floor('h')
    p0 = np.clip(np.load(f'{R}/{tag}/fusedpred_{s}.npz')['gate_const4'].astype(float), 0, 1.2)
    pos = pd.Series(np.arange(len(t)), index=h)
    start = t.min(); rows = []
    cut = [T for T in pd.date_range(start.normalize() + pd.offsets.MonthBegin(1), t.max(), freq='MS') if (T - start).days >= 90]
    for T in cut:
        T1 = T + pd.offsets.MonthBegin(1); tgt = (t >= T) & (t < T1)
        if tgt.sum() < 48: continue
        g0 = max(T - pd.Timedelta(hours=CTX), h.min())
        past = pd.date_range(g0, T - pd.Timedelta(hours=1), freq='h'); fut = pd.date_range(T, T1 - pd.Timedelta(hours=1), freq='h')
        ip = pos.reindex(past).values; iff = pos.reindex(fut).values          # row index in the data or NaN
        okp, okf = ~np.isnan(ip), ~np.isnan(iff); ip_, if_ = ip[okp].astype(int), iff[okf].astype(int)
        def cov(idx_ok, idx, n, col):
            v = np.zeros(n); v[idx_ok] = X[idx, FI[col]] if col != 'p0' else p0[idx]; return v
        pc = {c: cov(okp, ip_, len(past), c) for c in COVS + ['p0']}
        fc = {c: cov(okf, if_, len(fut), c) for c in COVS + ['p0']}
        inputs = []
        for Lv in LS:
            yt = np.full(len(past), np.nan)
            real = np.zeros(len(past), bool) if Lv == 0 else (past >= (T - pd.Timedelta(days=Lv)) if Lv != 'all' else np.ones(len(past), bool))
            yt[okp] = np.where(real[okp], y[ip_], p0[ip_])
            inputs.append({'target': yt, 'past_covariates': pc, 'future_covariates': fc})
        _, med = pipe.predict_quantiles(inputs, prediction_length=len(fut), quantile_levels=[0.5], batch_size=256)
        yt_obs = y[if_]
        for Lv, m in zip(LS, med):
            pr = np.clip(m[0, :].numpy()[okf], 0, 1.2)
            rows.append(dict(site=s, T=str(T.date()), L=str(Lv), method='chronos2', sse=float(np.sum((pr - yt_obs)**2)), n=int(okf.sum())))
        assert okf.sum() == tgt.sum(), (s, T, okf.sum(), tgt.sum())
    tmp = f'{out}/sse_{s}.csv.tmp'; pd.DataFrame(rows).to_csv(tmp, index=False); os.replace(tmp, f'{out}/sse_{s}.csv')
    return len(rows)//len(LS)

def plant_gapfree(pipe, s, var, out):
    """ARCHITECTURE_PLAN.md 21.3: present rows only, as one gap-free sequence (no hourly grid, no NaN)."""
    ddir, tag = VARIANTS[var]
    z = np.load(f'{ROOT}/{ddir}/{s}.npz'); y = z['y'].astype(float); X = z['X'].astype(float)
    t = pd.to_datetime(z['ts'], unit='s')
    p0 = np.clip(np.load(f'{R}/{tag}/fusedpred_{s}.npz')['gate_const4'].astype(float), 0, 1.2)
    def cov(idx): return {c: (X[idx, FI[c]] if c != 'p0' else p0[idx]) for c in COVS + ['p0']}
    start = t.min(); rows = []
    cut = [T for T in pd.date_range(start.normalize() + pd.offsets.MonthBegin(1), t.max(), freq='MS') if (T - start).days >= 90]
    for T in cut:
        fut = np.where((t >= T) & (t < T + pd.offsets.MonthBegin(1)))[0]
        if len(fut) < 48: continue
        past = np.where(t < T)[0][-CTX:]; pc, fc = cov(past), cov(fut); inputs = []
        for Lv in LS:
            real = np.zeros(len(past), bool) if Lv == 0 else (t[past] >= T - pd.Timedelta(days=Lv) if Lv != 'all' else np.ones(len(past), bool))
            inputs.append({'target': np.where(real, y[past], p0[past]), 'past_covariates': pc, 'future_covariates': fc})
        _, med = pipe.predict_quantiles(inputs, prediction_length=len(fut), quantile_levels=[0.5], batch_size=256)
        for Lv, m in zip(LS, med):
            pr = np.clip(m[0, :].numpy(), 0, 1.2)
            rows.append(dict(site=s, T=str(T.date()), L=str(Lv), method='chronos2_gapfree', sse=float(np.sum((pr - y[fut])**2)), n=len(fut)))
    tmp = f'{out}/sse_{s}.csv.tmp'; pd.DataFrame(rows).to_csv(tmp, index=False); os.replace(tmp, f'{out}/sse_{s}.csv')
    return len(rows)//len(LS)

def summary(var, root=f'{R}/chronos'):
    from scipy.stats import wilcoxon
    out = f'{root}/{var}'
    D = pd.concat([pd.read_csv(f'{out}/sse_{s}.csv') for s in CORE if os.path.exists(f'{out}/sse_{s}.csv') and os.path.getsize(f'{out}/sse_{s}.csv') > 10])
    D['L'] = D.L.astype(str)
    ref = pd.read_csv(f'{R}/skill_ref/ref_{var}.csv')
    assert len(D) == 8*len(ref), f'{var}: {len(D)} rows, expected {8*len(ref)}'
    P = D.groupby(['site', 'L']).agg(sse=('sse', 'sum'), n=('n', 'sum')).reset_index(); P['chronos2'] = 100*np.sqrt(P.sse/P.n)
    tag = {'sensor_loso': 'robust_loso_seed0', 'sensor_lodo': 'robust_lodo', 'ifs_loso': 'e2_ifs'}[var]
    M = pd.read_csv(f'{R}/{tag}/per_plant.csv'); M['L'] = M.L.astype(str)
    M = M.merge(P[['site', 'L', 'chronos2']], on=['site', 'L'], how='left'); assert M.chronos2.notna().all()
    M.to_csv(f'{out}/per_plant.csv', index=False)
    BASE = ['A1_scalar', 'A1_shape', 'A1_lgbm_local', 'A1_lgbm_resid', 'A1_xgb_ft']
    rows = []
    for Lv in [str(x) for x in LS]:
        g = M[M.L == Lv]; b = g[BASE].mean().idxmin() if Lv != '0' else g[['A1_phoebus', 'A1_xgb']].mean().idxmin()
        r = dict(L=Lv, chronos2=g.chronos2.mean(), best_baseline=b[3:], best=g[b].mean(), E2=g.E2.mean(),
                 E2_minus_chronos=(g.E2 - g.chronos2).mean(), E2_better_than_chronos=int((g.E2 < g.chronos2).sum()))
        r['p_E2_vs_chronos'] = wilcoxon(g.E2, g.chronos2, alternative='less').pvalue
        bb = g[[b, 'chronos2']].mean().idxmin(); r['best_incl_chronos'] = bb.replace('A1_', '')
        r['E2_minus_best_incl'] = (g.E2 - g[bb]).mean()
        rows.append(r)
    S = pd.DataFrame(rows)
    for k in ('7', '30'): pass
    p = S.set_index('L').loc[['7', '30'], 'p_E2_vs_chronos'].values; o = np.argsort(p); holm = np.empty(2)
    holm[o[0]] = min(1, 2*p[o[0]]); holm[o[1]] = max(holm[o[0]], min(1, p[o[1]]))
    S['p_holm_7_30'] = np.nan; S.loc[S.L == '7', 'p_holm_7_30'] = holm[0]; S.loc[S.L == '30', 'p_holm_7_30'] = holm[1]
    txt = f'# Chronos-2 baseline, {var} ({M.site.nunique()} plants; mean nRMSE %, A1 target hours)\n\n' + S.to_markdown(index=False, floatfmt='.4g') + '\n'
    open(f'{out}/summary.md', 'w', encoding='utf-8').write(txt); print(txt)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--variant', default='sensor_loso'); ap.add_argument('--sites', default=None)
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--device', default='cpu'); ap.add_argument('--out-root', default=None)
    ap.add_argument('--format', default='grid', choices=['grid', 'gapfree']); a = ap.parse_args()
    if a.out_root is None: a.out_root = f'{R}/chronos' if a.format == 'grid' else f'{R}/chronos_gapfree'
    if a.summary: summary(a.variant, a.out_root); sys.exit()
    import torch; from chronos import Chronos2Pipeline
    torch.manual_seed(0)
    out = f'{a.out_root}/{a.variant}'; os.makedirs(out, exist_ok=True)
    pipe = Chronos2Pipeline.from_pretrained('amazon/chronos-2', device_map=a.device)
    sites = a.sites.split(',') if a.sites else CORE
    for s in sites:
        if os.path.exists(f'{out}/sse_{s}.csv'): continue
        t0 = time.time(); n = (plant if a.format == 'grid' else plant_gapfree)(pipe, s, a.variant, out); print(f'{a.variant} {s}: {n} months, {time.time() - t0:.0f} s', flush=True)
    print('done', a.variant)

"""RMSE skill against the untrained physical model (ARCHITECTURE_PLAN.md section 20 A).

Reference: P/P_rated = POA/1000 * (1 - 0.004 (T_cell - 25)), clipped to [0, 1] (code/loso32.py `physical`), scored on exactly
the A1 target hours (same cut-offs as novel/a1_curve.py). Check: the same loop rescoring the fold's PHOEBUS prediction must
reproduce the A1 'phoebus' SSE.
Per plant: skill = 1 - nRMSE_method / nRMSE_ref (nRMSE pooled over the plant's target months, as in per_plant.csv).
usage: python novel/skill_ref.py      -> novel/results/skill_ref/ref_<variant>.csv, paper/tables/skill.{md,csv}
"""
import os, re, json
import numpy as np, pandas as pd
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); R = f'{ROOT}/novel/results'
OUT = f'{R}/skill_ref'; TAB = f'{ROOT}/paper/tables'; os.makedirs(OUT, exist_ok=True); os.makedirs(TAB, exist_ok=True)
FEAT = json.load(open(f'{ROOT}/novel/data/_index.json'))['FEATURES']; FI = {f: i for i, f in enumerate(FEAT)}
CORE = json.load(open(f'{ROOT}/novel/data/_index.json'))['CORE']
LS = ['0', '1', '3', '7', '14', '30', '90', 'all']
# variant: (data dir, PHOEBUS tag for the check, A1 sse file, per-plant scores)
VARIANTS = {'sensor_loso': ('novel/data', 'repro_loso', 'a1/loso_sse.csv', 'robust_loso_seed0'),
            'sensor_lodo': ('novel/data', 'repro_lodo3', 'a1/lodo_sse.csv', 'robust_lodo'),
            'ifs_loso': ('novel/data_wx/ifs', 'wx_ifs_loso', 'a1_ifs/loso_sse.csv', 'e2_ifs')}
METHODS = ['A1_phoebus', 'A1_xgb', 'A1_scalar', 'A1_shape', 'A1_lgbm_local', 'A1_lgbm_resid', 'A1_xgb_ft', 'chronos2', 'tabpfn_mixc', 'icl', 'E1', 'E2']

def physical(X): return np.clip(X[:, FI['poa_global']]/1000.0*(1 - 0.004*(X[:, FI['temp_cell']] - 25.0)), 0, 1)

def reference(var):
    ddir, tag, a1f, _ = VARIANTS[var]; rows = []
    A1 = pd.read_csv(f'{R}/{a1f}'); A1 = A1[(A1.method == 'phoebus') & (A1.L.astype(str) == '0')].set_index(['site', 'T'])
    for s in CORE:
        z = np.load(f'{ROOT}/{ddir}/{s}.npz'); y = z['y'].astype(float); X = z['X']; t = pd.to_datetime(z['ts'], unit='s')
        p0 = np.clip(np.load(f'{R}/{tag}/fusedpred_{s}.npz')['gate_const4'].astype(float), 0, 1.2); ph = physical(X)
        start = t.min()
        cut = [T for T in pd.date_range(start.normalize() + pd.offsets.MonthBegin(1), t.max(), freq='MS') if (T - start).days >= 90]
        for T in cut:
            tgt = (t >= T) & (t < T + pd.offsets.MonthBegin(1))
            if tgt.sum() < 48: continue
            rows.append(dict(site=s, T=str(T.date()), n=int(tgt.sum()), sse_ref=float(np.sum((ph[tgt] - y[tgt])**2)),
                             sse_p0=float(np.sum((np.clip(p0[tgt], 0, 1.2) - y[tgt])**2))))
    D = pd.DataFrame(rows)
    chk = D.set_index(['site', 'T']).join(A1[['sse']], how='inner')
    err = (chk.sse_p0 - chk.sse).abs().max()
    assert len(chk) == len(D) == len(A1) and err < 1e-6, f'{var}: target hours differ from A1 ({len(chk)}/{len(D)}/{len(A1)}, {err})'
    D.to_csv(f'{OUT}/ref_{var}.csv', index=False)
    P = D.groupby('site').agg(sse=('sse_ref', 'sum'), n=('n', 'sum'))
    return 100*np.sqrt(P.sse/P.n)

def main():
    rows = []
    for var, (_, _, _, tag) in VARIANTS.items():
        ref = reference(var); M = pd.read_csv(f'{R}/{tag}/per_plant.csv'); M['L'] = M.L.astype(str)
        G = pd.read_csv(f'{R}/chronos_gapfree/{var}/per_plant.csv'); G['L'] = G.L.astype(str)      # Chronos-2, gap-free (section 21)
        M = M.merge(G[['site', 'L', 'chronos2']], on=['site', 'L'], how='left'); assert M.chronos2.notna().all(), var
        for Lv in LS:
            g = M[M.L == Lv].set_index('site'); rr = ref.reindex(g.index)
            assert rr.notna().all(), var
            r = dict(variant=var, L=Lv, plants=len(g), reference_nrmse=rr.mean())
            for m in METHODS:
                r[m.replace('A1_', '')] = float(np.mean(1 - g[m]/rr))
            r['E2_skill_of_mean'] = 1 - g.E2.mean()/rr.mean()
            r['E2_median_skill'] = float(np.median(1 - g.E2/rr))          # added after the declaration: SOLETE (reference 2.1 %) dominates the mean
            r['E2_plants_neg'] = int((g.E2 > rr).sum())
            rows.append(r)
    T = pd.DataFrame(rows)       # paper names: E2 = cold-start ensemble (CSE), E1 = CSE without the shape term
    T = T.rename(columns=lambda c: re.sub(r'^E1(?=_|$)', 'CSE_no_shape', re.sub(r'^E2(?=_|$)', 'CSE', c))); T.to_csv(f'{TAB}/skill.csv', index=False)
    txt = ('# RMSE skill against the untrained physical model (mean of per-plant skill; 1 = perfect, 0 = no better than the '
           'reference)\n\nReference: POA/1000 (1 - 0.004 (T_cell - 25)), scored on the A1 target hours. reference_nrmse: its mean '
           'nRMSE (% of capacity). CSE = cold-start ensemble (internally E2). CSE_skill_of_mean: 1 - mean nRMSE(CSE) / mean nRMSE(reference).\n')
    for var in VARIANTS:
        txt += f'\n## {var}\n\n' + T[T.variant == var].drop(columns='variant').to_markdown(index=False, floatfmt='.3f') + '\n'
    open(f'{TAB}/skill.md', 'w', encoding='utf-8').write(txt); print(txt)

if __name__ == '__main__': main()

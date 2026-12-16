"""Attribution and sensitivity controls (2026-12-11, CONTROLS_PLAN.md): analysis of the Colab outputs, local, CPU, a few minutes.

Every comparison uses the paper's gate statistics: per plant nRMSE at 7 and 30 days, difference to the reference, plants better,
one-sided Wilcoxon signed-rank test.  Families with several variants are chosen per plant by leaving the plant (LOSO) or its dataset
(LODO) out, as in novel/a1_curve.py.  Missing inputs -> that section is skipped with a note.
  C1(i)   equal-weight ensembles of the baselines (BL5 = scalar, shape, lgbm_local, lgbm_resid, xgb_ft; BL3 = shape, lgbm_resid,
          xgb_ft) against E2                                                 needs novel/results/a1_preds
  C1(ii)  LightGBM on exactly the TabPFN rows against TabPFN, and E2 with LightGBM in place of TabPFN
                                                                             needs novel/results/lgbm_ctrl_<protocol>
  C2      fine-tuned transfer MLP against E2; best baseline recomputed with it   needs novel/results/transfer_mlp
  C3      E2 with the causal-fleet TabPFN against E2; DKASC separately          needs novel/results/tabpfn_causal
  C4      E2 on the nameplate scale, LODO and IFS inputs, against the baselines on the same scale
                                                                             needs a3_np_lodo, tabpfn_np_lodo, a1_np (lodo), a3_ifs_np, tabpfn_ifs_np, a1_ifs_np
  C5      baselines and E2 with PHOEBUS seeds 1 and 2 as the zero-shot base    needs novel/results/a1_ph1, a1_ph2
  C1(iii) E3 and single components on confirmation, LODO and IFS inputs: existing outputs, always run
usage: python novel/review_controls.py            output: novel/results/review/summary.md (+ per-section CSV files)
"""
import os, sys, json, subprocess
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); R = f'{ROOT}/novel/results'
OUT = f'{R}/review'; os.makedirs(OUT, exist_ok=True)
IDX = json.load(open(f'{ROOT}/novel/data/_index.json')); SPLIT = json.load(open(f'{ROOT}/novel/data/_split.json'))
SITES = [s for s in IDX['CORE'] if s != 'PVOD05']
DS = {m['site']: m['dataset'].replace('-2013', '').replace('-2019', '') for m in json.load(open(f'{ROOT}/sites/_site_meta.json'))}
LS = ['0', '1', '3', '7', '14', '30', '90', 'all']; GATE = ['7', '30']
E2_DIRS = {'loso': (f'{R}/tabpfn_run2,{R}/tabpfn_conf', f'{R}/a3_run1,{R}/a3_conf', f'{R}/robust_loso_seed0'),
           'lodo': (f'{R}/tabpfn_lodo', f'{R}/a3_lodo', f'{R}/robust_lodo')}
FAM5 = ['scalar', 'shape', 'lgbm_local', 'lgbm_resid', 'xgb_ft']; FAM3 = ['shape', 'lgbm_resid', 'xgb_ft']
txt = ['# Review controls (novel/review_controls.py)\n', 'Gate points 7 and 30 days; "better" = lower nRMSE than the reference; '
       'p = one-sided Wilcoxon signed-rank test (method better).\n']
have = lambda *ds: all(os.path.isdir(f'{R}/{d}') and os.listdir(f'{R}/{d}') for d in ds)
fold = lambda s, proto: s if proto == 'loso' else DS[s]

def compare(W, a, b, label, sites=None):
    """W: per plant x L table with columns a and b (nRMSE).  Rows of the gate table."""
    rows = []
    for Lv in GATE:
        w = W[W.L == Lv]
        if sites is not None: w = w[w.site.isin(sites)]
        d = (w[a] - w[b]).values
        p = wilcoxon(d, alternative='less').pvalue if len(d) > 5 and np.any(d != 0) else np.nan
        rows.append(dict(comparison=label, L=Lv, plants=len(d), method=w[a].mean(), reference=w[b].mean(), diff=d.mean(),
                         rel=100*d.mean()/w[b].mean(), better=f'{int((d < 0).sum())}/{len(d)}', p=p))
    return pd.DataFrame(rows)

ALL = []                                                    # every gate row, for paper/build_manuscript.py (controls.csv)
def table(D, title):
    D = D.copy(); D.columns = [str(c) for c in D.columns]; ALL.append(D.assign(section=title.split(' ')[0]))
    txt.append(f'\n## {title}\n'); txt.append(D.to_markdown(index=False, floatfmt='.3f')); print(f'\n{title}\n', D.round(3).to_string(index=False))

def choose(Pv, proto):
    """Pv: rows (site, L, method, nrmse) of one family's variants -> per (site, L) the variant chosen leaving the fold out"""
    out = []
    for Lv, g in Pv.groupby('L'):
        piv = g.pivot_table(index='site', columns='method', values='nrmse'); sites = piv.index.values
        for i, s in enumerate(sites):
            keep = [fold(o, proto) != fold(s, proto) for o in sites]
            m = piv.columns[int(np.argmin(piv[keep].mean(0).values))]
            out.append(dict(site=s, L=Lv, method=m, nrmse=piv.loc[s, m]))
    return pd.DataFrame(out)

def nrmse_rows(D):
    D = D.copy(); D['L'] = D.L.astype(str); g = D.groupby(['site', 'L', 'method'])[['sse', 'n']].sum().reset_index()
    g['nrmse'] = 100*np.sqrt(g.sse/g.n); return g

def best_baseline(P):
    """per L the baseline family with the lowest mean (as posthoc_ensemble.py), per plant its nRMSE"""
    bl = [c for c in P.columns if c.startswith('A1_') and c not in ('A1_phoebus', 'A1_xgb')]
    P = P.copy(); P['best'] = np.nan
    for Lv in P.L.unique():
        m = P.L == Lv; f = P.loc[m, bl].mean().idxmin(); P.loc[m, 'best'] = P.loc[m, f]; P.loc[m, 'best_family'] = f[3:]
    return P

def posthoc(tab, icl, out, proto, folds='ALL', **env):
    e = dict(os.environ, **{k: str(v) for k, v in env.items()})
    r = subprocess.run([sys.executable, f'{ROOT}/novel/posthoc_ensemble.py', '--tabpfn', tab, '--icl', icl, '--folds', folds,
                        '--protocol', proto, '--out', out], env=e, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    P = pd.read_csv(f'{out}/per_plant.csv'); P['L'] = P.L.astype(str); return best_baseline(P)

E2 = {p: best_baseline(pd.read_csv(f'{d[2]}/per_plant.csv').assign(L=lambda x: x.L.astype(str))) for p, d in E2_DIRS.items()}

# ── C1(iii) from existing outputs
rows = []
for label, d in (('confirmation, LOSO, 19 plants', 'confirmation'), ('LODO, 29 plants', 'robust_lodo'), ('IFS inputs, LOSO, 29 plants', 'e2_ifs'),
                 ('LOSO, 29 plants', 'robust_loso_seed0')):
    P = best_baseline(pd.read_csv(f'{R}/{d}/per_plant.csv').assign(L=lambda x: x.L.astype(str)))
    for m in ('E2', 'E1', 'E3', 'tabpfn_mixc', 'icl', 'shape'):
        c = compare(P, m, 'best', f'{label}: {m}'); rows.append(c)
table(pd.concat(rows), 'C1(iii) Ensembles and single components against the best baseline (existing outputs)')

# ── C1(i) baseline ensembles
if have('a1_preds'):
    rows = []
    for proto in ('loso', 'lodo'):
        ch = pd.read_csv(f'{R}/a1/{proto}_per_plant.csv'); ch['L'] = ch.L.astype(str)
        ch = ch.set_index(['site', 'L', 'family']).chosen
        res = []
        for s in SITES:
            f = f'{R}/a1_preds/preds_{proto}_{s}.npz'
            if not os.path.exists(f) or (s, '0', 'shape') not in ch.index: continue
            Z = np.load(f); y = np.load(f'{ROOT}/novel/data/{s}.npz')['y'].astype(float)
            for k in [k for k in Z.files if k.startswith('idx|')]:
                Td = k[4:]; yt = y[Z[k]]
                for Lv in LS:
                    pr = {fam: Z[f'{Td}|{Lv}|{ch[(s, Lv, fam)]}'] for fam in FAM5}
                    for name, fams in (('BL5', FAM5), ('BL3', FAM3)):
                        res.append(dict(site=s, L=Lv, method=name, sse=float(np.sum((np.mean([pr[x] for x in fams], 0) - yt)**2)), n=len(yt)))
        if not res: txt.append(f'\n(C1(i) {proto}: no hourly baseline predictions here yet)\n'); continue
        B = nrmse_rows(pd.DataFrame(res)).pivot_table(index=['site', 'L'], columns='method', values='nrmse').reset_index()
        W = E2[proto].merge(B, on=['site', 'L'])
        for m in ('BL5', 'BL3'): rows.append(compare(W, 'E2', m, f'{proto.upper()}: E2 vs {m}'))
        for m in ('BL5', 'BL3'): rows.append(compare(W, m, 'best', f'{proto.upper()}: {m} vs best single baseline'))
    if rows: table(pd.concat(rows), 'C1(i) Equal-weight ensembles of the baselines')
else: txt.append('\n## C1(i): skipped, novel/results/a1_preds not here yet\n')

# ── C1(ii) LightGBM on the TabPFN rows
rows = []
for proto in ('loso', 'lodo'):
    d = f'lgbm_ctrl_{proto}'
    if not have(d): txt.append(f'\n## C1(ii) {proto}: skipped, novel/results/{d} not here yet\n'); continue
    G = nrmse_rows(pd.concat(pd.read_csv(f'{R}/{d}/tabpfn_{s}.csv') for s in SITES if os.path.exists(f'{R}/{d}/tabpfn_{s}.csv')))
    C = choose(G[G.method.str.startswith('lgbm_mixc')], proto)
    W = E2[proto].merge(C.rename(columns={'nrmse': 'lgbm_rows'})[['site', 'L', 'lgbm_rows']], on=['site', 'L'])
    rows.append(compare(W, 'tabpfn_mixc', 'lgbm_rows', f'{proto.upper()}: TabPFN vs LightGBM on the same rows'))
    # E2 with LightGBM in place of TabPFN: write the chosen variant under the TabPFN key and rerun the ensemble
    tmp = f'{OUT}/lgbm_as_tabpfn_{proto}'; os.makedirs(tmp, exist_ok=True); pick = C.set_index(['site', 'L']).method
    for s in C.site.unique():
        Z = np.load(f'{R}/{d}/preds_{s}.npz'); o = {k: Z[k] for k in Z.files if k.startswith('idx|')}
        for k in o.copy():
            for Lv in LS: o[f'{k[4:]}|{Lv}|tabpfn_mixc'] = Z[f'{k[4:]}|{Lv}|{pick[(s, Lv)]}']
        np.savez_compressed(f'{tmp}/preds_{s}.npz', **o)
    P = posthoc(tmp, E2_DIRS[proto][1], f'{OUT}/e2_lgbm_{proto}', proto)
    W = E2[proto].merge(P[['site', 'L', 'E2']].rename(columns={'E2': 'E2_lgbm'}), on=['site', 'L'])
    rows.append(compare(W, 'E2', 'E2_lgbm', f'{proto.upper()}: E2 vs E2 with LightGBM in place of TabPFN'))
    rows.append(compare(W, 'E2_lgbm', 'best', f'{proto.upper()}: E2 with LightGBM vs best baseline'))
if rows: table(pd.concat(rows), 'C1(ii) LightGBM on exactly the TabPFN rows')

# ── C2 transfer MLP
if have('transfer_mlp'):
    rows = []
    for proto in ('loso', 'lodo'):
        fs = [f'{R}/transfer_mlp/sse_{proto}_{s}.csv' for s in SITES if os.path.exists(f'{R}/transfer_mlp/sse_{proto}_{s}.csv')]
        if not fs: continue
        C = choose(nrmse_rows(pd.concat(pd.read_csv(f) for f in fs)), proto).rename(columns={'nrmse': 'mlp_ft'})
        W = E2[proto].merge(C[['site', 'L', 'mlp_ft']], on=['site', 'L'])
        W['best_with_mlp'] = W.best
        for Lv in W.L.unique():
            m = W.L == Lv
            if W.loc[m, 'mlp_ft'].mean() < W.loc[m, 'best'].mean(): W.loc[m, 'best_with_mlp'] = W.loc[m, 'mlp_ft']
        rows += [compare(W, 'E2', 'mlp_ft', f'{proto.upper()}: E2 vs transfer MLP'), compare(W, 'mlp_ft', 'best', f'{proto.upper()}: transfer MLP vs best baseline'),
                 compare(W, 'E2', 'best_with_mlp', f'{proto.upper()}: E2 vs best of baselines and transfer MLP')]
        W.to_csv(f'{OUT}/c2_{proto}.csv', index=False)
    if rows: table(pd.concat(rows), 'C2 Fine-tuned transfer MLP')
else: txt.append('\n## C2: skipped, novel/results/transfer_mlp not here yet\n')

# ── C3 causal fleet
if have('tabpfn_causal'):
    P = posthoc(f'{R}/tabpfn_causal', E2_DIRS['loso'][1], f'{OUT}/e2_causal', 'loso')
    W = E2['loso'].merge(P[['site', 'L', 'E2', 'tabpfn_mixc']].rename(columns={'E2': 'E2_causal', 'tabpfn_mixc': 'tabpfn_causal'}), on=['site', 'L'])
    dk = [s for s in SITES if DS[s] == 'DKASC']
    rows = [compare(W, 'E2_causal', 'E2', 'LOSO: E2 causal fleet vs E2'), compare(W, 'E2_causal', 'best', 'LOSO: E2 causal fleet vs best baseline'),
            compare(W, 'tabpfn_causal', 'tabpfn_mixc', 'LOSO: TabPFN causal vs TabPFN'),
            compare(W, 'E2_causal', 'best', 'DKASC only: E2 causal fleet vs best baseline', dk),
            compare(W, 'E2', 'best', 'DKASC only: E2 vs best baseline', dk),
            compare(W, 'E2_causal', 'best', 'without DKASC: E2 causal fleet vs best baseline', [s for s in SITES if s not in dk])]
    table(pd.concat(rows), 'C3 TabPFN with a causal fleet')
else: txt.append('\n## C3: skipped, novel/results/tabpfn_causal not here yet\n')

# ── C4 nameplate scale, LODO and IFS inputs
rows = []
if have('a3_np_lodo', 'tabpfn_np_lodo') and os.path.exists(f'{R}/a1_np/lodo_per_plant.csv'):
    np_ = [s for s in SITES if os.path.exists(f'{R}/tabpfn_np_lodo/preds_{s}.npz')]
    P = posthoc(f'{R}/tabpfn_np_lodo', f'{R}/a3_np_lodo', f'{OUT}/e2_np_lodo', 'lodo', ','.join(np_), PV_TSCALE='nameplate')
    rows.append(compare(P, 'E2', 'best', f'LODO, nameplate scale ({len(np_)} plants): E2 vs best baseline'))
    rows.append(compare(E2['lodo'], 'E2', 'best', f'LODO, capacity scale, same {len(np_)} plants: E2 vs best baseline', np_))
if have('a3_ifs_np', 'tabpfn_ifs_np', 'a1_ifs_np'):
    np_ = [s for s in SITES if os.path.exists(f'{R}/tabpfn_ifs_np/preds_{s}.npz')]
    P = posthoc(f'{R}/tabpfn_ifs_np', f'{R}/a3_ifs_np', f'{OUT}/e2_ifs_np', 'loso', ','.join(np_), PV_TSCALE='nameplate', PV_INPUT='ifs')
    rows.append(compare(P, 'E2', 'best', f'IFS inputs, nameplate scale ({len(np_)} plants): E2 vs best baseline'))
    Pi = best_baseline(pd.read_csv(f'{R}/e2_ifs/per_plant.csv').assign(L=lambda x: x.L.astype(str)))
    rows.append(compare(Pi, 'E2', 'best', f'IFS inputs, capacity scale, same {len(np_)} plants: E2 vs best baseline', np_))
if rows: table(pd.concat(rows), 'C4 Nameplate scale under LODO and with IFS inputs')
else: txt.append('\n## C4: skipped, nameplate outputs not all here yet\n')

# ── C5 PHOEBUS seeds
rows = []
for seed in ('1', '2'):
    if not have(f'a1_ph{seed}'): txt.append(f'\n## C5 seed {seed}: skipped, novel/results/a1_ph{seed} not here yet\n'); continue
    for proto in ('loso', 'lodo'):
        P = posthoc(E2_DIRS[proto][0], E2_DIRS[proto][1], f'{OUT}/e2_ph{seed}_{proto}', proto, PV_PHOEBUS_SEED=seed)
        rows.append(compare(P, 'E2', 'best', f'{proto.upper()}, PHOEBUS seed {seed}: E2 vs best baseline'))
        rows.append(compare(P.merge(E2[proto][['site', 'L', 'E2']].rename(columns={'E2': 'E2_seed0'}), on=['site', 'L']), 'E2', 'E2_seed0',
                            f'{proto.upper()}, PHOEBUS seed {seed}: E2 vs E2 with seed 0'))
if rows: table(pd.concat(rows), 'C5 PHOEBUS seeds 1 and 2 as the zero-shot base')

open(f'{OUT}/summary.md', 'w', encoding='utf-8').write('\n'.join(txt) + '\n'); print(f'\nwritten {OUT}/summary.md')
pd.concat(ALL).to_csv(f'{OUT}/controls.csv', index=False); print(f'written {OUT}/controls.csv')

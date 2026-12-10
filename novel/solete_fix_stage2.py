"""SOLETE clock correction, stage 2 assembly (ARCHITECTURE_PLAN.md section 22.2-22.3): sensor inputs, LOSO, seed 0.

Inputs
  novel/results/solfix_gpu/{icl,tabpfn}_sol_{orig,fix}/preds_SOLETE.npz   Colab run (colab/PV_solfix.ipynb)
  novel/results/a1_{solorig,solfix}, solete_{orig,fix}_loso               local runs (A1 baselines, PHOEBUS)
  novel/results/chronos_gapfree_solfix/sensor_loso_solfix/sse_SOLETE.csv   Chronos-2 on the corrected arrays
  novel/results/robust_loso_seed0, chronos_gapfree/sensor_loso             the 29-plant table as published (original arrays)
Steps
  1. CSE (E2) and its parts at SOLETE from the control (original arrays) and the corrected run; the control must reproduce
     robust_loso_seed0's SOLETE row.
  2. The 29-plant table with SOLETE replaced.  Variants chosen by leave-one-plant-out (A1 w / lambda / k) are taken from
     a1_solfix, so the 3 other plant-rows whose choice changes are updated too; SG4's shape lambda at 7 days enters SG4's CSE,
     which is recomputed there from the original predictions.
  3. Declared tests, original against corrected: CSE against the best baseline at every L (Wilcoxon, one-sided), CSE against
     Chronos-2.
  4. Plant-level conformal 90 % intervals for CSE, original against corrected (SOLETE is a calibration plant for every other one).
usage: python novel/solete_fix_stage2.py
output: novel/results/solete_fix_stage2/{per_plant_orig.csv, per_plant_fix.csv, tests.csv, intervals.csv, summary.md}
"""
import os, sys
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import variant as V
V0 = (V.DATA, dict(V.PHOEBUS))                                      # default inputs, restored after each SOLETE variant
from posthoc_ensemble import ROOT, LS, plant, shape_pred
import e2_intervals as EI
from fuse import conformal_fit, conformal_eval
R = f'{ROOT}/novel/results'; G = f'{R}/solfix_gpu'; OUT = f'{R}/solete_fix_stage2'; os.makedirs(OUT, exist_ok=True)
S0 = 'SOLETE'; BASE = ['A1_scalar', 'A1_shape', 'A1_lgbm_local', 'A1_lgbm_resid', 'A1_xgb_ft']; ZS = ['A1_phoebus', 'A1_xgb']
VAR = {'orig': (f'{ROOT}/novel/data', 'solete_orig_loso', 'a1_solorig'), 'fix': (f'{ROOT}/novel/data_fix', 'solete_fix_loso', 'a1_solfix')}
FAM = {'A1_scalar': 'scalar', 'A1_shape': 'shape', 'A1_lgbm_local': 'lgbm_local', 'A1_lgbm_resid': 'lgbm_resid', 'A1_xgb_ft': 'xgb_ft',
       'A1_phoebus': 'phoebus', 'A1_xgb': 'xgb'}

def choices(a1):
    ch = pd.read_csv(f'{R}/{a1}/loso_per_plant.csv'); ch['L'] = ch.L.astype(str); return ch

def ensemble(S, tfile, ifile, data, ptag, ch):
    """posthoc_ensemble.py's P1 methods for one plant: per-L nRMSE and the hourly arrays (y, E2, months)"""
    V.DATA, V.PHOEBUS = data, {'loso': ptag}
    Tp, Ip = np.load(tfile), np.load(ifile); y, ts, p0, B = plant(S, 'loso')
    sse, hour = {}, {}
    for key in [k for k in Tp.files if k.startswith('idx|')]:
        Td = key[4:]; tgt = Tp[key]; assert np.array_equal(tgt, Ip[key]); T = int(pd.Timestamp(Td).value//10**9); yt = y[tgt]
        for Lv in LS:
            lam = float(ch[(ch.site == S) & (ch.L == Lv) & (ch.family == 'shape')].chosen.iat[0].split('lam')[1])
            P = dict(tabpfn_mixc=Tp[f'{Td}|{Lv}|tabpfn_mixc'], icl=Ip[f'{Td}|{Lv}|icl'], shape=np.clip(shape_pred(y, ts, p0, B, T, Lv, lam, tgt), 0, 1.2))
            P['E1'] = (P['tabpfn_mixc'] + P['icl'])/2; P['E2'] = (P['tabpfn_mixc'] + P['icl'] + P['shape'])/3; P['E3'] = (P['tabpfn_mixc'] + P['shape'])/2
            for m, pr in P.items():
                s = sse.setdefault((Lv, m), [0.0, 0]); s[0] += float(np.sum((np.clip(pr, 0, 1.2) - yt)**2)); s[1] += len(tgt)
            h = hour.setdefault(Lv, dict(y=[], E2=[])); h['y'].append(yt); h['E2'].append(np.clip(P['E2'], 0, 1.2))
    W = pd.DataFrame([dict(site=S, L=Lv, method=m, nrmse=100*np.sqrt(s/n)) for (Lv, m), (s, n) in sse.items()])
    W = W.pivot_table(index=['site', 'L'], columns='method', values='nrmse').reset_index()
    V.DATA, V.PHOEBUS = V0[0], dict(V0[1])
    return W, {Lv: {k: np.concatenate(v) for k, v in h.items()} for Lv, h in hour.items()}

def chronos(f):
    s = pd.read_csv(f); g = s.groupby('L')[['sse', 'n']].sum(); return {str(k): 100*np.sqrt(v.sse/v.n) for k, v in g.iterrows()}

def tests(M, tag):
    rows = []
    for Lv in LS:
        g = M[M.L == Lv]; b = g[ZS if Lv == '0' else BASE].mean().idxmin(); d = g.E2 - g[b]; dc = g.E2 - g.chronos2
        rows.append(dict(table=tag, L=Lv, plants=len(g), best_baseline=b[3:], best=g[b].mean(), CSE=g.E2.mean(), chronos2=g.chronos2.mean(),
                         CSE_minus_best=d.mean(), better=int((d < 0).sum()), p=wilcoxon(g.E2, g[b], alternative='less').pvalue if Lv != '0' else np.nan,
                         CSE_minus_chronos2=dc.mean(), better_than_chronos2=int((dc < 0).sum()),
                         p_chronos2=wilcoxon(g.E2, g.chronos2, alternative='less').pvalue))
    return pd.DataFrame(rows)

def intervals(H, tag):
    folds = sorted({s for s, _ in H}); rows = []
    for Lv in LS:
        for S in folds:
            cf = conformal_fit([(H[(s, Lv)]['y'], H[(s, Lv)]['E2']) for s in folds if s != S])
            ev = conformal_eval(H[(S, Lv)]['y'], H[(S, Lv)]['E2'], cf)['q_plant']
            rows.append(dict(table=tag, L=Lv, site=S, coverage=ev['coverage'], width=ev['width']))
    return pd.DataFrame(rows)

def main():
    lines = ['# SOLETE clock correction, stage 2: sensor inputs, LOSO, seed 0 (ARCHITECTURE_PLAN.md 22.3)\n']
    # 1. SOLETE: control and corrected
    W = {}; HS = {}
    for v, tag in (('orig', 'sol_orig'), ('fix', 'sol_fix')):
        data, ptag, a1 = VAR[v]
        W[v], HS[v] = ensemble(S0, f'{G}/tabpfn_{tag}/preds_{S0}.npz', f'{G}/icl_{tag}/preds_{S0}.npz', data, ptag, choices(a1))
    pub = pd.read_csv(f'{R}/robust_loso_seed0/per_plant.csv'); pub['L'] = pub.L.astype(str)
    ref = pub[pub.site == S0].set_index('L'); ctl = W['orig'].set_index('L')
    dmax = {m: float((ctl[m] - ref[m]).abs().max()) for m in ('tabpfn_mixc', 'icl', 'shape', 'E2')}
    lines.append('## 1. Control (Colab, original arrays) against the published SOLETE row\n')
    lines.append('Largest difference in per-L nRMSE (points): ' + ', '.join(f'{m} {d:.4f}' for m, d in dmax.items()) + '\n')
    # A1 baselines at SOLETE and Chronos-2
    for v in ('orig', 'fix'):
        ch = choices(VAR[v][2]); a = ch[ch.site == S0].pivot_table(index='L', columns='family', values='nrmse')
        for c, f in FAM.items(): W[v][c] = W[v].L.map(a[f])
    W['orig']['chronos2'] = W['orig'].L.map(chronos(f'{R}/chronos_gapfree/sensor_loso/sse_{S0}.csv'))
    W['fix']['chronos2'] = W['fix'].L.map(chronos(f'{R}/chronos_gapfree_solfix/sensor_loso_solfix/sse_{S0}.csv'))
    cols = ['tabpfn_mixc', 'icl', 'shape', 'E2', 'A1_scalar', 'A1_shape', 'A1_lgbm_local', 'A1_lgbm_resid', 'A1_xgb_ft', 'chronos2']
    T1 = []
    for Lv in LS:
        o, f = W['orig'].set_index('L').loc[Lv], W['fix'].set_index('L').loc[Lv]
        T1.append(dict(L=Lv, **{f'{c}': f'{o[c]:.2f} → {f[c]:.2f}' for c in cols}))
    lines.append('## SOLETE, nRMSE (%), control → corrected\n')
    lines.append(pd.DataFrame(T1).rename(columns={'E2': 'CSE'}).to_markdown(index=False) + '\n')
    # 2. 29-plant tables
    M0 = pub.merge(pd.read_csv(f'{R}/chronos_gapfree/sensor_loso/per_plant.csv').assign(L=lambda x: x.L.astype(str))[['site', 'L', 'chronos2']], on=['site', 'L'])
    a1o = choices('a1'); key = lambda d: d.set_index(['site', 'L', 'family']).nrmse
    chk = max(float((M0.set_index(['site', 'L'])[c] - key(a1o).xs(f, level='family').reindex(M0.set_index(['site', 'L']).index)).abs().max()) for c, f in FAM.items())
    lines.append(f'Published A1 columns against a1/loso_per_plant.csv: largest difference {chk:.2e} (same months)\n')
    M1 = M0.copy().set_index(['site', 'L'])
    a1f = key(choices('a1_solfix'))
    for c, f in FAM.items(): M1[c] = a1f.xs(f, level='family').reindex(M1.index).values
    # SG4 (and any other plant) whose shape lambda changed: recompute its CSE from the original predictions
    chf, cho = choices('a1_solfix'), a1o
    sh = chf[chf.family == 'shape'].merge(cho[cho.family == 'shape'], on=['site', 'L', 'family'], suffixes=('', '_o'))
    moved = sh[(sh.chosen != sh.chosen_o) & (sh.site != S0)][['site', 'L', 'chosen_o', 'chosen']]
    H0 = EI.hourly('loso'); H1 = dict(H0)
    for S in moved.site.unique():
        find = lambda dirs: next(f'{R}/{d}/preds_{S}.npz' for d in dirs if os.path.exists(f'{R}/{d}/preds_{S}.npz'))
        w, h = ensemble(S, find(EI.RUNS['loso'][0]), find(EI.RUNS['loso'][1]), f'{ROOT}/novel/data', 'repro_loso', chf)
        for Lv in moved[moved.site == S].L:
            for m in ('E1', 'E2', 'E3', 'shape'): M1.loc[(S, Lv), m] = w.set_index('L').loc[Lv, m]
            H1[(S, Lv)] = h[Lv]
    lines.append('Leave-one-plant-out choices that change at other plants: ' +
                 '; '.join(f'{r.site} L={r.L} {r.family}: {r.chosen_o} → {r.chosen}' for r in
                           choices('a1_solfix').merge(a1o, on=['site', 'L', 'family'], suffixes=('', '_o')).query('chosen != chosen_o and site != @S0').itertuples()) +
                 ' (SG4 shape enters its CSE, recomputed)\n')
    fx = W['fix'].set_index(['site', 'L'])
    for c in ['E1', 'E2', 'E3', 'icl', 'shape', 'tabpfn_mixc', 'chronos2']: M1.loc[fx.index, c] = fx[c]
    M1 = M1.reset_index(); M0.to_csv(f'{OUT}/per_plant_orig.csv', index=False); M1.to_csv(f'{OUT}/per_plant_fix.csv', index=False)
    for S, Lv in [(S0, l) for l in LS]: H1[(S, Lv)] = HS['fix'][Lv]
    # 3. tests
    T = pd.concat([tests(M0, 'published'), tests(M1, 'SOLETE corrected')]); T.to_csv(f'{OUT}/tests.csv', index=False)
    lines.append('## 2-3. 29-plant means and declared tests (CSE = E2), published → SOLETE corrected\n')
    P, F = (T[T.table == t].set_index('L') for t in ('published', 'SOLETE corrected'))
    rows = []
    for Lv in LS:
        p, f = P.loc[Lv], F.loc[Lv]
        rows.append({'L': Lv, 'best baseline': p.best_baseline + ('' if p.best_baseline == f.best_baseline else f' → {f.best_baseline}'),
                     'best': f'{p.best:.3f} → {f.best:.3f}', 'CSE': f'{p.CSE:.3f} → {f.CSE:.3f}',
                     'CSE − best': f'{p.CSE_minus_best:+.3f} → {f.CSE_minus_best:+.3f}', 'better': f'{p.better} → {f.better}',
                     'p': '' if Lv == '0' else f'{p.p:.2g} → {f.p:.2g}', 'Chronos-2': f'{p.chronos2:.3f} → {f.chronos2:.3f}',
                     'CSE − Chronos-2': f'{p.CSE_minus_chronos2:+.3f} → {f.CSE_minus_chronos2:+.3f}',
                     'better than Chronos-2': f'{p.better_than_chronos2} → {f.better_than_chronos2}', 'p (Chronos-2)': f'{p.p_chronos2:.2g} → {f.p_chronos2:.2g}'})
    lines.append(pd.DataFrame(rows).to_markdown(index=False) + '\n')
    flips = [(Lv, k) for Lv in ('7', '30') for k, a, b in (('CSE vs best, p<0.05', P.loc[Lv, 'p'] < .05, F.loc[Lv, 'p'] < .05),
                                                           ('CSE better on mean', P.loc[Lv, 'CSE_minus_best'] < 0, F.loc[Lv, 'CSE_minus_best'] < 0),
                                                           ('gate 0.3 points', P.loc[Lv, 'CSE_minus_best'] <= -.3, F.loc[Lv, 'CSE_minus_best'] <= -.3)) if a != b]
    flips += [(Lv, 'CSE vs Chronos-2, p<0.05') for Lv in LS if (P.loc[Lv, 'p_chronos2'] < .05) != (F.loc[Lv, 'p_chronos2'] < .05)]
    lines.append('Declared tests that change: ' + ('none' if not flips else '; '.join(f'L={a}: {b}' for a, b in flips)) + '\n')
    # 4. intervals
    I = pd.concat([intervals(H0, 'published'), intervals(H1, 'SOLETE corrected')]); I.to_csv(f'{OUT}/intervals.csv', index=False)
    J = I.groupby(['table', 'L']).agg(cov_mean=('coverage', 'mean'), cov_worst=('coverage', 'min'), ge85=('coverage', lambda c: int((c >= .85).sum())),
                                      width=('width', 'mean')).reset_index()
    sol = I[I.site == S0].pivot_table(index='L', columns='table', values='coverage').add_prefix('SOLETE cov, ')
    J = J.pivot_table(index='L', columns='table', values=['cov_mean', 'cov_worst', 'ge85', 'width']); J.columns = [f'{a}, {b}' for a, b in J.columns]
    J = J.join(sol).reindex(LS)
    lines.append('## 4. CSE 90 % intervals, plant-level conformal (q_plant), 29 plants\n'); lines.append(J.to_markdown(floatfmt='.3f') + '\n')
    txt = '\n'.join(lines); open(f'{OUT}/summary.md', 'w', encoding='utf-8').write(txt); print(txt)

if __name__ == '__main__': main()

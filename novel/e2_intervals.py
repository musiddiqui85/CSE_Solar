"""Calibrated 90 % intervals for the confirmed ensemble E2 (ARCHITECTURE_PLAN.md section 17, specified before running).

Plant-level conformal (fuse.py conformal_fit / conformal_eval) on E2's hourly predictions on the A1 targets.  For each test plant
and history length L the calibration plants are the other scorable plants (LOSO) or the plants of the other datasets (LODO).
Reference rows: the same rule on PHOEBUS (the zero-shot model), and TabPFN's raw 5-95 % quantiles from its own CSVs.
usage: python novel/e2_intervals.py
output: novel/results/e2_intervals/{per_plant.csv, summary.md}
"""
import os, sys, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from posthoc_ensemble import ROOT, IDX, LS, plant, shape_pred
from fuse import conformal_fit, conformal_eval
R = f'{ROOT}/novel/results'; OUT = f'{R}/e2_intervals'; os.makedirs(OUT, exist_ok=True)
DSMAP = {m['site']: m['dataset'].replace('-2013', '').replace('-2019', '') for m in json.load(open(f'{ROOT}/sites/_site_meta.json'))}
RUNS = {'loso': (['tabpfn_run2', 'tabpfn_conf'], ['a3_run1', 'a3_conf'], 'robust_loso_seed0'),
        'lodo': (['tabpfn_lodo'], ['a3_lodo'], 'robust_lodo')}
FOLDS = [s for s in IDX['CORE'] if s != 'PVOD05']

def hourly(proto):
    """{(S, L): {'y', 'E2', 'phoebus'}} concatenated over the plant's A1 target months, plus the check against the scored SSE"""
    tdirs, idirs, ref = RUNS[proto]
    find = lambda dirs, S: next(f'{R}/{d}/preds_{S}.npz' for d in dirs if os.path.exists(f'{R}/{d}/preds_{S}.npz'))
    ch = pd.read_csv(f'{R}/a1/{proto}_per_plant.csv'); ch['L'] = ch.L.astype(str)
    H, sse = {}, []
    for S in FOLDS:
        Tp, Ip = np.load(find(tdirs, S)), np.load(find(idirs, S)); y, ts, p0, B = plant(S, proto)
        for key in [k for k in Tp.files if k.startswith('idx|')]:
            Td = key[4:]; tgt = Tp[key]; T = int(pd.Timestamp(Td).value//10**9)
            for Lv in LS:
                lam = float(ch[(ch.site == S) & (ch.L == Lv) & (ch.family == 'shape')].chosen.iat[0].split('lam')[1])
                sh = np.clip(shape_pred(y, ts, p0, B, T, Lv, lam, tgt), 0, 1.2)
                e2 = np.clip((Tp[f'{Td}|{Lv}|tabpfn_mixc'] + Ip[f'{Td}|{Lv}|icl'] + sh)/3, 0, 1.2)
                d = H.setdefault((S, Lv), dict(y=[], E2=[], phoebus=[]))
                d['y'].append(y[tgt]); d['E2'].append(e2); d['phoebus'].append(p0[tgt])
                sse.append(dict(site=S, T=Td, L=Lv, sse=float(np.sum((e2 - y[tgt])**2))))
    H = {k: {m: np.concatenate(v) for m, v in d.items()} for k, d in H.items()}
    ref = pd.read_csv(f'{R}/{ref}/sse.csv'); ref = ref[ref.method == 'E2']; ref['L'] = ref.L.astype(str)
    m = pd.DataFrame(sse).merge(ref, on=['site', 'T', 'L'], suffixes=('', '_ref'))
    print(f'{proto}: E2 rebuilt, {len(m)} plant-months matched, max |sse - scored sse| = {np.abs(m.sse - m.sse_ref).max():.2e}', flush=True)
    return H

def main():
    rows = []
    for proto in ('loso', 'lodo'):
        H = hourly(proto)
        for Lv in LS:
            for S in FOLDS:
                cal = [s for s in FOLDS if s != S and (proto == 'loso' or DSMAP[s] != DSMAP[S])]
                for meth in ('E2', 'phoebus'):
                    if meth == 'phoebus' and Lv != '0': continue
                    cf = conformal_fit([(H[(s, Lv)]['y'], H[(s, Lv)][meth]) for s in cal])
                    ev = conformal_eval(H[(S, Lv)]['y'], H[(S, Lv)][meth], cf)
                    for rule in ('q_plant', 'q_pool'):
                        rows.append(dict(protocol=proto.upper(), L=Lv, method=meth, rule=rule, site=S, n_cal=len(cal),
                                         coverage=ev[rule]['coverage'], width=ev[rule]['width']))
        # TabPFN's own 5-95 % quantiles (seed 0), from its per-month CSVs
        for S in FOLDS:
            # seed-0 LOSO CSVs were not copied from Colab; seed 1 is used there (labelled in the method name)
            f = next((f'{R}/{d}/tabpfn_{S}.csv' for d in RUNS[proto][0] + ['tabpfn_s1'] if os.path.exists(f'{R}/{d}/tabpfn_{S}.csv')))
            x = pd.read_csv(f); x = x[x.method == 'tabpfn_mixc']; x['L'] = x.L.astype(str)
            for Lv, g in x.groupby('L'):
                rows.append(dict(protocol=proto.upper(), L=Lv, method='tabpfn_mixc' + (' (seed 1)' if 'tabpfn_s1' in f else ''), rule='raw quantiles', site=S, n_cal=0,
                                 coverage=float(np.average(g.cov90, weights=g.n)), width=float(np.average(g.width90, weights=g.n))*100))
    D = pd.DataFrame(rows); D.to_csv(f'{OUT}/per_plant.csv', index=False)
    S = (D.groupby(['protocol', 'method', 'rule', 'L'])
          .agg(plants=('site', 'size'), cov_mean=('coverage', 'mean'), cov_worst=('coverage', 'min'),
               ge85=('coverage', lambda c: int((c >= 0.85).sum())), ge90=('coverage', lambda c: int((c >= 0.90).sum())),
               width=('width', 'mean')).reset_index())
    S['L'] = pd.Categorical(S.L, LS, ordered=True); S = S.sort_values(['protocol', 'method', 'rule', 'L'])
    lines = ['# 90 % intervals for E2 on the A1 targets (ARCHITECTURE_PLAN.md section 17)\n',
             'Coverage per plant over its target hours; width in % of capacity (mean over plants). Seed 0.\n']
    for proto in ('LOSO', 'LODO'):
        lines.append(f'\n## {proto}\n'); lines.append(S[S.protocol == proto].drop(columns='protocol').to_markdown(index=False, floatfmt='.3f'))
    txt = '\n'.join(lines) + '\n'; print(txt); open(f'{OUT}/summary.md', 'w', encoding='utf-8').write(txt)

if __name__ == '__main__': main()

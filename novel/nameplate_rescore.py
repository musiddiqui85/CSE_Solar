"""Day-0 scale sensitivity: rescore saved zero-shot predictions with a nameplate scale (ARCHITECTURE_PLAN.md section 23).

Targets and predictions are stored as fractions of C, the plant's 99.9th-percentile daytime power over its whole record.
A new plant does not know C. Here a prediction p is deployed with a day-0 scale S instead:
    (a) S = N                  nameplate
    (b) S = N * rho            rho = median C/N over the fold's training plants that have a nameplate
and scored in units of C (prediction p*S/C against y), so every number is comparable with the paper's tables.
The weekly energy anchor (Study 3, rung 'week', lag 1) is applied in units of S (truth y*C/S), so its clip at 1.2 is
relative to S, not C; w is chosen by leave-one-plant-out over the 25 plants (as Study 3b).

usage: python novel/nameplate_rescore.py   -> novel/results/nameplate/{per_site.csv, summary.csv, summary.md}
"""
import os, sys, json, glob
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, f'{ROOT}/novel')
import study3_ladder as L3

R = f'{ROOT}/novel/results'; OUT = f'{R}/nameplate'; os.makedirs(OUT, exist_ok=True)
META = {m['site']: m for m in json.load(open(f'{ROOT}/sites/_site_meta.json'))}
CORE = L3.CORE
NP = [s for s in CORE if META[s].get('nameplate_kw') == META[s].get('nameplate_kw') and META[s].get('nameplate_kw')]
CN = {s: META[s]['capacity_kw'] / META[s]['nameplate_kw'] for s in NP}
DS = {s: META[s]['dataset'] for s in CORE}
W = L3.W


def rho(target, proto):
    train = [s for s in NP if s != target and (proto == 'LOSO' or DS[s] != DS[target])]
    return float(np.median([CN[s] for s in train]))


def load_pred(model, proto, s):
    if model == 'PHOEBUS':
        tag = 'repro_loso' if proto == 'LOSO' else 'repro_lodo3'
        return np.load(f'{R}/{tag}/fusedpred_{s}.npz')['gate_const4'].astype(float)
    tag = 'trees_loso' if proto == 'LOSO' else 'trees_lodo'
    return np.clip(np.load(f'{R}/{tag}/pred_{s}.npz')['xgb'].astype(float), 0, 1.2)


def rows_for(model, proto):
    out = []
    for s in NP:
        p = load_pred(model, proto, s); f = L3.site_frame(s); y = f['y']
        C, N = META[s]['capacity_kw'], META[s]['nameplate_kw']
        scales = {'C (as published)': C, 'nameplate': N, 'nameplate x fleet C/N': N * rho(s, proto)}
        for lab, S in scales.items():
            fS = dict(f); fS['y'] = y * C / S                     # truth in units of S
            m, q = L3.anchored(fS, p, 'week', 1)                  # p is a fraction of S
            if m.sum() == 0: continue
            k = S / C                                             # back to units of C
            rec = dict(model=model, protocol=proto, site=s, scale=lab, S_over_C=k,
                       zero_shot=L3.err(y, p * k, m), **{f'w{w}': L3.err(y, q[w] * k, m) for w in W})
            out.append(rec)
    return out


def summarise(P):
    rows = []
    for (model, proto, scale), g in P.groupby(['model', 'protocol', 'scale'], sort=False):
        piv = g[[f'w{w}' for w in W]].values
        lopo = np.array([piv[i, np.nanargmin(np.nanmean(np.delete(piv, i, 0), 0))] for i in range(len(g))])
        P.loc[g.index, 'anchored_lopo'] = lopo
        rows.append(dict(model=model, protocol=proto, scale=scale, plants=len(g), zero_shot=g.zero_shot.mean(),
                         worst_zs=g.zero_shot.max(), anchored=lopo.mean(), worst_anch=lopo.max(),
                         gain=g.zero_shot.mean() - lopo.mean(), rel_gain=100 * (1 - lopo.mean() / g.zero_shot.mean()),
                         better_at=int((lopo < g.zero_shot.values).sum()),
                         p=wilcoxon(lopo, g.zero_shot, alternative='less').pvalue))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    recs = []
    for model in ('PHOEBUS', 'XGBoost'):
        for proto in ('LOSO', 'LODO'):
            recs += rows_for(model, proto)
    P = pd.DataFrame(recs)
    S = summarise(P)
    P.to_csv(f'{OUT}/per_site.csv', index=False); S.to_csv(f'{OUT}/summary.csv', index=False)
    rho_tab = pd.DataFrame([dict(site=s, dataset=DS[s], C_over_N=CN[s], rho_LOSO=rho(s, 'LOSO'), rho_LODO=rho(s, 'LODO')) for s in NP])
    rho_tab.to_csv(f'{OUT}/rho.csv', index=False)
    txt = ['# Day-0 scale: nameplate rescoring (ARCHITECTURE_PLAN.md section 23)', '',
           f'{len(NP)} plants with a nameplate. nRMSE in % of C (as in the paper). Weekly anchor, w by leave-one-plant-out.', '',
           S.to_markdown(index=False, floatfmt='.3f'), '',
           f'C/N over the {len(NP)} plants: median {np.median(list(CN.values())):.3f}, range {min(CN.values()):.2f}-{max(CN.values()):.2f}.']
    open(f'{OUT}/summary.md', 'w', encoding='utf-8').write('\n'.join(txt) + '\n')
    print('\n'.join(txt))

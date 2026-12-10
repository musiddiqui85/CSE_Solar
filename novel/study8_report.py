"""Study 8 report: seed spread of PHOEBUS, wider tuning of XGBoost, PHOEBUS hyper-parameter search.
usage: python novel/study8_report.py      -> novel/results/study8/summary.md and csv files
"""
import os, glob, json
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
ROOT = os.environ.get('LOSO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
R = f'{ROOT}/novel/results'; OUT = f'{R}/study8'; os.makedirs(OUT, exist_ok=True)
CORE = json.load(open(f'{ROOT}/novel/data/_index.json'))['CORE']
Y = {s: np.load(f'{ROOT}/novel/data/{s}.npz')['y'].astype(float) for s in CORE}
nrmse = lambda y, p: 100*np.sqrt(np.mean((p - y)**2))
lines = []
def say(s=''): print(s, flush=True); lines.append(s)
def md(df, f='.3f'): return df.to_markdown(index=False, floatfmt=f)

def fused_preds(tag):
    fs = glob.glob(f'{R}/{tag}/fusedpred_*.npz')
    return {os.path.basename(f)[10:-4]: np.load(f)['gate_const4'].astype(float) for f in fs} if len(fs) >= 30 else None
def fused_cov(tag):
    fs = glob.glob(f'{R}/{tag}/fused_*.json')
    return {os.path.basename(f)[6:-5]: json.load(open(f))['gate_const4']['conformal']['q_plant']['coverage'] for f in fs} if len(fs) >= 30 else None
def xgb_preds(tag):
    fs = glob.glob(f'{R}/{tag}/pred_*.npz')
    return {os.path.basename(f)[5:-4]: np.clip(np.load(f)['xgb'].astype(float), 0, 1) for f in fs} if len(fs) >= 30 else None
def score(P): return pd.Series({s: nrmse(Y[s], P[s]) for s in CORE})

say('# Study 8\n')
# ───────── seeds
for proto, tags, ref in [('LOSO', ['repro_loso', 'seed1_loso', 'seed2_loso'], 'trees_loso'), ('LODO', ['repro_lodo3', 'seed1_lodo3', 'seed2_lodo3'], 'lodo_tuned')]:
    X = xgb_preds(ref); rows = []; got = []
    for i, t in enumerate(tags):
        P = fused_preds(t)
        if P is None: rows.append(dict(seed=i, tag=t, status='not run')); continue
        e = score(P); c = pd.Series(fused_cov(t)); got.append(P)
        r = dict(seed=i, tag=t, status='done', nRMSE_mean=e.mean(), worst=e.max(), q_plant_ge85=int((c >= .85).sum()), q_plant_worst=c.min())
        if X: ex = score(X); r.update(better_than_xgb=int((e < ex).sum()), p_one_sided=wilcoxon(e, ex, alternative='less').pvalue, xgb_mean=ex.mean())
        rows.append(r)
    if len(got) >= 2:
        avg = {s: np.mean([P[s] for P in got], 0) for s in CORE}; e = score(avg)
        r = dict(seed='mean of seeds', tag='+'.join(tags[:len(got)]), status='done', nRMSE_mean=e.mean(), worst=e.max())
        if X: ex = score(X); r.update(better_than_xgb=int((e < ex).sum()), p_one_sided=wilcoxon(e, ex, alternative='less').pvalue)
        rows.append(r)
    T = pd.DataFrame(rows); T.to_csv(f'{OUT}/seeds_{proto}.csv', index=False)
    say(f'## 8. Seed spread of PHOEBUS, {proto} (reference: tuned XGBoost; one-sided Wilcoxon PHOEBUS better)\n'); say(md(T)); say()

# ───────── wider tuning
for proto, base in [('LOSO', 'trees_loso'), ('LODO', 'lodo_tuned')]:
    B = xgb_preds(base); rows = []
    if B is None: continue
    eb = score(B); rows.append(dict(setting='8 trials, mean objective (paper)', nRMSE_mean=eb.mean(), worst=eb.max()))
    for obj in ('mean', 'robust'):
        P = xgb_preds(f'xgbwide_{proto.lower()}_{obj}_48')
        if P is None: rows.append(dict(setting=f'48 trials, {obj} objective', status='not run')); continue
        e = score(P); rows.append(dict(setting=f'48 trials, {obj} objective', nRMSE_mean=e.mean(), worst=e.max(), better_than_8=int((e < eb).sum()),
                                       p_two_sided=wilcoxon(e, eb).pvalue))
    T = pd.DataFrame(rows); T.to_csv(f'{OUT}/xgb_tuning_{proto}.csv', index=False)
    say(f'## 8a. XGBoost tuning budget and objective, {proto}\n'); say(md(T)); say()
    ps = [json.load(open(f))['params'] for f in glob.glob(f'{R}/xgbwide_{proto.lower()}_robust_48/params_*.json')]
    if ps: say('Median chosen settings (48 trials, robust): ' + json.dumps({k: round(float(np.median([p[k] for p in ps])), 4) for k in ps[0]}) + '\n')

# ───────── PHOEBUS search
f = f'{R}/phoebus_search.json'
if os.path.exists(f):
    S = pd.DataFrame(json.load(open(f))).sort_values('dev_nRMSE'); S.to_csv(f'{OUT}/phoebus_search.csv', index=False)
    say('## 8c. PHOEBUS hyper-parameter search on the 10 development plants (config 0 = frozen design)\n'); say(md(S)); say()
    P1, P0, X = fused_preds('searched_loso'), fused_preds('repro_loso'), xgb_preds('trees_loso')
    if P1 and P0:
        e1, e0 = score(P1), score(P0)
        DEV = json.load(open(f'{ROOT}/novel/data/_split.json'))['DEV']; CONF = [s for s in CORE if s not in DEV]
        say(f'Best searched configuration, run once on all 30 plants (LOSO): mean {e1.mean():.3f} vs frozen design {e0.mean():.3f}; '
            f'confirmation-20 plants {e1[CONF].mean():.3f} vs {e0[CONF].mean():.3f}; better at {(e1 < e0).sum()}/30, two-sided p = {wilcoxon(e1, e0).pvalue:.3f}')
        if X: ex = score(X); say(f'Against tuned XGBoost: better at {(e1 < ex).sum()}/30, one-sided p = {wilcoxon(e1, ex, alternative="less").pvalue:.3f}')
open(f'{OUT}/summary.md', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')

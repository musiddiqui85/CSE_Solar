"""Study 9a evaluation: what is lost when on-site sensors are replaced by downloaded weather, and how much of it one
month of the plant's own power recovers.
Inputs  measured (the paper), era5 (reanalysis, not ex-ante), ifs (ECMWF IFS HRES archived forecasts, short lead, ex-ante),
        and on the 10 PVOD stations the vendor day-ahead NWP shipped with PVOD (novel/data_nwp).
Scored sets  ALL = 30 plants, every row (measured vs era5);  IFS = the rows that have an IFS forecast (25 plants plus
        PVDAQ1433 from 2017; DKA1A/1C/3A/4A end in 2016 and are out) - every input is scored on exactly these rows.
9.1  every model x input x protocol (models trained and tested on the same input type)
9.2  month and week anchors (Study 3 rule, w by leave-one-plant-out) on top of each input
9.3  XGBoost under LODO with the paper's tuned settings, trained on one input type and tested on another
9.4  PVOD: the downloaded forecasts against the vendor day-ahead NWP
usage: python novel/study9_eval.py          -> novel/results/study9/*.csv, summary.md
"""
import os, sys, glob, json
import numpy as np, pandas as pd
ROOT = os.environ.get('LOSO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
sys.path.insert(0, f'{ROOT}/code'); sys.path.insert(0, f'{ROOT}/novel')
from sklearn.preprocessing import StandardScaler
import loso32 as L
R = f'{ROOT}/novel/results'; OUT = f'{R}/study9'; os.makedirs(OUT, exist_ok=True)
CORE = L.CORE
DIRS = dict(measured=f'{ROOT}/novel/data', era5=f'{ROOT}/novel/data_wx/era5', ifs=f'{ROOT}/novel/data_wx/ifs', vendor=f'{ROOT}/novel/data_nwp')
Z = {s: np.load(f'{DIRS["measured"]}/{s}.npz') for s in CORE}
Y = {s: Z[s]['y'].astype(float) for s in CORE}
IFSROWS = {s: np.load(f'{DIRS["ifs"]}/{s}.npz')['wx_src'].astype(bool) for s in CORE}
SET = dict(ALL={s: np.ones(len(Y[s]), bool) for s in CORE}, IFS={s: IFSROWS[s] for s in CORE if IFSROWS[s].sum() >= 200})
DS = {s: L.META[s]['dataset'].replace('-2013', '').replace('-2019', '') for s in CORE}
lines = []
def say(s=''): print(s, flush=True); lines.append(s)
def md(df, f='.3f'): return df.to_markdown(index=False, floatfmt=f)
nrmse = lambda y, p: 100*np.sqrt(np.mean((p - y)**2))

TAG = {('LODO', 'measured'): ('trees_lodo', 'repro_lodo3'), ('LOSO', 'measured'): ('trees_loso', 'repro_loso')}
for src in ('era5', 'ifs'):
    TAG[('LODO', src)] = (f'wx_{src}_trees_lodo', f'wx_{src}_lodo3'); TAG[('LOSO', src)] = (f'wx_{src}_trees_loso', f'wx_{src}_loso')
MODELS = [('PHOEBUS', None), ('XGBoost', 'xgb'), ('Mean(trees)', 'mean_trees'), ('Physical, untrained', 'physical')]
def preds(proto, inp, model):
    trees, ph = TAG[(proto, inp)]; key = dict(MODELS)[model]
    if key is None:
        fs = glob.glob(f'{R}/{ph}/fusedpred_*.npz'); g = lambda f: np.load(f)['gate_const4']; n = 10
    else:
        fs = glob.glob(f'{R}/{trees}/pred_*.npz'); g = lambda f: np.load(f)[key]; n = 5
    if len(fs) < 30: return None
    return {os.path.basename(f)[n:-4]: np.clip(g(f).astype(float), 0, 1.2) for f in fs}

# ───────── 9.0 input quality
I = pd.read_csv(f'{OUT}/9_inputs.csv')
say('# Study 9a: downloaded weather instead of on-site sensors\n')
say('## 9.0 How close the downloaded inputs are to the sensors (daylight hours; r = Pearson correlation)\n')
q = I.assign(dataset=I.site.map(DS)).groupby(['source', 'dataset'])[['r_poa', 'poa_bias', 'r_temp', 'r_power_poa_measured', 'r_power_poa_source']].mean().reset_index()
say(md(q)); say()

# ───────── 9.1 main table
rows, PER = [], []
for proto in ('LODO', 'LOSO'):
    for model, _ in MODELS:
        base = preds(proto, 'measured', model)
        for inp in ('measured', 'era5', 'ifs'):
            P = preds(proto, inp, model)
            if P is None or base is None: rows.append(dict(protocol=proto, model=model, input=inp, status='not run')); continue
            for sname, S in SET.items():
                if inp == 'ifs' and sname == 'ALL': continue
                e = pd.Series({s: nrmse(Y[s][m], P[s][m]) for s, m in S.items()}); eb = pd.Series({s: nrmse(Y[s][m], base[s][m]) for s, m in S.items()})
                for s in S: PER.append(dict(protocol=proto, model=model, input=inp, set=sname, site=s, dataset=DS[s], nRMSE=e[s]))
                r = dict(protocol=proto, model=model, input=inp, set=sname, plants=len(S), nRMSE_mean=e.mean(), worst=e.max(), gap_to_measured=e.mean() - eb.mean())
                if inp != 'measured': r.update(worse_at=int((e > eb).sum()))
                rows.append(r)
T = pd.DataFrame(rows); T.to_csv(f'{OUT}/9_1_models.csv', index=False); PER = pd.DataFrame(PER); PER.to_csv(f'{OUT}/9_1_per_site.csv', index=False)
say('## 9.1 Models trained and tested on each input type\n'); say(md(T)); say()
if len(PER):
    g = PER[(PER.set == 'IFS') & (PER.model.isin(['PHOEBUS', 'XGBoost']))].pivot_table(index=['protocol', 'model', 'dataset'], columns='input', values='nRMSE').reset_index()
    say('Mean nRMSE by held-out dataset, IFS rows\n'); say(md(g)); say()

# ───────── 9.2 anchors (Study 3 rule: k = 1 + w (r - 1), r = clip(sum y / sum p over the previous month or its last week))
W = np.array([0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0])
def anchored(y, p, ts, day, rung):
    mon = pd.to_datetime(ts, unit='s').to_period('M').asi8; months = np.unique(mon); scored = np.zeros(len(y), bool)
    out = {w: p.copy() for w in W}
    for m in months:
        if m - 1 not in months: continue
        prev, cur = mon == m - 1, mon == m
        if prev.sum() < 48 or cur.sum() < 48: continue
        a = prev if rung == 'month' else prev & (day > day[prev].max() - 7)
        if a.sum() < 4 or p[a].sum() < 0.5: continue
        r = float(np.clip(y[a].sum()/p[a].sum(), 0.5, 1.5))
        for w in W: out[w][cur] = np.clip((1 + w*(r - 1))*p[cur], 0, 1.2)
        scored |= cur
    return scored, out
rows = []
for proto in ('LODO', 'LOSO'):
    for model in ('PHOEBUS', 'XGBoost', 'Physical, untrained'):
        for inp in ('measured', 'era5', 'ifs'):
            P = preds(proto, inp, model)
            if P is None: continue
            for rung in ('month', 'week'):
                base, piv = [], []
                for s, rws in SET['IFS'].items():
                    m, q = anchored(Y[s][rws], P[s][rws], Z[s]['ts'][rws], Z[s]['day'][rws], rung)
                    base.append(nrmse(Y[s][rws][m], P[s][rws][m])); piv.append([nrmse(Y[s][rws][m], q[w][m]) for w in W])
                base, piv = np.array(base), np.array(piv)
                pick = [int(np.argmin(np.delete(piv, i, 0).mean(0))) for i in range(len(base))]
                lopo = np.array([piv[i, pick[i]] for i in range(len(base))])
                rows.append(dict(protocol=proto, model=model, input=inp, rung=rung, zero_shot=base.mean(), anchored=lopo.mean(),
                                 gain=base.mean() - lopo.mean(), better_at=int((lopo < base).sum()), w_median=float(np.median(W[pick]))))
A = pd.DataFrame(rows); A.to_csv(f'{OUT}/9_2_anchor.csv', index=False)
say("## 9.2 One month (or week) of the plant's own power on top of each input (IFS rows, months with a previous month)\n"); say(md(A)); say()

# ───────── 9.3 / 9.4  XGBoost cross-input under LODO (paper LODO-tuned settings)
def site(s, inp):
    os.environ['ZS_DATA'] = DIRS[inp]; d = L.load_site(s); os.environ.pop('ZS_DATA'); return d
cross_f = f'{OUT}/9_3_cross_per_site.csv'
if not os.path.exists(cross_f):
    D = {inp: {s: site(s, inp) for s in CORE} for inp in ('measured', 'era5', 'ifs')}
    D['vendor'] = {s: site(s, 'vendor') for s in CORE if s.startswith('PVOD')}
    res = []
    for g in sorted(set(DS.values())):
        tests = [s for s in CORE if DS[s] == g]; tr = [s for s in CORE if DS[s] != g]
        prm = json.load(open(f'{R}/lodo_tuned/done_{g}.json'))['xgb']
        for tin in ('measured', 'era5', 'ifs'):
            X = np.vstack([D[tin][s]['X'][L.day_mask(D[tin][s], L.TRAIN_CAP)] for s in tr]); y = np.concatenate([D[tin][s]['y'][L.day_mask(D[tin][s], L.TRAIN_CAP)] for s in tr])
            sc = StandardScaler().fit(X); mdl = L.fit_tree('xgb', prm, sc.transform(X), y)
            for S in tests:
                for te in ('measured', 'era5', 'ifs', 'vendor'):
                    if S not in D[te]: continue
                    p = np.clip(mdl.predict(sc.transform(D[te][S]['X'])), 0, 1)
                    for sname, SS in SET.items():
                        if S in SS: res.append(dict(dataset=g, site=S, train=tin, test=te, set=sname, nRMSE=nrmse(Y[S][SS[S]], p[SS[S]]), nMBE=100*np.mean(p[SS[S]] - Y[S][SS[S]])))
        print(g, 'done', flush=True)
    pd.DataFrame(res).to_csv(cross_f, index=False)
C = pd.read_csv(cross_f)
M = C[(C.set == 'IFS') & (C.test != 'vendor')].groupby(['train', 'test']).nRMSE.mean().unstack()
say('## 9.3 XGBoost under LODO: trained on one input, tested on another (IFS rows, mean nRMSE; rows = training input)\n'); say(md(M.reset_index())); say()
V = C[(C.set == 'ALL') & C.site.str.startswith('PVOD')].groupby(['train', 'test']).agg(nRMSE=('nRMSE', 'mean'), nMBE=('nMBE', 'mean')).reset_index()
say('## 9.4 PVOD stations (10 plants): downloaded forecasts against the vendor day-ahead NWP, XGBoost under LODO\n'); say(md(V)); say()
open(f'{OUT}/summary.md', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')

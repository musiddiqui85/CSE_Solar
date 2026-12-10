"""Study 3: the information ladder (STUDY_PLAN_improvements.md, Stage 3).

The zero-shot prediction p of calendar month m is rescaled with information from month m - lag of the SAME plant:
    energy rungs : k = 1 + w (r - 1),  r = clip(sum y / sum p over the anchor hours, 0.5, 1.5)
                   clear_day (best clear day), week (last 7 days), month, month_clear (kt_POA > 0.7, elev > 25)
    power rungs  : month_hourly  y ~ a + b p            (least squares on one month of hourly power, few-shot)
                   q3_hourly     y ~ a + b p + c p kt   (three previous months of hourly power, few-shot)
3a  w chosen on each fold's OUT-OF-BAG training plants (PHOEBUS), so the target's power never chooses its own w;
    leave-one-plant-out choice reported alongside
3b  the same anchor on the tree baselines and the physical model (w by leave-one-plant-out)
3c  all rungs; 3d anchor age (lag 1, 2, 3 months); 3e forecasting (month rung); 3f q_plant intervals re-calibrated on
    anchored OOB predictions
usage: python novel/study3_ladder.py            -> novel/results/study3/*.csv and summary.md
"""
import os, sys, glob, json, pickle
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
ROOT = os.environ.get('LOSO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
sys.path.insert(0, f'{ROOT}/novel')
from fuse import experts, fit_gate, gate_w, conformal_fit, conformal_eval
from availability import FI
R = f'{ROOT}/novel/results'; OUT = f'{R}/study3'; os.makedirs(OUT, exist_ok=True)
CORE = json.load(open(f'{ROOT}/novel/data/_index.json'))['CORE']
DATA = {s: dict(np.load(f'{ROOT}/novel/data/{s}.npz')) for s in CORE}
W = np.array([0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0])
ENERGY = ['clear_day', 'week', 'month', 'month_clear']; POWER = ['month_hourly', 'q3_hourly']
lines = []
def say(s=''): print(s, flush=True); lines.append(s)
def md(df, f='.2f'): return df.to_markdown(index=False, floatfmt=f)

def site_frame(s, rows=None):
    d = DATA[s]; idx = np.arange(len(d['y'])) if rows is None else rows
    t = pd.to_datetime(d['ts'][idx], unit='s'); X = d['X'][idx]
    return dict(y=d['y'][idx].astype(float), month=t.to_period('M').asi8, day=d['day'][idx], kt=X[:, FI['kt_poa']], elev=X[:, FI['elev']])

def anchored(f, p, rung, lag=1):
    """returns (scored mask, {w: prediction}) for an energy rung, or (mask, prediction) for a power rung."""
    y, mon, day, kt, el = f['y'], f['month'], f['day'], f['kt'], f['elev']
    months = np.unique(mon); scored = np.zeros(len(y), bool)
    out = {w: np.array(p, float) for w in W} if rung in ENERGY else np.array(p, float)
    clear = (kt > 0.7) & (el > 25)
    for m in months:
        src = [m - lag] if rung != 'q3_hourly' else [m - 3, m - 2, m - 1]
        if not all(s_ in months for s_ in src): continue
        prev = np.isin(mon, src); cur = mon == m
        if prev.sum() < 48 or cur.sum() < 48: continue
        if rung in ENERGY:
            if rung == 'month': a = prev
            elif rung == 'month_clear': a = prev & clear
            elif rung == 'week': a = prev & (day > day[prev].max() - 7)
            else:
                dd = pd.Series(kt[prev]).groupby(day[prev]).mean(); a = prev & (day == dd.idxmax())
            if a.sum() < 4 or p[a].sum() < 0.5: continue
            r = float(np.clip(y[a].sum()/p[a].sum(), 0.5, 1.5))
            for w in W: out[w][cur] = np.clip((1 + w*(r - 1))*p[cur], 0, 1.2)
        else:
            A = np.column_stack([np.ones(prev.sum()), p[prev]] + ([p[prev]*kt[prev]] if rung == 'q3_hourly' else []))
            c = np.linalg.lstsq(A, y[prev], rcond=None)[0]
            B = np.column_stack([np.ones(cur.sum()), p[cur]] + ([p[cur]*kt[cur]] if rung == 'q3_hourly' else []))
            out[cur] = np.clip(B @ c, 0, 1.2)
        scored |= cur
    return scored, out

def err(y, q, m): return 100*np.sqrt(np.mean((q[m] - y[m])**2)) if m.sum() else np.nan

# ───────────────────────── PHOEBUS: OOB-fitted w (3a), rungs (3c), lag (3d), intervals (3f)
def oob_fused(pk):
    """fused OOB prediction of every OOB plant with the fold's constant four-expert gate (as fuse.py, gate_const4)."""
    ms = pk['members']; names = ['ctx', 'free', 'gbdt', 'phys']; cal = []
    for j in sorted({o for m in ms for o in m['oob']}):
        ex, nu = experts(ms, [(m['kind'],) + tuple(m['oob_pred'][j]) for m in ms if j in m['oob']]); cal.append((j, ex, nu))
    c = [(ex, nu, DATA[j]['y']) for j, ex, nu in cal if all(n in ex for n in names)]
    if len(c) < 5: c = [(ex, nu, DATA[j]['y']) for j, ex, nu in cal if sum(n in ex for n in names) >= 2]
    th = fit_gate(c, names, False); w = gate_w(th, 0.0, names); out = {}
    for j, ex, nu in cal:
        pres = [i for i, n in enumerate(names) if n in ex]
        out[j] = sum(w[i]*ex[names[i]] for i in pres)/max(sum(w[i] for i in pres), 1e-9)
    return out

def phoebus(tag, proto):
    fs = sorted(glob.glob(f'{R}/{tag}/members_*.pkl'))
    if len(fs) < 30: say(f'\n{proto}: {tag} not complete, skipped'); return None
    recs, cover = [], []
    for f in fs:
        pk = pickle.load(open(f, 'rb')); S = pk['site']
        p = np.load(f'{R}/{tag}/fusedpred_{S}.npz')['gate_const4'].astype(float); fS = site_frame(S)
        oob = oob_fused(pk); fo = {j: site_frame(j) for j in oob}
        for lag in (1, 2, 3):
            for rung in (ENERGY + POWER if lag == 1 else ['month']):
                mS, qS = anchored(fS, p, rung, lag)
                if mS.sum() == 0: continue
                base = err(fS['y'], p, mS)
                if rung in ENERGY:
                    # choose w on OOB plants of this fold
                    cw = []
                    for j, pj in oob.items():
                        mj, qj = anchored(fo[j], pj, rung, lag)
                        if mj.sum(): cw.append([err(fo[j]['y'], qj[w], mj) for w in W])
                    w_oob = float(W[np.argmin(np.nanmean(cw, 0))]) if cw else 0.0
                    rec = dict(site=S, rung=rung, lag=lag, base=base, w_oob=w_oob, oob=err(fS['y'], qS[w_oob], mS), **{f'w{w}': err(fS['y'], qS[w], mS) for w in W})
                    if rung == 'month' and lag == 1:   # 3f: intervals re-calibrated on anchored OOB predictions
                        pc0, pc1 = [], []
                        for j, pj in oob.items():
                            mj, qj = anchored(fo[j], pj, rung, lag)
                            if mj.sum(): pc0.append((fo[j]['y'][mj], pj[mj])); pc1.append((fo[j]['y'][mj], qj[w_oob][mj]))
                        if len(pc0) >= 9:
                            for lab, pc, q in [('zero-shot', pc0, p), ('anchored', pc1, qS[w_oob])]:
                                cf = conformal_fit(pc); ce = conformal_eval(fS['y'][mS], q[mS], cf)
                                cover.append(dict(site=S, variant=lab, cov_plant=ce['q_plant']['coverage'], width_plant=ce['q_plant']['width'],
                                                  cov_pool=ce['q_pool']['coverage'], width_pool=ce['q_pool']['width']))
                else:
                    rec = dict(site=S, rung=rung, lag=lag, base=base, oob=err(fS['y'], qS, mS))
                recs.append(rec)
    T = pd.DataFrame(recs); T.to_csv(f'{OUT}/phoebus_{proto}_per_site.csv', index=False)
    rows = []
    for (rung, lag), g in T.groupby(['rung', 'lag']):
        g = g.dropna(subset=['oob'])
        row = dict(rung=rung, lag=lag, plants=len(g), zero_shot=g.base.mean(), anchored_oob_w=g.oob.mean(), worst_zs=g.base.max(), worst_anch=g.oob.max(),
                   better_at=int((g.oob < g.base).sum()), p=wilcoxon(g.oob, g.base, alternative='less').pvalue if len(g) > 5 else np.nan)
        if rung in ENERGY:
            row['w_oob_median'] = g.w_oob.median()
            piv = g[[f'w{w}' for w in W]].values      # leave-one-plant-out choice for comparison
            lopo = [piv[i, np.nanargmin(np.nanmean(np.delete(piv, i, 0), 0))] for i in range(len(g))]
            row['anchored_lopo_w'] = float(np.mean(lopo))
        rows.append(row)
    S_ = pd.DataFrame(rows).sort_values(['lag', 'anchored_oob_w'])
    S_.to_csv(f'{OUT}/phoebus_{proto}_summary.csv', index=False)
    say(f'\n## PHOEBUS, {proto}: ladder (3a, 3c) and anchor age (3d)\n'); say(md(S_, '.3f'))
    if cover:
        C = pd.DataFrame(cover); C.to_csv(f'{OUT}/intervals_{proto}_per_site.csv', index=False)
        Cs = C.groupby('variant').agg(cov_plant_mean=('cov_plant', 'mean'), cov_plant_worst=('cov_plant', 'min'), plants_ge_85=('cov_plant', lambda x: int((x >= .85).sum())),
                                      width_plant=('width_plant', 'mean'), cov_pool_worst=('cov_pool', 'min'), width_pool=('width_pool', 'mean')).reset_index()
        say(f'\n## 3f. Intervals with the month anchor, {proto} (scored months only)\n'); say(md(Cs, '.3f'))
    return T

# ───────────────────────── 3b: other models, w by leave-one-plant-out
def others(tag, proto, keys):
    fs = glob.glob(f'{R}/{tag}/pred_*.npz')
    if len(fs) < 30: say(f'\n{proto}: {tag} not complete, 3b skipped'); return
    rows = []
    for key, lab in keys:
        per = []
        for f in fs:
            S = os.path.basename(f)[5:-4]; p = np.clip(np.load(f)[key].astype(float), 0, 1.2); fS = site_frame(S)
            for rung in ('week', 'month', 'month_hourly'):
                m, q = anchored(fS, p, rung)
                if m.sum(): per.append(dict(site=S, rung=rung, base=err(fS['y'], p, m), **({f'w{w}': err(fS['y'], q[w], m) for w in W} if rung in ENERGY else {'w1.0': err(fS['y'], q, m)})))
        P = pd.DataFrame(per)
        for rung, g in P.groupby('rung'):
            cols = [c for c in g.columns if c.startswith('w') and g[c].notna().all()]; piv = g[cols].values
            lopo = np.array([piv[i, np.nanargmin(np.nanmean(np.delete(piv, i, 0), 0))] for i in range(len(g))])
            rows.append(dict(model=lab, rung=rung, zero_shot=g.base.mean(), anchored=lopo.mean(), gain=g.base.mean() - lopo.mean(),
                             better_at=int((lopo < g.base.values).sum()), p=wilcoxon(lopo, g.base, alternative='less').pvalue))
    T = pd.DataFrame(rows); T.to_csv(f'{OUT}/models_{proto}.csv', index=False)
    say(f'\n## 3b. The anchor on other models, {proto} (w by leave-one-plant-out)\n'); say(md(T, '.3f'))

# ───────────────────────── 3e: forecasting
def forecast(tag, proto):
    fs = glob.glob(f'{R}/{tag}/fusedpred_*.npz')
    if len(fs) < 30: say(f'\n{proto}: {tag} not complete, 3e skipped'); return
    from fcbase import pairs
    import zsnet
    rows = []
    for f in fs:
        S = os.path.basename(f)[10:-4]; z = np.load(f); t, hh, j = pairs(zsnet.load(S))
        assert len(j) == len(z['y'])
        for h in range(3):
            m = hh == h; fS = site_frame(S, j[m]); p = z['gate_const4'][m].astype(float)
            sm, q = anchored(fS, p, 'month')
            if sm.sum(): rows.append(dict(site=S, h=h + 1, base=err(fS['y'], p, sm), **{f'w{w}': err(fS['y'], q[w], sm) for w in W}))
    P = pd.DataFrame(rows); out = []
    for h, g in P.groupby('h'):
        piv = g[[f'w{w}' for w in W]].values; lopo = np.array([piv[i, np.nanargmin(np.nanmean(np.delete(piv, i, 0), 0))] for i in range(len(g))])
        out.append(dict(h=h, zero_shot=g.base.mean(), anchored=lopo.mean(), better_at=int((lopo < g.base.values).sum()), p=wilcoxon(lopo, g.base, alternative='less').pvalue))
    T = pd.DataFrame(out); T.to_csv(f'{OUT}/forecast_{proto}.csv', index=False)
    say(f'\n## 3e. PHOEBUS-FC with the month anchor, {proto}\n'); say(md(T, '.3f'))

if __name__ == '__main__':
    say('# Study 3: information ladder\n')
    phoebus('repro_loso', 'LOSO'); phoebus('repro_lodo3', 'LODO')
    keys = [('xgb', 'XGBoost'), ('mean_trees', 'Mean(trees)'), ('physical', 'Physical, untrained')]
    others('trees_loso', 'LOSO', keys); others('trees_lodo', 'LODO', keys)
    forecast('repro_fc3', 'LOSO'); forecast('repro_fc_lodo3', 'LODO')
    open(f'{OUT}/summary.md', 'w', encoding='utf-8').write('\n'.join(lines) + '\n')

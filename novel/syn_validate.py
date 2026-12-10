"""Stage A2 gate: do synthetic plants look like the real ones?  Per-plant statistics, computed identically for the 30
benchmark plants (novel/data) and the synthetic plants (novel/data_syn), with p = the untrained physical model.
  phys_nrmse     nRMSE of the untrained physical model
  scale_left     error left after one in-sample scale factor, as a fraction of phys_nrmse        (O1 of arch_headroom)
  shape_left     error left after the 6-term shape correction, fraction of phys_nrmse              (O3 without clipping)
  daily_left     error left after one scale factor per day, fraction of phys_nrmse                  (O5)
  ratio_median   median daily energy ratio y / p;   ratio_iqr  its interquartile range
  flagged        share of days flagged by the availability detector (lo = 0.5)
  clip_share     share of hours with y > 0.97
  ampm           log of (energy ratio before noon) / (energy ratio after noon)
  temp_slope     slope of y / p against cell temperature, hours with POA > 500 W m-2 (per K)
  kt_median      median POA clearness, elevation > 20 deg
  resid_ac1      lag-1 autocorrelation of hourly residuals y - k p within days
Gate (pre-registered in ARCHITECTURE_PLAN.md, stage A2): for every statistic, at least 90 % of the real plants lie inside
the 2.5-97.5 % range of the synthetic plants.
usage: python novel/syn_validate.py [--syn novel/data_syn] [--real-only]
"""
import os, sys, glob, json, argparse
import numpy as np, pandas as pd
from scipy.stats import ks_2samp
ROOT = os.environ.get('LOSO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
FEATURES = json.load(open(f'{ROOT}/novel/data/_index.json'))['FEATURES']; FI = {f: i for i, f in enumerate(FEATURES)}
CORE = json.load(open(f'{ROOT}/novel/data/_index.json'))['CORE']
sys.path.insert(0, f'{ROOT}/novel'); from availability import flags
nr = lambda y, p: 100*np.sqrt(np.mean((p - y)**2))

def stats(X, y, day):
    y = y.astype(float); p = np.clip(X[:, FI['poa_global']]/1000*(1 - 0.004*(X[:, FI['temp_cell']] - 25)), 0, 1)
    e0 = nr(y, p); k = (p @ y)/max(p @ p, 1e-9)
    dT = (X[:, FI['temp_cell']] - 25)/25
    B = p[:, None]*np.column_stack([np.ones_like(p), X[:, FI['ha_sin']], X[:, FI['ha_cos']], dT, X[:, FI['kt_poa']], X[:, FI['cos_aoi']]])
    c = np.linalg.lstsq(B, y, rcond=None)[0]
    q = pd.DataFrame(dict(y=y, p=p, py=p*y, pp=p*p, day=day))
    g = q.groupby('day'); kd = (g.py.transform('sum')/g.pp.transform('sum').clip(1e-9)).values
    dd = g.agg(y=('y', 'sum'), p=('p', 'sum'), n=('y', 'size')); dd = dd[(dd.n >= 4) & (dd.p > 0.5)]; r = dd.y/dd.p
    am = X[:, FI['ha_sin']] < 0
    hot = X[:, FI['poa_global']] > 500
    ts_ = np.polyfit(X[hot, FI['temp_cell']], y[hot]/np.maximum(p[hot], 1e-3), 1)[0] if hot.sum() > 50 else np.nan
    res = y - k*p; same = day[1:] == day[:-1]
    ac = np.corrcoef(res[1:][same], res[:-1][same])[0, 1] if same.sum() > 50 else np.nan
    return dict(phys_nrmse=e0, scale_left=nr(y, k*p)/e0, shape_left=nr(y, B @ c)/e0, daily_left=nr(y, kd*p)/e0,
                ratio_median=float(r.median()), ratio_iqr=float(r.quantile(.75) - r.quantile(.25)),
                flagged=float(flags(X, y, day, lo=0.5).mean()), clip_share=float((y > 0.97).mean()),
                ampm=float(np.log((y[am].sum()/p[am].sum())/(y[~am].sum()/p[~am].sum()))),
                temp_slope=float(ts_), kt_median=float(np.median(X[X[:, FI['elev']] > 20, FI['kt_poa']])), resid_ac1=float(ac))

def table(files):
    rows = []
    for f in files:
        z = np.load(f); rows.append(dict(id=os.path.basename(f)[:-4], **stats(z['X'], z['y'], z['day'])))
    return pd.DataFrame(rows)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--syn', default=f'{ROOT}/novel/data_syn'); ap.add_argument('--real-only', action='store_true')
    ap.add_argument('--tag', default=''); a = ap.parse_args()
    OUT = f'{ROOT}/novel/results/a2'; os.makedirs(OUT, exist_ok=True)
    rf = f'{OUT}/stats_real.csv'
    Rr = pd.read_csv(rf) if os.path.exists(rf) else table([f'{ROOT}/novel/data/{s}.npz' for s in CORE]); Rr.to_csv(rf, index=False)
    cols = [c for c in Rr.columns if c != 'id']
    if a.real_only: print(Rr.describe().T[['mean', 'min', '25%', '50%', '75%', 'max']].round(3).to_string()); sys.exit()
    S = table(sorted(glob.glob(f'{a.syn}/*.npz'))); S.to_csv(f'{OUT}/stats_syn{a.tag}.csv', index=False)
    rows = []
    for c in cols:
        lo, hi = np.nanquantile(S[c], [0.025, 0.975]); rv = Rr[c].dropna()
        rows.append(dict(statistic=c, real_median=rv.median(), real_min=rv.min(), real_max=rv.max(), syn_p2_5=lo, syn_median=S[c].median(), syn_p97_5=hi,
                         real_inside=float(((rv >= lo) & (rv <= hi)).mean()), ks=ks_2samp(rv, S[c].dropna()).statistic))
    T = pd.DataFrame(rows); T['pass'] = T.real_inside >= 0.9
    txt = (f'# Stage A2: synthetic ({len(S)} plants) against real (30 plants)\n\n' + T.to_markdown(index=False, floatfmt='.3f') +
           f'\n\nGate (every statistic covers >= 90 % of real plants): {"PASS" if T["pass"].all() else "FAIL"}\n')
    print(txt); open(f'{OUT}/gate{a.tag}.md', 'w', encoding='utf-8').write(txt)

"""Study 9a: build model inputs from downloaded weather instead of on-site sensors.
Same rows, targets and plant geometry as novel/data/<site>.npz; every weather input (GHI, DNI, DHI, air temperature,
wind) comes from the archive and is passed through the paper's own feature builder (code/features32.build_frame).
  novel/data_wx/era5/<site>.npz   ERA5 reanalysis, all rows
  novel/data_wx/ifs/<site>.npz    ECMWF IFS archived forecast where it exists (2017 on); earlier rows filled with ERA5
                                  and marked wx_ifs = False (used for training only, never scored)
Time alignment: archive values are hour-ending means; the benchmark's timestamps are interval centres, so the archive
hour ending at ts + 30 min is used.  SOLETE matches best one hour later all year (diagnostic in study9_align.csv), so
it uses ts + 90 min.  The shift is chosen from weather alone, never from power.
usage: python novel/study9_build.py
"""
import os, sys, json
import numpy as np, pandas as pd
ROOT = os.environ.get('LOSO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
W = f'{ROOT}/novel/data_wx'
os.environ['PV_FEAT'] = f'{W}/_feat_unused'
sys.path.insert(0, f'{ROOT}/code')
import features32 as F32, loso32 as L
LOC = json.load(open(f'{W}/site_loc.json')); FI = {f: i for i, f in enumerate(L.FEATURES)}
OFF = {s: (-731 if L.META[s]['dataset'] == 'Yulin' else 0) for s in L.CORE}      # Yulin is really 2019 (see study9_download.py)
SHIFT = {s: (90 if s == 'SOLETE' else 30) for s in L.CORE}
def raw(src, s):
    f = f'{W}/raw/{src}_{LOC[s]}.csv'
    if not os.path.exists(f): return None
    e = pd.read_csv(f); e.index = pd.to_datetime(e.time, utc=True); return e.drop(columns='time')
def build(s, src):
    z = dict(np.load(f'{ROOT}/novel/data/{s}.npz')); t = pd.to_datetime(z['ts'], unit='s', utc=True)
    tq = t + pd.Timedelta(minutes=SHIFT[s]) + pd.Timedelta(days=OFF[s])
    era = raw('era5', s).reindex(tq)
    if src == 'era5': e = era; is_src = np.ones(len(t), bool)
    else:
        e0 = raw('ifs', s); e = e0.reindex(tq) if e0 is not None else era*np.nan
        is_src = e.shortwave_radiation.notna().values
        e = e.where(np.broadcast_to(is_src[:, None], e.shape), era)
    m = dict(L.META[s]); m['tilt'], m['azimuth'] = float(z['meta'][0]), float(z['meta'][1]); m['mount'] = 'fixed'; m['site'] = s
    d = pd.DataFrame(dict(p_norm=z['y'], capacity_kw=m['capacity_kw']), index=t)
    nan = np.full(len(t), np.nan)
    fr = F32.build_frame(d, m, e.shortwave_radiation.values, e.direct_normal_irradiance.values, e.diffuse_radiation.values,
                         nan, e.temperature_2m.values, e.wind_speed_10m.values).reindex(t)
    Xw = fr[L.FEATURES].values.astype(np.float32)
    bad = ~np.isfinite(Xw); Xw = np.where(bad, z['X'], Xw)            # (none expected) keep native values if the builder dropped a row
    z['X'] = Xw
    ph = z['phys'].copy(); ph[:, 0] = fr['poa_direct'].values; ph[:, 1] = fr['poa_diffuse'].values
    ph[:, 6] = fr['temp_air'].values; ph[:, 7] = fr['wind'].values; z['phys'] = np.nan_to_num(ph).astype(np.float32)
    z['wx_src'] = is_src; z['cloud'] = e.cloud_cover.values.astype(np.float32)
    os.makedirs(f'{W}/{src}', exist_ok=True); np.savez_compressed(f'{W}/{src}/{s}.npz', **z)
    Xn = np.load(f'{ROOT}/novel/data/{s}.npz')['X']; up = Xn[:, FI['elev']] > 10
    c = lambda k: float(np.corrcoef(Xn[up, FI[k]], Xw[up, FI[k]])[0, 1])
    return dict(site=s, source=src, rows=len(t), source_rows=float(is_src.mean()), bad_cells=int(bad.sum()),
                r_poa=c('poa_global'), r_temp=c('temp_air'),
                poa_bias=float(Xw[up, FI['poa_global']].mean()/Xn[up, FI['poa_global']].mean() - 1),
                r_power_poa_measured=float(np.corrcoef(z['y'][up], Xn[up, FI['poa_global']])[0, 1]),
                r_power_poa_source=float(np.corrcoef(z['y'][up], Xw[up, FI['poa_global']])[0, 1]))
rows = []
for src in sys.argv[1:] or ('era5', 'ifs'):
    for s in L.CORE: rows.append(build(s, src)); print(rows[-1], flush=True)
R = pd.DataFrame(rows); os.makedirs(f'{ROOT}/novel/results/study9', exist_ok=True)
R.to_csv(f'{ROOT}/novel/results/study9/9_inputs.csv', index=False); print(R.round(3).to_string())

"""Study 9a download: hourly weather at every core plant from two free Open-Meteo archives.
  era5  reanalysis (archive-api, models=era5), whole plant period, all 30 plants     (not ex-ante: an upper bound)
  ifs   ECMWF IFS HRES 9 km archived forecasts (historical-forecast-api, models=ecmwf_ifs), from 2017-01-01;
        each hour comes from the latest run issued before it (short lead, roughly 0-12 h), so it is ex-ante
Values are preceding-hour means labelled at the hour end, UTC.  Saved raw to novel/data_wx/raw/<src>_<loc>.csv.
usage: python novel/study9_download.py
"""
import os, sys, json, time, urllib.request, urllib.parse
import numpy as np, pandas as pd
ROOT = os.environ.get('LOSO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
sys.path.insert(0, f'{ROOT}/code'); import loso32 as L
OUT = f'{ROOT}/novel/data_wx/raw'; os.makedirs(OUT, exist_ok=True)
VARS = 'shortwave_radiation,direct_radiation,diffuse_radiation,direct_normal_irradiance,temperature_2m,wind_speed_10m,cloud_cover'
SRC = dict(era5=('https://archive-api.open-meteo.com/v1/archive', 'era5', None),
           ifs=('https://historical-forecast-api.open-meteo.com/v1/forecast', 'ecmwf_ifs', '2017-01-01'))
# Yulin's timestamps say 2021 but its measured daily irradiance matches ERA5 exactly 731 days earlier (2019; daily r = 0.75-0.90
# at the best offset, under 0.6 at every other offset within +-3 years), so its weather is fetched for 2019.
OFFSET = {s: (-731 if L.META[s]['dataset'] == 'Yulin' else 0) for s in L.CORE}
def loc(s): m = L.META[s]; return f"{m['lat']:.3f}_{m['lon']:.3f}" + ('_m731' if OFFSET[s] else '')
periods = {}
for s in L.CORE:
    ts = np.load(f'{ROOT}/novel/data/{s}.npz')['ts']; t = pd.to_datetime(ts, unit='s', utc=True) + pd.Timedelta(days=OFFSET[s])
    a, b = (t.min() - pd.Timedelta('1D')).date(), (t.max() + pd.Timedelta('1D')).date()
    k = loc(s); lo, hi = periods.get(k, (a, b)); periods[k] = (min(lo, a), max(hi, b))
json.dump({s: loc(s) for s in L.CORE}, open(f'{ROOT}/novel/data_wx/site_loc.json', 'w'), indent=1)
def get(url, q):
    for k in range(6):
        try:
            with urllib.request.urlopen(url + '?' + urllib.parse.urlencode(q), timeout=120) as r: return json.load(r)
        except Exception as e:
            print('   retry', k, e, flush=True); time.sleep(20*(k + 1))
    raise RuntimeError('download failed')
for src, (url, model, first) in SRC.items():
    for k, (a, b) in periods.items():
        f = f'{OUT}/{src}_{k}.csv'
        if os.path.exists(f): continue
        lat, lon = k.split('_')[:2]; a = max(pd.Timestamp(a), pd.Timestamp(first)) if first else pd.Timestamp(a); b = pd.Timestamp(b)
        if a > b: print(src, k, 'no coverage'); continue
        parts = []
        edges = list(pd.date_range(a, b, freq='180D')) + [b + pd.Timedelta('1D')]
        for x, y in zip(edges[:-1], edges[1:]):
            j = get(url, dict(latitude=lat, longitude=lon, start_date=str(x.date()), end_date=str((y - pd.Timedelta('1D')).date()),
                              hourly=VARS, models=model, timezone='UTC', wind_speed_unit='ms'))
            parts.append(pd.DataFrame(j['hourly'])); time.sleep(1)
        d = pd.concat(parts).drop_duplicates('time'); d.to_csv(f, index=False)
        print(src, k, str(a.date()), str(b.date()), len(d), 'rows, missing GHI', round(d.shortwave_radiation.isna().mean(), 3), flush=True)
print('download done')

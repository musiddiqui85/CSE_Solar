"""Stage A2 weather for synthetic plants: ERA5 hourly (Open-Meteo archive) at extra locations spread over climates, 2019-2021.
None is within 50 km of a benchmark plant, so plants built on them never share weather with a test plant.
usage: python novel/syn_download.py      -> novel/data_wx/raw_syn/era5_<lat>_<lon>.csv and locations.json (with elevation)
"""
import os, json, time, urllib.request, urllib.parse
import pandas as pd
ROOT = os.environ.get('LOSO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
OUT = f'{ROOT}/novel/data_wx/raw_syn'; os.makedirs(OUT, exist_ok=True)
VARS = 'shortwave_radiation,diffuse_radiation,direct_normal_irradiance,temperature_2m,wind_speed_10m'
LOCS = [  # Europe
    (52.5, 13.4), (48.1, 11.6), (40.4, -3.7), (37.4, -6.0), (45.5, 9.2), (51.5, -0.1), (59.3, 18.1), (60.2, 24.9), (38.0, 23.7), (44.4, 26.1),
    # Middle East and Africa
    (24.7, 46.7), (25.3, 55.3), (31.2, 29.9), (30.0, 31.2), (33.9, -6.9), (14.7, -17.4), (9.0, 38.7), (-1.3, 36.8), (-26.2, 28.0), (-33.9, 18.4),
    (12.0, 8.5), (23.6, 58.4),
    # South Asia
    (24.9, 67.0), (31.5, 74.3), (28.6, 77.2), (19.1, 72.9), (13.1, 80.3), (23.0, 72.6), (26.9, 75.8), (33.7, 73.1),
    # East Asia
    (39.9, 116.4), (31.2, 121.5), (23.1, 113.3), (30.6, 104.1), (43.8, 87.6), (36.1, 103.8), (35.7, 139.7), (37.6, 127.0), (34.7, 135.5), (45.8, 126.5),
    # South-East Asia and Oceania
    (13.8, 100.5), (14.6, 121.0), (-6.2, 106.8), (1.35, 103.8), (-33.9, 151.2), (-37.8, 145.0), (-31.95, 115.9), (-27.5, 153.0), (-34.9, 138.6),
    # Americas
    (33.4, -112.1), (36.2, -115.1), (34.1, -118.2), (35.1, -106.6), (29.8, -95.4), (40.7, -74.0), (41.9, -87.6), (47.6, -122.3), (19.4, -99.1),
    (-23.5, -46.6), (-33.4, -70.6), (-12.0, -77.0), (4.7, -74.1), (45.5, -73.6)]
def get(q):
    url = 'https://archive-api.open-meteo.com/v1/archive'
    for k in range(6):
        try:
            with urllib.request.urlopen(url + '?' + urllib.parse.urlencode(q), timeout=600) as r: return json.load(r)
        except Exception as e: print('   retry', k, e, flush=True); time.sleep(20*(k + 1))
    raise RuntimeError('download failed')
meta_f = f'{OUT}/locations.json'; meta = json.load(open(meta_f)) if os.path.exists(meta_f) else {}
for lat, lon in LOCS:
    k = f'{lat:.3f}_{lon:.3f}'; f = f'{OUT}/era5_{k}.csv'
    if os.path.exists(f): continue
    parts = []
    for y in (2019, 2020, 2021):
        j = get(dict(latitude=lat, longitude=lon, start_date=f'{y}-01-01', end_date=f'{y}-12-31', hourly=VARS, models='era5', timezone='UTC', wind_speed_unit='ms'))
        parts.append(pd.DataFrame(j['hourly'])); time.sleep(1)
    pd.concat(parts).drop_duplicates('time').to_csv(f, index=False)
    meta[k] = dict(lat=lat, lon=lon, alt=float(j.get('elevation') or 0.0)); json.dump(meta, open(meta_f, 'w'), indent=1)
    print(k, 'done', flush=True)
print('download done', len(meta))

import os as _os; _R = _os.environ.get('LOSO_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
"""Arrays for the new zero-shot model: per plant, features, physics inputs, and 1-3 h forecasting targets.

Nothing here uses the power of any plant except as the training/evaluation target y.
Physics inputs per hour t: plane-of-array beam / diffuse(+ground), cos(AOI), sun elevation, sun azimuth relative
to the array, tilt, air temperature, wind.  Forecast inputs for t+h (h = 1..3): only quantities known at time t
(clear-sky POA components, geometry at t+h); weather after t is never used as an input.
"""
import os, json, warnings
import numpy as np, pandas as pd, pvlib
warnings.filterwarnings('ignore')
ROOT = f'{_R}'; OUT = f'{ROOT}/novel/data'
FEATURES = json.load(open(f'{ROOT}/feat/features.json'))['FEATURES']
META = {m['site']: m for m in json.load(open(f'{ROOT}/sites/_site_meta.json'))}
CORE = sorted([s for s, m in META.items() if m['group'] == 'CORE'])
EXT = ['IN1', 'IN2']                      # METU NCC (Cyprus) is not used at all
H = 3

def geom(t, m):
    loc = pvlib.location.Location(m['lat'], m['lon'], tz='UTC', altitude=max(0.0, m['alt'] or 0.0))
    sp = loc.get_solarposition(t); cs = loc.get_clearsky(t, model='ineichen', solar_position=sp)
    zen = sp['apparent_zenith'].values.clip(0, 90); azi = sp['azimuth'].values
    tilt = float(m['tilt']); az = float(m['azimuth'] if m['azimuth'] is not None else (180.0 if m['lat'] >= 0 else 0.0))
    r = pvlib.irradiance.get_total_irradiance(tilt, az, zen, azi, cs['dni'], cs['ghi'], cs['dhi'],
                                              dni_extra=pvlib.irradiance.get_extra_radiation(t), model='haydavies')
    aoi = np.nan_to_num(pvlib.irradiance.aoi(tilt, az, zen, azi), nan=90.0)
    ha = np.deg2rad(np.asarray(pvlib.solarposition.hour_angle(t, m['lon'], np.asarray(sp['equation_of_time']))))
    rel = (azi - az + 180) % 360 - 180
    return dict(cs_g=np.nan_to_num(np.asarray(r['poa_global'])).clip(0), cs_b=np.nan_to_num(np.asarray(r['poa_direct'])).clip(0),
                cs_ghi=np.asarray(cs['ghi']).clip(0), elev=sp['apparent_elevation'].values, cos_aoi=np.cos(np.deg2rad(aoi)).clip(0, 1),
                rel_az=rel, ha_sin=np.sin(ha), ha_cos=np.cos(ha), tilt=np.full(len(t), tilt))

for s in CORE + EXT:
    m = META[s]
    d = pd.read_csv(f'{ROOT}/feat/{s}.csv', index_col=0, parse_dates=True).sort_index()
    t = d.index
    g0 = geom(t, m)
    X = d[FEATURES].values.astype(np.float32)
    phys = np.column_stack([d['poa_direct'], d['poa_diffuse'], g0['cos_aoi'], g0['elev'], g0['rel_az'], g0['tilt'],
                            d['temp_air'], d['wind'], d['poa_cs'], g0['cs_b']]).astype(np.float32)
    gap = np.r_[True, (np.diff(t.values).astype('timedelta64[m]').astype(int) != 60)]
    run = np.cumsum(gap) - 1
    pos = pd.Series(np.arange(len(t)), index=t)
    fut_idx = np.full((len(t), H), -1, np.int64); fut_geo = np.zeros((len(t), H, 8), np.float32)
    for h in range(1, H + 1):
        th = t + pd.Timedelta(hours=h)
        j = pos.reindex(th).values
        ok = np.isfinite(j)
        jj = np.where(ok, j, -1).astype(np.int64)
        ok &= (jj >= 0) & (run[np.clip(jj, 0, None)] == run)       # same contiguous daytime run
        fut_idx[:, h - 1] = np.where(ok, jj, -1)
        gh = geom(th, m)
        fut_geo[:, h - 1, :] = np.column_stack([gh['cs_g'], gh['cs_b'], gh['cs_ghi'], gh['elev'], gh['cos_aoi'], gh['rel_az'],
                                                gh['ha_sin'], gh['ha_cos']])
    np.savez_compressed(f'{OUT}/{s}.npz', X=X, y=d['y'].values.astype(np.float32), phys=phys, run=run,
                        day=t.normalize().values.astype('datetime64[D]').astype(np.int64), ts=t.values.astype('datetime64[s]').astype(np.int64),
                        fut_idx=fut_idx, fut_geo=fut_geo,
                        meta=np.array([m['tilt'], m['azimuth'] if m['azimuth'] is not None else 180.0, m['lat']], np.float32))
    print(s, len(t), 'forecast targets available h=1..3:', [(fut_idx[:, h] >= 0).mean().round(2) for h in range(H)], flush=True)
json.dump(dict(CORE=CORE, EXT=EXT, FEATURES=FEATURES, PHYS=['Gb', 'Gd', 'cos_aoi', 'elev', 'rel_az', 'tilt', 'temp_air', 'wind', 'poa_cs', 'cs_b'],
               FUT=['cs_g', 'cs_b', 'cs_ghi', 'elev', 'cos_aoi', 'rel_az', 'ha_sin', 'ha_cos']), open(f'{OUT}/_index.json', 'w'), indent=1)

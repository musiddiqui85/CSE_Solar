"""SOLETE clock correction (ARCHITECTURE_PLAN.md section 22): rebuild SOLETE's arrays with time stamps + 1 h.

Inputs are the stored arrays (the raw files are not on this machine): measured GHI, POA, air temperature and wind from
novel/data/SOLETE.npz, IFS weather from novel/data_wx/raw. Same rows, same targets y.
  1. Control: rebuilding at the ORIGINAL times with the original orientation must reproduce the stored arrays (checks that the
     rebuild from stored arrays is faithful).
  2. Orientation: the harmoniser's fit_orientation (same grid) at the original and at the corrected times.
  3. Corrected arrays: novel/data_fix/<site>.npz (other plants copied unchanged) and novel/data_wx_fix/ifs/SOLETE.npz.
usage: python novel/solete_fix.py
"""
import os, sys, json, shutil
import numpy as np, pandas as pd, pvlib
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, f'{ROOT}/code')
os.environ.setdefault('PV_FEAT', f'{ROOT}/novel/data_wx/_feat_unused')
import features32 as F32
from harmonize32 import fit_orientation
S = 'SOLETE'; NEW = f'{ROOT}/novel/data_fix'; NEWW = f'{ROOT}/novel/data_wx_fix/ifs'; OUT = f'{ROOT}/novel/results/solete_fix'
for d in (NEW, NEWW, OUT): os.makedirs(d, exist_ok=True)
FEAT = json.load(open(f'{ROOT}/novel/data/_index.json'))['FEATURES']; FI = {f: i for i, f in enumerate(FEAT)}
META = {m['site']: m for m in json.load(open(f'{ROOT}/sites/_site_meta.json'))}
LOC = json.load(open(f'{ROOT}/novel/data_wx/site_loc.json'))

def geom(t, m):                                     # novel/prep.py geom(), verbatim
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

def build(z, t, m, ghi, temp, wind, poa):
    """Sensor-style arrays at times t (prep.py logic) from the given weather; returns a dict like the stored npz."""
    m = dict(m); nan = np.full(len(t), np.nan)
    d = pd.DataFrame(dict(p_norm=z['y'], capacity_kw=m['capacity_kw']), index=t)
    fr = F32.build_frame(d, m, ghi, nan, nan, poa, temp, wind).reindex(t)
    X = fr[FEAT].values.astype(np.float32); assert np.isfinite(X).all(), 'builder dropped rows'
    g0 = geom(t, m)
    phys = np.column_stack([fr['poa_direct'], fr['poa_diffuse'], g0['cos_aoi'], g0['elev'], g0['rel_az'], g0['tilt'],
                            fr['temp_air'], fr['wind'], fr['poa_cs'], g0['cs_b']]).astype(np.float32)
    fut_geo = np.zeros_like(z['fut_geo'])
    for h in range(1, fut_geo.shape[1] + 1):
        gh = geom(t + pd.Timedelta(hours=h), m)
        fut_geo[:, h - 1, :] = np.column_stack([gh['cs_g'], gh['cs_b'], gh['cs_ghi'], gh['elev'], gh['cos_aoi'], gh['rel_az'], gh['ha_sin'], gh['ha_cos']])
    out = dict(z); out.update(X=X, phys=phys, fut_geo=fut_geo, ts=t.values.astype('datetime64[s]').astype(np.int64),
                              day=t.normalize().values.astype('datetime64[D]').astype(np.int64),
                              meta=np.array([m['tilt'], m['azimuth'], m['lat']], np.float32))
    return out

def ifs_weather(t_query):
    e = pd.read_csv(f'{ROOT}/novel/data_wx/raw/ifs_{LOC[S]}.csv'); e.index = pd.to_datetime(e.time, utc=True)
    era = pd.read_csv(f'{ROOT}/novel/data_wx/raw/era5_{LOC[S]}.csv'); era.index = pd.to_datetime(era.time, utc=True)
    e = e.reindex(t_query); era = era.reindex(t_query); is_src = e.shortwave_radiation.notna().values
    e = e.where(np.broadcast_to(is_src[:, None], e.shape), era); return e, is_src

def build_ifs(z_sensor, t, m, z_ifs_old, t_query):
    """study9_build.build() for source 'ifs', at times t, weather from t_query."""
    e, is_src = ifs_weather(t_query); mm = dict(m); mm['mount'] = 'fixed'; mm['site'] = S
    d = pd.DataFrame(dict(p_norm=z_sensor['y'], capacity_kw=m['capacity_kw']), index=t); nan = np.full(len(t), np.nan)
    fr = F32.build_frame(d, mm, e.shortwave_radiation.values, e.direct_normal_irradiance.values, e.diffuse_radiation.values,
                         nan, e.temperature_2m.values, e.wind_speed_10m.values).reindex(t)
    Xw = fr[FEAT].values.astype(np.float32); bad = ~np.isfinite(Xw); Xw = np.where(bad, z_sensor['X'], Xw)
    z = dict(z_sensor); z['X'] = Xw
    ph = z['phys'].copy(); ph[:, 0] = fr['poa_direct'].values; ph[:, 1] = fr['poa_diffuse'].values
    ph[:, 6] = fr['temp_air'].values; ph[:, 7] = fr['wind'].values; z['phys'] = np.nan_to_num(ph).astype(np.float32)
    z['wx_src'] = is_src; z['cloud'] = e.cloud_cover.values.astype(np.float32)
    for k in z_ifs_old.files:
        if k not in z: z[k] = z_ifs_old[k]
    return z, int(bad.sum())

def maxdiff(a, b): return {k: float(np.nanmax(np.abs(a[k].astype(float) - b[k].astype(float)))) for k in ('X', 'phys', 'fut_geo')}

def main():
    z = dict(np.load(f'{ROOT}/novel/data/{S}.npz')); m = dict(META[S]); m['site'] = S
    t0 = pd.to_datetime(z['ts'], unit='s', utc=True); t1 = t0 + pd.Timedelta(hours=1)
    X = z['X']; ghi, poa, temp, wind = (X[:, FI[k]].astype(float) for k in ('ghi', 'poa_global', 'temp_air', 'wind'))
    log = {}
    # 1. control: original times, original orientation
    c = build(z, t0, m, ghi, temp, wind, poa); log['control_maxdiff'] = maxdiff(c, z)
    log['control_maxdiff_per_feature'] = {f: float(np.abs(c['X'][:, i] - X[:, i]).max()) for i, f in enumerate(FEAT)}
    # 2. orientation
    to, ao, eo = fit_orientation(ghi, poa, t0, m['lat'], m['lon'], m['alt'])
    tn, an, en = fit_orientation(ghi, poa, t1, m['lat'], m['lon'], m['alt'])
    log['orientation_original_times'] = dict(tilt=to, azimuth=ao, rmse=eo); log['orientation_corrected_times'] = dict(tilt=tn, azimuth=an, rmse=en)
    log['orientation_harmoniser'] = dict(tilt=m['tilt'], azimuth=m['azimuth'])
    # 3. corrected arrays
    mf = dict(m); mf['tilt'], mf['azimuth'] = tn, an
    f = build(z, t1, mf, ghi, temp, wind, poa)
    np.savez_compressed(f'{NEW}/{S}.npz', **f)
    for p in os.listdir(f'{ROOT}/novel/data'):
        if p != f'{S}.npz' and (p.endswith('.npz') or p.endswith('.json')): shutil.copy2(f'{ROOT}/novel/data/{p}', f'{NEW}/{p}')
    zi = np.load(f'{ROOT}/novel/data_wx/ifs/{S}.npz')
    ci, _ = build_ifs(z, t0, m, zi, t0 + pd.Timedelta(minutes=90)); log['ifs_control_maxdiff'] = maxdiff(ci, zi)
    fi, nbad = build_ifs(f, t1, mf, zi, t1 + pd.Timedelta(minutes=30)); log['ifs_bad_cells'] = nbad
    np.savez_compressed(f'{NEWW}/{S}.npz', **fi)
    # what changed (corrected against original), hours with elevation > 10 deg
    up = f['X'][:, FI['elev']] > 10
    log['changed'] = {k: dict(r=float(np.corrcoef(X[up, FI[k]], f['X'][up, FI[k]])[0, 1]), mean_abs_change=float(np.abs(X[up, FI[k]] - f['X'][up, FI[k]]).mean()))
                      for k in ('cos_zen', 'cos_aoi', 'poa_cs', 'kt_poa', 'poa_direct', 'temp_cell')}
    phys = lambda XX: np.clip(XX[:, FI['poa_global']]/1000*(1 - 0.004*(XX[:, FI['temp_cell']] - 25)), 0, 1)
    nr = lambda p: float(100*np.sqrt(np.mean((p - z['y'])**2)))
    log['physical_reference_nrmse_all_hours'] = dict(original=nr(phys(X)), corrected=nr(phys(f['X'])))
    log['r_kt_poa_vs_power_normalised'] = dict(
        original=float(np.corrcoef(X[up, FI['kt_poa']], z['y'][up]/np.maximum(X[up, FI['poa_cs']], 1))[0, 1]),
        corrected=float(np.corrcoef(f['X'][up, FI['kt_poa']], z['y'][up]/np.maximum(f['X'][up, FI['poa_cs']], 1))[0, 1]))
    json.dump(log, open(f'{OUT}/rebuild_log.json', 'w'), indent=1); print(json.dumps(log, indent=1))

if __name__ == '__main__': main()

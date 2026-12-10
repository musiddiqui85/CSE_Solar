import os as _os; _R = _os.environ.get('LOSO_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
"""Location-agnostic features for the 31-plant LOSO study (same 25 features as the 4-site study).

No latitude/longitude/site id reaches the main models: every feature is a dimensionless ratio or a
physical quantity whose meaning is identical at any site. Site descriptors (lat, |lat|, lon, alt, tilt,
mount) are stored in separate columns and used ONLY in the coordinate-ablation experiment.

Changes vs the 4-site features.py:
  * dual-axis trackers (DKASC 1A/1B): surface normal follows the sun (AOI = 0);
  * where GHI and DHI are both measured, DNI = (GHI - DHI)/cos(z) (closure) instead of Erbs;
  * POA-only sites (PVDAQ, Kaggle India): GHI/DNI/DHI recovered from measured POA with GTI-DIRINT;
  * PVOD: a second, ex-ante feature set built from the stations' NWP forecasts (forecasting arm).
"""
import os, json, warnings
import numpy as np, pandas as pd, pvlib
warnings.filterwarnings('ignore')
SRC = os.environ.get('PV_SITES', _R + '/sites')
OUT = os.environ.get('PV_FEAT', _R + '/feat')
os.makedirs(OUT, exist_ok=True); os.makedirs(f'{OUT}_nwp', exist_ok=True)

FEATURES = [
 'poa_global', 'poa_direct', 'poa_diffuse', 'ghi', 'beam_frac',
 'kt', 'kt_poa', 'cs_ghi', 'poa_cs',
 'elev', 'cos_zen', 'cos_aoi', 'airmass',
 'temp_air', 'temp_cell', 'temp_delta', 'wind',
 'declination', 'season', 'ha_sin', 'ha_cos',
 'poa_sq', 'poa_temp', 'kt_elev', 'clearness_ratio',
]
SITE_DESC = ['lat', 'abs_lat', 'lon', 'alt', 'tilt', 'mount_code']
MOUNT_CODE = {'fixed': 0, 'singleaxis': 1, 'dualaxis': 2}

def geometry(t, lat, lon, alt, mount, tilt, azimuth):
    loc = pvlib.location.Location(lat, lon, tz='UTC', altitude=alt)
    sp = loc.get_solarposition(t)
    cs = loc.get_clearsky(t, model='ineichen', solar_position=sp)
    zen = sp['apparent_zenith'].values.clip(0, 90)
    azi = sp['azimuth'].values
    if mount == 'dualaxis':
        s_tilt, s_azi = zen.copy(), azi.copy()
    elif mount == 'singleaxis':
        tr = pvlib.tracking.singleaxis(zen, azi, axis_tilt=0, axis_azimuth=0 if lat >= 0 else 180,
                                       max_angle=90, backtrack=True, gcr=0.35)
        s_tilt = np.nan_to_num(np.asarray(tr['surface_tilt']), nan=0.0)
        s_azi = np.nan_to_num(np.asarray(tr['surface_azimuth']), nan=180.0 if lat >= 0 else 0.0)
    else:
        s_tilt = np.full(len(t), float(tilt))
        s_azi = np.full(len(t), float(azimuth if azimuth is not None else (180.0 if lat >= 0 else 0.0)))
    return sp, cs, zen, azi, s_tilt, s_azi

def build_frame(d, meta, ghi, dni, dhi, poa_meas, temp_air, wind):
    t = d.index
    lat, lon, alt = meta['lat'], meta['lon'], meta['alt']
    mount = meta['mount']; tilt = meta['tilt'] if meta['tilt'] is not None else abs(lat)
    sp, cs, zen, azi, s_tilt, s_azi = geometry(t, lat, lon, alt, mount, tilt, meta.get('azimuth'))
    cosz = np.cos(np.deg2rad(zen))
    dni_extra = np.asarray(pvlib.irradiance.get_extra_radiation(t))
    ghi = np.asarray(ghi, float); dni = np.asarray(dni, float); dhi = np.asarray(dhi, float)
    poa_meas = np.asarray(poa_meas, float)

    # ── POA-only sites: recover GHI/DNI/DHI from measured plane-of-array irradiance
    if np.isfinite(ghi).mean() < 0.5 and np.isfinite(poa_meas).mean() > 0.5:
        aoi0 = pvlib.irradiance.aoi(s_tilt, s_azi, zen, azi)
        try:
            gd = pvlib.irradiance.gti_dirint(pd.Series(poa_meas, index=t), pd.Series(aoi0, index=t), pd.Series(zen, index=t),
                                             pd.Series(azi, index=t), t, s_tilt, s_azi, calculate_gt_90=True, max_iterations=30)
            ghi, dni, dhi = gd['ghi'].values, gd['dni'].values, gd['dhi'].values
        except Exception as e:
            print('   gti_dirint failed:', e)
        bad = ~np.isfinite(ghi)
        if bad.any():   # fall back: same clear-sky index on the horizontal as on the plane
            cg_poa = pvlib.irradiance.get_total_irradiance(s_tilt, s_azi, zen, azi, cs['dni'], cs['ghi'], cs['dhi'])['poa_global']
            ghi = np.where(bad, np.asarray(cs['ghi'])*np.clip(poa_meas/np.maximum(np.asarray(cg_poa), 1), 0, 1.3), ghi)
    ghi = np.clip(np.nan_to_num(ghi), 0, 1500)

    # ── weather-only validity check of the measured diffuse / direct channels (never uses power):
    #    on clear hours (kt > 0.75, elevation > 20 deg) the diffuse fraction must be 0.05-0.40 and
    #    DNI*cos(z) + DHI must close GHI within +-15 %; otherwise the channel is ignored and GHI is decomposed (Erbs)
    have_dhi, have_dni = np.isfinite(dhi), np.isfinite(dni)
    clr = (ghi/np.maximum(np.asarray(cs['ghi']), 1) > 0.75) & (sp['apparent_elevation'].values > 20)
    dhi_ok, dni_ok = True, True
    if have_dhi.mean() > 0.5 and clr.sum() > 50:
        fd = np.nanmedian((dhi/np.maximum(ghi, 1))[clr]); dhi_ok = 0.05 <= fd <= 0.40
    if have_dni.mean() > 0.5 and clr.sum() > 50:
        dh = np.where(have_dhi, dhi, 0)
        clo = np.nanmedian(((dni*cosz + dh)/np.maximum(ghi, 1))[clr]); dni_ok = 0.85 <= clo <= 1.15 and dhi_ok
    if not dhi_ok: have_dhi = np.zeros_like(have_dhi)
    if not dni_ok: have_dni = np.zeros_like(have_dni)
    meta['_dhi_used'], meta['_dni_used'] = bool(have_dhi.mean() > 0.5), bool(have_dni.mean() > 0.5)
    dni_cl = np.where(have_dhi, (ghi - np.nan_to_num(dhi))/np.maximum(cosz, 0.087), np.nan)
    erbs = pvlib.irradiance.erbs(pd.Series(ghi, index=t), pd.Series(zen, index=t), t)
    dni = np.where(have_dni, dni, np.where(have_dhi, dni_cl, erbs['dni'].values))
    dhi = np.where(have_dhi, dhi, np.where(have_dni, ghi - np.nan_to_num(dni)*cosz, erbs['dhi'].values))
    dni = np.clip(np.nan_to_num(dni), 0, 1200); dhi = np.clip(np.nan_to_num(dhi), 0, 900)

    def poa_of(_dni, _ghi, _dhi):
        r = pvlib.irradiance.get_total_irradiance(s_tilt, s_azi, zen, azi, _dni, _ghi, _dhi,
                                                  dni_extra=dni_extra, model='haydavies')
        return tuple(np.nan_to_num(np.asarray(r[k])).clip(0) for k in ['poa_global', 'poa_direct', 'poa_diffuse'])
    mg, mb, md = poa_of(dni, ghi, dhi)
    cg, _, _ = poa_of(np.asarray(cs['dni']), np.asarray(cs['ghi']), np.asarray(cs['dhi']))

    use_meas = np.isfinite(poa_meas) & (poa_meas >= 0) & (poa_meas < 1600)
    poa_g = np.where(use_meas, poa_meas, mg)
    scale = poa_g/np.maximum(mg, 1.0)
    poa_b = (mb*scale).clip(0); poa_b = np.minimum(poa_b, poa_g); poa_d = (poa_g - poa_b).clip(0)
    poa_cs = cg.clip(1e-3); cs_ghi = np.asarray(cs['ghi']).clip(1e-3)

    wind_f = pd.Series(np.asarray(wind, float), index=t).interpolate(limit=3).fillna(1.0).values.clip(0, 40)
    temp_air = np.asarray(temp_air, float)
    tcell = pvlib.temperature.faiman(poa_g, temp_air, wind_f)
    dec = np.rad2deg(pvlib.solarposition.declination_spencer71(t.dayofyear.values))
    ha = np.deg2rad(np.asarray(pvlib.solarposition.hour_angle(t, lon, np.asarray(sp['equation_of_time']))))
    aoi = np.nan_to_num(pvlib.irradiance.aoi(s_tilt, s_azi, zen, azi), nan=90.0)
    elev = sp['apparent_elevation'].values

    f = pd.DataFrame(index=t)
    f['poa_global'], f['poa_direct'], f['poa_diffuse'] = poa_g, poa_b, poa_d
    f['ghi'] = ghi
    f['beam_frac'] = poa_b/np.maximum(poa_g, 1.0)
    f['kt'] = np.clip(ghi/cs_ghi, 0, 1.3)
    f['kt_poa'] = np.clip(poa_g/poa_cs, 0, 1.3)
    f['cs_ghi'], f['poa_cs'] = cs_ghi, poa_cs
    f['elev'] = elev
    f['cos_zen'] = cosz
    f['cos_aoi'] = np.cos(np.deg2rad(aoi)).clip(0, 1)
    f['airmass'] = np.nan_to_num(pvlib.atmosphere.get_relative_airmass(zen), nan=40.0).clip(0, 40)
    f['temp_air'] = temp_air
    f['temp_cell'] = tcell
    f['temp_delta'] = tcell - temp_air
    f['wind'] = wind_f
    f['declination'] = dec
    f['season'] = dec*np.sign(lat)
    f['ha_sin'], f['ha_cos'] = np.sin(ha), np.cos(ha)
    f['poa_sq'] = (poa_g/1000.0)**2
    f['poa_temp'] = (poa_g/1000.0)*tcell
    f['kt_elev'] = f['kt_poa']*np.sin(np.deg2rad(elev.clip(0)))
    f['clearness_ratio'] = np.clip(poa_g/np.maximum(ghi, 1.0), 0, 3)
    f['y'] = d['p_norm'].values
    f['site'] = meta['site']
    f['capacity_kw'] = d['capacity_kw'].values
    f['lat'], f['abs_lat'], f['lon'], f['alt'] = lat, abs(lat), lon, alt
    f['tilt'] = tilt if mount == 'fixed' else -1.0
    f['mount_code'] = MOUNT_CODE[mount]
    f['meas_poa'] = use_meas.astype(int)
    f['dhi_used'], f['dni_used'] = int(meta['_dhi_used']), int(meta['_dni_used'])
    return f.replace([np.inf, -np.inf], np.nan).dropna(subset=FEATURES + ['y'])

if __name__ == '__main__':
    metas = json.load(open(f'{SRC}/_site_meta.json'))
    summary = []
    for m in metas:
        d = pd.read_csv(f"{SRC}/{m['site']}.csv", index_col=0, parse_dates=True).sort_index()
        f = build_frame(d, m, d['ghi'], d['dni'], d['dhi'], d['poa_meas'], d['temp_air'], d['wind'])
        f.to_csv(f"{OUT}/{m['site']}.csv")
        r_poa = np.corrcoef(f.poa_global, f.y)[0, 1]
        phys = np.clip(f.poa_global/1000*(1 - 0.004*(f.temp_cell - 25)), 0, 1)
        r2_phys = 1 - ((f.y - phys)**2).sum()/((f.y - f.y.mean())**2).sum()
        summary.append(dict(site=m['site'], group=m['group'], n=len(f), mount=m['mount'], meas_poa=round(f.meas_poa.mean(), 2),
                            dhi_used=m['_dhi_used'], dni_used=m['_dni_used'],
                            r_poa_y=round(r_poa, 3), phys_r2=round(r2_phys, 3)))
        print(f"{m['site']:9s} {m['group']:4s} n={len(f):>6} {m['mount']:8s} measPOA={f.meas_poa.mean():.0%} DHI={'meas' if m['_dhi_used'] else 'Erbs'} DNI={'meas' if m['_dni_used'] else '-'}  r(POA,y)={r_poa:.3f}  "
              f"untrained-physics R2={r2_phys:.3f}", flush=True)
        # ── ex-ante (NWP) feature set for PVOD stations
        if m['dataset'] == 'PVOD' and 'nwp_ghi' in d:
            dn = d.dropna(subset=['nwp_ghi', 'nwp_temp'])
            fn = build_frame(dn, m, dn['nwp_ghi'].clip(lower=0), np.full(len(dn), np.nan), np.full(len(dn), np.nan),
                             np.full(len(dn), np.nan), dn['nwp_temp'], dn['nwp_wind'])
            fn.to_csv(f"{OUT}_nwp/{m['site']}.csv")
            print(f"          NWP set n={len(fn)}  r(POA_nwp,y)={np.corrcoef(fn.poa_global, fn.y)[0,1]:.3f}", flush=True)
    pd.DataFrame(summary).to_csv(f'{OUT}/_feature_summary.csv', index=False)
    json.dump(dict(FEATURES=FEATURES, SITE_DESC=SITE_DESC), open(f'{OUT}/features.json', 'w'), indent=1)

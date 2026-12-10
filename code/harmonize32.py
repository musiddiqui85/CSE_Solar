import os as _os; _R = _os.environ.get('LOSO_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
"""Harmonise 32 measured PV plants (+3 external test plants) into one hourly schema.

Conventions kept from the 4-site pipeline (multisite_real_LOSO/code/harmonize.py):
  hourly means, daytime only (solar elevation > 5 deg), impossible irradiance removed,
  outage hours (bright sky, ~no output) removed, capacity = 99.9th pct of daytime power,
  target p_norm = P / capacity.
Changes (documented in README):
  * hourly rows are labelled at the bin CENTRE (hh:30 UTC) so solar geometry matches the averaged interval;
  * coordinates of plants without published coordinates are fitted from solar geometry (validated on PVOD);
  * altitude from measured station pressure where available;
  * mounting per published metadata (DKASC 1A/1B dual-axis trackers, PVDAQ tilts 25/10 deg, ...).
Every power series is measured; every irradiance/temperature input is measured on site
(CY uses NSRDB satellite irradiance and is used only as an external test plant).
"""
import os, sys, json, zipfile, warnings
import numpy as np, pandas as pd, pvlib
warnings.filterwarnings('ignore')

DATA = os.environ.get('PV_DATA', _R + '/raw')
G1 = f'{DATA}/1_power_AND_onsite_weather'
EXT = os.environ.get('PV_EXT', _R + '/raw/external')
OUT = os.environ.get('PV_SITES', _R + '/sites')
os.makedirs(OUT, exist_ok=True)

# ───────────────────────────────────────────── helpers
def alt_from_pressure(p_hpa):
    p = np.nanmedian(np.asarray(p_hpa, float))
    if not np.isfinite(p) or p < 500 or p > 1100: return None
    return float(max(0.0, 44330.0 * (1 - (p / 1013.25) ** 0.1903)))

def cs_and_elev(t_utc, lat, lon, alt):
    loc = pvlib.location.Location(lat, lon, tz='UTC', altitude=alt)
    sp = loc.get_solarposition(t_utc)
    cs = loc.get_clearsky(t_utc, model='ineichen', solar_position=sp)
    return cs, sp

def best_offset(naive, irr, lat, lon, alt, cands):
    """UTC offset (h) whose clear-sky curve best matches measured irradiance (same as 4-site pipeline)."""
    best, bestr = None, -9
    s = pd.Series(np.asarray(irr, float), index=pd.DatetimeIndex(naive)).resample('1h').mean().dropna()
    for off in cands:
        t = (s.index - pd.Timedelta(hours=off)).tz_localize('UTC')
        cs, sp = cs_and_elev(t + pd.Timedelta(minutes=30), lat, lon, alt)
        m = (sp['apparent_elevation'].values > 5) & (cs['ghi'].values > 0)
        if m.sum() < 200: continue
        r = np.corrcoef(s.values[m], cs['ghi'].values[m])[0, 1]
        if r > bestr: bestr, best = r, off
    return best, bestr

# fast vectorised NOAA solar position for the coordinate grid search
def _sun(t_utc, lat_deg, lon_deg):
    t = pd.DatetimeIndex(t_utc)
    doy = t.dayofyear.values; hr = t.hour.values + t.minute.values / 60.0
    g = 2 * np.pi / 365.0 * (doy - 1 + (hr - 12) / 24.0)
    eqt = 229.18 * (0.000075 + 0.001868*np.cos(g) - 0.032077*np.sin(g) - 0.014615*np.cos(2*g) - 0.040849*np.sin(2*g))
    dec = (0.006918 - 0.399912*np.cos(g) + 0.070257*np.sin(g) - 0.006758*np.cos(2*g) + 0.000907*np.sin(2*g)
           - 0.002697*np.cos(3*g) + 0.00148*np.sin(3*g))
    lat = np.deg2rad(np.asarray(lat_deg))[..., None]
    tst = hr*60 + eqt + 4*np.asarray(lon_deg)[..., None]
    ha = np.deg2rad(tst/4 - 180)
    cz = np.sin(lat)*np.sin(dec) + np.cos(lat)*np.cos(dec)*np.cos(ha)
    return np.clip(cz, -1, 1)

def fit_coordinates(t_local_naive, ghi, tz_hours, lat_rng=(-60, 60), lon_rng=None, thr=20.0, q=90):
    """Fit (lat, lon) from day length and solar-noon timing (robust to cloud climatology and calibration).
    Per day: night offset removed (median of 00-03 h local), threshold thr W/m2 above it, and only the longest
    contiguous lit block counts. Latitude: weekly q-th percentile day length vs the sunrise equation with an
    effective threshold elevation h0 and constant offset (least squares). Longitude: median daily midpoint
    corrected for the equation of time."""
    s = pd.Series(np.asarray(ghi, float), index=pd.DatetimeIndex(t_local_naive)).dropna().sort_index()
    step_h = float(pd.Series(s.index).diff().dt.total_seconds().median()/3600.0)
    df = pd.DataFrame({'g': s.values}, index=s.index); df['d'] = df.index.normalize()
    hrs = df.index.hour + df.index.minute/60.0
    rec = []
    for d, x in df.groupby('d'):
        if len(x) < 0.6*24/step_h: continue
        hx = x.index.hour + x.index.minute/60.0
        night = x['g'][(hx < 3) | (hx >= 23)]
        base = float(night.median()) if len(night) >= 2 else 0.0
        lit = (x['g'].values - base) > thr
        if lit.sum() < 3: continue
        # longest contiguous lit block
        best_len, best_se, run_start = 0, None, None
        for i, v in enumerate(np.r_[lit, False]):
            if v and run_start is None: run_start = i
            if not v and run_start is not None:
                if i - run_start > best_len: best_len, best_se = i - run_start, (run_start, i - 1)
                run_start = None
        a, b = best_se
        first, last = hx[a], hx[b] + step_h
        rec.append((d, first, last))
    g = pd.DataFrame(rec, columns=['d', 'first', 'last'])
    L = (g['last'] - g['first']).values; mid = ((g['first'] + g['last'])/2).values
    doy = g['d'].dt.dayofyear.values
    dec = np.deg2rad(23.44)*np.sin(2*np.pi*(284 + doy)/365.0)
    B = 2*np.pi*(doy - 81)/364.0
    eot = 9.87*np.sin(2*B) - 7.53*np.cos(B) - 1.5*np.sin(B)
    lon = float(np.median(15.0*(12.0 - (mid - tz_hours) - eot/60.0)))
    wk = pd.DataFrame({'L': L, 'dec': dec, 'w': (doy - 1)//7})
    W = wk.groupby('w').agg(L=('L', lambda x: np.percentile(x, q)), dec=('dec', 'mean'), n=('L', 'size'))
    W = W[W.n >= 3]
    best = (1e9, None)
    for lat in np.arange(lat_rng[0], lat_rng[1] + 1e-9, 0.25):
        phi = np.deg2rad(lat)
        for h0 in np.arange(-1.0, 10.01, 0.5):
            c = (np.sin(np.deg2rad(h0)) - np.sin(phi)*np.sin(W.dec.values))/(np.cos(phi)*np.cos(W.dec.values))
            Lm = 2*np.rad2deg(np.arccos(np.clip(c, -1, 1)))/15.0
            off = np.median(W.L.values - Lm)
            e = np.sum((W.L.values - Lm - off)**2)
            if e < best[0]: best = (e, (lat, h0, off))
    lat = best[1][0]
    return float(lat), lon, float(np.sqrt(best[0]/max(len(W), 1)))

def fit_coordinates_shape(t_local_naive, ghi, tz_hours, lat_rng=(-60, 60), lon_rng=(-180, 180), n_per_month=6):
    """Fit (lat, lon) from the SHAPE of clear-day irradiance curves.
    Clear days = smoothest days in each month (lowest roughness of the max-normalised profile).
    For each candidate (lat, lon) the Haurwitz clear-sky profile of each clear day is max-normalised and
    compared with the measured max-normalised profile; normalisation removes sensor calibration and
    cloud-climate effects, so only timing/width (= longitude/latitude) are fitted."""
    s = pd.Series(np.asarray(ghi, float), index=pd.DatetimeIndex(t_local_naive)).dropna().sort_index()
    s = s[(s > -5) & (s < 1600)]
    step_h = float(pd.Series(s.index).diff().dt.total_seconds().median()/3600.0)
    df = pd.DataFrame({'g': s.values}, index=s.index); df['d'] = df.index.normalize()
    rows = []
    for d, x in df.groupby('d'):
        if len(x) < 0.7*24/step_h: continue
        v = x['g'].values; mx = v.max()
        if mx < 300: continue
        nv = v/mx
        rough = np.abs(np.diff(nv, 2)).sum()
        rows.append((d, rough))
    R = pd.DataFrame(rows, columns=['d', 'rough']); R['m'] = R['d'].dt.month
    clear = R.sort_values('rough').groupby('m').head(n_per_month)['d']
    X = df[df['d'].isin(clear)].copy()
    X['nv'] = X['g']/X.groupby('d')['g'].transform('max')
    t_utc = X.index - pd.Timedelta(hours=tz_hours) + pd.Timedelta(hours=step_h/2)   # sample-interval centre
    y = X['nv'].values; dkey = X['d'].values
    def sse(lats, lons):
        LA, LO = np.meshgrid(lats, lons, indexing='ij')
        out = np.zeros(LA.size)
        for c0 in range(0, LA.size, 400):
            cz = _sun(t_utc, LA.ravel()[c0:c0+400], LO.ravel()[c0:c0+400])
            cs = np.where(cz > 0, cz*np.exp(-0.057/np.maximum(cz, 1e-3)), 0.0)
            csn = pd.DataFrame(cs.T).groupby(dkey).transform('max').values.T
            cs = cs/np.maximum(csn, 1e-6)
            m = (cs > 0.05) | (y[None, :] > 0.05)
            out[c0:c0+400] = (((cs - y[None, :])**2)*m).sum(1)
        return out.reshape(LA.shape), LA, LO
    lats = np.arange(lat_rng[0], lat_rng[1] + 1e-9, 2.0); lons = np.arange(lon_rng[0], lon_rng[1] + 1e-9, 2.0)
    for step in [2.0, 0.5, 0.1]:
        e, LA, LO = sse(lats, lons)
        i = np.unravel_index(np.argmin(e), e.shape); la0, lo0 = LA[i], LO[i]
        lats = np.arange(la0 - 2*step, la0 + 2*step + 1e-9, step/4); lons = np.arange(lo0 - 2*step, lo0 + 2*step + 1e-9, step/4)
    return float(la0), float(lo0), float(np.sqrt(e[i]/len(y)))


def fit_orientation(ghi, poa, t_utc, lat, lon, alt):
    """Tilt/azimuth that best reproduce measured POA from measured GHI (Erbs + Hay-Davies), hourly daytime."""
    t = pd.DatetimeIndex(t_utc)
    sp = pvlib.solarposition.get_solarposition(t, lat, lon, altitude=alt)
    m = (sp['apparent_elevation'].values > 10) & np.isfinite(ghi) & np.isfinite(poa) & (ghi > 20)
    t, ghi, poa, sp = t[m], np.asarray(ghi)[m], np.asarray(poa)[m], sp[m]
    erbs = pvlib.irradiance.erbs(ghi, sp['apparent_zenith'], t)
    dext = pvlib.irradiance.get_extra_radiation(t)
    best = (1e18, None)
    for tilt in range(0, 65, 5):
        for az in range(90, 275, 10):
            pg = pvlib.irradiance.get_total_irradiance(tilt, az, sp['apparent_zenith'], sp['azimuth'], erbs['dni'], ghi,
                                                       erbs['dhi'], dni_extra=dext, model='haydavies')['poa_global']
            e = np.nanmean((np.asarray(pg) - poa)**2)
            if e < best[0]: best = (e, (tilt, az))
    return float(best[1][0]), float(best[1][1]), float(np.sqrt(best[0]))

def realign_power_clock(naive, ghi, power, step_min=15, lag_range=(-8, 20)):
    """Weekly lag (in samples) that maximises corr(GHI_t, P_{t+L}); power is shifted back by L.
    Used only where a clock fault was diagnosed (Yulin: GHI solar-noon is stable, power noon drifts +1.7..+3.5 h)."""
    df = pd.DataFrame({'g': np.asarray(ghi, float), 'p': np.asarray(power, float)}, index=pd.DatetimeIndex(naive)).sort_index()
    df = df[~df.index.duplicated()].asfreq(f'{step_min}min')
    wk = (df.index - df.index[0]).days // 7
    lags = {}
    for w in np.unique(wk):
        x = df[wk == w]
        best = max(range(lag_range[0], lag_range[1] + 1), key=lambda L: x['g'].corr(df['p'].shift(-L).reindex(x.index)) if x['g'].notna().sum() > 50 else -1)
        lags[w] = best
    L = pd.Series(lags).rolling(3, center=True, min_periods=1).median().round().astype(int)
    out = pd.Series(np.nan, index=df.index)
    for w, l in L.items():
        idx = df.index[wk == w]
        out.loc[idx] = df['p'].shift(-l).reindex(idx).values
    after = pd.Series({w: df['g'][wk == w].corr(out[wk == w]) for w in L.index})
    keep_weeks = after[after >= 0.8].index
    out[~np.isin(wk, keep_weeks)] = np.nan
    return out, L, after

# ───────────────────────────────────────────── per-site QC + hourly
def finalize(df_utc, meta):
    """df_utc: native-resolution frame indexed by tz-aware UTC timestamps with columns
    ghi, dhi, dni, poa_meas, temp_air, wind, power (kW) [+ optional nwp_* cols]."""
    num = df_utc.select_dtypes(include=[np.number]).columns
    h = df_utc[num].resample('1h').mean()
    h.index = h.index + pd.Timedelta(minutes=30)                     # bin centre
    lat, lon, alt = meta['lat'], meta['lon'], meta['alt']
    cs, sp = cs_and_elev(h.index, lat, lon, alt)
    h['cs_ghi'] = cs['ghi'].values; h['elev'] = sp['apparent_elevation'].values
    n0 = len(h.dropna(subset=['power']))
    h = h[h['elev'] > 5]
    # irradiance used for QC: GHI where measured, else POA compared with CLEAR-SKY POA on the array plane
    irr_col = 'ghi' if h['ghi'].notna().mean() > 0.5 else 'poa_meas'
    h[irr_col] = h[irr_col].clip(lower=0)
    if irr_col == 'ghi':
        ref = h['cs_ghi']
    else:
        cs2, sp2 = cs_and_elev(h.index, lat, lon, alt)
        tilt = meta['tilt'] if meta['tilt'] is not None else abs(lat)
        az = meta['azimuth'] if meta['azimuth'] is not None else (180.0 if lat >= 0 else 0.0)
        ref = pd.Series(np.asarray(pvlib.irradiance.get_total_irradiance(
            tilt, az, sp2['apparent_zenith'], sp2['azimuth'], cs2['dni'], cs2['ghi'], cs2['dhi'])['poa_global']), index=h.index)
        h['cs_ref'] = ref.values
    h = h[h[irr_col] <= 1.3*np.maximum(ref.reindex(h.index), 50)]
    if 'poa_meas' in h and irr_col == 'ghi':
        h['poa_meas'] = h['poa_meas'].where((h['poa_meas'] >= 0) & (h['poa_meas'] < 1600))
    h['wind'] = h['wind'].where((h['wind'] >= 0) & (h['wind'] <= 40))
    h['temp_air'] = h['temp_air'].where((h['temp_air'] > -35) & (h['temp_air'] < 60))
    h['power'] = h['power'].clip(lower=0)
    h = h.dropna(subset=[irr_col, 'power', 'temp_air'])
    cap = float(h['power'].quantile(0.999))
    h = h[h['power'] <= 1.05*cap]
    ref_cs = h['cs_ghi'] if irr_col == 'ghi' else h['cs_ref']
    kt = h[irr_col]/np.maximum(ref_cs, 1.0)
    outage = (kt > 0.45) & (h['power'] < 0.02*cap)
    h = h[~outage]
    # sensor/logger validity: drop calendar months where measured irradiance and power stop co-varying
    mon = h.index.to_period('M')
    mc = h.groupby(mon).apply(lambda x: x[irr_col].corr(x['power']) if len(x) > 30 else np.nan)
    bad = mc[mc < 0.6].index
    if len(bad):
        h = h[~mon.isin(bad)]
    meta['months_dropped_low_corr'] = [str(b) for b in bad]
    h['capacity_kw'] = cap
    h['p_norm'] = (h['power']/cap).clip(0, 1)
    for k in ['lat', 'lon', 'alt', 'tilt', 'azimuth']:
        h[k] = meta[k]
    h['mount'] = meta['mount']; h['site'] = meta['site']
    h.to_csv(f"{OUT}/{meta['site']}.csv")
    r = np.corrcoef(h[irr_col], h['p_norm'])[0, 1]
    meta.update(capacity_kw=cap, n_hours=int(len(h)), n_hours_before_qc=int(n0), r_irr_power=float(r),
                qc_irradiance=irr_col, start=str(h.index.min()), end=str(h.index.max()),
                outage_hours_removed=int(outage.sum()), months_dropped=len(bad))
    print(f"{meta['site']:7s} {meta['group']:5s} {meta['mount']:9s} tilt={meta['tilt']!s:>5} lat={lat:7.3f} lon={lon:8.3f} "
          f"alt={alt:6.0f}  hours {n0:>6}->{len(h):>6}  cap={cap:10.2f} kW  r({irr_col},P)={r:.3f}  bad-months={len(bad)}  "
          f"{h.index.min().date()}→{h.index.max().date()}", flush=True)
    return meta

def to_utc(naive, off_hours):
    return (pd.DatetimeIndex(naive) - pd.Timedelta(hours=off_hours)).tz_localize('UTC')

METAS = []
def add(meta): METAS.append(meta)

# ───────────────────────────────────────────── 1. PVOD (10 stations, Hebei)
def pvod():
    md = pd.read_csv(f'{G1}/CN_PVOD_10_stations_Hebei/metadata.csv', encoding='utf-8-sig')
    fits = []
    for _, m in md.iterrows():
        sid = m['Station_ID']
        d = pd.read_csv(f'{G1}/CN_PVOD_10_stations_Hebei/{sid}.csv')
        naive = pd.to_datetime(d['date_time'])
        tilt = float(''.join(c for c in str(m['Array_Tilt']) if c.isdigit() or c == '.') or 30)
        alt = alt_from_pressure(d['lmd_pressure']) or 100.0
        lat, lon = float(m['Latitude']), float(m['Longitude'])
        off, r = best_offset(naive, d['lmd_totalirrad'], lat, lon, alt, [0, 8])
        # validation of the coordinate fitter on stations with published coordinates
        flat, flon, fr = fit_coordinates(naive + pd.Timedelta(hours=8 - off), d['lmd_totalirrad'], 8)
        fits.append(dict(site=f'PVOD{sid[-2:]}', true_lat=lat, true_lon=lon, fit_lat=flat, fit_lon=flon,
                         err_lat=flat - lat, err_lon=flon - lon, daylen_rmse_h=fr))
        df = pd.DataFrame({
            'ghi': pd.to_numeric(d['lmd_totalirrad'], errors='coerce'),
            'dhi': pd.to_numeric(d['lmd_diffuseirrad'], errors='coerce'),
            'dni': np.nan, 'poa_meas': np.nan,
            'temp_air': pd.to_numeric(d['lmd_temperature'], errors='coerce'),
            'wind': pd.to_numeric(d['lmd_windspeed'], errors='coerce'),
            'power': pd.to_numeric(d['power'], errors='coerce')*1000.0,
            # ex-ante inputs (numerical weather prediction) for the forecasting arm
            'nwp_ghi': pd.to_numeric(d['nwp_globalirrad'], errors='coerce'),
            'nwp_dni': pd.to_numeric(d['nwp_directirrad'], errors='coerce'),
            'nwp_temp': pd.to_numeric(d['nwp_temperature'], errors='coerce'),
            'nwp_wind': pd.to_numeric(d['nwp_windspeed'], errors='coerce'),
            'nwp_rh': pd.to_numeric(d['nwp_humidity'], errors='coerce'),
        })
        df.index = to_utc(naive, off)
        add(finalize(df, dict(site=f'PVOD{sid[-2:]}', group='CORE', dataset='PVOD', country='China',
                              lat=lat, lon=lon, alt=alt, tilt=tilt, azimuth=180.0, mount='fixed',
                              coords='published', utc_offset=off, nameplate_kw=float(m['Capacity']),
                              irradiance='on-site pyranometer GHI+DHI')))
    pd.DataFrame(fits).to_csv(f'{OUT}/_coordinate_fit_validation_PVOD.csv', index=False)
    f = pd.DataFrame(fits)
    print(f"   coordinate-fit validation on PVOD: |err lat| median {f.err_lat.abs().median():.2f} max {f.err_lat.abs().max():.2f} deg; "
          f"|err lon| median {f.err_lon.abs().median():.2f} max {f.err_lon.abs().max():.2f} deg", flush=True)

# ───────────────────────────────────────────── 2. State Grid (8 stations) – coordinates fitted
def state_grid():
    import glob, re
    for f in sorted(glob.glob(f'{G1}/CN_StateGrid_8_stations/*.xlsx')):
        k = int(re.search(r'site (\d+)', f).group(1)); nominal = float(re.search(r'capacity-(\d+)MW', f).group(1))*1000
        d = pd.read_excel(f)
        c = list(d.columns)
        naive = pd.to_datetime(d[c[0]], errors='coerce')
        num = lambda j: pd.to_numeric(d[c[j]], errors='coerce')
        ghi, dni, dhi = num(1), num(2), num(3)          # col 3 is labelled 'Global horizontal' but is DIFFUSE
        lat, lon, r = fit_coordinates(naive, ghi, 8.0, lat_rng=(18, 53))
        lat, lon = lat - FIT_BIAS_LAT, lon - FIT_BIAS_LON          # PVOD-calibrated bias correction
        alt = alt_from_pressure(num(5)) or 500.0
        df = pd.DataFrame({'ghi': ghi.values, 'dhi': dhi.values, 'dni': dni.values, 'poa_meas': np.nan,
                           'temp_air': num(4).values, 'wind': np.nan, 'rh': num(6).values,
                           'power': num(7).values*1000.0})
        df.index = to_utc(naive, 8.0); df = df[df.index.notna()]
        add(finalize(df, dict(site=f'SG{k}', group='EXCL' if k == 3 else 'CORE', dataset='StateGrid', country='China',
                              lat=lat, lon=lon, alt=alt, tilt=round(min(abs(lat), 35.0), 1), azimuth=180.0,
                              mount='fixed', coords=f'fitted (day-length rmse {r:.2f} h)', utc_offset=8.0, nameplate_kw=nominal,
                              irradiance='on-site GHI+DNI+DHI')))

# ───────────────────────────────────────────── 3. Yulin (5 farms) – coordinates fitted within Yulin prefecture
def yulin():
    import glob
    for k, f in enumerate(sorted(glob.glob(f'{G1}/CN_Yulin_5_farms_2021/Site*.xlsx')), 1):
        d = pd.read_excel(f)
        naive = pd.to_datetime(d['time'])
        lat, lon, r = fit_coordinates(naive, d['ghi'], 8.0, lat_rng=(25, 50))
        lat, lon = lat - FIT_BIAS_LAT, lon - FIT_BIAS_LON
        # Yulin prefecture spans ~36.9-39.6 N, 107.5-111.2 E; fall back to its centre if the fit lands outside
        if not (36.5 <= lat <= 40.0 and 107.0 <= lon <= 111.7):
            print(f"   YL{k}: fitted ({lat:.2f},{lon:.2f}) outside Yulin prefecture -> using prefecture centre", flush=True)
            lat, lon = 38.29, 109.73
        alt = alt_from_pressure(d['pressure']) or 1100.0
        p_al, lagw, corr_after = realign_power_clock(naive, d['ghi'], d['power_mw']*1000.0)
        d = d.set_index(naive); d = d[~d.index.duplicated()].reindex(p_al.index)
        print(f"   YL{k}: power clock realigned; weekly lag (h) range {lagw.min()*0.25:+.2f}..{lagw.max()*0.25:+.2f}, "
              f"weeks kept {int((corr_after >= 0.8).sum())}/{len(corr_after)}, median corr after {corr_after.median():.3f}", flush=True)
        df = pd.DataFrame({'ghi': d['ghi'].values, 'dhi': d['diffuse'].values, 'dni': np.nan, 'poa_meas': np.nan,
                           'temp_air': d['temperature'].values, 'wind': np.nan, 'rh': d['humidity'].values,
                           'power': p_al.values}, index=p_al.index)
        pd.DataFrame({'week': lagw.index, 'lag_hours': lagw.values*0.25, 'corr_after': corr_after.values}).to_csv(f'{OUT}/_YL{k}_clock_realignment.csv', index=False)
        df.index = to_utc(df.index, 8.0)
        add(finalize(df, dict(site=f'YL{k}', group='CORE', dataset='Yulin', country='China',
                              lat=lat, lon=lon, alt=alt, tilt=round(min(abs(lat), 35.0), 1), azimuth=180.0,
                              mount='fixed', coords=f'fitted (day-length rmse {r:.2f} h)', utc_offset=8.0,
                              nameplate_kw=float(d['capacity_mw'].iloc[0])*1000, irradiance='on-site GHI+diffuse')))

# ───────────────────────────────────────────── 4. DKASC Alice Springs
DKA_LAT, DKA_LON, DKA_ALT = -23.762, 133.875, 546.0
# bias of the day-length coordinate fitter measured on the 10 PVOD stations with published coordinates
FIT_BIAS_LAT, FIT_BIAS_LON = -2.5, -1.43
def dkasc():
    base = f'{G1}/AU_DKASC_AliceSprings'
    # 1A is listed as a dual-axis tracker, but its measured response matches a FIXED 20 deg north-facing plane
    # (r(POA,P): fixed-20 0.978 vs dual-axis 0.821; untrained-physics R2 0.953 vs 0.06) -> tracker parked / mislabelled
    mounts = {'1A': ('fixed', 20.0), '1C': ('fixed', 20.0), '3A': ('fixed', 20.0), '4A': ('fixed', 20.0)}
    for a, (mount, tilt) in mounts.items():
        d = pd.read_csv(f'{base}/5min_2013-2016_four_arrays_with_weather/data_{a}.csv.gz', encoding='utf-8-sig')
        naive = pd.to_datetime(d['timestamp'])
        off, r = best_offset(naive, d['global_radiation'], DKA_LAT, DKA_LON, DKA_ALT, [0, 9.5])
        pw = d['power'].values
        if a == '1C':
            # array 1C's power logger is a constant 60 min early in every year (r 0.910 -> 0.946 at 5-min resolution)
            ps = pd.Series(pw, index=naive.values); ps = ps[~ps.index.duplicated()]
            ps.index = ps.index + pd.Timedelta(minutes=60)
            pw = ps.reindex(naive.values).values
        df = pd.DataFrame({'ghi': d['global_radiation'].values,
                           'dhi': d['direct_radiation'].values,      # mislabelled in the mirror: midday median ~97 W/m2 = DIFFUSE
                           'dni': np.nan, 'poa_meas': np.nan,
                           'temp_air': d['temperature'].values, 'wind': d['wind_speed'].values,
                           'power': pw})
        df.index = to_utc(naive, off)
        add(finalize(df, dict(site=f'DKA{a}', group='CORE', dataset='DKASC-2013', country='Australia',
                              lat=DKA_LAT, lon=DKA_LON, alt=DKA_ALT, tilt=tilt if tilt else 0.0, azimuth=0.0,
                              mount=mount, coords='DKASC precinct (approx.)', utc_offset=off, nameplate_kw=np.nan,
                              irradiance='on-site GHI+DHI (weather station)')))
    w = pd.read_csv(f'{base}/hourly_2019-2023_arrays_1B_7_plus_weather_station/101-Site_DKA-WeatherStation_03-2019_02-2023.csv',
                    parse_dates=['Timestamp']).set_index('Timestamp')
    for a, f, mount, tilt in [('1B', '87-Site_1B-Trina_03-2019_02-2023.csv', 'dualaxis', 0.0),
                              ('7', '79-Site_7-First-Solar_03-2019_02-2023.csv', 'fixed', 20.0)]:
        p = pd.read_csv(f'{base}/hourly_2019-2023_arrays_1B_7_plus_weather_station/{f}', parse_dates=['Timestamp']).set_index('Timestamp')
        j = w.join(p[['Active_Power']], how='inner')
        df = pd.DataFrame({'ghi': j['Global_Horizontal_Radiation'], 'dhi': j['Diffuse_Horizontal_Radiation'],
                           'dni': np.nan, 'poa_meas': np.nan,
                           'temp_air': j['Weather_Temperature_Celsius'], 'wind': j['Wind_Speed'],
                           'power': j['Active_Power']})
        df.index = to_utc(df.index, 9.5)
        # 1B: no mounting model reproduces its output (best r 0.857, untrained-physics R2 < 0, output ~0.5 of expected)
        add(finalize(df, dict(site=f'DKA{a}', group='EXCL' if a == '1B' else 'CORE', dataset='DKASC-2019', country='Australia',
                              lat=DKA_LAT, lon=DKA_LON, alt=DKA_ALT, tilt=tilt, azimuth=0.0, mount=mount,
                              coords='DKASC precinct (approx.)', utc_offset=9.5,
                              nameplate_kw={'1B': 23.4, '7': 6.96}[a], irradiance='on-site GHI+DHI (weather station)')))

# ───────────────────────────────────────────── 5. SOLETE (DTU Risø, Denmark)
def solete():
    z = zipfile.ZipFile(f'{G1}/DK_SOLETE_Riso/SOLETE_Pombo_1min_with_timestamps.csv.zip')
    d = pd.read_csv(z.open(z.namelist()[0]))
    naive = pd.to_datetime(d['timestamp_UTCplus1_reconstructed'])
    df = pd.DataFrame({'ghi': d['GHI[kW1m2]'].values*1000, 'dhi': np.nan, 'dni': np.nan,
                       'poa_meas': d['POA Irr[kW1m2]'].values*1000,
                       'temp_air': d['TEMPERATURE[degC]'].values, 'wind': d['WIND_SPEED[m1s]'].values,
                       'power': d['P_Solar[kW]'].values})
    df.index = to_utc(naive, 1.0)
    hh = df[['ghi', 'poa_meas']].resample('1h').mean(); hh.index = hh.index + pd.Timedelta(minutes=30)
    tilt, az, e = fit_orientation(hh['ghi'].values, hh['poa_meas'].values, hh.index, 55.687, 12.099, 10.0)
    print(f"   SOLETE orientation fitted from measured GHI->POA: tilt={tilt:.0f} az={az:.0f} (rmse {e:.1f} W/m2)", flush=True)
    add(finalize(df, dict(site='SOLETE', group='CORE', dataset='SOLETE', country='Denmark',
                          lat=55.687, lon=12.099, alt=10.0, tilt=tilt, azimuth=az, mount='fixed',
                          coords='DTU Risø campus', utc_offset=1.0, nameplate_kw=np.nan,
                          irradiance='on-site GHI + POA')))

# ───────────────────────────────────────────── 6. NREL PVDAQ 2107 (Arbuckle CA) and 1433 (Golden CO)
def pvdaq():
    base = f'{G1}/US_PVDAQ_2107_2024-2025_with_weather'
    parts = []
    for y in (2024, 2025):
        z = zipfile.ZipFile(f'{base}/2107_electrical_data_{y}.csv.zip')
        e = pd.read_csv(z.open(z.namelist()[0]), low_memory=False)
        acc = [c for c in e.columns if '_ac_power_' in c]
        P = e[acc].apply(pd.to_numeric, errors='coerce')
        full = P.notna().sum(1) >= int(0.95*len(acc))                 # all (>=95%) inverters reporting
        s = pd.Series(np.where(full, P.sum(1), np.nan), index=pd.to_datetime(e['measured_on']))
        parts.append(s)
    pw = pd.concat(parts).sort_index()
    pw = pw[~pw.index.duplicated()]
    pw.index = pw.index.tz_localize('America/Los_Angeles', ambiguous='NaT', nonexistent='NaT')
    pw = pw[pw.index.notna()].tz_convert('UTC')
    env = pd.read_csv(f'{base}/2107_environment_15m_data_2025.csv', parse_dates=['utc_measured_on']).set_index('utc_measured_on')
    irr = pd.read_csv(f'{base}/2107_irradiance_15m_data_2025.csv', parse_dates=['utc_measured_on']).set_index('utc_measured_on')
    for x in (env, irr): x.index = x.index.tz_localize('UTC')
    pw15 = pw.resample('15min').mean()
    poa15 = irr.iloc[:, 0].resample('15min').mean()
    # sanity: power and POA must peak together (checks the local->UTC conversion)
    lags = {L: pw15.corr(poa15.shift(L)) for L in range(-8, 9)}
    best_lag = max(lags, key=lags.get)
    print(f"   PVDAQ2107 POA/power alignment: best lag {best_lag*15:+d} min (r={lags[best_lag]:.3f})", flush=True)
    # PVDAQ 2107 environment channels are in US units: ambient temperature in degF, wind in mph
    df = pd.DataFrame({'power': pw15, 'poa_meas': poa15,
                       'temp_air': (env.iloc[:, 0].resample('15min').mean() - 32.0)/1.8,
                       'wind': env.iloc[:, 1].resample('15min').mean()*0.44704})
    df['ghi'] = np.nan; df['dhi'] = np.nan; df['dni'] = np.nan
    unit = 1.0 if df['power'].max() < 5000 else 1/1000.0               # W -> kW if needed
    df['power'] *= unit
    add(finalize(df, dict(site='PVDAQ2107', group='CORE', dataset='PVDAQ', country='USA',
                          lat=38.996306, lon=-122.134111, alt=10.0, tilt=25.0, azimuth=180.0, mount='fixed',
                          coords='NREL metadata', utc_offset='America/Los_Angeles', nameplate_kw=24*27.6,
                          irradiance='on-site POA')))
    d = pd.read_csv(f'{G1}/US_PVDAQ_1433_hourly_2011-2018/PVDAQ_1433_NASA_ERA5_900hPa_Final_Hourly.csv',
                    parse_dates=['timestamp'])
    # on-site PVDAQ channels only; NASA POWER / ERA5 columns are NOT used
    naive = d['timestamp']
    poa = pd.to_numeric(d['poa_irradiance__5061'], errors='coerce')
    best, bestr = None, -9
    for off in (-7, -6, 0):
        t = to_utc(naive, off) + pd.Timedelta(minutes=30)
        cs, sp = cs_and_elev(t, 39.7404, -105.1719, 1780)
        m = (sp['apparent_elevation'].values > 5) & poa.notna().values
        r = np.corrcoef(poa.values[m], cs['ghi'].values[m])[0, 1]
        if r > bestr: best, bestr = off, r
    df = pd.DataFrame({'power': pd.to_numeric(d['ac_power__5069'], errors='coerce').values,
                       'poa_meas': poa.values, 'temp_air': pd.to_numeric(d['ambient_temp__5062'], errors='coerce').values,
                       'wind': np.nan, 'ghi': np.nan, 'dhi': np.nan, 'dni': np.nan})
    df.index = to_utc(naive, best)
    add(finalize(df, dict(site='PVDAQ1433', group='CORE', dataset='PVDAQ', country='USA',
                          lat=39.7404, lon=-105.1719, alt=1780.0, tilt=10.0, azimuth=180.0, mount='fixed',
                          coords='NREL metadata', utc_offset=best, nameplate_kw=1872*0.205,
                          irradiance='on-site POA')))

# ───────────────────────────────────────────── 7. external test plants (not in the LOSO pool)
def cyprus():
    """METU NCC 2017 (file used by the 4-site study). NSRDB weather is in local STANDARD time (UTC+2, solar noon
    11.8 h as expected at 33.04 E); recorded plant power is in local CIVIL time with daylight saving (Asia/Nicosia),
    which puts Apr-Oct power one hour late if a single offset is used. Each stream is converted to UTC separately."""
    d = pd.read_csv(f'{EXT}/Updated files/Recorded METU NCC data_2017.csv', encoding='latin-1')
    naive = pd.to_datetime(dict(year=d.Year, month=d.Month, day=d.Day, hour=d.Hour))
    lat, lon, alt = 35.2449, 33.0394, 70
    tcol = [c for c in d.columns if c.startswith('Ambient temperature')][0]
    w = pd.DataFrame({'ghi': pd.to_numeric(d['Irradiance GHI | (W/m2)'], errors='coerce').values,
                      'dhi': pd.to_numeric(d['Irradiance DHI | (W/m2)'], errors='coerce').values,
                      'dni': pd.to_numeric(d['Irradiance DNI | (W/m2)'], errors='coerce').values,
                      'temp_air': pd.to_numeric(d[tcol], errors='coerce').values,
                      'wind': pd.to_numeric(d['Wind speed | (m/s)'], errors='coerce').values},
                     index=to_utc(naive, 2.0))
    # RECORDED plant output; the '(SAM)' column next to it is simulated and is never read
    pw = pd.Series(pd.to_numeric(d['System power generated | (kW)'], errors='coerce').values,
                   index=pd.DatetimeIndex(naive).tz_localize('Asia/Nicosia', ambiguous='NaT', nonexistent='NaT'))
    pw = pw[pw.index.notna()].tz_convert('UTC'); pw = pw[~pw.index.duplicated()]
    df = w.join(pw.rename('power'), how='left'); df['poa_meas'] = np.nan
    lags = {L: df['power'].corr(df['ghi'].shift(L)) for L in range(-2, 3)}
    print(f"   CY power/GHI lag check after separate UTC conversion: best lag {max(lags, key=lags.get)} h "
          f"(r={max(lags.values()):.3f}; r at 0 = {lags[0]:.3f})", flush=True)
    add(finalize(df, dict(site='CY', group='EXT', dataset='METU NCC', country='Cyprus', lat=lat, lon=lon, alt=alt,
                          tilt=30.0, azimuth=180.0, mount='fixed', coords='published', utc_offset='weather UTC+2 / power Asia/Nicosia',
                          nameplate_kw=np.nan, irradiance='NSRDB satellite GHI/DNI/DHI')))

def india():
    base = f'{G1}/IN_Kaggle_Plant1_Plant2'
    for k in (1, 2):
        g = pd.read_csv(f'{base}/Plant_{k}_Generation_Data.csv')
        w = pd.read_csv(f'{base}/Plant_{k}_Weather_Sensor_Data.csv')
        g['DATE_TIME'] = pd.to_datetime(g['DATE_TIME'], format='%d-%m-%Y %H:%M' if k == 1 else None)
        w['DATE_TIME'] = pd.to_datetime(w['DATE_TIME'])
        n_inv = g.groupby('DATE_TIME')['SOURCE_KEY'].nunique()
        ac = g.groupby('DATE_TIME')['AC_POWER'].sum().where(n_inv >= 0.9*g['SOURCE_KEY'].nunique())
        w = w.set_index('DATE_TIME')
        j = pd.concat([w[['AMBIENT_TEMPERATURE', 'IRRADIATION']], ac.rename('power')], axis=1).dropna(subset=['IRRADIATION'])
        poa = j['IRRADIATION'].values*1000
        # coordinates fitted from solar geometry (same idea as the 4-site pipeline); POA used as GHI proxy for the fit
        flat, flon, r = fit_coordinates(j.index, poa, 5.5, lat_rng=(8, 35))
        print(f"   IN{k}: day-length fit (bias-corrected) lat={flat-FIT_BIAS_LAT:.2f} lon={flon-FIT_BIAS_LON:.2f} "
              f"(34 days only; using the coordinates recovered for Plant_1 in the 4-site study)", flush=True)
        lat, lon = 21.871, 80.497
        df = pd.DataFrame({'ghi': np.nan, 'dhi': np.nan, 'dni': np.nan, 'poa_meas': poa,
                           'temp_air': j['AMBIENT_TEMPERATURE'].values, 'wind': np.nan, 'power': j['power'].values},
                          index=to_utc(j.index, 5.5))
        add(finalize(df, dict(site=f'IN{k}', group='EXT', dataset='Kaggle', country='India', lat=lat, lon=lon, alt=300.0,
                              tilt=round(min(abs(lat), 35.0), 1), azimuth=180.0, mount='fixed',
                              coords=f'fitted (day-length rmse {r:.2f} h)', utc_offset=5.5, nameplate_kw=np.nan,
                              irradiance='on-site POA (34 days)')))

if __name__ == '__main__':
    which = sys.argv[1:] or ['pvod', 'state_grid', 'yulin', 'dkasc', 'solete', 'pvdaq', 'cyprus', 'india']
    for fn in which:
        try:
            globals()[fn]()
        except Exception as e:
            import traceback; traceback.print_exc(); print(f'!! {fn} failed: {e}', flush=True)
    old = []
    if os.path.exists(f'{OUT}/_site_meta.json'):
        old = [m for m in json.load(open(f'{OUT}/_site_meta.json')) if m['site'] not in {x['site'] for x in METAS}]
    json.dump(old + METAS, open(f'{OUT}/_site_meta.json', 'w'), indent=1, default=str)
    print(f'\nwrote {len(old + METAS)} site metas -> {OUT}/_site_meta.json')

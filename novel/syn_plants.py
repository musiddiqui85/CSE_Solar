"""Stage A2 of ARCHITECTURE_PLAN.md: synthetic PV plants for pretraining the in-context model.

Weather sources
  meas   the measured GHI, air temperature and wind of each benchmark plant (GHI decomposed with Erbs), at its location
  era5   ERA5 at each benchmark location (novel/data_wx/raw) and at ~60 extra locations (novel/data_wx/raw_syn)
Each synthetic plant is a random window (1 to 2 years) of one source, with random TRUE properties
  orientation      metadata tilt/azimuth (what features are built from) + a true error (usually small, sometimes large)
  DC/AC ratio      inverter clipping;  inverter efficiency
  temperature      coefficient gamma, Faiman u0/u1 (mounting)
  optics           incidence-angle modifier, low-light loss
  soiling          linear accumulation, random cleanings;  degradation per year
  shading          distant horizon over an azimuth sector (beam removed), near rows at low sun (beam reduced)
  availability     full-outage days, partial-availability blocks of days, curtailment days
  sensor           multiplicative and additive noise; occasionally a one-hour timestamp offset
Processing identical to code/harmonize32.py and code/features32.py: daytime (elevation > 5 deg), capacity = 99.9th
percentile of power, outage hours (kt > 0.45 and power < 2 % of capacity) dropped, y = clip(P / capacity, 0, 1),
features built from the METADATA orientation exactly as for a real plant.

Leakage rule: every plant records its source plant (src_site) and dataset (src_dataset); a fold must drop synthetic plants
whose source is a test plant (LOSO) or a test dataset (LODO).  Extra-location plants have no source plant.
usage: python novel/syn_plants.py --n-meas 20 --n-era5-real 6 --n-era5-extra 12 [--workers 7] [--out novel/data_syn]
output: <out>/<id>.npz (X, y, ts, day, p_phys, meta) and <out>/index.csv (one row per plant: source and true parameters)
"""
import os, sys, json, glob, argparse
import numpy as np, pandas as pd
ROOT = os.environ.get('LOSO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
os.environ.setdefault('PV_FEAT', f'{ROOT}/novel/data_wx/_feat_unused')
sys.path.insert(0, f'{ROOT}/code'); sys.path.insert(0, f'{ROOT}/novel')
import pvlib
import features32 as F32, loso32 as L
FI = {f: i for i, f in enumerate(L.FEATURES)}
DS = {s: L.META[s]['dataset'].replace('-2013', '').replace('-2019', '') for s in L.CORE}

# ───────────────────────────── weather sources
def sources():
    S = []
    for s in L.CORE:                                       # measured weather of each benchmark plant
        m = L.META[s]; S.append(dict(name=f'meas_{s}', kind='meas', src_site=s, src_dataset=DS[s], lat=m['lat'], lon=m['lon'], alt=m['alt'] or 0.0))
    loc = json.load(open(f'{ROOT}/novel/data_wx/site_loc.json'))
    seen = set()
    for s in L.CORE:                                       # ERA5 at benchmark locations (one per location)
        k = loc[s]
        if k in seen or not os.path.exists(f'{ROOT}/novel/data_wx/raw/era5_{k}.csv'): continue
        seen.add(k); m = L.META[s]
        S.append(dict(name=f'era5real_{k}', kind='era5', file=f'{ROOT}/novel/data_wx/raw/era5_{k}.csv', src_site=s, src_dataset=DS[s],
                      lat=m['lat'], lon=m['lon'], alt=m['alt'] or 0.0, shared_sites=[x for x in L.CORE if loc[x] == k]))
    lf = f'{ROOT}/novel/data_wx/raw_syn/locations.json'
    if os.path.exists(lf):
        for k, v in json.load(open(lf)).items():           # ERA5 at extra locations (no benchmark plant nearby)
            S.append(dict(name=f'era5x_{k}', kind='era5', file=f'{ROOT}/novel/data_wx/raw_syn/era5_{k}.csv', src_site='', src_dataset='',
                          lat=v['lat'], lon=v['lon'], alt=v['alt']))
    return S

def load_weather(src):
    """returns DataFrame indexed by interval-centre UTC time, daytime rows only: ghi, dni, dhi, temp, wind"""
    if src['kind'] == 'meas':
        z = np.load(f"{ROOT}/novel/data/{src['src_site']}.npz"); X = z['X']
        t = pd.to_datetime(z['ts'], unit='s', utc=True)
        w = pd.DataFrame(dict(ghi=X[:, FI['ghi']].astype(float), temp=X[:, FI['temp_air']].astype(float), wind=X[:, FI['wind']].astype(float)), index=t)
        w = w[~w.index.duplicated()]
        sp = pvlib.solarposition.get_solarposition(w.index, src['lat'], src['lon'], src['alt'])
        e = pvlib.irradiance.erbs(w.ghi, sp['apparent_zenith'], w.index)
        w['dni'], w['dhi'] = e['dni'].values, e['dhi'].values
        return w
    e = pd.read_csv(src['file']); t = pd.to_datetime(e.time, utc=True) - pd.Timedelta(minutes=30)
    w = pd.DataFrame(dict(ghi=e.shortwave_radiation.values, dni=e.direct_normal_irradiance.values, dhi=e.diffuse_radiation.values,
                          temp=e.temperature_2m.values, wind=e.wind_speed_10m.values), index=t).dropna()
    sp = pvlib.solarposition.get_solarposition(w.index, src['lat'], src['lon'], src['alt'])
    return w[sp['apparent_elevation'].values > 5]

# ───────────────────────────── one plant
def sample_params(rs, lat):
    eq = 180.0 if lat >= 0 else 0.0
    tilt_nom = float(np.clip(abs(lat)*rs.uniform(0.6, 1.1) + rs.normal(0, 3), 3, 60))
    az_nom = eq if rs.rand() < 0.8 else float(eq + rs.choice([-1, 1])*rs.uniform(10, 90))
    big = rs.rand() < 0.15
    p = dict(tilt_nom=round(tilt_nom, 1), az_nom=round(az_nom % 360, 1),
             d_tilt=float(rs.normal(0, 8 if big else 3)), d_az=float(rs.normal(0, 30 if big else 6)),
             ilr=float(rs.uniform(1.0, 1.2) if rs.rand() < 0.8 else rs.uniform(1.2, 1.45)), eta_inv=float(rs.uniform(0.95, 0.985)),
             gamma=float(rs.uniform(-0.0045, -0.0025)), u0=float(rs.uniform(18, 32)), u1=float(rs.uniform(3, 9)),
             iam_b=float(rs.uniform(0.03, 0.07)), k_lowlight=float(rs.uniform(0, 0.03)), derate=float(rs.uniform(0.80, 0.98)),
             soil_rate=float(rs.choice([0, rs.uniform(0, 0.003)], p=[0.3, 0.7])), clean_days=float(rs.uniform(10, 120)), soil_max=float(rs.uniform(0.03, 0.2)),
             degr=float(rs.uniform(0, 0.01)),
             hor=bool(rs.rand() < 0.4), hor_h=float(rs.uniform(4, 20)), hor_az=float(rs.uniform(0, 360)), hor_w=float(rs.uniform(30, 140)),
             rowshade=bool(rs.rand() < 0.3), rows_e=float(rs.uniform(8, 22)), rows_f=float(rs.uniform(0.3, 0.9)),
             p_out=float(rs.choice([0, rs.uniform(0, 0.015)], p=[0.4, 0.6])), p_part=float(rs.choice([0, rs.uniform(0, 0.02)], p=[0.5, 0.5])),
             part_len=float(rs.uniform(2, 30)), p_curt=float(rs.choice([0, rs.uniform(0, 0.04)], p=[0.6, 0.4])),
             noise=float(rs.uniform(0.005, 0.03)),
             mis_bias=float(rs.normal(0, 0.04)), mis_drift=float(rs.normal(0, 0.02)), sig_d=float(np.exp(rs.uniform(np.log(0.005), np.log(0.6)))),
             sig_h=float(np.exp(rs.uniform(np.log(0.01), np.log(0.3)))), phi_h=float(rs.uniform(0.5, 0.9)), sig_dfrac=float(rs.uniform(0.0, 0.35)),
             t_bias=float(rs.normal(0, 1.5)), perez=bool(rs.rand() < 0.7), dfrac_bias=float(rs.normal(0, 0.2)), soil_winter=float(rs.uniform(0, 3)), k_am=float(rs.uniform(0, 0.03)),
             p_snow=float(rs.choice([0, rs.uniform(0.1, 0.6)], p=[0.5, 0.5])), snow_days=float(rs.uniform(1, 6)),
             bad=bool(rs.rand() < 0.06), bad_len=float(rs.uniform(30, 150)), bad_f=float(rs.uniform(0.3, 0.7)), shift_h=int(rs.choice([0, -1, 1], p=[0.94, 0.03, 0.03])))
    return p

def true_weather(w, sp, cs, p, rs):
    """the irradiance the ARRAY receives, from the irradiance the SENSOR (or reanalysis) reports: a calibration bias and drift,
    a day-level and an AR(1) hour-level multiplicative mismatch that grows with broken cloud, a perturbed diffuse fraction,
    and an air-temperature offset.  Features are built from the reported weather, power from this one."""
    t = w.index; n = len(t); days = (t - t[0]).days.values
    kt = np.clip(w.ghi.values/np.maximum(cs['ghi'].values, 1), 0, 1.2)
    cl = 0.3 + 2.8*np.clip(kt, 0, 1)*(1 - np.clip(kt, 0, 1))
    ud, inv = np.unique(days, return_inverse=True)
    ed = rs.normal(0, p['sig_d'], len(ud))[inv]
    eh = np.zeros(n); z = rs.normal(0, p['sig_h']*np.sqrt(1 - p['phi_h']**2), n); z0 = rs.normal(0, p['sig_h'], n)
    for i in range(n):                                     # stationary AR(1) within each day, restarted every morning
        eh[i] = p['phi_h']*eh[i - 1] + z[i] if i and days[i] == days[i - 1] else z0[i]
    m = np.exp(p['mis_bias'] + p['mis_drift']*days/365.25 + cl*(ed + eh))
    ghi = w.ghi.values*m
    fd = np.clip(w.dhi.values/np.maximum(w.ghi.values, 1)*np.exp(p['dfrac_bias'] + rs.normal(0, p['sig_dfrac'], len(ud))[inv]), 0.03, 1)
    dhi = np.minimum(ghi*fd, ghi)
    cz = np.cos(np.deg2rad(sp['apparent_zenith'].values)).clip(0.087)
    dni = ((ghi - dhi)/cz).clip(0, 1200)
    return pd.DataFrame(dict(ghi=ghi, dni=dni, dhi=dhi, temp=w.temp.values + p['t_bias'], wind=w.wind.values), index=t)

def simulate(w, src, p, rs):
    t = w.index; lat, lon, alt = src['lat'], src['lon'], src['alt']
    loc = pvlib.location.Location(lat, lon, altitude=alt)
    sp = loc.get_solarposition(t); zen = sp['apparent_zenith'].values; azi = sp['azimuth'].values
    elev = 90 - zen
    w = true_weather(w, sp, loc.get_clearsky(t, solar_position=sp), p, rs)
    tilt, az = float(np.clip(p['tilt_nom'] + p['d_tilt'], 0, 75)), (p['az_nom'] + p['d_az']) % 360
    aoi = pvlib.irradiance.aoi(tilt, az, zen, azi)
    poa = pvlib.irradiance.get_total_irradiance(tilt, az, zen, azi, w.dni.values, w.ghi.values, w.dhi.values,
                                                dni_extra=pvlib.irradiance.get_extra_radiation(t).values,
                                                airmass=pvlib.atmosphere.get_relative_airmass(zen),
                                                model='perez' if p['perez'] else 'haydavies')   # the array need not follow the features' model
    beam = np.nan_to_num(np.asarray(poa['poa_direct'])).clip(0); diff = np.nan_to_num(np.asarray(poa['poa_diffuse'])).clip(0)
    if p['hor']:
        d = np.abs((azi - p['hor_az'] + 180) % 360 - 180); h = p['hor_h']*np.clip(1 - d/(p['hor_w']/2), 0, 1)
        beam = np.where(elev < h, 0.0, beam)
    if p['rowshade']: beam = np.where(elev < p['rows_e'], beam*(1 - p['rows_f']*(1 - elev/p['rows_e'])), beam)
    beam = beam*pvlib.iam.ashrae(np.nan_to_num(aoi, nan=90), p['iam_b'])
    g = (beam + 0.97*diff).clip(0)
    tc = pvlib.temperature.faiman(g, w.temp.values, w.wind.values, u0=p['u0'], u1=p['u1'])
    days = (t - t[0]).days.values
    soil = np.zeros(len(t))
    if p['soil_rate'] > 0:                                  # accumulation with cleanings at random intervals
        ud = np.unique(days); acc, lvl = {}, 0.0; nxt = rs.exponential(p['clean_days'])
        tday = pd.Series(w.temp.values, index=days).groupby(level=0).mean(); tmed = tday.median()
        for dday in ud:
            if dday >= nxt: lvl = 0.0; nxt = dday + rs.exponential(p['clean_days'])
            rate = p['soil_rate']*(1 + p['soil_winter']*(tday.get(dday, tmed) < tmed))     # dry-season (cold) dust
            lvl = min(lvl + rate, p['soil_max']); acc[dday] = lvl
        soil = np.array([acc[x] for x in days])
    ll = 1 + p['k_lowlight']*np.log(np.clip(g, 20, None)/1000)
    am = np.nan_to_num(pvlib.atmosphere.get_relative_airmass(zen), nan=38).clip(1, 38)
    ll = ll*np.clip(1 - p['k_am']*(am - 1.5), 0.7, 1.02)               # spectral loss at high air mass (low winter sun)
    pdc = g/1000*(1 + p['gamma']*(tc - 25))*ll*p['derate']*(1 - soil)*(1 - p['degr']*days/365.25)
    pac = np.minimum(p['eta_inv']*pdc, 1/p['ilr']).clip(0)
    ud = np.unique(days); A = {}
    out = set(ud[rs.rand(len(ud)) < p['p_out']])
    part = {}
    for dday in ud:
        if rs.rand() < p['p_part']:
            f = rs.uniform(0.4, 0.95); n = int(rs.geometric(1/p['part_len']))
            for k in range(n): part[dday + k] = f
    curt = set(ud[rs.rand(len(ud)) < p['p_curt']]); clev = {dday: rs.uniform(0.4, 0.9) for dday in curt}
    if p['bad']:                                           # a long stretch of partial availability (PVOD09-like)
        b0 = int(rs.uniform(0, max(1, ud[-1] - p['bad_len'])))
        for dday in range(b0, b0 + int(p['bad_len'])): part[dday] = p['bad_f']
    snow = {}
    if p['p_snow'] > 0:                                    # snow cover on cold days, melting over a few days
        dT = pd.Series(w.temp.values, index=days).groupby(level=0).mean()
        for dday, tm in dT.items():
            if tm < 0.5 and rs.rand() < p['p_snow']:
                c = rs.uniform(0.3, 1.0)
                for k in range(int(rs.geometric(1/p['snow_days']))): snow[dday + k] = max(snow.get(dday + k, 0), c*(1 - k/8))
    av = np.array([0.0 if x in out else part.get(x, 1.0)*(1 - min(snow.get(x, 0.0), 1.0)) for x in days])
    pac = pac*av
    cmask = np.isin(days, list(curt))
    if cmask.any(): pac = np.where(cmask, np.minimum(pac, np.array([clev.get(x, 1) for x in days])*pac.max()), pac)
    pac = (pac*(1 + rs.normal(0, p['noise'], len(t))) + rs.normal(0, 0.003, len(t))).clip(0)
    P = pd.Series(pac, index=t)
    if p['shift_h']: P = P.reindex(t - pd.Timedelta(hours=p['shift_h'])).fillna(0.0).set_axis(t)
    return P.values

def make_plant(args):
    i, src, seed, out = args
    f = f'{out}/{i}.npz'
    if os.path.exists(f): return None
    rs = np.random.RandomState(seed)
    w = load_weather(src)
    span = (w.index[-1] - w.index[0]).days
    win = int(rs.uniform(365, 730))
    if span > win:
        a = w.index[0] + pd.Timedelta(days=int(rs.uniform(0, span - win))); w = w[(w.index >= a) & (w.index < a + pd.Timedelta(days=win))]
    if len(w) < 1000: return None
    p = sample_params(rs, src['lat'])
    P = simulate(w, src, p, rs)
    cap = float(np.quantile(P, 0.999))
    if cap <= 0: return None
    meta = dict(lat=src['lat'], lon=src['lon'], alt=src['alt'], mount='fixed', tilt=p['tilt_nom'], azimuth=p['az_nom'], site=i)
    d = pd.DataFrame(dict(p_norm=P/cap, capacity_kw=1.0), index=w.index)
    nan = np.full(len(w), np.nan)
    fr = F32.build_frame(d, meta, w.ghi.values, w.dni.values, w.dhi.values, nan, w.temp.values, w.wind.values).reindex(w.index)
    X = fr[L.FEATURES].values.astype(np.float32)
    ok = np.isfinite(X).all(1) & ~((fr['kt'].values > 0.45) & (P < 0.02*cap))      # harmonize32 outage-hour rule
    X, y, t = X[ok], np.clip(P[ok]/cap, 0, 1).astype(np.float32), w.index[ok]
    ts = (t.asi8//10**9).astype(np.int64)
    ph = np.clip(X[:, FI['poa_global']]/1000*(1 - 0.004*(X[:, FI['temp_cell']] - 25)), 0, 1).astype(np.float32)
    np.savez_compressed(f, X=X, y=y, ts=ts, day=ts//86400, p_phys=ph, meta=np.array([p['tilt_nom'], p['az_nom'], src['lat']], np.float32))
    return dict(id=i, source=src['name'], kind=src['kind'], src_site=src['src_site'], src_dataset=src['src_dataset'],
                shared_sites=','.join(src.get('shared_sites', [src['src_site']] if src['src_site'] else [])),
                lat=src['lat'], lon=src['lon'], rows=int(len(y)), start=str(t[0].date()), end=str(t[-1].date()), **p)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n-meas', type=int, default=20); ap.add_argument('--n-era5-real', type=int, default=6)
    ap.add_argument('--n-era5-extra', type=int, default=12); ap.add_argument('--workers', type=int, default=7)
    ap.add_argument('--out', default=f'{ROOT}/novel/data_syn'); ap.add_argument('--seed', type=int, default=2026); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    S = sources(); jobs = []; n = 0
    for k, src in enumerate(S):
        reps = a.n_meas if src['kind'] == 'meas' else (a.n_era5_real if src['name'].startswith('era5real') else a.n_era5_extra)
        for r in range(reps): jobs.append((f'syn{n:05d}', src, a.seed*1000 + n, a.out)); n += 1
    print(len(S), 'sources,', len(jobs), 'plants', flush=True)
    from multiprocessing import Pool
    rows = []
    with Pool(a.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(make_plant, jobs, chunksize=4)):
            if r: rows.append(r)
            if k % 100 == 0: print(k, flush=True)
    idx_f = f'{a.out}/index.csv'
    old = pd.read_csv(idx_f) if os.path.exists(idx_f) else pd.DataFrame()
    I = pd.concat([old, pd.DataFrame(rows)]).drop_duplicates('id').sort_values('id'); I.to_csv(idx_f, index=False)
    print('plants in index:', len(I), I.groupby('kind').size().to_dict())

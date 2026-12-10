"""Evidence for the dataset errata (PAPER_PLAN.md section 2.4 item 7). Uses only measured irradiance (never power) and
independent references: ERA5 reanalysis (Open-Meteo archive) and clear-sky irradiance from solar geometry (pvlib).

1. Yulin year.  Daily sums of measured GHI against ERA5 at the same hours shifted by d days, d = -1096..+1096 (3 years either
   way).  A control plant (PVOD00) goes through the same scan.  Extra ERA5 years are cached in
   novel/data_wx/raw/era5scan_<site>.csv (shortwave radiation only).
2. SOLETE clock.  Hourly measured GHI against (a) ERA5 GHI and (b) clear-sky GHI, with the timestamps shifted by
   -3..+3 h; per season for ERA5.  Every other core plant goes through the same ERA5 scan as a control.
Conventions as in novel/study9_build.py: the benchmark's timestamps are interval centres; ERA5 values are hour-ending means,
so the ERA5 hour ending at ts + 30 min (+ shift) is used.
Outputs: novel/results/errata/{yulin_year_scan.csv, clock_scan.csv, summary.md}; paper/tables/errata.{md,csv}.
Rows 3-7 of the paper table are faults found and corrected while harmonising the raw files (code/harmonize32.py); the raw
files are not on this machine, so their numbers are quoted from the harmoniser's diagnostics, not recomputed here.
usage: python novel/errata.py [--table]      (--table: rebuild the paper table from the saved scans, no download)
"""
import os, sys, json, time, urllib.request, urllib.parse
import numpy as np, pandas as pd, pvlib
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, f'{ROOT}/code'); import loso32 as L
FEAT = json.load(open(f'{ROOT}/novel/data/_index.json'))['FEATURES']; GHI = FEAT.index('ghi')
RAW = f'{ROOT}/novel/data_wx/raw'; LOC = json.load(open(f'{ROOT}/novel/data_wx/site_loc.json'))
OUT = f'{ROOT}/novel/results/errata'; os.makedirs(OUT, exist_ok=True)
URL = 'https://archive-api.open-meteo.com/v1/archive'

def measured(s):
    z = np.load(f'{ROOT}/novel/data/{s}.npz')
    return pd.Series(z['X'][:, GHI].astype(float), index=pd.to_datetime(z['ts'], unit='s', utc=True))

def era5_scan_file(s, a, b):
    f = f'{RAW}/era5scan_{s}.csv'
    if os.path.exists(f):
        e = pd.read_csv(f); e.index = pd.to_datetime(e.time, utc=True); return e.shortwave_radiation
    m = L.META[s]; parts = []
    for y0 in range(a.year, b.year + 1):
        x, y = max(a, pd.Timestamp(f'{y0}-01-01', tz='UTC')), min(b, pd.Timestamp(f'{y0}-12-31', tz='UTC'))
        q = dict(latitude=f"{m['lat']:.3f}", longitude=f"{m['lon']:.3f}", start_date=str(x.date()), end_date=str(y.date()),
                 hourly='shortwave_radiation', models='era5', timezone='UTC')
        for k in range(6):
            try:
                with urllib.request.urlopen(URL + '?' + urllib.parse.urlencode(q), timeout=120) as r: j = json.load(r); break
            except Exception as ex:
                print('   retry', k, ex, flush=True); time.sleep(20*(k + 1))
        else: raise RuntimeError('download failed')
        parts.append(pd.DataFrame(j['hourly'])); time.sleep(1)
    d = pd.concat(parts).drop_duplicates('time'); d.to_csv(f, index=False); print('downloaded', s, len(d), 'hours', flush=True)
    return era5_scan_file(s, a, b)

def year_scan(s):
    g = measured(s); t = g.index
    a = (t.min() - pd.Timedelta(days=1100)).normalize(); b = min((t.max() + pd.Timedelta(days=1100)).normalize(), pd.Timestamp('2025-12-31', tz='UTC'))
    a = max(a, pd.Timestamp('1950-01-01', tz='UTC'))
    e = era5_scan_file(s, a, b); day = t.floor('D'); md = g.groupby(day).sum(); rows = []
    for d in range(-1096, 1097):
        v = e.reindex(t + pd.Timedelta(minutes=30) + pd.Timedelta(days=d)).values
        ok = ~np.isnan(v)
        if ok.mean() < 0.9: continue
        ed = pd.Series(v[ok]).groupby(day[ok]).sum(); x = md.reindex(ed.index)
        rows.append(dict(site=s, offset_days=d, days=len(ed), r_daily=float(np.corrcoef(x, ed)[0, 1])))
    return pd.DataFrame(rows)

def clock_scan(s):
    g = measured(s); t = g.index; m = L.META[s]; rows = []
    off = -731 if m['dataset'] == 'Yulin' else 0
    e = pd.read_csv(f'{RAW}/era5_{LOC[s]}.csv'); e.index = pd.to_datetime(e.time, utc=True); e = e.shortwave_radiation
    loc = pvlib.location.Location(m['lat'], m['lon'], altitude=m.get('alt', 0) or 0)
    season = np.array(['DJF', 'DJF', 'MAM', 'MAM', 'MAM', 'JJA', 'JJA', 'JJA', 'SON', 'SON', 'SON', 'DJF'])[t.month - 1]
    if m['lat'] < 0: season = pd.Series(season).map(dict(DJF='JJA', JJA='DJF', MAM='SON', SON='MAM')).values   # local seasons
    for h in range(-3, 4):
        v = e.reindex(t + pd.Timedelta(minutes=30 + 60*h) + pd.Timedelta(days=off)).values
        cs = loc.get_clearsky(t + pd.Timedelta(hours=h), model='ineichen')['ghi'].values
        ok = ~np.isnan(v)
        r = dict(site=s, dataset=m['dataset'], shift_h=h, r_era5=float(np.corrcoef(g.values[ok], v[ok])[0, 1]),
                 r_clearsky=float(np.corrcoef(g.values, cs)[0, 1]))
        for se in ('DJF', 'MAM', 'JJA', 'SON'):
            k = ok & (season == se)
            r[f'r_era5_{se}'] = float(np.corrcoef(g.values[k], v[k])[0, 1]) if k.sum() > 100 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)

def main():
    Y = pd.concat([year_scan(s) for s in ['YL1', 'YL2', 'YL3', 'YL4', 'YL5', 'PVOD00']]); Y.to_csv(f'{OUT}/yulin_year_scan.csv', index=False)
    C = pd.concat([clock_scan(s) for s in L.CORE]); C.to_csv(f'{OUT}/clock_scan.csv', index=False)
    txt = ['# Dataset errata: evidence (novel/errata.py)\n', '\n## 1. Yulin year (daily GHI sums against ERA5 shifted by d days)\n']
    ys = []
    for s, g in Y.groupby('site', sort=False):
        b = g.loc[g.r_daily.idxmax()]; far = g[(g.offset_days - b.offset_days).abs() > 3]
        z = g[g.offset_days == 0]
        ys.append(dict(site=s, offsets_scanned=len(g), best_offset_days=int(b.offset_days), r_best=b.r_daily, days=int(b.days),
                       r_at_0=float(z.r_daily.iat[0]) if len(z) else np.nan, best_other_offset=int(far.loc[far.r_daily.idxmax()].offset_days),
                       r_best_other=far.r_daily.max()))
    txt.append(pd.DataFrame(ys).to_markdown(index=False, floatfmt='.3f'))
    txt.append('\nbest_other: highest r more than 3 days away from the best offset. PVOD00 is a control plant.\n')
    txt.append('\n## 2. Clock shift (hourly GHI against ERA5 and clear-sky GHI, timestamps shifted by h hours)\n')
    cs = []
    for s, g in C.groupby('site', sort=False):
        i, j = g.r_era5.idxmax(), g.r_clearsky.idxmax()
        z = g[g.shift_h == 0].iloc[0]; be = g.loc[g.r_era5.idxmax()]
        cs.append(dict(site=s, dataset=g.dataset.iat[0], best_shift_era5=int(g.shift_h[i]), r_era5_0=z.r_era5, r_era5_best=be.r_era5,
                       best_shift_clearsky=int(g.shift_h[j]), r_cs_0=z.r_clearsky, r_cs_best=g.r_clearsky.max(),
                       seasons_best_at_best=int(sum(g.loc[g[f'r_era5_{se}'].idxmax(), 'shift_h'] == be.shift_h
                                                    for se in ('DJF', 'MAM', 'JJA', 'SON') if g[f'r_era5_{se}'].notna().any())),
                       seasons=int(sum(g[f'r_era5_{se}'].notna().any() for se in ('DJF', 'MAM', 'JJA', 'SON')))))
    txt.append(pd.DataFrame(cs).to_markdown(index=False, floatfmt='.3f'))
    so = C[C.site == 'SOLETE'].set_index('shift_h')
    txt.append('\n### SOLETE by season (r with ERA5)\n'); txt.append(so[['r_era5', 'r_era5_DJF', 'r_era5_MAM', 'r_era5_JJA', 'r_era5_SON', 'r_clearsky']].to_markdown(floatfmt='.3f'))
    open(f'{OUT}/summary.md', 'w', encoding='utf-8').write('\n'.join(txt) + '\n'); print('\n'.join(txt))

def table():
    Y = pd.read_csv(f'{OUT}/yulin_year_scan.csv'); C = pd.read_csv(f'{OUT}/clock_scan.csv')
    yl = Y[Y.site.str.startswith('YL')]; best = yl.loc[yl.groupby('site').r_daily.idxmax()]
    assert (best.offset_days == -731).all()
    at0 = yl[yl.offset_days == 0].r_daily
    other = pd.concat([g[(g.offset_days + 731).abs() > 3].r_daily for _, g in yl.groupby('site')])
    ctl = Y[Y.site == 'PVOD00']; cb = ctl.loc[ctl.r_daily.idxmax()]
    so = C[C.site == 'SOLETE'].set_index('shift_h'); rest = C[C.site != 'SOLETE']
    be = rest.loc[rest.groupby('site').r_era5.idxmax()]; bc = rest.loc[rest.groupby('site').r_clearsky.idxmax()]
    n_rest = rest.site.nunique(); n0_e = int((be.shift_h == 0).sum()); n0_c = int((bc.shift_h == 0).sum())
    seas = [so[f'r_era5_{q}'].idxmax() for q in ('DJF', 'MAM', 'JJA', 'SON')]; assert seas == [1]*4
    f2 = lambda v: f'{v:.2f}'
    odd = None
    for s_, g in rest.groupby('site'):
        g = g.set_index('shift_h')
        if g.r_era5.idxmax() != 0:
            assert odd is None and g.r_era5.max() - g.r_era5[0] < 0.001 and g.r_clearsky.idxmax() == 0, s_
            odd = pd.Series(dict(site=s_, r0=g.r_era5[0], r1=g.r_era5.max()))
    rows = [
        dict(dataset='Yulin', plants='YL1-YL5', issue='Timestamps say 2021; the data are from 2019 (731 days earlier, same calendar dates).',
             evidence=(f'Daily GHI sums against ERA5: best match at -731 days at all five plants (r {f2(best.r_daily.min())}-{f2(best.r_daily.max())}); '
                       f'r {f2(at0.min())}-{f2(at0.max())} at the stated dates and at most {f2(other.max())} at any other offset within 3 years. '
                       f'Control plant PVOD00: best at {int(cb.offset_days)} days (r {f2(cb.r_daily)}).'),
             handling='Downloaded weather (ERA5, IFS) fetched for 2019.', effect='None on sensor-input results: dates and solar geometry are unchanged.',
             checked='recomputed (novel/errata.py)'),
        dict(dataset='SOLETE', plants='SOLETE', issue='Timestamps labelled UTC+1 behave as UTC: after conversion they are one hour early.',
             evidence=(f'Measured GHI matches ERA5 best 1 h later (r {so.r_era5[1]:.3f} against {so.r_era5[0]:.3f}) in all four seasons, so not daylight '
                       f'saving; it also matches clear-sky GHI from solar geometry best 1 h later (r {so.r_clearsky[1]:.3f} against {so.r_clearsky[0]:.3f}). '
                       f'Best shift 0 h at {n0_e} of the other {n_rest} plants against ERA5 and {n0_c} of {n_rest} against clear sky'
                       + (f' (the exception, {odd.site}, is a tie: r {odd.r0:.3f} at 0 h and {odd.r1:.3f} at +1 h, and clear sky gives 0 h).' if odd is not None else '.')),
             handling='Downloaded weather aligned 1 h later.',
             effect='Not corrected in the sensor-input benchmark: solar-geometry features at this one plant are 1 h off. Measured irradiance and power share the logger clock, so they agree with each other.',
             checked='recomputed (novel/errata.py)'),
        dict(dataset='Yulin', plants='YL1-YL5', issue='Power-logger clock drifts against the irradiance logger.',
             evidence='GHI solar noon is stable; power solar noon drifts by +1.7 to +3.5 h.',
             handling='Power shifted back week by week to match GHI; weeks with r < 0.8 after alignment dropped.', effect='Corrected.',
             checked='harmoniser diagnostic'),
        dict(dataset='DKASC 2013', plants='DKA1A', issue='Listed as a dual-axis tracker; behaves as a fixed 20 deg north-facing plane (tracker parked or mislabelled).',
             evidence='r(POA, power) 0.978 for fixed 20 deg against 0.821 for dual-axis; untrained physical model R2 0.953 against 0.06.',
             handling='Modelled as fixed, 20 deg, north-facing.', effect='Corrected.', checked='harmoniser diagnostic'),
        dict(dataset='DKASC 2013', plants='DKA1C', issue='Power logger a constant 60 min early in every year.',
             evidence='r(GHI, power) at 5-min resolution 0.910 before and 0.946 after a 60-min shift.',
             handling='Power shifted 60 min later.', effect='Corrected.', checked='harmoniser diagnostic'),
        dict(dataset='DKASC 2013', plants='DKA1A, 1C, 3A, 4A', issue="The column 'direct_radiation' in the copy used here holds diffuse irradiance.",
             evidence='Midday median about 97 W/m2, the size of diffuse, not direct, irradiance.',
             handling='Used as diffuse horizontal irradiance.', effect='Corrected.', checked='harmoniser diagnostic'),
        dict(dataset='DKASC 2019', plants='DKA1B', issue='Output cannot be reproduced by any mounting model.',
             evidence='Best r(model, power) 0.857; untrained physical model R2 below 0; output about half the expected value.',
             handling='Plant excluded.', effect='Not among the 30 core plants.', checked='harmoniser diagnostic'),
    ]
    T = pd.DataFrame(rows); T.to_csv(f'{ROOT}/paper/tables/errata.csv', index=False)
    md = ['# Dataset errata and data faults\n',
          'Rows 1-2: errors in the published metadata, found by checking measured irradiance against ERA5 reanalysis and solar geometry '
          '(novel/errata.py; power is never used). Rows 3-7: faults found and corrected while harmonising the raw files (code/harmonize32.py); '
          'numbers quoted from the harmoniser diagnostics.\n',
          T.to_markdown(index=False)]
    open(f'{ROOT}/paper/tables/errata.md', 'w', encoding='utf-8').write('\n'.join(md) + '\n'); print('\n'.join(md))

if __name__ == '__main__':
    if '--table' not in sys.argv: main()
    table()

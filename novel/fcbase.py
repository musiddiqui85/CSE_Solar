import os as _os; _R = _os.environ.get('LOSO_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
"""Zero-shot forecasting baselines (h = 1..3 h), leave-one-site-out, same inputs as the new model (no power of the test plant).

  persist_phys : smart persistence of the plane-of-array clear-sky indices (total and beam) -> untrained PVWatts-type model
  persist_lgbm : the same persisted irradiance turned into the 25 nowcast features at t+h -> LightGBM nowcast model
                 trained on the 29 training plants (measured features)
  direct_lgbm  : LightGBM trained directly on [features at t, t-1, t-2, geometry/clear-sky at t+h, h] -> power at t+h
LightGBM uses the median of the per-fold nested-tuned hyper-parameters of the main 30-plant study.
"""
import os, sys, json, argparse, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, f'{_R}/code')
from zsnet import load, metrics, day_mask, CORE, FEATURES, NOV
from zsfc import prev_index, H, KT
from loso32 import make_tree
import pvlib

def median_lgbm():
    ch = [json.load(open(f'{_R}/results/main/fold_{s}.json'))['chosen']['lgbm'] for s in CORE]
    df = pd.DataFrame([dict(c['params'], n_estimators=c['best_iteration']) for c in ch]); out = {}
    for c in df.columns:
        v = df[c].median(); out[c] = int(round(v)) if c in ('num_leaves', 'max_depth', 'min_child_samples', 'n_estimators') else float(v)
    return out
FI = {f: i for i, f in enumerate(FEATURES)}

def persisted(d, t, h):
    """irradiance / temperature at t+h from persistence of the clear-sky indices at t (weather only)."""
    ph = d['phys']; fg = d['fut_geo'][t, h]
    kt_poa = d['X'][t, FI['kt_poa']]; kb = np.clip(ph[t, 0]/np.maximum(ph[t, 9], 20.0), 0, 1.3); kt = d['X'][t, FI['kt']]
    G = kt_poa*fg[:, 0]; Gb = np.minimum(kb*fg[:, 1], G); ghi = kt*fg[:, 2]
    ta, ws = ph[t, 6], ph[t, 7]
    tc = ta + G/(25.0 + 6.84*ws)
    return G, Gb, ghi, ta, ws, tc, fg

def synth_features(d, t, h):
    G, Gb, ghi, ta, ws, tc, fg = persisted(d, t, h)
    X = np.zeros((len(t), len(FEATURES)), np.float32)
    elev = fg[:, 3]; zen = 90 - elev
    X[:, FI['poa_global']] = G; X[:, FI['poa_direct']] = Gb; X[:, FI['poa_diffuse']] = G - Gb; X[:, FI['ghi']] = ghi
    X[:, FI['beam_frac']] = Gb/np.maximum(G, 1.0); X[:, FI['kt']] = d['X'][t, FI['kt']]; X[:, FI['kt_poa']] = d['X'][t, FI['kt_poa']]
    X[:, FI['cs_ghi']] = fg[:, 2]; X[:, FI['poa_cs']] = fg[:, 0]; X[:, FI['elev']] = elev; X[:, FI['cos_zen']] = np.cos(np.deg2rad(zen))
    X[:, FI['cos_aoi']] = fg[:, 4]; X[:, FI['airmass']] = np.nan_to_num(pvlib.atmosphere.get_relative_airmass(zen), nan=40.0).clip(0, 40)
    X[:, FI['temp_air']] = ta; X[:, FI['temp_cell']] = tc; X[:, FI['temp_delta']] = tc - ta; X[:, FI['wind']] = ws
    X[:, FI['declination']] = d['X'][t, FI['declination']]; X[:, FI['season']] = d['X'][t, FI['season']]
    X[:, FI['ha_sin']] = fg[:, 6]; X[:, FI['ha_cos']] = fg[:, 7]; X[:, FI['poa_sq']] = (G/1000)**2; X[:, FI['poa_temp']] = G/1000*tc
    X[:, FI['kt_elev']] = X[:, FI['kt_poa']]*np.sin(np.deg2rad(np.clip(elev, 0, 90))); X[:, FI['clearness_ratio']] = np.clip(G/np.maximum(ghi, 1.0), 0, 3)
    return X

def pairs(d, rows=None):
    n = len(d['y']); rows = np.ones(n, bool) if rows is None else rows
    T, Hh, J = [], [], []
    for h in range(H):
        j = d['fut_idx'][:, h]; ok = rows & (j >= 0); T.append(np.where(ok)[0]); Hh.append(np.full(ok.sum(), h)); J.append(j[ok])
    return np.concatenate(T), np.concatenate(Hh), np.concatenate(J)

def direct_X(d, t, h):
    p1, p2 = prev_index(d['run']); fg = d['fut_geo'][t, h]
    return np.column_stack([d['X'][t], d['X'][p1[t]], d['X'][p2[t]], fg, h]).astype(np.float32)

GENERIC_LGBM = dict(n_estimators=800, learning_rate=0.05, num_leaves=31, max_depth=-1, min_child_samples=50, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0)

def lodo_main():
    from zsnet import dataset_of
    out = f'{NOV}/results/fcbase_lodo'; os.makedirs(out, exist_ok=True)
    D = {s: load(s) for s in CORE}; prm = GENERIC_LGBM
    for g in sorted({dataset_of(s) for s in CORE}):
        tests = [s for s in CORE if dataset_of(s) == g]; tr = [s for s in CORE if dataset_of(s) != g]
        Xn = np.concatenate([D[s]['X'][day_mask(D[s]['day'], 3000)] for s in tr]); yn = np.concatenate([D[s]['y'][day_mask(D[s]['day'], 3000)] for s in tr])
        m = make_tree('lgbm', prm).fit(Xn, yn)
        XX, YY = [], []
        for s in tr:
            ts, hs, js = pairs(D[s], day_mask(D[s]['day'], 2000)); XX.append(direct_X(D[s], ts, hs)); YY.append(D[s]['y'][js])
        m2 = make_tree('lgbm', prm).fit(np.concatenate(XX), np.concatenate(YY))
        for S in tests:
            d = D[S]; t, h, j = pairs(d); y = d['y'][j]; G, Gb, ghi, ta, ws, tc, fg = persisted(d, t, h)
            pred = {'persist_phys': np.clip(G/1000*(1 - 0.004*(tc - 25)), 0, 1), 'persist_lgbm': np.clip(m.predict(synth_features(d, t, h)), 0, 1),
                    'direct_lgbm': np.clip(m2.predict(direct_X(d, t, h)), 0, 1)}
            np.savez_compressed(f'{out}/fc_{S}.npz', y=y, h=h, t=t, **pred)
        print(g, 'done', flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--worker', type=int, default=0); ap.add_argument('--n-workers', type=int, default=1)
    ap.add_argument('--protocol', default='loso')
    a = ap.parse_args()
    if a.protocol == 'lodo': lodo_main(); sys.exit(0)
    out = f'{NOV}/results/fcbase'; os.makedirs(out, exist_ok=True)
    D = {s: load(s) for s in CORE}; prm = median_lgbm(); print(prm)
    for i, S in enumerate(CORE):
        if i % a.n_workers != a.worker or os.path.exists(f'{out}/fc_{S}.npz'): continue
        tr = [s for s in CORE if s != S]
        d = D[S]; t, h, j = pairs(d); y = d['y'][j]
        G, Gb, ghi, ta, ws, tc, fg = persisted(d, t, h)
        pred = {'persist_phys': np.clip(G/1000*(1 - 0.004*(tc - 25)), 0, 1)}
        # nowcast LightGBM on measured features, applied to persisted features
        Xn = np.concatenate([D[s]['X'][day_mask(D[s]['day'], 3000)] for s in tr]); yn = np.concatenate([D[s]['y'][day_mask(D[s]['day'], 3000)] for s in tr])
        m = make_tree('lgbm', prm).fit(Xn, yn); pred['persist_lgbm'] = np.clip(m.predict(synth_features(d, t, h)), 0, 1)
        # direct multi-horizon LightGBM
        XX, YY = [], []
        for s in tr:
            ts, hs, js = pairs(D[s], day_mask(D[s]['day'], 2000)); XX.append(direct_X(D[s], ts, hs)); YY.append(D[s]['y'][js])
        m2 = make_tree('lgbm', prm).fit(np.concatenate(XX), np.concatenate(YY)); pred['direct_lgbm'] = np.clip(m2.predict(direct_X(d, t, h)), 0, 1)
        np.savez_compressed(f'{out}/fc_{S}.npz', y=y, h=h, t=t, **pred)
        print(S, ' '.join(f"{k}: " + '/'.join(f"{metrics(y[h == k2], v[h == k2])['R2']:.3f}" for k2 in range(H)) for k, v in pred.items()), flush=True)

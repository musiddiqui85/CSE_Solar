"""Availability detector shared by Study 2 (see STUDY_PLAN_improvements.md).

A day is flagged when the plant's measured energy, divided by the energy of the UNTRAINED physical model
(measured POA, PVWatts-type, gamma = -0.004), lies outside [lo, 1/lo].  Days with fewer than 4 daytime hours or a
negligible physical energy are never flagged.  Optional hourly mode flags single hours with POA > 200 W m-2 whose
ratio is outside the same band.

Use
  * on a TEST plant: only to choose which hours are scored ("available-days" score);
  * on TRAINING plants: to drop flagged days from the labels a model learns from (Study 2d).
It never creates a model input.
"""
import json, os
import numpy as np, pandas as pd
ROOT = os.environ.get('LOSO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
FEATURES = json.load(open(f'{ROOT}/novel/data/_index.json'))['FEATURES']; FI = {f: i for i, f in enumerate(FEATURES)}

def physical(X):
    return np.clip(X[:, FI['poa_global']]/1000*(1 - 0.004*(X[:, FI['temp_cell']] - 25)), 0, 1)

def day_ratio(X, y, day, ref=None):
    ph = physical(X) if ref is None else np.asarray(ref, float)
    g = pd.DataFrame(dict(y=y, ph=ph, day=day)).groupby('day').agg(y=('y', 'sum'), ph=('ph', 'sum'), n=('y', 'size'))
    g = g[(g.n >= 4) & (g.ph > 0.5)]
    return g.y/g.ph

def flags(X, y, day, lo=0.5, mode='day', ref=None):
    """boolean array, True = hour belongs to an unavailable (flagged) day or is a flagged hour."""
    if lo is None or lo <= 0: return np.zeros(len(y), bool)
    if mode == 'hour':
        ph = physical(X) if ref is None else np.asarray(ref, float)
        ok = X[:, FI['poa_global']] > 200
        r = np.where(ok, y/np.maximum(ph, 1e-3), 1.0)
        return ok & ((r < lo) | (r > 1/lo))
    r = day_ratio(X, y, day, ref)
    bad = r[(r < lo) | (r > 1/lo)].index.values
    return np.isin(day, bad)

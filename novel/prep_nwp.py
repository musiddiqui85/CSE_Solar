import os as _os; _R = _os.environ.get('LOSO_ROOT', _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..')))
"""Day-ahead NWP version of the PVOD arrays: identical rows/targets, but every weather input comes from the station's
numerical weather prediction (issued before the day) instead of the on-site measurements."""
import numpy as np, pandas as pd, json
ROOT = f'{_R}'; FEATURES = json.load(open(f'{ROOT}/feat/features.json'))['FEATURES']
for i in range(10):
    s = f'PVOD{i:02d}'
    z = dict(np.load(f'{ROOT}/novel/data/{s}.npz'))
    a = pd.read_csv(f'{ROOT}/feat_nwp/{s}.csv', index_col=0, parse_dates=True).sort_index()
    assert len(a) == len(z['y']) and np.allclose(a['y'].values, z['y'])
    z['X'] = a[FEATURES].values.astype(np.float32)
    ph = z['phys'].copy(); ph[:, 0] = a['poa_direct']; ph[:, 1] = a['poa_diffuse']; ph[:, 6] = a['temp_air']; ph[:, 7] = a['wind']
    z['phys'] = ph.astype(np.float32)
    np.savez_compressed(f'{ROOT}/novel/data_nwp/{s}.npz', **z); print(s, len(a))

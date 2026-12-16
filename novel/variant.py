"""Input variant for the cold-start pipeline (ARCHITECTURE_PLAN.md section 18).

PV_INPUT unset      on-site sensor inputs (novel/data), results in novel/results/a1, a3; PHOEBUS repro_loso / repro_lodo3  (default)
PV_INPUT=ifs|era5   downloaded weather (novel/data_wx/<src>, Study 9), results in a1_<src>, a3_<src>; PHOEBUS wx_<src>_loso / wx_<src>_lodo3
Import before code/loso32.py: it sets ZS_DATA, which loso32.load_site reads.  _index.json and _split.json always come from novel/data.
"""
import os
ROOT = os.environ.get('LOSO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
SRC = os.environ.get('PV_INPUT', '').strip()
META = f'{ROOT}/novel/data'
# SOLETE clock correction (ARCHITECTURE_PLAN.md section 22), sensor LOSO only: solfix = corrected SOLETE arrays,
# solorig = the original arrays rerun on this machine as the control.  Other plants' arrays are identical in both.
SOL = {'solfix': ('novel/data_fix', 'solete_fix_loso'), 'solorig': ('novel/data', 'solete_orig_loso')}
DATA = f'{ROOT}/{SOL[SRC][0]}' if SRC in SOL else f'{ROOT}/novel/data_wx/{SRC}' if SRC else META
if SRC: os.environ['ZS_DATA'] = DATA
SUF = f'_{SRC}' if SRC else ''
PHOEBUS = ({'loso': SOL[SRC][1]} if SRC in SOL else {'loso': f'wx_{SRC}_loso', 'lodo': f'wx_{SRC}_lodo3'} if SRC
           else {'loso': 'repro_loso', 'lodo': 'repro_lodo3'})
A1 = f'{ROOT}/novel/results/a1{SUF}'
A3 = f'{ROOT}/novel/results/a3{SUF}'

# Review runs (2026-12-11).  PV_PHOEBUS_SEED=1|2 swaps the PHOEBUS run used as the zero-shot base p0 of the scalar and shape
# baselines and of the CSE shape component (seed 0 = repro_loso / repro_lodo3).  Sensor inputs only.
PSEED = os.environ.get('PV_PHOEBUS_SEED', '').strip()
if PSEED and PSEED != '0':
    assert not SRC, 'PV_PHOEBUS_SEED is defined for sensor inputs only'
    PHOEBUS = {'loso': f'seed{PSEED}_loso', 'lodo': f'seed{PSEED}_lodo3'}
    A1 = f'{A1}_ph{PSEED}'

# Test-plant scale (revision): PV_TSCALE=nameplate scores the evaluated plant in fractions of its nameplate N, a scale known
# at commissioning, instead of the full-record capacity proxy C.  Training plants keep C (their records are complete).
# The evaluated plant's power fractions y = P/C become y*C/N, and every zero-shot prediction (a fraction of C, learned on the
# training plants) is multiplied by the median C/N of the fold's training plants with a nameplate.  Results go to *_np.
TSCALE = os.environ.get('PV_TSCALE', '').strip()
A1_BASE = f'{ROOT}/novel/results/a1{SUF}'     # fold XGBoost bases are fitted on training plants and do not change
if TSCALE: A1 = f'{A1}_np'
A1_OUT = os.environ.get('PV_A1_OUT', '').strip() or A1   # review runs: write a1_curve.py outputs elsewhere (A1 stays the input)
def _meta():
    import json
    return {m['site']: m for m in json.load(open(f'{ROOT}/sites/_site_meta.json'))}
def np_sites():
    """scorable plants with a reported nameplate"""
    import json
    M = _meta(); return [s for s in json.load(open(f'{META}/_index.json'))['CORE'] if s != 'PVOD05' and M[s].get('nameplate_kw') == M[s].get('nameplate_kw') and M[s].get('nameplate_kw')]
def tscale(s, proto='loso'):
    """(k_y, k_pred) for evaluated plant s; (1, 1) unless PV_TSCALE=nameplate"""
    if not TSCALE: return 1.0, 1.0
    import numpy as np
    M = _meta(); ds = lambda x: M[x]['dataset'].replace('-2013', '').replace('-2019', '')
    N = M[s].get('nameplate_kw'); assert N and N == N, f'{s} has no nameplate'
    tr = [x for x in np_sites() if x != s and (proto == 'loso' or ds(x) != ds(s))]
    return float(M[s]['capacity_kw']/N), float(np.median([M[x]['capacity_kw']/M[x]['nameplate_kw'] for x in tr]))

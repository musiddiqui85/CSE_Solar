"""Study 8c: hyper-parameter search for PHOEBUS on the 10 DEVELOPMENT plants only (design-freeze rule).
Samples N configurations (seeded) around the frozen design, runs LOSO on the development plants, fuses, and ranks
by the development mean nRMSE of PHOEBUS (gate_const4).  The best configuration is written to
novel/run_configs/phoebus_loso_searched.json for a single run on all 30 plants.
usage: python novel/phoebus_search.py --n 16 --workers 6
"""
import os, sys, json, glob, argparse, subprocess
import numpy as np
ROOT = os.environ.get('LOSO_ROOT', os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')))
ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=16); ap.add_argument('--workers', type=int, default=6); a = ap.parse_args()
base = json.load(open(f'{ROOT}/novel/run_configs/phoebus_loso.json')); base.pop('protocol', None)
DEV = json.load(open(f'{ROOT}/novel/data/_split.json'))['DEV']
SPACE = dict(hid=[64, 128, 256], drop=[0.0, 0.1, 0.2, 0.3], mult_scale=[0.3, 0.5, 0.8], add_scale=[0.05, 0.1, 0.2],
             phys_aux=[0.0, 0.1, 0.3, 0.6], bag_frac=[0.6, 0.7, 0.8], lr=[1e-3, 3e-3], wd=[1e-4, 1e-3])
rs = np.random.RandomState(2026); cfgs = [dict(base)]          # config 0 = frozen design (reference)
for i in range(a.n - 1):
    c = dict(base); c.update({k: v[rs.randint(len(v))] for k, v in SPACE.items()}); cfgs.append(c)
env = dict(os.environ, LOSO_ROOT=ROOT); res = []
for i, c in enumerate(cfgs):
    tag = f'search_{i:02d}'; out = f'{ROOT}/novel/results/{tag}'
    if len(glob.glob(f'{out}/fused_*.json')) < len(DEV):
        ps = [subprocess.Popen([sys.executable, f'{ROOT}/novel/zsnet.py', '--tag', tag, '--sites', ','.join(DEV), '--cfg', json.dumps(c),
                                '--worker', str(w), '--n-workers', str(a.workers)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT) for w in range(a.workers)]
        [p.wait() for p in ps]
        subprocess.run([sys.executable, f'{ROOT}/novel/fuse.py', tag], env=env, stdout=subprocess.DEVNULL)
    e = [json.load(open(f))['gate_const4']['metrics']['nRMSE'] for f in glob.glob(f'{out}/fused_*.json')]
    res.append(dict(config=i, dev_nRMSE=float(np.mean(e)) if len(e) == len(DEV) else None, **{k: c[k] for k in SPACE}))
    print(res[-1], flush=True)
    json.dump(res, open(f'{ROOT}/novel/results/phoebus_search.json', 'w'), indent=1)
ok = [r for r in res if r['dev_nRMSE'] is not None]; best = min(ok, key=lambda r: r['dev_nRMSE'])
json.dump(cfgs[best['config']], open(f'{ROOT}/novel/run_configs/phoebus_loso_searched.json', 'w'), indent=1)
print('best', best, 'reference', res[0], flush=True)

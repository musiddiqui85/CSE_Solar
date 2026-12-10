"""Dataset-level sensitivity of the CSE gain (reviewer point: plants share datasets, so plant-level p-values overstate
the evidence).  For each run and history length: the gain CSE - best baseline averaged within each dataset, how many
datasets improve (one-sided sign test over datasets), the range of the plant-mean gain when each dataset is left out in
turn, and a dataset-cluster bootstrap interval.  Also E1 (TabPFN + PV-ICL) and E2 (+ shape) side by side.
usage: python novel/dataset_sensitivity.py     -> paper/tables/dataset_sensitivity.csv, novel/results/dataset_sensitivity.md
"""
import os, json
import numpy as np, pandas as pd
from scipy.stats import binomtest
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); R = f'{ROOT}/novel/results'
DS = {m['site']: m['dataset'].replace('-2013', '').replace('-2019', '') for m in json.load(open(f'{ROOT}/sites/_site_meta.json'))}
BASE = ['A1_scalar', 'A1_shape', 'A1_lgbm_local', 'A1_lgbm_resid', 'A1_xgb_ft']
RUNS = [('Confirmation (19 plants)', 'confirmation'), ('LOSO (29 plants)', 'robust_loso_seed0'),
        ('LODO (29 plants)', 'robust_lodo'), ('IFS, fully covered (24 plants)', 'e2_ifs_24')]
rng = np.random.default_rng(0); rows = []
for name, folder in RUNS:
    P = pd.read_csv(f'{R}/{folder}/per_plant.csv'); P['L'] = P.L.astype(str); P['ds'] = P.site.map(DS)
    for Lv in ('7', '30'):
        g = P[P.L == Lv].copy(); b = g[BASE].mean().idxmin()
        for m in ('E2', 'E1'):
            g['d'] = g[m] - g[b]; dm = g.groupby('ds').d.mean(); dss = list(dm.index)
            lodo = [g[g.ds != k].d.mean() for k in dss]
            boot = []
            for _ in range(10000):
                pick = rng.choice(dss, len(dss)); boot.append(np.mean(np.concatenate([g[g.ds == k].d.values for k in pick])))
            rows.append(dict(run=name, L=Lv, method=m, best_baseline=b[3:], n_plants=len(g), mean_gain=g.d.mean(),
                             plants_better=int((g.d < 0).sum()), n_datasets=len(dss), datasets_better=int((dm < 0).sum()),
                             sign_p=binomtest(int((dm < 0).sum()), len(dss), 0.5, alternative='greater').pvalue,
                             ds_macro=dm.mean(), ds_worst=dm.max(), ds_worst_name=dm.idxmax(), ds_best=dm.min(), ds_best_name=dm.idxmin(),
                             leave_ds_out_min=min(lodo), leave_ds_out_max=max(lodo),
                             boot_lo=np.percentile(boot, 2.5), boot_hi=np.percentile(boot, 97.5),
                             **{f'ds_{k}': v for k, v in dm.items()}))
T = pd.DataFrame(rows); T.to_csv(f'{ROOT}/paper/tables/dataset_sensitivity.csv', index=False)
open(f'{R}/dataset_sensitivity.md', 'w', encoding='utf-8').write(__doc__ + '\n' + T.to_markdown(index=False, floatfmt='.3f') + '\n')
print(T[['run', 'L', 'method', 'best_baseline', 'mean_gain', 'plants_better', 'datasets_better', 'n_datasets', 'sign_p', 'ds_worst', 'ds_worst_name', 'leave_ds_out_min', 'leave_ds_out_max', 'boot_lo', 'boot_hi']].to_string(float_format=lambda x: f'{x:.3f}'))

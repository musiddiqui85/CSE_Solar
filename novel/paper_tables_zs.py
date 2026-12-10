"""Paper tables for the zero-shot part (PAPER_PLAN.md section 2.3 items 3-4).

1. Zero-shot table: every model under LOSO and LODO, all hours and available days (Study 2a per-plant scores), with PHOEBUS
   also given as the mean of three seeds and as the three-seed ensemble (Study 8 runs). Each model vs tuned XGBoost:
   plants better and two-sided Wilcoxon p.
2. Compute table: training and prediction cost of the cold-start components on a Colab T4 (logs of the robustness runs).
usage: python novel/paper_tables_zs.py   -> paper/tables/zero_shot.{md,csv}, paper/tables/compute.md
"""
import os, glob, json, re
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); R = f'{ROOT}/novel/results'
TAB = f'{ROOT}/paper/tables'; os.makedirs(TAB, exist_ok=True)
CORE = json.load(open(f'{ROOT}/novel/data/_index.json'))['CORE']
Y = {s: np.load(f'{ROOT}/novel/data/{s}.npz')['y'].astype(float) for s in CORE}
nrmse = lambda y, p: 100*np.sqrt(np.mean((p - y)**2))
SEEDS = {'LOSO': ['repro_loso', 'seed1_loso', 'seed2_loso'], 'LODO': ['repro_lodo3', 'seed1_lodo3', 'seed2_lodo3']}

def fused(tag): return {s: np.load(f'{R}/{tag}/fusedpred_{s}.npz')['gate_const4'].astype(float) for s in CORE}

def zero_shot():
    A = pd.read_csv(f'{R}/study2/2a_per_site.csv'); rows = []
    for proto in ('LOSO', 'LODO'):
        a = A[A.protocol == proto]; ref = a[a.model == 'XGBoost'].set_index('site').nRMSE_all
        per = {m: g.set_index('site') for m, g in a.groupby('model')}
        # PHOEBUS: per-seed scores and the three-seed ensemble
        P = [fused(t) for t in SEEDS[proto]]
        seed_scores = [pd.Series({s: nrmse(Y[s], p[s]) for s in CORE}) for p in P]
        ens = pd.Series({s: nrmse(Y[s], np.mean([p[s] for p in P], 0)) for s in CORE})
        chk = (seed_scores[0] - per['PHOEBUS'].nRMSE_all).abs().max()
        assert chk < 1e-6, f'PHOEBUS seed 0 differs from Study 2a by {chk}'
        extra = {'PHOEBUS, mean of 3 seeds': pd.concat(seed_scores, axis=1).mean(1), 'PHOEBUS, 3-seed ensemble': ens}
        for m, g in per.items():
            e = g.nRMSE_all.reindex(ref.index)
            r = dict(protocol=proto, model=m, mean=e.mean(), median=e.median(), worst=e.max(), mean_available_days=g.nRMSE_avail.mean())
            if m != 'XGBoost': r.update(better_than_xgb=int((e < ref).sum()), p_vs_xgb=wilcoxon(e, ref).pvalue)
            rows.append(r)
        for m, e in extra.items():
            e = e.reindex(ref.index)
            rows.append(dict(protocol=proto, model=m, mean=e.mean(), median=e.median(), worst=e.max(),
                             better_than_xgb=int((e < ref).sum()), p_vs_xgb=wilcoxon(e, ref).pvalue))
        rng = [s.mean() for s in seed_scores]
        rows[-2]['note'] = f'seeds {rng[0]:.2f} / {rng[1]:.2f} / {rng[2]:.2f}'
    T = pd.DataFrame(rows).sort_values(['protocol', 'mean'], ascending=[False, True])
    T.to_csv(f'{TAB}/zero_shot.csv', index=False)
    txt = ('# Zero-shot results, 30 plants (nRMSE %, all hours unless stated)\n\n'
           'p_vs_xgb: two-sided Wilcoxon over plants against tuned XGBoost; better_than_xgb: plants with lower error. '
           'Available days: availability and curtailment days removed from scoring (Study 2a detector).\n')
    for proto in ('LOSO', 'LODO'):
        txt += f'\n## {proto}\n\n' + T[T.protocol == proto].drop(columns='protocol').to_markdown(index=False, floatfmt='.3f') + '\n'
    open(f'{TAB}/zero_shot.md', 'w', encoding='utf-8').write(txt); print(txt)

def compute():
    # TabPFN: per-plant wall time and months from the seed-2 LOSO Colab log (pasted by the user, 2026-11-30)
    tab = {'PVDAQ1433': (2317, 82), 'PVDAQ2107': (537, 19), 'PVOD00': (195, 7), 'PVOD01': (251, 9), 'PVOD02': (214, 8),
           'PVOD03': (57, 2), 'PVOD04': (232, 9), 'PVOD06': (218, 8), 'PVOD07': (254, 9), 'PVOD08': (253, 9), 'PVOD09': (130, 5),
           'SG1': (458, 17), 'SG2': (518, 18), 'SG4': (572, 20), 'SG5': (569, 20), 'SG6': (557, 20), 'SG7': (577, 20),
           'SG8': (453, 16), 'SOLETE': (331, 12), 'YL1': (229, 8), 'YL2': (197, 7), 'YL3': (199, 7), 'YL4': (225, 8), 'YL5': (200, 7)}
    per_month = np.array([t/m for t, m in tab.values()])
    # in-context model: step timings from the training logs of the robustness runs
    pre, ft = [], []
    for f in glob.glob(f'{R}/a3_s*_*/train.log') + glob.glob(f'{R}/a3_lodo/train.log'):
        for l in open(f, encoding='utf-8'):
            m = re.match(r'\s+step (\d+)/(\d+)\s+rmse [\d.]+\s+(\d+)s', l)
            if m and m.group(1) == m.group(2): (pre if m.group(2) == '3000' else ft).append(int(m.group(3)))
    ft = np.array(ft); ft = ft[ft > 80]                     # drop runs resumed from a checkpoint (partial timings)
    txt = f"""# Compute cost on one Colab T4 GPU

| Component | Step | Time | Notes |
|---|---|---|---|
| TabPFN v2 (untuned, 8 estimators) | fit + predict one plant-month at one history length | {per_month.mean()/8:.1f} s | {per_month.mean():.0f} s per plant-month for all 8 history lengths (range {per_month.min():.0f}-{per_month.max():.0f} s over {len(tab)} plants); context about 2,500 rows; no training |
| In-context model | pretraining on synthetic plants (once) | {np.median(pre)/60:.1f} min | 3,000 steps, 0.91 M parameters; median of {len(pre)} runs |
| In-context model | fine-tuning on the training plants (once per fold) | {np.median(ft):.0f} s | 1,000 steps; median of {len(ft)} folds |
| In-context model | prediction for a new plant | 8 s on a desktop CPU for one plant's 160 predictions | measured locally: SG7, 20 months x 8 history lengths, including start-up and data loading; forward pass only, no gradient steps on the new plant; matches the Colab predictions to 2e-7 |
| Shape correction, energy anchor | fit + predict | milliseconds (CPU) | closed form (6-parameter ridge) |

For a new plant in operation the cost is one TabPFN call plus one forward pass of the in-context model per forecast month:
about {per_month.mean()/8:.1f} s on a T4, almost all of it TabPFN. Pretraining and fine-tuning happen once, before deployment. The full 29-plant learning-curve evaluation
(8 history lengths, every month) takes about {sum(t for t, m in tab.values())/3600*29/len(tab):.1f} T4-hours for TabPFN and about {(np.median(pre)*2 + np.median(ft)*29)/3600:.1f} T4-hours for the in-context model.
"""
    open(f'{TAB}/compute.md', 'w', encoding='utf-8').write(txt); print(txt)

if __name__ == '__main__':
    zero_shot(); compute()

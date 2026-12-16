# Cold-start photovoltaic power prediction from days of history

Code and result tables for the paper

> M. U. Siddiqui, H. S. Qureshi, *A Physics-Structured In-Context Learning Ensemble for Cold-Start Photovoltaic Power
> Prediction from Days of History* (submitted).

A newly commissioned PV plant has days, not months, of measured power. The **cold-start ensemble (CSE)** uses those first
days without retraining. It averages three predictions:

1. **TabPFN v2**, used as an in-context regressor over the new plant's hours and rows from other plants;
2. **PV-ICL**, a physics-structured in-context network pretrained on synthetic plants;
3. a closed-form **shape correction** of PHOEBUS, our physics-structured zero-shot model.

No model takes a gradient step on the new plant. Plant-level calibration adds nominal 90 % intervals.

This repository contains only what the paper uses: the scripts behind every number, table and figure in the manuscript
and its Supplementary Information, and the result tables those numbers are read from.

## Contents

| Path | Contents |
|---|---|
| `code/` | Data harmonisation (`harmonize32.py`), features (`features32.py`), and the nested-tuned tree and physical baselines (`loso32.py`). |
| `novel/` | Data preparation, PHOEBUS, the cold-start pipeline, the analyses reported in the paper, and the figure and table scripts (listed below). |
| `novel/queue_*.sh` | The run queues for the zero-shot experiments (PHOEBUS runs, tree refits, seeds, weather inputs). |
| `novel/run_configs/` | Settings of the PHOEBUS runs. |
| `novel/data/_index.json`, `_split.json` | Plant lists, the 25 feature names, and the 10 development / 20 confirmation split (seed 2026; 19 confirmation plants are scorable in the learning curve because PVOD05 spans fewer than 90 days). |
| `novel/results/` | The result files the paper reads (per-plant metrics, summaries, training logs). |
| `paper/tables/` | Tables the paper is built from. |
| `results/main/fold_*.json` | Nested-tuned tree settings chosen in each fold. |
| `sites/_site_meta.json`, `feat/features.json` | Plant metadata and the feature list. |
| `ARCHITECTURE_PLAN.md` | The dated design and protocol log: every gate, selection rule and confirmation run was written here before it was run. Scripts cite it by section. |
| `STUDY_PLAN_improvements.md` | The pre-registered plan for the zero-shot studies. |
| `CONTROLS_PLAN.md` | The dated plan of the attribution and sensitivity controls (SI Table D11), written before they were run, with an addendum on two fixes made during the runs. |

The measured data, the model-ready arrays and the saved predictions are not included. See [DATA.md](DATA.md) for where
to download each dataset.

### Scripts by paper element

| Paper element | Scripts (`novel/` unless noted) |
|---|---|
| Data preparation | `code/harmonize32.py`, `code/features32.py`, `prep.py`, `prep_nwp.py`, `availability.py`, `solete_fix.py`, `study9_download.py`, `study9_build.py` |
| PHOEBUS and zero-shot baselines | `zsnet.py`, `fuse.py`, `regbdt.py`, `code/loso32.py`, `lodo_tuned.py`, `lodo_base.py`, `refit_trees.py`, `phoebus_search.py`, `tune_wide.py` |
| Learning-curve baselines | `a1_curve.py`, `variant.py` |
| Synthetic plants | `syn_download.py`, `syn_plants.py`, `syn_validate.py` |
| PV-ICL | `icl_prep.py`, `icl_model.py` |
| TabPFN v2 | `tabpfn_curve.py` |
| Cold-start ensemble | `posthoc_ensemble.py` |
| Intervals | `e2_intervals.py` |
| Chronos-2 baseline | `chronos_curve.py` |
| Error headroom | `arch_headroom.py`, `arch_causal.py` |
| Energy reading and weather inputs | `study3_ladder.py`, `study9_eval.py` |
| Availability, capacity proxy, training without flagged days | `study2.py` |
| Fusion and interval variants | `study45.py` |
| Sensor-modality augmentation | `study7_modality.py` |
| Seeds, tuning and PHOEBUS search | `study8_report.py` |
| 1-3 h forecasting check | `fcbase.py`, `fc_tuned.py`, `zsfc.py`, `fusefc.py` |
| Skill scores, nameplate scale, dataset sensitivity | `skill_ref.py`, `nameplate_rescore.py`, `dataset_sensitivity.py` |
| Data errata (Yulin dates, SOLETE clock) | `errata.py`, `solete_fix.py`, `solete_fix_stage2.py` |
| Attribution and sensitivity controls (SI Table D11) | `review_controls.py`, `transfer_mlp.py` (with options of `a1_curve.py`, `tabpfn_curve.py`, `icl_model.py`) |
| Figures and tables | `paper_figs.py`, `paper_figs2.py`, `fig_cse.py`, `paper_tables_main.py`, `paper_tables_zs.py` |

## Install

Python 3.11 or later.

```bash
pip install -r requirements.txt
export LOSO_ROOT=$(pwd)      # all scripts find the repository root through this variable
```

TabPFN v2 downloads its regressor checkpoint on first use; Chronos-2 is loaded from `amazon/chronos-2`. PV-ICL
pretraining, TabPFN and Chronos-2 need a GPU at full scale (we used one Tesla T4); everything else runs on a CPU.

## Reproducing the paper

### 1. Model-ready arrays (after downloading the data, see DATA.md)

```bash
python code/harmonize32.py
python code/features32.py
python novel/prep.py
python novel/prep_nwp.py
python novel/solete_fix.py
python novel/study9_download.py
python novel/study9_build.py
```

### 2. Zero-shot models

```bash
python code/loso32.py               # nested-tuned trees and physical baselines -> results/main/
python novel/lodo_tuned.py          # tuned settings for leave-one-dataset-out
bash novel/queue_studies12.sh       # PHOEBUS LOSO/LODO, tree refits, forecasting check, availability study
bash novel/queue_overnight.sh       # PHOEBUS seeds and search, studies 2-8
bash novel/queue_study9.sh          # PHOEBUS and trees on downloaded weather
```

### 3. Cold start

Development plants, then the single confirmation run (`ARCHITECTURE_PLAN.md`, sections 13-14):

```bash
python novel/a1_curve.py --protocol loso
python novel/syn_download.py && python novel/syn_plants.py && python novel/syn_validate.py
python novel/icl_prep.py --folds ALL
python novel/icl_model.py --stage all --folds DEV --out novel/results/a3_run1
python novel/tabpfn_curve.py --folds DEV --methods mixc --save-preds --out novel/results/tabpfn_run1 --icl novel/results/a3_run1
python novel/posthoc_ensemble.py --tabpfn novel/results/tabpfn_run1 --icl novel/results/a3_run1 --folds DEV --out novel/results/posthoc_p1

python novel/icl_model.py --stage all --folds CONF --bpre b_pre_syn_conf.npz --out novel/results/a3_conf
python novel/tabpfn_curve.py --folds CONF --methods mixc --save-preds --out novel/results/tabpfn_conf --icl novel/results/a3_conf
python novel/posthoc_ensemble.py --tabpfn novel/results/tabpfn_conf --icl novel/results/a3_conf --folds CONF --out novel/results/confirmation
```

Variants use the same three steps:

- leave-one-dataset-out: `--protocol lodo --folds ALL` (after `a1_curve.py --protocol lodo` and `icl_prep.py --protocol lodo`);
- other seeds: `--seed k`;
- no synthetic pretraining: `icl_model.py --no-syn`;
- downloaded weather instead of sensors: set `PV_INPUT=ifs` (or `era5`);
- nameplate scale: set `PV_TSCALE=nameplate`.

Then intervals (`e2_intervals.py`), the Chronos-2 baseline (`chronos_curve.py --format gapfree`), and the analyses
listed in the table above. Each script's docstring gives its inputs and outputs.

Attribution and sensitivity controls (`CONTROLS_PLAN.md`, SI Table D11), after the seed-0 LOSO and LODO runs above.
Run each command for `--protocol loso` and `--protocol lodo` where it takes one:

```bash
PV_A1_OUT=novel/results/a1_preds python novel/a1_curve.py --protocol loso --save-preds               # (i) baseline means
python novel/tabpfn_curve.py --folds ALL --protocol loso --methods lgbm_mixc_a,lgbm_mixc_b,lgbm_mixc_c \
    --save-preds --out novel/results/lgbm_ctrl_loso --icl ''                                       # (ii) LightGBM on TabPFN rows
python novel/transfer_mlp.py --protocol loso --folds ALL --out novel/results/transfer_mlp          # (iii) transfer MLP
python novel/tabpfn_curve.py --folds ALL --methods mixc --fleet-causal --save-preds \
    --out novel/results/tabpfn_causal --icl ''                                                     # (iv) causal fleet
PV_PHOEBUS_SEED=1 PV_A1_OUT=novel/results/a1_ph1 python novel/a1_curve.py --protocol loso           # (v) PHOEBUS seed 1 (and 2)
PV_TSCALE=nameplate PV_A1_OUT=novel/results/a1_np python novel/a1_curve.py --protocol lodo          # (v) nameplate scale, LODO
PV_TSCALE=nameplate python novel/icl_model.py --protocol lodo --folds ALL --ckpt novel/results/a3_lodo --out novel/results/a3_np_lodo
python novel/review_controls.py                                                                    # all comparisons
```

The nameplate runs with archived IFS inputs follow the same pattern with `PV_INPUT=ifs PV_TSCALE=nameplate`
(`a1_curve.py` into `a1_ifs_np`, `icl_model.py --stage preds` from the saved IFS models into `a3_ifs_np`, and
`tabpfn_curve.py --methods mixc` into `tabpfn_ifs_np`; under LODO, TabPFN into `tabpfn_np_lodo`).
`review_controls.py` writes `novel/results/review/controls.csv`, which the paper reads.

### 4. Figures and tables

```bash
python novel/paper_figs.py
python novel/paper_figs2.py
python novel/fig_cse.py
python novel/paper_tables_main.py
python novel/paper_tables_zs.py
```

`paper_tables_zs.py` reads the saved PHOEBUS predictions from step 2, which are too large to include. The table it
writes, `paper/tables/zero_shot.csv`, is included.

## Licence

Code: MIT (see [LICENSE](LICENSE)). The measured datasets keep their original licences; see [DATA.md](DATA.md).

## Citation

Please cite the paper (see [CITATION.cff](CITATION.cff)). The reference will be updated on publication.

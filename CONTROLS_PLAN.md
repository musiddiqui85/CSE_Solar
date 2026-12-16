# Run plan for the attribution and sensitivity controls (2026-12-11)

These are the attribution and sensitivity controls of the cold-start ensemble (CSE), SI Table D11. All of them run on Colab, and none retrains PV-ICL. Analysis happens locally afterwards with `python novel/review_controls.py`, which writes `novel/results/review/summary.md`.

Each comparison uses the paper's gate statistics: per-plant nRMSE at 7 and 30 days, the mean difference, plants better, and a one-sided Wilcoxon test. Where a method has several variants, the variant is chosen per plant by leaving that plant out (LOSO) or its dataset out (LODO), as for the baselines. These rules are fixed here, before any run.

## What to upload and run

1. Upload `colab/pv_review.zip` (993 MB) to `MyDrive/pv_paper/`. One upload serves all three notebooks.
2. Open the three notebooks. They can run at the same time in separate Colab sessions:

| Notebook | Runtime | Time (approx.) | Runs |
|---|---|---|---|
| `colab/PV_review_cpu.ipynb` | CPU | 6–8 h | C1(i), C1(ii), C5, C4 baselines |
| `colab/PV_review_gpu1.ipynb` | T4 GPU | 5 h | C3, C2 |
| `colab/PV_review_gpu2.ipynb` | T4 GPU | 6.5 h | C4 TabPFN and PV-ICL |

3. In each notebook use Runtime > Run all. If a session drops, use Run all again; finished plants are skipped.
4. Each notebook starts with a control check:
   - CPU: the baselines reproduce the saved errors.
   - GPU 1: TabPFN reproduces the saved seed-0 predictions.
   - GPU 2: PV-ICL reproduces its saved LODO and IFS predictions.
   
   If a control check fails, stop.
5. At the end, each notebook lists the folders to download into `novel/results/`. Then run `novel/review_controls.py`.

The controls were tested on this machine:
- Baselines: identical sums of squared errors (LOSO and LODO).
- PV-ICL: hourly predictions differ from the saved ones by at most 2 × 10⁻⁷.
- The bundle was also unpacked and every code path run from it alone.

## The runs

| ID | Question a referee asks | Run | Notebook, output folder |
|---|---|---|---|
| C1(i) | Does any ensemble beat the best baseline, or is it specific to CSE's members? | All baselines rerun with hourly predictions saved (LOSO and LODO, 29 plants). Equal-weight means of the leave-out-chosen variants: BL5 (scalar, shape, local LightGBM, residual LightGBM, fine-tuned XGBoost) and BL3 (shape, residual LightGBM, fine-tuned XGBoost; three members, like CSE). Compared with E2. | CPU, `a1_preds` |
| C1(ii) | Is TabPFN's gain from in-context learning, or from the features and fleet rows it is given? | LightGBM fitted on exactly the TabPFN rows and features (own history plus 1,500 fleet rows, correction features, own-plant flag). Three fixed settings, chosen leave-out. Compared with TabPFN, and E2 rebuilt with LightGBM in place of TabPFN. | CPU, `lgbm_ctrl_loso`, `lgbm_ctrl_lodo` |
| C1(iii) | Do the single components or E3 already do as well? | No run: from existing outputs (confirmation, LODO, IFS, LOSO). | — |
| C2 | What about a conventional neural transfer-learning baseline? | Fleet-pretrained MLP (features plus physical model; held-out fold as in the bases). Fine-tuned at every target month on the history: all layers (lr 1e-4) or output layer only (lr 1e-3), k = 10–200 steps, variant chosen leave-out. Also added to the best-baseline set. | GPU 1, `transfer_mlp` |
| C3 | Does TabPFN gain from fleet hours recorded after the target month (shared weather)? | TabPFN's 1,500 fleet rows redrawn at every target month from training-plant hours before that month only. E2 recomputed from them. DKASC (co-located plants) reported separately. | GPU 1, `tabpfn_causal` |
| C4 | Does the nameplate-scale result also hold under LODO and with forecast inputs? | Evaluated plant on the nameplate scale (24 plants) under LODO and with IFS inputs (LOSO). Baselines, TabPFN and PV-ICL rescored; PV-ICL from its saved models. | GPU 2 + CPU, `a3_np_lodo`, `tabpfn_np_lodo`, `a1_np` (lodo files), `a3_ifs_np`, `tabpfn_ifs_np`, `a1_ifs_np` |
| C5 | Does CSE depend on the PHOEBUS run used for the shape component? | Baselines and shape component on PHOEBUS seeds 1 and 2 (LOSO and LODO). TabPFN and PV-ICL unchanged (they do not use PHOEBUS). E2 recomputed. | CPU, `a1_ph1`, `a1_ph2` |
| C6 | Day-ahead power prediction at a fixed lead | Not run. See below. | — |

## Results already available (C1(iii), from saved outputs)

Mean nRMSE (%). "Best" is the best baseline family at that history length.

| Set | L | Best | E2 | E1 | E3 | TabPFN | PV-ICL |
|---|---|---|---|---|---|---|---|
| LOSO, 29 plants | 7 d | 7.54 | 7.02 | 6.94 | 7.17 | 7.25 | 7.33 |
| | 30 d | 7.14 | 6.67 | 6.62 | 6.79 | 6.77 | 7.24 |
| LODO, 29 plants | 7 d | 7.88 | 7.11 | 6.96 | 7.39 | 7.36 | 7.44 |
| | 30 d | 7.29 | 6.75 | 6.72 | 6.92 | 6.93 | 7.43 |
| IFS inputs, 29 plants | 7 d | 13.62 | 13.27 | 13.27 | 13.40 | 13.83 | 13.34 |
| | 30 d | 13.30 | 12.98 | 12.93 | 13.18 | 13.37 | 13.18 |

**Findings:**
- Every ensemble beats every single component.
- E1 is marginally better than the pre-specified E2 almost everywhere. The paper already reports E1 and E3 as not selected.
- With IFS inputs, TabPFN alone does not beat the best baseline (+0.22 at 7 days). The gain there comes from combining components.

These numbers can be cited as they stand. The rows on the confirmation plants are in `novel/results/review/summary.md` after the analysis script runs.

## C6, day-ahead at a fixed lead

The archived IFS inputs come from Open-Meteo's historical-forecast archive, which stitches together the latest run before each hour (lead about 0–12 h). A fixed day-ahead lead needs per-run archives. Possible sources:
- Open-Meteo's previous-runs service. Its coverage was not checked; it is expected to start after most of the records.
- ECMWF's MARS/TIGGE archives, which need an account and a licence.

Decision: C6 is not run. The paper describes the forecast-input study as short-lead ex-ante inputs and leaves day-ahead leads to the limitations.

## Code changes made for these runs

None of these changes alters an existing result. Each new behaviour is off by default, and the controls above confirm unchanged outputs.

| File | Change |
|---|---|
| `novel/variant.py` | `PV_PHOEBUS_SEED` (C5); `PV_A1_OUT` (write baseline outputs to a new folder) |
| `novel/a1_curve.py` | `--save-preds` (hourly predictions of every variant) |
| `novel/tabpfn_curve.py` | `lgbm_mixc_a/b/c` methods and `--lgbm-jobs` (C1(ii)); `--fleet-causal` (C3); summary skipped when its baseline files are absent |
| `novel/icl_model.py` | LODO: `--ckpt` (use saved models) and the nameplate scale (C4) |
| `novel/transfer_mlp.py` | new (C2) |
| `novel/review_controls.py` | new (analysis) |
| `colab/make_review.py` | new; builds the Colab bundle and the three notebooks (not included here) |

## Addendum (2026-12-15): fixes made while the runs were in progress

Neither fix changes a comparison, a scoring rule or an existing result.

| File | Fix |
|---|---|
| `novel/tabpfn_curve.py` | C3: at a plant's earliest cut-offs no training plant has 40 days of data before $T$, so with no own history TabPFN had no rows to fit. With fewer than 50 rows it now returns the base forecast, as the LightGBM methods of C1(ii) already did. |
| `novel/icl_model.py` | C4: LODO with `--ckpt` loads the synthetic plants only when a model must be trained, since saved models need none. |

All three control checks passed on Colab. XGBoost had to be pinned to 3.0.2 for the baselines to reproduce exactly.

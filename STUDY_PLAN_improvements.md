# Study plan: testing the proposed improvements to the zero-shot PV benchmark

Companion to `REVIEW_novelty_and_improvements.md`. Written 2026-10-28. Every experiment below reuses the existing 30-plant benchmark, the LOSO and LODO protocols, the 10/20 development/confirmation split and the nested-tuning loop; nothing is scored on a plant whose power touched the model, except where a rung of the information ladder says so explicitly.

---

## 0. Ground rules (pre-registration)

Fix these before any new run and keep them in a dated file (`prereg.md`) in the repository.

- **Primary endpoint.** Mean nRMSE over 30 plants under **LODO**. LOSO is secondary. Forecasting h = 1 is tertiary.
- **Reference model.** Tuned XGBoost (LODO 9.41 %, LOSO 8.95 %) for prediction; nested-tuned direct XGBoost for forecasting. PHOEBUS is a second reference, not the target.
- **Success threshold.** A change counts only if it lowers the primary endpoint by at least 0.3 points *and* is better at 19 or more of 30 plants with one-sided Wilcoxon p < 0.05 after Holm correction over the family of changes tested in the same stage. From the per-plant standard deviations in the current tables, 0.3 points is roughly the minimum detectable effect at n = 30; anything smaller is reported as "no detectable change".
- **Design freeze.** Each new component is designed on the 10 development plants only (`_split.json`), frozen, then run once on all 30. Confirmation-20 results are reported next to all-30 results, as in the current paper.
- **Seeds.** Three seeds for every learned model from Stage 2 onward (members are already seeded; loop over `seed` in `cfg`). Report mean and seed spread.
- **Compute budget.** One LOSO PHOEBUS run is 75 min on two cores; one LODO run about 40 min; nested tuning of three tree families with 8 trials took the bulk of the earlier study. Budget below assumes the same two-core machine; a GPU or an 8-core box divides the wall-clock by 3 to 4.
- **Negative results are kept.** Every stage ends with a one-line entry in the design log (Section 7.4 of the manuscript).

---

## Stage 1. Restore the pipeline (prerequisite, 1 day)

1. Copy `loso32.py`, `results/main/fold_*.json` and `tables/per_site_metrics_long.csv` from the other machine.
2. Add `paths.py` (`ROOT = os.environ.get('LOSO_ROOT', <project dir>)`) and replace the 48 hard-coded `absolute` paths.
3. Run `prep.py` and `prep_nwp.py` to regenerate `novel/data/*.npz` and `novel/data_nwp/*.npz`.
4. **Reproduction check.** Re-run `fuse.py phoebus_loso` and `fuse.py phoebus_lodo3` from the saved `members_*.pkl` and confirm Tables 9 and 10 to two decimals. Then re-run one LOSO fold (PVOD03) and one LODO fold (SOLETE) end to end and confirm the fold JSONs.

Exit criterion: Tables 9, 10, 12 and 16 reproduce.

---

## Stage 2. Target definition and availability (no training; 2 days)

**Hypothesis H1.** A measurable share of the residual error is plant availability and curtailment, which no weather-driven model can predict; removing it changes the ranking of nothing but lowers every model's error and the worst-plant error most.

**Already done on saved predictions** (`ladder_analysis.py`, Part A): flagging 4 % of hours lowers LODO error from 9.71 to 9.01 and the worst plant from 21.2 to 17.4.

**Experiments.**

- 2a. Apply the same detector to every baseline (XGBoost, Mean(trees), physical, Transformer) from the saved baseline predictions. Report a second column "available days" in Tables 9 and 10. Expect every model to drop by 0.5 to 0.7 points and the ranking to be unchanged.
- 2b. Detector sensitivity: `lo` ∈ {0.4, 0.5, 0.6}; daily versus hourly flagging; detector from the untrained physical model versus from the learned-physics expert. Report the fraction of energy flagged per plant and per dataset.
- 2c. Capacity proxy: recompute C as the 99.9th percentile of *available* days only; report PVOD09 and PVOD06 before and after; add a column "C / nameplate" to Table 2.
- 2d. **Training-side cleaning (needs Stage 1).** Retrain tuned XGBoost and PHOEBUS under LODO with flagged days removed from the *training* plants only. Score on all test hours and on available test hours.

**Deliverables.** Table "achievable ceiling": for each model, nRMSE on all hours and on available days, LOSO and LODO. One figure (already drafted: `analysis_extra/fig_ceiling_and_ladder.png`, panel a).

**Decision.** If 2d lowers LODO error of tuned XGBoost by ≥ 0.3 points, training-side cleaning becomes part of the benchmark's standard pipeline and every later stage uses it.

---

## Stage 3. The information ladder (fusion-level only; 3 days)

**Hypothesis H2.** One metered scalar per month from the target plant, used as a shrunk multiplicative anchor, lowers zero-shot error more than any architectural change, and one week of energy is as good as a month of hourly power.

**Already done** (`ladder_analysis.py`, Part B, w chosen leave-one-plant-out): LODO 9.58 to 7.60 with one week's energy.

**Experiments.**

- 3a. **OOB-fitted shrinkage.** Move the anchor into `fuse.py`: for every OOB plant of every fold, compute the previous-month ratio on its OOB predictions and fit w (and the clip range) by minimising the OOB plant-averaged MSE. The target plant's power is then used only for its own anchor, exactly as a utility bill would be. Compare with the leave-one-plant-out w (0.7).
- 3b. **Model-agnostic check.** Apply the same anchor to tuned XGBoost, Mean(trees) and the untrained physical model (needs the `pred_*.npz` of `lodo_tuned` and `results/main`). Hypothesis: the gain is similar for all models, so the anchor is a property of the problem, not of PHOEBUS.
- 3c. **Rungs.** nothing; 1 clear day; 1 week; 1 month energy; 1 month clear-hour energy; 1 month hourly power (a + b·p); 3 months hourly power (per-plant XGBoost fine-tune on the residual, i.e. tier 4); same-site oracle. All rolling, scored on the following month.
- 3d. **Anchor age.** Anchor from month m applied to m+1, m+2, m+3. Shows how fast the gain decays and whether a quarterly bill is enough.
- 3e. **Forecasting.** Apply the month anchor to PHOEBUS-FC and direct XGBoost at h = 1 to 3.
- 3f. **Intervals.** Re-calibrate q_plant on anchored OOB predictions; report coverage and width per rung. Expect narrower intervals at equal coverage because the plant-level bias is partly removed.

**Deliverables.** Ladder figure (panel b of the existing draft, extended with the extra rungs and the baselines), one table per protocol, and a new tier "0.5, metered energy" in Table 1 of the manuscript.

**Decision.** H2 is confirmed if 3a and 3b both show ≥ 1.0 point gain under LODO for every learned model. Then the ladder becomes the headline figure.

---

## Stage 4. Fusion under dataset shift (fusion-level only; 2 days)

**Hypothesis H3.** OOB fusion fails under LODO because four weights are fitted on five OOB datasets; shrinkage toward equal weights, or a sky-state-conditioned gate, recovers at least the equal-weight result (9.40 %) and can reach the bagged GBDT (9.39 %).

**Experiments** (all in `fuse.py`, on saved members; three variants, Holm-corrected as one family).

- 4a. Logit shrinkage: add λ‖a‖² with λ chosen by leave-one-OOB-dataset-out inside the fold.
- 4b. Sky-state gate: w(x) = softmax(A·[1, kt_POA, sin(elev), beam fraction]) fitted on OOB hours; evaluate whether the physics expert dominates on clear hours at the atypical datasets (SOLETE, PVDAQ).
- 4c. Stacking on OOB with non-negative ridge instead of Nelder-Mead softmax.
- Also for forecasting (`fusefc.py`), per horizon.

**Decision.** Keep the variant that is best on the development plants, then run once on all 30. Cite and distinguish arXiv 2609.15035 (horizon-specific expert fusion).

---

## Stage 5. Intervals (fusion-level only; 2 days)

**Hypothesis H4.** A conditional scale and plant-weighted calibration cut q_plant width by a third at equal per-plant coverage.

- 5a. Conformalised quantile regression: an OOB-trained LightGBM quantile model for the 5th and 95th percentiles on (p, kt_POA, elev, beam fraction, temp_cell); q_plant applied to the CQR scores.
- 5b. Weighted conformal with plant weights from fingerprint distance (kernel bandwidth chosen on OOB plants).
- 5c. Horizon-specific calibration for PHOEBUS-FC.
- 5d. Report per plant: coverage, mean width, interval score (Winkler), and the number of plants ≥ 85 % and ≥ 90 %.

**Decision.** Adopt if mean width falls ≥ 25 % with plants ≥ 85 % unchanged (30/30 LOSO, 29/30 LODO).

---

## Stage 6. Tier-0 foundation-model baselines (3 to 4 days)

**Hypothesis H5.** Tabular in-context models (TabPFN v2) tie or beat tuned XGBoost at tier 0; selecting the context by fingerprint similarity gives the first positive result for the fingerprint.

- 6a. TabPFN v2 regression on the 25 features; context = up to 10,000 rows drawn day-balanced from the training plants; LOSO and LODO; no tuning.
- 6b. TabPFN-TS and Chronos-2 with the 25 features as covariates and an empty target history (Longarini et al. 2026 setting), on the forecasting task.
- 6c. **Fingerprint-selected context.** Context rows drawn from the k training plants nearest in DeepSets-fingerprint space (k ∈ {5, 10, 20}, chosen on development plants). Ablation: random context versus fingerprint-selected context.
- 6d. Cost and memory per fold; TabPFN is CPU-feasible at 10k rows.

**Decision.** Any of 6a to 6c that beats tuned XGBoost under LODO by the success threshold becomes a new reference model in Tables 9 and 10.

---

## Stage 7. Sensor-modality domain randomisation (feature level, then full retrain; 1 week)

**Hypothesis H6.** The sign of the LODO bias follows the irradiance measurement modality of the held-out dataset; training on modality-augmented copies of the training plants makes the learners invariant to it.

- 7a. Diagnostic (no training): table of LODO nMBE per dataset against the modality column of `_site_meta.json`; same for the untrained physical model. Confirms the pattern in Section 3 of the review.
- 7b. In `prep.py`, for every plant that measures GHI+DNI+DHI or GHI+DHI, generate a GHI-only (Erbs) feature copy; for every plant with measured POA, a POA-only (GTI-DIRINT) copy; add a modality flag feature.
- 7c. Retrain tuned XGBoost and PHOEBUS under LODO on the union (plants capped at the same number of hours in total, so the balance across plants is unchanged). Score on the test plant's native modality.
- 7d. Ablation: modality flag with and without augmentation.

**Decision.** Adopt if the per-dataset |nMBE| under LODO falls by half and the mean nRMSE by ≥ 0.3 points.

---

## Stage 8. Tuning for shift, wider and for every model (compute-heavy; 1 to 2 weeks)

**Hypothesis H7.** The 12 % tuning gain was obtained with 8 trials; 48 trials and a worst-dataset objective give a further ≥ 0.3 points under LODO, and tuning the deep networks with the same loop removes the "deep nets not tuned" caveat.

- 8a. XGBoost, LightGBM, CatBoost: 48 TPE trials, same inner loop; objective (i) mean inner R², (ii) mean minus 0.5·s.d. across inner held-out datasets. Report chosen hyper-parameters versus the current ones (leaf weight, γ).
- 8b. MLP and Transformer: 16-trial search over width, depth, dropout, learning rate, weight decay with the same inner loop under LODO.
- 8c. PHOEBUS: tune `hid`, `drop`, `mult_scale`, `add_scale`, `phys_aux`, `bag_frac` with 16 trials on the development plants' inner loop only (its design freeze allows hyper-parameters, not components).
- 8d. Three seeds for everything in this stage.

---

## Stage 9. New information for forecasting (optional, 2 to 4 weeks)

- 9a. Open-Meteo historical forecast archive (or ERA5) at all 30 sites: day-ahead arm under LODO for all plants, replacing the 10-station PVOD-only arm.
- 9b. Satellite cloud-motion features for h = 1 to 3 (Himawari-8/9 for China and Australia, GOES for the USA, MSG for Denmark): optical-flow advected clear-sky index at the site. Compare with persistence-based PHOEBUS-FC and direct XGBoost.

---

## Reporting

For every stage, one table per protocol with: mean, median, worst plant, 95 % bootstrap CI, better-at count, one-sided Wilcoxon p, Holm-corrected p within the stage's family, and seed spread. All per-plant numbers go into `tables/*_per_site_long.csv` as now, so `analyze2.py` can regenerate the manuscript tables.

Suggested final structure of the paper after the plan: (1) benchmark and protocols; (2) the achievable ceiling (Stage 2); (3) the information ladder (Stage 3); (4) models at tier 0, including foundation models (Stages 6 to 8); (5) uncertainty (Stage 5); (6) forecasting (Stages 4, 9); (7) design log and negative results.

## Timeline on the two-core machine

| week | stages |
|---|---|
| 1 | 1, 2a to 2c, 3a to 3d |
| 2 | 2d, 3e to 3f, 4, 5 |
| 3 | 6 |
| 4 to 5 | 7, 8 |
| later | 9 |

Stages 2 to 5 need no retraining and can start as soon as Stage 1 is done; Stages 6 to 8 are independent of each other and can run in parallel on separate machines.

---

## Run status (2026-10-28)

Two background queues, started from `novel/`:

| queue | log | contents |
|---|---|---|
| `queue_studies12.sh` | `novel/logs/queue_studies12.log` | Study 1 reproduction (LOSO, LODO, forecasting) and Study 2 retraining without flagged days |
| `queue_overnight.sh` | `novel/logs/overnight.log` | starts when the first prints ALL DONE: reports for Studies 1 to 5; two extra seeds of PHOEBUS under LOSO and LODO; Study 7; XGBoost with 48 trials (two objectives, LODO; mean objective, LOSO); PHOEBUS search on the 10 development plants and the winner once on all 30; Study 8 report |

Results land in `novel/results/study1`, `study2`, `study3`, `study45`, `study7`, `study8` (each with `summary.md`).
Not scheduled: Study 6 (TabPFN works but needs a GPU: 1,500 context x 1,500 predictions took 157 s on this CPU) and Study 9 (needs weather downloads).
Changes to shared code: `code/loso32.py` reads `novel/data/<site>.npz` when `feat/<site>.csv` is absent; `novel/zsnet.py` and `novel/regbdt.py` drop availability-flagged training days only when `ZS_AVAIL_LO` is set.

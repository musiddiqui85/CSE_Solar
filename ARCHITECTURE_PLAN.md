# A new architecture: in-context plant identification

Plan, 2026-10-29. Companion to `REVIEW_novelty_and_improvements.md` and `STUDY_PLAN_improvements.md`.
Evidence scripts: `novel/arch_headroom.py`, `novel/arch_causal.py` (results in `novel/results/arch/`).

Naming note (2026-12-08): the paper calls E2 the cold-start ensemble (CSE). The declarations below keep the name E2 as written.

---

## 1. Why the current line is a dead end

Studies 1 to 9 changed almost everything that sits *inside* a zero-shot model and found no change that clears the 0.3-point threshold:

| what was changed | best result | source |
|---|---|---|
| fusion rule (equal, shrinkage, sky gate, stacking) | no gain over the constant gate | Study 4 |
| interval method (conditional, CQR, weighted) | no narrower intervals at equal coverage | Study 5 |
| sensor-modality augmentation and flag | 9.30 vs 9.35, p = 0.08 | Study 7 |
| more tuning (48 trials, robust objective) | worse under LODO | Study 8 |
| PHOEBUS hyper-parameter search | frozen design stays best | Study 8 |
| downloaded weather as input | +5 points for every model | Study 9 |

The seed spread of PHOEBUS alone (LOSO 8.78 to 9.05) is as large as the PHOEBUS-XGBoost gap. At fixed information, architectures are at a noise floor.

## 2. Where the remaining error is

Corrections fitted on each plant's own power, applied to the saved zero-shot predictions (in-sample, so upper bounds):

| correction on top of PHOEBUS (mean nRMSE, 30 plants) | LODO | LOSO |
|---|---|---|
| none (zero-shot) | 9.72 | 8.78 |
| one scale factor per plant | 8.31 | 7.88 |
| scale + clipping level | 8.31 | 7.88 |
| 7-parameter physical shape (scale, morning/afternoon asymmetry, temperature, clearness, incidence angle, clipping) | 6.91 | 6.74 |
| one scale factor per month | 6.64 | 6.50 |
| one scale factor per day (availability ceiling) | 4.61 | 4.48 |
| LightGBM trained on the plant's own data, alternate weeks (site-specific model) | 5.80 | 5.80 |

The causal version, which uses only the plant's past (months that have a previous month):

| correction fitted on the plant's past only | LODO | LOSO | better than scalar |
|---|---|---|---|
| none | 9.59 | 8.64 | |
| scale from the previous month (Study 3 rule, w = 1) | 7.82 | 7.56 | |
| 6-parameter shape from the previous month, ridge-shrunk to the zero-shot prediction | **7.22** | **7.05** | 25/30, 27/30 |
| same shape from the previous three months | 7.64 | 7.43 | 19/30, 18/30 |
| LightGBM on all earlier months of the plant | **6.78** | **6.78** | 19/30, 18/30 |

Four conclusions drive the design:

1. **Clipping does not matter; shape does.** The second parameter adds nothing, while morning/afternoon asymmetry, temperature and irradiance response remove as much error as the scale factor.
2. **The information is in the plant's own power, not in better weather modelling.** Even a crude 6-parameter correction from one month beats every architecture change by a factor of five.
3. **Recency matters.** Three months of history are worse than one when weighted equally: the plant drifts (soiling, availability, degradation).
4. **With enough history, a plant-specific model wins.** The ideal model must therefore behave like PHOEBUS with no history, like a shape correction with a little history, and like a site-specific model with a lot. No single existing model does all three.

## 3. Proposed architecture

**One network that takes any amount of the target plant's own history as input, from none to months, and is trained across plants to use it.** Zero-shot becomes the empty-history case of the same model, so the paper's present claim is kept, and the paper gains the whole learning curve of a new plant: commissioning day, first day, first week, first month.

Working name: **PV-ICL** (in-context plant identification).

### 3.1 Components

1. **Prior prediction p0.** The fold's PHOEBUS prediction (out-of-bag for training plants, as fusion already uses). The new network corrects p0; it does not replace it. This keeps every zero-shot result and makes the empty-context case safe.
2. **Context encoder.** The plant's history hours, each as (weather features, sun geometry, measured power, p0, power/p0, age of the hour in days, availability flag from `novel/availability.py`). A set transformer with inducing points (fixed cost in the number of context hours) produces:
   - a **plant latent z** (mean and variance, about 16 numbers): the amortised posterior over the plant's parameters;
   - an **attention path**: each query hour attends to context hours with similar sun position and clearness, so localised effects such as horizon shading at one sun angle are copied from history rather than averaged away.
   Age enters every context token, so the encoder can learn the recency weighting that the 3-month fit lacked.
3. **Physics-structured decoder.**
   `ŷ = p0 · exp(θ(z) · φ(x)) + h(x, z, attention)`, with φ = (1, hour-angle sine and cosine, cell-temperature deviation, clearness, incidence cosine), the basis that gave 7.22 above; θ(z) maps the latent to those coefficients; h is a small bounded residual network.
   With an empty context, z takes its learned prior value and ŷ is p0 with a global correction.
4. **Predictive distribution.** Quantile heads (5 to 95 %) trained with the pinball loss, so the intervals narrow as context accumulates. This addresses Study 5, where post-hoc methods could not narrow intervals.

Size: about 0.3 M parameters. Context of up to about 4,000 daylight hours (six months). Runs on the existing CPU; a GPU shortens pretraining (Section 3.3).

### 3.2 Training: episodes that mimic deployment

For each training plant, draw a cutoff date T and a context length L (L = 0 with probability 0.2, otherwise log-uniform between 1 and 180 days). Context = the plant's hours in [T − L, T); targets = the hours in [T, T + 30 days). Strictly causal, never crossing a fold boundary. Loss: pinball over quantiles, plus a small KL term on z.

### 3.3 The data problem, and synthetic plants

A learned prior over plants needs many plants; the benchmark has 29 training plants per LOSO fold and fewer per LODO fold. Two remedies, both ablated:

- **Synthetic plants (pretraining).** pvlib simulations driven by the real weather of the training plants and by ERA5 at random locations (the Study 9 downloader already does this), with randomised tilt and azimuth, DC/AC ratio, temperature coefficient, soiling ramps and cleaning events, partial outages, horizon shading masks and inverter curves. Thousands of plants, generated on the fly. This is the prior-data-fitted-network idea applied to PV physics.
- **Relabelled real plants (augmentation).** Real training-plant power multiplied by smooth random distortions (slow drift, orientation-like asymmetry) to create pseudo-plants with known corrections.

Pretrain on synthetic plants, then fine-tune on the real training plants of each fold.

### 3.4 What is new

| prior work | what it does | difference |
|---|---|---|
| Longarini et al. (2026) | synthetic production history from metadata, fed to generic time-series foundation models for cold start | no learned plant identification, no physics decoder, synthetic history not real power; cold start only |
| Park et al. (2023) | zero-shot PV as a correlation-weighted sum of site-specific models | fixed models, no use of the target's own power, no learning curve |
| Soleimani et al. (2026) | attentive neural process for household load, conditioned on the household's own history | load, not PV; no physics structure; no synthetic prior |
| Jayawardhana et al. (2026); TabPFN-TS | generic tabular in-context learners for time series | generic prior; used here as a baseline (needs a GPU, Study 6) |
| Oreshkin et al. (2026) | zero-shot forecasting from simulated series alone | univariate SARIMA simulator, no physics or covariates |
| Liu et al. (2022) | MAML fine-tuning for few-shot series | gradient fine-tuning per new task; used here as a baseline |

The contribution: amortised physical identification of an unseen plant from whatever history it has, in one model covering the cold-start curve, tested under LOSO and LODO.

## 4. Evaluation

**Protocol.** Same LOSO and LODO folds, design freeze on the 10 development plants, three seeds. For every test plant and every monthly cutoff, evaluate the next 30 days with context lengths L = 0, 1, 3, 7, 14, 30, 90 days and all available history. Report the learning curve.

**Baselines at every L** (all causal, all on identical rows):
1. PHOEBUS zero-shot (L = 0 reference);
2. PHOEBUS + scalar anchor (Study 3);
3. PHOEBUS + 6-parameter ridge shape correction (Section 2);
4. local LightGBM on the context only, and with p0 as an input;
5. XGBoost fine-tuned on the context (warm start from the fold's tuned model);
6. MAML-style fine-tuning of the PHOEBUS networks on the context;
7. TabPFN with the context as in-context rows (GPU; on a subset if the CPU is too slow).

**Pre-registered endpoints** (primary under LODO):
- **H1 (non-inferiority, L = 0):** within 0.3 points of PHOEBUS.
- **H2 (primary, L = 7 and 30 days):** at least 0.3 points better than the best baseline at the same L, at 19 or more of 30 plants, one-sided Wilcoxon p < 0.05 after Holm correction across the two L values.
- **H3 (long context):** no worse than local LightGBM with all history (within 0.3).
- **H4 (intervals):** 90 % intervals with at least 85 % coverage at 30/30 plants at every L, and narrower than plant-level conformal at L ≥ 7.
- **H5 (ablations):** synthetic pretraining, the physics decoder and the attention path each contribute; reported whatever the sign.

Targets for orientation: at L = 30 the bars to beat are 7.22 (shape correction) and 6.78 (local model, longer history); at L = 0 the bar is 9.72.

## 5. Stages

| stage | content | time (8-core CPU) | gate |
|---|---|---|---|
| A0 | headroom and causal checks | done | passed: shape beats scalar at 25/30 |
| A1 | baselines 1 to 5 along the learning curve, all L, both protocols | 2 to 3 days | defines the curve to beat |
| A2 | synthetic plant generator; check against real plants (distribution of clearness, daily ratio, clipping frequency, morning/afternoon asymmetry) | 3 to 4 days | synthetic distributions cover the real ones |
| A3 | model, episodic training, development plants only, LOSO; design freeze | 1 to 1.5 weeks | stop if no gain of 0.3 over the best baseline at L = 7 or 30 on the development plants |
| A4 | all 30 plants, LOSO and LODO, three seeds | 3 to 5 days of compute | H1 to H4 |
| A5 | ablations; baselines 6 and 7 | 3 days (TabPFN needs a GPU) | H5 |
| A6 | forecasting variant: context includes the latest hours, horizons 1 to 3 h, against PHOEBUS-FC | 1 week | optional |

Total: about 4 to 5 weeks to a go or no-go on the full benchmark, with the first hard gate after about 2.5 weeks.

## 6. Risks

- **Leakage.** Context must end before the first target hour and never include another fold's test plant; availability flags are computed from context hours only. A unit test checks both for every episode.
- **The scalar anchor may already take most of the gain at short L.** A1 measures this before any model is built. The shape result (7.22 against 7.82) suggests there is room.
- **Synthetic-to-real gap.** Mitigated by fine-tuning on real plants and by the ablation; if synthetic pretraining does not help, it is dropped.
- **Little history in early months.** Exactly what the learning curve measures; the prior covers it.
- **Compute.** Pretraining on the CPU is feasible for a 0.3 M-parameter model, but a GPU would cut it from days to hours and is required for the TabPFN baseline.

## 7. Alternatives considered

| option | verdict |
|---|---|
| Pure zero-shot model trained on a synthetic prior | covered by PV-ICL at L = 0; Study 7 suggests input-side augmentation alone does not help |
| Spatial graph across neighbouring plants (as a stand-in for satellite cloud motion) | only three usable clusters (PVOD, Yulin, co-located DKASC arrays); deferred |
| Time-series foundation models (Chronos-2, TabPFN-TS) as the main model | generic priors; kept as baselines; GPU needed |
| A larger or deeper PHOEBUS | at the seed noise floor (Section 1) |

## References

- Jayawardhana, M., Sharma, N., Meidani, K., et al. (2026). Zero-shot multivariate time series forecasting using tabular prior fitted networks. arXiv. https://doi.org/10.48550/arxiv.2604.08400
- Liu, L., Han, J., Cui, H. N., et al. (2022). Meta-learning for few-shot time series forecasting. *Journal of Intelligent & Fuzzy Systems*. https://doi.org/10.3233/jifs-212228
- Longarini, L., Rongoni, A., Silenzi, S., et al. (2026). Time series foundation models based on physics-informed synthetic histories for cold-start photovoltaic forecasting. arXiv. https://doi.org/10.48550/arxiv.2606.07457
- Oreshkin, B. N., Jauhari, M., Selvam, R. K., et al. (2026). Zero-shot forecasting by simulation alone. arXiv. https://doi.org/10.48550/arxiv.2601.00970
- Park, S., Kim, D., Moon, J., et al. (2023). Zero-shot photovoltaic power forecasting scheme based on a deep learning model and correlation coefficient. *International Journal of Energy Research*. https://doi.org/10.1155/2023/9936542
- Schreiber, J., & Sick, B. (2022). Synthetic photovoltaic and wind power forecasting data. arXiv. https://doi.org/10.48550/arxiv.2204.00411
- Soleimani, R., Visentin, A., Pesch, D. (2026). Behaviour-conditioned neural processes for adaptive residential short-term load forecasting. arXiv. https://doi.org/10.48550/arxiv.2607.16168

---

## 8. Stage A1 result (2026-11-19): the learning curve to beat

`novel/a1_curve.py`; tables in `novel/results/a1/curve_lodo.md` and `curve_loso.md`. 29 plants (PVOD05 has under 90 days of data),
monthly targets with at least 90 days of history, every history length scored on the same hours. Mean nRMSE, LODO:

| history | PHOEBUS | XGBoost | scalar | shape | local LightGBM | residual LightGBM on PHOEBUS | fine-tuned XGBoost | best |
|---|---|---|---|---|---|---|---|---|
| 0 | 10.03 | 9.56 | | | | | | 9.56 |
| 1 day | | | 8.82 | 9.29 | | | 9.56 | 8.82 |
| 3 days | | | 8.17 | 8.11 | | | 9.61 | 8.11 |
| 7 days | | | 7.89 | 7.95 | 10.96 | 8.64 | 8.73 | 7.89 |
| 14 days | | | 7.81 | 7.65 | 8.80 | 7.72 | 8.32 | 7.65 |
| 30 days | | | 7.91 | 7.52 | 7.70 | 7.29 | 7.94 | 7.29 |
| 90 days | | | 8.60 | 7.89 | 7.32 | 7.09 | 7.86 | 7.09 |
| all | | | 8.86 | 7.98 | 6.98 | 6.92 | 7.47 | 6.92 |

(blank = falls back to the zero-shot prediction because the history is too short). LOSO shows the same pattern, 8.99 at zero history to 6.83 with all history.

- **No baseline is best everywhere.** Fixed one- or six-parameter rules win up to two weeks; a residual model on top of PHOEBUS wins from one month. This is the gap the in-context model must close with one network.
- **Old history hurts the simple rules** (scalar: 7.81 at 14 days, 8.86 with all history), confirming that recency must be learned.
- **Fine-tuning XGBoost is a weak baseline** at every length.
- **Revised H2 targets (LODO):** at 7 days, at most 7.59 (best 7.89 minus 0.3); at 30 days, at most 6.99 (7.29 minus 0.3). With zero history, within 0.3 of 9.56 (XGBoost) or 10.03 (PHOEBUS) on these months.

GPU check (Colab, Tesla T4): the encoder-decoder inner loop runs at 56 episodes per second (about 1 hour per 200,000 episodes, against about 10 hours on the local CPU); TabPFN 1,500 x 1,500 in 4.7 s (157 s on the CPU).

---

## 9. Stage A2 result (2026-11-19): synthetic plants

Generator `novel/syn_plants.py`, check `novel/syn_validate.py`; data in `novel/data_syn/` (index with source and true parameters in `index.csv`),
gate tables in `novel/results/a2/`.

**What a synthetic plant is.** A 1-2 year window of real weather (the measured GHI, temperature and wind of a benchmark plant, or ERA5 at a benchmark
location), a plant with random true properties, and the same processing as the real data (daytime hours above 5 deg, capacity = 99.9th percentile,
outage hours dropped, features built from the *metadata* orientation). True properties: orientation error against metadata, DC/AC ratio, inverter
efficiency, temperature coefficient and mounting, incidence-angle and low-light and spectral losses, Perez or Hay-Davies transposition, winter-weighted
soiling with random cleanings, degradation, horizon and row shading, snow, outage days, partial-availability blocks, a rare months-long partial outage,
curtailment, noise, an occasional one-hour timestamp offset, and a sensor-to-array mismatch (calibration bias and drift, day-level and AR(1)
hour-level multiplicative error growing with broken cloud, diffuse-fraction error, air-temperature offset).

**Calibration.** The first version was far too easy (untrained physical model 5 % error against 12 % on real plants). Four rounds of widening the
mismatch and adding winter effects brought it in line. Final set: 808 plants (600 on measured weather, 208 on ERA5), 297 MB.

**Gate: PASS.** For all twelve statistics at least 90 % of the real plants lie inside the synthetic 2.5-97.5 % range:

| statistic | real median | synthetic median | synthetic 95 % range | real plants inside |
|---|---|---|---|---|
| physical-model nRMSE | 11.95 | 10.61 | 3.8 to 22.3 | 93 % |
| error left after one scale factor | 0.86 | 0.82 | 0.42 to 1.00 | 97 % |
| error left after the shape correction | 0.64 | 0.68 | 0.31 to 0.96 | 97 % |
| error left after a scale per day | 0.46 | 0.38 | 0.13 to 0.84 | 97 % |
| day-to-day spread of the energy ratio | 0.24 | 0.13 | 0.04 to 0.47 | 93 % |
| flagged-day share | 0.014 | 0.011 | 0 to 0.24 | 97 % |
| temperature slope of the ratio | 0.006 | 0.003 | -0.003 to 0.011 | 90 % |
| within-day residual autocorrelation | 0.77 | 0.83 | 0.50 to 0.95 | 90 % |

(full table: `novel/results/a2/gate.md`.)

**Caveats.**
- The generator was calibrated against summary statistics of all 30 benchmark plants, test plants included. This is distribution-level information
  (wide parameter ranges), never a fit to any plant's hours, but it is not the strict 10-plant design freeze. The A5 ablation (with and without
  synthetic pretraining), reported on the 20 confirmation plants, is the check that it confers no unfair advantage.
- Coverage passes, but two distributions are shifted: synthetic plants have less day-to-day spread (median 0.13 against 0.24) and a weaker
  temperature slope (0.003 against 0.006); the morning/afternoon asymmetry is much wider than in the real plants (orientation errors are generous).
- **Leakage rule for training:** 600 plants reuse a benchmark plant's measured weather and 208 reuse ERA5 at a benchmark location. A fold must drop
  every synthetic plant whose `src_site` (or `shared_sites`, for co-located DKASC arrays) is a test plant (LOSO) or in the test dataset (LODO).
- ERA5 at about 60 extra locations (other climates) is still downloading (`novel/syn_download.py`; the Open-Meteo archive is slow today). When it
  finishes, `python novel/syn_plants.py --n-meas 20 --n-era5-real 8 --n-era5-extra 12` adds about 740 plants without touching the existing ones,
  and `python novel/syn_validate.py` re-checks the gate.

---

## 10. Stage A3 status (2026-11-19): model built, ready for the GPU run

Code: `novel/icl_prep.py` (base predictions), `novel/icl_model.py` (model, episodes, training, evaluation on the A1 targets), Colab notebook
`colab/PV_A3_train.ipynb` with add-on `colab/pv_a3.zip`.

**Design decisions taken during A3 (on development plants only):**
- **Base prediction = the fold's tuned XGBoost, not PHOEBUS.** PHOEBUS member weights are not stored, so PHOEBUS cannot predict on synthetic
  plants. XGBoost can, for every plant: the fold model for the test plant and for synthetic plants; a 5-group cross-fit for the real training
  plants (neither the plant's nor the test plant's power shaped its base); a model on the 20 confirmation plants for the shared pretraining.
- **Closed-form context summaries are fed to the model.** A first version learned an excellent zero-shot prior (SG7: 6.24 against 7.90 for
  PHOEBUS) but hardly used the history (5.99 with all history, against 4.2 to 4.9 for the A1 baselines). Adding the summaries the baselines use
  (energy ratios over all / 7 / 1 days, ridge shape coefficients, residual statistics; and the scale- and shape-corrected base for each hour) fixed this.

**CPU check, one development plant (SG7), small model (d = 64), 400 + 150 steps:**

| history | in-context model | best A1 baseline | difference |
|---|---|---|---|
| 0 | 6.36 | 7.90 (PHOEBUS) | -1.54 |
| 1 day | 5.19 | 6.05 (scalar) | -0.86 |
| 3 days | 5.10 | 5.65 (shape) | -0.55 |
| 7 days | 5.06 | 4.90 (residual LightGBM) | +0.16 |
| 30 days | 5.05 | 4.47 (residual LightGBM) | +0.58 |
| all | 5.11 | 4.51 (residual LightGBM) | +0.60 |

One plant and a short run: indicative only. 90 % intervals cover 94-98 % (too wide). The full run (d = 128, 3,000 pretraining + 1,000 fine-tuning
steps per fold, histories up to 2,048 hours) is about 1.5 to 2 hours on a T4 and decides the A3 gate on all 10 development plants.

The extra-location ERA5 download for more synthetic climates is still crawling (2 of 62 locations); A3 runs without it.

---

## 11. Stage A3 result (2026-11-19): gate FAILED

Full run on a Colab T4 (25 minutes): d = 128, 0.91 M parameters, 3,000 pretraining steps on 536 synthetic plants, 1,000 fine-tuning steps per
fold, 10 development plants, LOSO, A1 targets. Files: `novel/results/a3_run1/` (copied from Drive `pv_paper/a3_run1/`).

| history | in-context model | best A1 baseline | difference | plants better |
|---|---|---|---|---|
| 0 | 10.45 | 9.79 (PHOEBUS) | +0.66 | 2/10 |
| 1 day | 8.97 | 8.98 (shape) | -0.01 | 5/10 |
| 3 days | 8.43 | 8.30 (shape) | +0.13 | 7/10 |
| 7 days | 8.02 | 7.95 (shape) | +0.07 | 6/10 |
| 14 days | 7.90 | 7.76 (shape) | +0.14 | 6/10 |
| 30 days | 7.92 | 7.62 (shape) | +0.30 | 3/10 |
| 90 days | 8.07 | 7.65 (residual LightGBM) | +0.42 | 4/10 |
| all | 8.04 | 7.83 (residual LightGBM) | +0.21 | 4/10 |

Gate: at least 0.3 better at 7 or 30 days. Result: +0.07 and +0.30 (worse). **FAIL.** 90 % intervals cover 83-88 %.

**Why.**
- **The learned model is, on average, the closed-form shape correction it was given as an input**, no better. It wins modestly on typical plants
  (DKA7, PVDAQ1433, SG7, YL2, YL3 at 7 days) and loses on atypical ones.
- **It under-corrects plants outside the synthetic prior.** PVOD09 (long partial availability, energy ratio 0.51, below the synthetic 2.5 % quantile
  of 0.74): 7.85 at 7 days against 5.23 for the shape fit. The prior pulls corrections towards typical plants: the classic shrinkage failure of
  amortised inference when the prior is too narrow.
- **With no history it harms some plants** (PVOD03 10.94 against 6.66 for its own XGBoost base; PVOD09, YL2): a zero-shot bias learned from the
  synthetic-plus-real mixture that does not transfer.
- Pretraining loss stopped improving after about 1,000 of 3,000 steps (9.14 -> 9.11), so longer training alone is unlikely to change the picture.

**Per the pre-registered rule this line stops here.** Any further variant would be tuned on the same 10 development plants after seeing this result,
so it would have to be declared as a post-hoc iteration, and the 20 confirmation plants must stay untouched until a single final run.

---

## 12. Untuned TabPFN on the A1 targets (2026-11-19): gate FAILED, but the first method to beat the baselines on most plants

`novel/tabpfn_curve.py`, Colab T4 (~3.7 hours, all 226 development plant-months complete), results in `novel/results/tabpfn_run1/`.
TabPFN v2 regression, 8 estimators, no training. Every method scored on exactly the same plant-months.

| history | best baseline | own history only | own + 1,500 hours of other plants | in-context model (A3) |
|---|---|---|---|---|
| 0 | 9.79 (PHOEBUS) | 10.09 (= base) | 10.47 | 10.45 |
| 1 day | 8.98 (shape) | 14.69 | 9.47 | 8.97 |
| 3 days | 8.30 (shape) | 11.21 | 8.58 | 8.43 |
| 7 days | 7.95 (shape) | 10.28 | **7.76** (7/10 plants better, p = 0.25) | 8.02 |
| 14 days | 7.76 (shape) | 9.50 | **7.44** (8/10, p = 0.08) | 7.90 |
| 30 days | 7.62 (shape) | 8.50 | **7.45** (6/10, p = 0.19) | 7.92 |
| 90 days | 7.65 (residual LightGBM) | 8.17 | **7.40** (7/10, p = 0.02) | 8.07 |
| all | 7.83 (residual LightGBM) | 7.73 | **7.40** (6/10, p = 0.04) | 8.04 |

(p: one-sided Wilcoxon over the 10 plants, uncorrected.) 90 % intervals cover 82-86 % (mixed version): under-covered.

- **Gate: FAIL** (needs -0.3 at 7 or 30 days; got -0.18 and -0.17). But the mixed version is better than every baseline at every history
  length from 7 days on, which no other method managed.
- **Own history alone is poor**: with only a few days of rows TabPFN extrapolates badly (14.7 with one day). Seeing other plants' hours, marked
  with an own-plant flag, is what makes it work: the other plants act as the prior, the own rows as the correction.
- **It succeeds where the A3 model failed**: PVOD09 (unusual availability) 4.74 at 7 days against 5.23 (shape) and 7.85 (A3). It fails at SG8
  (16.3 against 15.6) and PVDAQ1433 at 7 days.
- **TabPFN and the A3 model win on different plants** (A3: PVDAQ1433, YL2, YL3, SG8; TabPFN: DKA4A, DKA7, SG7, PVOD07, PVOD09), so an
  ensemble may beat both. Untested, and post-hoc.

**Candidate declared post-hoc iteration (not run):** the mixed context plus the closed-form corrections as features (scale- and shape-corrected
base for every row, computed for other plants' rows from their own preceding 30 days), and an ensemble with the A3 model. Development plants only;
the 20 confirmation plants are touched once, at the end.

---

## 13. Declared post-hoc iteration P1 (specified 2026-11-19, before any run)

Designed after seeing the A3 and TabPFN development results, so it is post-hoc by construction. Fixed in advance:
- **tabpfn_mixc**: the mixed TabPFN context (1,500 hours from the 29 other plants, own history up to 1,000 hours, own-plant flag) plus three
  features on every row: base scaled by the history's energy ratio, base corrected by the history's ridge shape fit (lambda 0.1), and
  log(1 + history hours). For other plants' rows these come from that plant's own history before a random cutoff (4 cutoffs per plant,
  history length 0 with p = 0.1, else log-uniform 1-180 days), exactly mirroring the test plant. 8 estimators, untuned.
- **Ensembles, equal weights, no fitting:** E1 = mean(tabpfn_mixc, A3 model) is the **primary** candidate; secondary: E2 = mean(tabpfn_mixc,
  A3 model, A1 shape on PHOEBUS), E3 = mean(tabpfn_mixc, A1 shape).
- **Gate unchanged:** at least 0.3 better than the best A1 baseline at 7 or 30 days, 10 development plants, LOSO.
- **Afterwards:** whichever single method is best on the development plants (chosen by mean of the 7- and 30-day differences) is run
  once on the 20 confirmation plants. No further iteration after that run.

### P1 result (2026-11-20): primary ensemble PASSES on the development plants

Files: `novel/results/posthoc_p1/` (summary, per-plant, sums of squares); predictions in `novel/results/tabpfn_run2/` and `novel/results/a3_run1/preds_*.npz`.
Sanity checks: recomputed shape baseline equals A1 exactly; every prediction file covers all 226 development plant-months.

| history | best A1 baseline | tabpfn_mixc | A3 model | E1 = mean(tabpfn_mixc, A3) | E2 = E1 members + shape | E3 = tabpfn_mixc + shape |
|---|---|---|---|---|---|---|
| 0 | 9.79 | 10.47 | 10.45 | 10.20 | 9.99 | 9.93 |
| 1 day | 8.98 | 9.49 | 8.97 | 8.89 | **8.77** | 8.92 |
| 3 days | 8.30 | 8.57 | 8.43 | 7.99 | **7.97** | 8.18 |
| 7 days | 7.95 | 7.85 | 8.02 | **7.53** (8/10, p = 0.005) | 7.55 (10/10) | 7.68 |
| 14 days | 7.76 | 7.53 | 7.90 | **7.32** (10/10, p = 0.001) | 7.33 (10/10) | 7.44 |
| 30 days | 7.62 | 7.54 | 7.92 | 7.31 (9/10, p = 0.002) | **7.22** (10/10) | 7.31 |
| 90 days | 7.65 | 7.50 | 8.07 | 7.34 | **7.22** | 7.28 |
| all | 7.83 | 7.53 | 8.04 | **7.30** | 7.31 | 7.43 |

(p: one-sided Wilcoxon over 10 plants, uncorrected.)

- **Gate:** E1 (primary) PASS (7 d -0.42, 30 d -0.31); E2 PASS (-0.40, -0.40); E3 PASS (-0.26, -0.31); tabpfn_mixc alone FAIL (-0.10, -0.08).
- **Selected for confirmation by the pre-declared rule** (best mean of the 7- and 30-day differences): **E2** (-0.397 against -0.365 for E1).
- The correction features did not help TabPFN on its own (7 days: 7.85 against 7.76 for the plain mixed version in run 1). The gain comes from
  averaging models that err on different plants.
- **With no history every ensemble is worse than PHOEBUS** (E2 9.99 against 9.79): zero-shot stays PHOEBUS.
- Caveat: designed and selected on the same 10 plants after seeing earlier results; the confirmation run is the real test.

**Confirmation run (pre-declared, once):** E2 on the 20 confirmation plants, LOSO, A1 targets, same recipe mirrored: A3 pretraining on synthetic
plants not sourced from any confirmation plant, with the pretraining base fitted on the 10 development plants only (the development run used the
mirror image); fold bases, cross-fitting, fine-tuning, TabPFN settings and equal weights unchanged.

### Confirmation run prepared (2026-11-20)

19 scorable confirmation plants (PVOD05 has no target month), 298 plant-months. Mirrored pretraining base `b_pre_syn_conf.npz`: XGBoost fitted on
the 10 development plants; 264 synthetic plants (those not built on any confirmation plant's weather; the development run had 536). Fold bases and
cross-fitting built by `novel/icl_prep.py --folds CONF`. Colab: `colab/PV_confirmation.ipynb` with add-on `colab/pv_conf.zip`; outputs
`a3_conf/` and `tabpfn_conf/` on Drive; ensemble afterwards with `python novel/posthoc_ensemble.py --tabpfn novel/results/tabpfn_conf --icl
novel/results/a3_conf --folds CONF --out novel/results/confirmation`. The selected method is E2; E1 and E3 are reported alongside but do not
replace E2 whatever the result.

## 14. Confirmation result (2026-11-20): the selected ensemble E2 is CONFIRMED on the untouched plants

Run once, as declared. 19 scorable confirmation plants, 298 plant-months, LOSO, A1 targets. Checks: training log shows the mirrored pretraining
(264 synthetic plants) and all 19 folds; every prediction file covers exactly the A1 months; recomputed shape baseline equals A1 exactly.
Files: `novel/results/confirmation/`, predictions in `novel/results/a3_conf/` and `novel/results/tabpfn_conf/`.

**E2 = mean(TabPFN with correction features, A3 in-context model, A1 shape correction on PHOEBUS), equal weights:**

| history | best A1 baseline | E2 | difference | relative | plants better | one-sided Wilcoxon p |
|---|---|---|---|---|---|---|
| 0 | 8.57 (PHOEBUS) | 8.63 | +0.06 | +0.7 % | 7/19 | |
| 1 day | 7.78 | 7.50 | -0.27 | -3.5 % | 13/19 | 0.036 |
| 3 days | 7.44 | 6.91 | -0.53 | -7.1 % | 17/19 | 0.00002 |
| **7 days** | 7.33 | **6.74** | **-0.59** | **-8.1 %** | **17/19** | **0.00001** |
| 14 days | 7.01 | 6.53 | -0.49 | -7.0 % | 18/19 | < 0.00001 |
| **30 days** | 6.85 | **6.39** | **-0.47** | **-6.8 %** | **17/19** | **0.00003** |
| 90 days | 6.55 | 6.46 | -0.09 | -1.4 % | 13/19 | 0.16 |
| all | 6.30 | 6.37 | +0.07 | +1.1 % | 11/19 | 0.51 |

- **Gate: PASS** at both points (-0.59 and -0.47; Holm-corrected p = 0.00002 and 0.00003).
- The other ensembles, reported but not selected: E1 = mean(TabPFN, A3) -0.71 / -0.60 (better than E2 here); E3 -0.43 / -0.33; TabPFN alone
  -0.39 / -0.49; A3 alone -0.37 / +0.03.
- **Where it helps:** 3 days to 1 month of plant history (7-8 % lower error than the best closed-form or local model). With 3+ months of
  history a residual LightGBM on PHOEBUS is as good; with no history PHOEBUS stays best.
- Against the zero-shot model on the same months, one week of history takes the error from 8.57 (PHOEBUS) to 6.74 (-21 %).
- Remaining caveats: E2 was designed after development-plant results (declared post-hoc), then confirmed once on untouched plants; the
  generator of the synthetic plants used summary statistics of all 30 plants (section 9); LOSO only (LODO not run); one seed.

## 15. Robustness checks (specified 2026-11-20, before any run)

Same recipe as the confirmed E2, no changes to models, settings or weights.
- **LODO (6 dataset folds, 29 scorable plants, seed 0).** Fold bases `novel/results/a3/b_lodo_<dataset>.npz` (`icl_prep.py --protocol lodo`):
  test plants from the A1 LODO fold model; real training plants only from other datasets, cross-fitted in 5 groups with the fold's
  LODO-tuned settings; synthetic plants not built on the held-out dataset's weather (e.g. PVOD fold 528 of 808). One pretraining per
  dataset on that synthetic set, fine-tuning on the other datasets' real plants plus that set. TabPFN's other-plant context drawn from other
  datasets only. Scored against the A1 LODO baselines (shape on PHOEBUS LODO), same gate. The Colab notebook rebuilds the LODO bases from
  data already on Drive, so the TabPFN and in-context runs use identical bases.
- **Seeds (LOSO, 29 plants).** In-context model retrained with seeds 1 and 2 (development and confirmation mirrors); TabPFN with seeds 1
  and 2 (random state and other-plant samples). Shape is deterministic. Report E2 per seed and the spread; seed 0 on all 29 plants is
  -0.52 at 7 days (27/29 plants better) and -0.47 at 30 days (25/29), `novel/results/robust_loso_seed0/`.
- Colab: `colab/PV_robustness.ipynb`, sections in priority order (LODO first), resumable across sessions, about 15 T4-hours in total.

## 16. Robustness result (2026-11-30): E2 holds under LODO and across seeds

All runs as specified in section 15, all complete: 29 plants in each folder, sanity check (recomputed shape against A1) 0.0000 everywhere.
During the run `novel/tabpfn_curve.py` gained per-month checkpoints (`partial_<S>.npz`) because Colab sessions ended mid-plant;
a kill-and-resume test gave bit-identical predictions, so results are unaffected.

**LODO (seed 0), 29 plants, against the A1 LODO baselines** (`novel/results/robust_lodo/`)

| History | Best baseline | E2 | E2 − best | Plants better | Wilcoxon p (one-sided) |
|---|---|---|---|---|---|
| 0 | xgb 9.556 | 9.592 | +0.036 | 11/29 | |
| 1 d | scalar 8.818 | 8.382 | −0.437 | 23/29 | |
| 7 d | scalar 7.891 | 7.133 | **−0.759** | 28/29 | 4.7e-08 |
| 30 d | lgbm_resid 7.290 | 6.753 | **−0.537** | 24/29 | 4.4e-06 |
| 90 d | lgbm_resid 7.087 | 6.854 | −0.233 | 20/29 | |
| all | lgbm_resid 6.921 | 6.848 | −0.073 | 16/29 | |

Gate PASS. The margin is larger than under LOSO (−0.52 / −0.47), because the baselines lose more when the whole dataset is held out
while the ensemble's correction from the plant's own history does not depend on having a sibling plant in training.

**LOSO seeds, 29 plants** (`novel/results/robust_loso_seed{0,1,2}/`)

| Seed | E2 − best, 7 d | plants better | p | E2 − best, 30 d | plants better | p |
|---|---|---|---|---|---|---|
| 0 | −0.523 | 27/29 | 1.9e-08 | −0.470 | 25/29 | 6.0e-06 |
| 1 | −0.529 | 27/29 | 1.3e-08 | −0.457 | 25/29 | 9.2e-06 |
| 2 | −0.549 | 28/29 | 3.7e-09 | −0.465 | 24/29 | 1.6e-05 |
| mean ± range | −0.534 (range 0.026) | | | −0.464 (range 0.013) | | |

Seed spread is about 0.03 nRMSE points, an order of magnitude below the effect. Components vary more than the ensemble
(TabPFN alone at 7 days −0.29 to −0.35; in-context model alone −0.21 to −0.23), which is the averaging doing its job.

**Observations, not re-selections.** E1 (TabPFN + in-context, without shape) beats E2 in every run here (LODO −0.93 / −0.57; LOSO seeds
−0.61 to −0.64 / −0.49 to −0.53), as it did on the confirmation plants. E2 stays the reported method because it was selected on the
development plants before confirmation; switching now would be selection on the test data. E1 can be reported as a secondary
result. At zero history no ensemble beats the zero-shot baseline (E2 +0.04 LODO, +0.11 to +0.20 LOSO); the gain appears from
1 day of history and fades by 90 days to all history.

## 17. Intervals for E2 (specified 2026-11-30, before any run)

E2 has no calibrated intervals; TabPFN's own 90 % quantiles cover 0.83-0.86. One method, fixed here, no variants tried:
the manuscript's plant-level conformal rule (`fuse.py: conformal_fit`) applied to E2's hourly predictions on the A1 targets.
- For each test plant S and history length L: calibration plants = the other scorable plants (LOSO), or the plants of the other
  datasets (LODO, so the held-out dataset contributes nothing). Their E2 residuals on their own A1 target months at the same L
  give the scale s(p) = a + b p (least squares on |residual|) and the plant-level quantile q_plant (alpha = 0.1, the
  ceil((n+1)(1 - alpha))-th smallest per-plant 90 % quantile of |residual| / s). q_pool (hours pooled, plants weighted equally)
  is reported alongside, as in the manuscript.
- Interval: [max(0, p - q s(p)), p + q s(p)]. Scored on the test plant's A1 target hours at the same L.
- Report per L: mean per-plant coverage, worst plant, plants >= 85 % and >= 90 %, mean width (% of capacity). Seed 0, LOSO (29
  plants) and LODO (29 plants). Reference: the same rule on PHOEBUS at L = 0 and TabPFN's raw 5-95 % quantiles.
- Script: `novel/e2_intervals.py`; output `novel/results/e2_intervals/`.

**Result (2026-11-30).** Run once as specified; E2 rebuilt exactly (max SSE difference 4e-15 against the scored runs). Plant-level
conformal holds for E2 at every history length: mean per-plant coverage 0.96, 28 of 29 plants at or above 85 % (29/29 at L = 0
under LOSO), worst plant 0.80-0.82 (LOSO) and 0.75-0.81 (LODO). Width falls with history: LOSO 40.5 (zero-shot) to 35.3 at 7 days
and 34.3 at 30 days (-13 % and -15 %); LODO, against zero-shot PHOEBUS at 46.2, to 35.7 and 33.0 (-23 % and -28 %).
TabPFN's own quantiles under-cover (mean 0.82-0.86; only 10-19 of 29 plants at 85 %). q_pool keeps 0.90 on average but fails
8-9 plants, as in the manuscript. Files: `novel/results/e2_intervals/`, `paper/tables/intervals.csv`.

## 18. Two follow-up runs (specified 2026-11-30, before any run)

Same E2 recipe, settings and seed 0 as confirmed; nothing is tuned on these runs.

**A5. E2 without synthetic pretraining (the check promised in section 9 for the generator caveat).** The generator was calibrated on
summary statistics of all 30 plants. If synthetic pretraining carries that information into the confirmation result, removing it should
remove the gain. Run: the in-context model is trained per fold from scratch on the 29 other real plants only, for the same total number of
steps (3,000 + 1,000), at the pretraining learning rate, normalisation from the training plants; everything else unchanged
(`icl_model.py --no-syn`). E2 = mean(TabPFN as confirmed, this model, shape). Plants: the 19 confirmation plants, LOSO, scored on the A1
targets against the same baselines. Report E2 and the in-context model alone at 7 and 30 days next to the confirmed values (−0.59 / −0.47).
Reading: if E2 without synthetic pretraining keeps most of the gain (within 0.15 of the confirmed difference at both points), the generator
caveat does not affect the headline; if the gain falls below the 0.3 gate, synthetic pretraining is essential and the caveat stays prominent.

**IFS. E2 with downloaded weather forecasts instead of on-site sensors.** The realistic case for a plant without its own pyranometer.
Inputs: `novel/data_wx/ifs/` (Study 9: ECMWF IFS archived forecasts, same rows and targets as the measured data). Every component is
rebuilt on these inputs: PHOEBUS zero-shot on IFS (`wx_ifs_loso`, already run in Study 9), the A1 baselines and their fold XGBoost
(`novel/results/a1_ifs/`), the in-context model's bases (`a3_ifs/`) with the development/confirmation mirrored pretraining, TabPFN, and E2.
Tuned settings are the measured-input ones (as in Study 9). Synthetic plants are unchanged (sensor-like inputs). LOSO, 29 plants, seed 0.
Scored against the A1 baselines rebuilt on IFS, same gate. Switch: environment variable `PV_INPUT=ifs` (`novel/variant.py`); with it unset
every script behaves exactly as before.

**Addendum to the IFS run (2026-12-03, before any IFS result is back).** The IFS archive does not reach back to every plant's period.
`novel/data_wx/ifs/` falls back to ERA5 reanalysis where it has no IFS (`wx_src` = False): all hours of DKA1A, DKA1C, DKA3A and DKA4A
(2013-2016) and 90 % of PVDAQ1433 (2010-2018). Reporting is therefore: primary, all 29 plants ("downloaded weather": IFS where the archive
exists, ERA5 before it); secondary, the 24 plants with IFS on every hour (the 29 minus those five). Same gate on both; nothing else changes.

## 19. Results of the follow-up runs (2026-12-07)

All folders complete (A5 19 plants; IFS in-context model 10 + 19, TabPFN 29). Sanity: recomputed shape equals the A1 baseline of the
same inputs exactly (0.0000) in every run.

**A5, E2 without synthetic pretraining, 19 confirmation plants** (`novel/results/a5_nosyn/`)

| | 7 days: E2 − best | plants better | p | 30 days: E2 − best | plants better | p |
|---|---|---|---|---|---|---|
| Confirmed (with synthetic pretraining) | −0.59 | 17/19 | 1e-5 | −0.47 | 17/19 | 3e-5 |
| A5 (no synthetic plants) | **−0.60** | 19/19 | 2e-6 | **−0.45** | 14/19 | 2e-3 |

Reading rule (section 18): within 0.15 of the confirmed difference at both points → **met** (+0.01 and +0.02 points of difference).
The generator caveat does not affect the headline. The in-context model alone does get worse without synthetic plants (7 days −0.07
instead of −0.37; 30 days +0.56 instead of +0.03), so pretraining helps that component, but the ensemble does not depend on it: TabPFN
and the shape term carry E2 where the in-context model weakens.

**IFS, E2 on downloaded weather, LOSO** (`novel/results/e2_ifs/`, `e2_ifs_24/`); baselines rebuilt on the same inputs

| Plants | History | Best baseline | E2 | E2 − best | plants better | p |
|---|---|---|---|---|---|---|
| all 29 (primary) | 7 days | 13.61 (xgb_ft) | 13.27 | **−0.35** (−2.6 %) | 27/29 | 1e-6 |
| all 29 (primary) | 30 days | 13.30 (xgb_ft) | 12.97 | **−0.33** (−2.5 %) | 27/29 | 2e-7 |
| 24 with IFS on every hour | 7 days | 13.92 | 13.54 | −0.37 | 22/24 | 1e-5 |
| 24 with IFS on every hour | 30 days | 13.60 | 13.28 | −0.32 | 22/24 | 5e-6 |

Gate PASS on both sets, by a small margin at 30 days. Differences from the sensor-input case:
- Everything is about 6 points worse (zero-shot 14.15 against 8.99), and history helps far less: the best baseline gains 0.85 points from
  0 to 30 days (sensors: 1.85). The forecast error itself cannot be corrected from the plant's power.
- The gain is smaller in absolute (−0.35 against −0.52) and relative terms (−2.6 % against −7 %), but more consistent across plants
  (27/29) and it persists to 90 days and all history (−0.31, −0.27), where on sensor inputs it fades.
- The components swap roles: TabPFN alone is worse than the baselines on IFS (+0.22 at 7 days), the in-context model is the better
  single model (−0.28). E1 and E2 are nearly equal (−0.35 / −0.38 and −0.35 / −0.33).
- With no history E2 equals the best zero-shot model (+0.01).

## 20. Skill score and a foundation-model baseline (specified 2026-12-07, before any run)

Prompted by the literature check in `PAPER_PLAN.md` section 2.7. Neither addition changes the confirmed E2 result (section 14);
both are reported next to it.

**A. Skill against a named reference (descriptive, no gate).**
- Reference: the untrained physical model, P/P_rated = POA/1000 · (1 − 0.004 (T_cell − 25)), clipped to [0, 1]; it needs only
  the plant's metadata and its weather input, so it is what an operator has on day 0 (Yang et al. 2020 recommend an RMSE skill
  score against a stated reference; persistence does not fit a month-ahead hindcast).
- Scored on exactly the A1 target hours. Per plant: skill = 1 − nRMSE_method / nRMSE_ref, nRMSE pooled over the plant's target
  months as in `per_plant.csv`. Reported per history length as the mean of per-plant skill and as 1 − mean nRMSE / mean
  nRMSE_ref, for every method, LOSO and LODO on sensor inputs, and LOSO on IFS inputs.

**B. Chronos-2 as a zero-shot time-series foundation-model baseline.**
- Model: `amazon/chronos-2` (chronos-forecasting 3.0.0), no fine-tuning, median of the predictive distribution, run on CPU.
  *Note added 2026-12-07, before any Chronos-2 result was looked at:* the run may be finished on a Colab GPU (`colab/PV_chronos.ipynb`, same script with `--device cuda`). Only one device's results are used for all three variants; they are accepted only if `novel/chronos_check.py` finds per-plant nRMSE within 0.05 points of the plants already finished on the CPU. A rerun of one plant from the bundle on the CPU reproduced the local result exactly (difference 0.0000).
- Following Longarini et al. (2026): the target history that a new plant lacks is filled with a synthetic history. Here the
  synthetic history is the fold's zero-shot PHOEBUS prediction p0 (a stronger generator than a metadata-only physical model;
  Longarini et al. find the generator matters little).
- For each A1 cut-off T and history length L, the input is an hourly grid over the 2,048 hours before T (the model's default
  context length; so L = 90 days and "all" both see the last 85 days of real power). Target: real power in [T − L, T), p0 before
  T − L. Hours absent from the data are missing (NaN) in the target and 0 in the covariates.
- Covariates, past and known future: poa_global, temp_cell, kt_poa, cos_zen and p0. Horizon: the whole target month (up to 744 h,
  within the model's 1,024-hour limit). Predictions clipped to [0, 1.2] and scored on the same A1 target hours as every
  other method.
- Runs: LOSO and LODO on sensor inputs (p0 from `repro_loso`, `repro_lodo3`), LOSO on IFS inputs (p0 from `wx_ifs_loso`); all 29
  plants. Run once; no tuning of the context length, covariates or quantile.
- Reporting: Chronos-2 is added to the learning-curve tables and figure. Added test: E2 against Chronos-2 at 7 and 30 days
  (one-sided Wilcoxon, Holm over the two), and E2 against the best of {existing baselines, Chronos-2}. If Chronos-2 beats E2
  at 7 or 30 days, the paper says so in the abstract and discussion; the confirmed result is not re-labelled.
- TabPFN-TS is not run separately: E2's TabPFN component already does what TabPFN-TS does (TabPFN regression on the plant's own
  context rows with weather covariates), without TabPFN-TS's calendar features, and it is reported alone in every table.

## 21. Chronos-2: declared run, diagnosis, and a gap-free input format (2026-12-07)

### 21.1 Declared run (section 20 B) - result
Run on a Colab T4 (`colab/PV_chronos.ipynb`); `novel/chronos_check.py` found the GPU numbers identical to the local CPU run on all
31 plants finished on both (largest difference 0.0000 points), so the GPU results are used for all three variants
(`novel/results/chronos_gpu/<variant>/summary.md`). Mean nRMSE (%), 29 plants:

| inputs, protocol | L = 0 | 7 days | 30 days | all | E2 at 7 / 30 days | E2 better at 7 / 30 days | Holm p, 7 / 30 days |
|---|---|---|---|---|---|---|---|
| sensors, LOSO | 12.25 | 11.59 | 11.36 | 10.97 | 7.02 / 6.67 | 28 / 29 plants | 4e-9 / 4e-9 |
| sensors, LODO | 13.10 | 11.69 | 11.29 | 11.00 | 7.13 / 6.75 | 28 / 29 | 4e-9 / 4e-9 |
| IFS, LOSO | 15.61 | 15.89 | 16.53 | 16.27 | 13.27 / 12.97 | 27 / 29 | 9e-9 / 4e-9 |

Chronos-2 in the declared format is worse than zero-shot PHOEBUS at every history length, although PHOEBUS's prediction is one of
its inputs. The best baseline including Chronos-2 is unchanged at every L.

### 21.2 Diagnosis (after seeing 21.1; one plant-month and two more, scratch scripts, not part of the results)
The plants' files hold daytime hours only, so on the declared hourly grid about 60-70 % of the context target is missing
(every night). On DKA1A, October 2013, 7 days of history: Chronos-2 forecasts almost the same clear-day profile every day and
misses the overcast days (12 October: measured mean 0.14, PHOEBUS 0.15, Chronos-2 0.49), month nRMSE 14.7 % against 2.9 % for
PHOEBUS. Filling night hours with zero power does not help (15.2 %). Feeding the same rows as one gap-free sequence (present
hours only, in order) gives 4.6 % with covariates and 28 % without them: in that format the model does use the covariates.
PVDAQ1433 (Sept. 2014) gap-free: 7.1 % at 7 days and 5.2 % at 30 days against 11.5 % zero-shot; SG7 (March 2020): 7.0 / 6.4 %
against 7.0 %. The declared format therefore understates Chronos-2, and the paper cannot rest the comparison on it.

### 21.3 Gap-free format (specified now, before any full run)
- Context: the last 2,048 rows of the plant before T (present hours only, in time order; no grid, no NaN). Target = measured
  power for rows at or after T - L, the fold's zero-shot PHOEBUS prediction before (as in 20 B). Covariates as in 20 B
  (poa_global, temp_cell, kt_poa, cos_zen, p0), past and known future.
- Horizon: exactly the A1 target rows of the month (prediction length = their number, at most 744), median, clipped to [0, 1.2].
- Runs: the same three variants, on Colab (`colab/PV_chronos_gapfree.ipynb`), checked against two plants run locally on the CPU
  (same 0.05-point rule as 20 B).
- Reporting: both formats are reported (the declared one in the SI, with this diagnosis). The main-text Chronos-2 baseline and
  the section 20 B tests (E2 against Chronos-2 at 7 and 30 days, one-sided Wilcoxon, Holm; E2 against the best of {baselines,
  Chronos-2}) use whichever format has the lower mean nRMSE averaged over 7 and 30 days under sensor LOSO, decided per format,
  not per plant. If Chronos-2 beats E2 at 7 or 30 days, the abstract and discussion say so.

### 21.4 Gap-free result (2026-12-07)
Run on a Colab T4 (`colab/PV_chronos_gapfree.ipynb`); identical to the two plants run locally on the CPU (largest difference
0.0000 points). Results in `novel/results/chronos_gapfree/<variant>/summary.md`. Mean nRMSE (%), 29 plants:

| inputs, protocol | L = 0 | 7 days | 30 days | all | E2 at 7 / 30 days | E2 better at 7 / 30 days | Holm p, 7 / 30 days |
|---|---|---|---|---|---|---|---|
| sensors, LOSO | 9.53 | 8.30 | 7.92 | 7.53 | 7.02 / 6.67 | 27 / 27 plants | 3e-8 / 2e-8 |
| sensors, LODO | 10.50 | 8.71 | 8.02 | 7.60 | 7.13 / 6.75 | 26 / 27 | 1e-7 / 1e-7 |
| IFS, LOSO | 14.49 | 14.10 | 14.08 | 13.97 | 13.27 / 12.97 | 29 / 27 | 4e-9 / 2e-8 |

- Rule of 21.3: gap-free (mean of 7 and 30 days, sensor LOSO: 8.11 %) beats the grid (11.48 %), so the gap-free format is the
  main-text Chronos-2 baseline; the grid run and the diagnosis go to the SI.
- E2 beats Chronos-2 at 7 and 30 days in every variant (declared tests pass). Chronos-2 is never the best baseline at any L: the
  best of {baselines, Chronos-2} is the same model as before everywhere, so E2's margin over the best baseline is unchanged.
- Chronos-2 is also behind the simple corrections (scalar, shape) from 1 day on and behind zero-shot PHOEBUS at L = 0, although
  PHOEBUS's prediction is one of its covariates. With IFS inputs it improves little with history (14.5 to 14.0 %).

## 22. SOLETE clock correction (declared 2026-12-08, before any run)

**Finding** (`novel/errata.py`, `paper/tables/errata.md`): SOLETE's timestamps, labelled UTC+1, behave as UTC, so after the
harmoniser's conversion every hour is labelled one hour early. Measured GHI matches ERA5 and clear-sky geometry best 1 h later,
in all four seasons; no other plant shows a shift. Measured irradiance and power share the logger clock, so they agree with
each other; what is wrong is everything computed from the time stamp.

**Affected inputs at SOLETE.** Solar geometry features (cs_ghi, poa_cs, elev, cos_zen, cos_aoi, airmass, hour angle, kt, kt_poa,
kt_elev), the Erbs split of measured POA into direct and diffuse, the tilt/azimuth fitted from GHI and POA (55 deg / 190 deg), the
`phys` and `fut_geo` arrays, and the same geometry in the IFS-input arrays (whose weather was already aligned 1 h later).

**Correction.** Time stamps + 1 h. Tilt and azimuth refitted with the harmoniser's `fit_orientation` (same grid) on the hourly
GHI and POA at the corrected times. Features rebuilt with `features32.build_frame` from the stored measured GHI, POA, air
temperature and wind (the raw files are not on this machine, so the same rows are kept); `phys` and `fut_geo` as in
`novel/prep.py`; IFS arrays as in `novel/study9_build.py` with the standard 30-min alignment on the corrected times. Corrected
arrays go to `novel/data_fix/` and `novel/data_wx_fix/ifs/`; the original arrays are not touched.

**Scope.** Only SOLETE's own held-out fold is rerun. Under LOSO and LODO SOLETE is never in its own fold's training data, so that
fold is exact. The other plants' folds keep SOLETE's original rows in training (1 of 29 training plants) and are not rerun; this
is stated as a limitation.
- Stage 1 (local CPU, now): PHOEBUS, LOSO, SOLETE fold, `phoebus_loso` settings, seed 0, then `fuse.py`; zero-shot nRMSE of
  gate_const4 and of the untrained physical reference, before and after. Control: the same fold run on the original arrays on
  the same machine, so that the difference measures the correction and not hardware or library differences.
- Stage 2 (scope agreed by the authors after stage 1): the A1 learning curve for SOLETE's fold (closed-form and tree baselines,
  TabPFN, in-context model, E2, Chronos-2, intervals), sensor LOSO first, then LODO and IFS.

**Reporting.** The confirmation (section 14) and every table already produced stay as run: they are pre-registered and use the
data as published. The corrected-SOLETE results are a data-correction sensitivity check in the SI, with one sentence in the main
text giving the change in SOLETE's numbers and in the 29-plant means. Same recipe, settings and seeds; nothing is tuned or
selected on these runs. If the correction would flip any declared test (zero-shot gate, E2 against the best baseline at 7 or
30 days, E2 against Chronos-2), the main text says so.

### 22.1 Stage 1 result (2026-12-08)
Rebuild (`novel/solete_fix.py`, log in `novel/results/solete_fix/rebuild_log.json`):
- Control passes: rebuilding at the original times with the original orientation reproduces the stored sensor arrays (largest
  feature difference 6e-5) and the stored IFS arrays exactly, so the rebuild from stored arrays is faithful.
- Orientation at the corrected times: tilt 60 deg, azimuth 200 deg (POA fit RMSE 59 W/m2, against 74 W/m2 for 55 / 190 at the
  original times). 60 deg is the edge of the harmoniser's grid; an unrestricted check puts the optimum at 65 / 195 (RMSE 56).
  The declared grid value (60 / 200) is used.
- Geometry agrees with the power after the fix: r(kt_poa, power / clear-sky POA) 0.85 → 0.95 on hours above 10 deg.
- The untrained physical reference is unchanged (2.07 %): it uses measured POA and cell temperature only.

PHOEBUS, LOSO, SOLETE fold (`novel/results/solete_{orig,fix}_loso/`), nRMSE (%):

| inputs | gate_const4 (PHOEBUS) | ctx expert | free expert | gbdt expert | phys expert |
|---|---|---|---|---|---|
| original (control; identical to `repro_loso`) | 8.93 | 8.56 | 9.45 | 10.22 | 5.74 |
| corrected | 9.57 | 9.75 | 10.07 | 10.36 | 6.00 |
| diagnostic, not declared: corrected times, original orientation | 9.60 | 9.84 | 9.97 | 10.44 | 5.83 |

- The correction makes zero-shot PHOEBUS 0.63 points worse at SOLETE, through the time stamps, not the orientation. The error
  is spread over the day (elevation below / above 15 deg: 9.8 / 9.5 %) with a small negative bias (−2.1 points); models
  trained on other plants simply transfer less well to SOLETE's correct geometry. The 29-plant LOSO zero-shot mean would move
  from 8.99 to about 9.01 %; no declared test changes.

### 22.2 Stage 2, sensor LOSO, seed 0 (agreed by the authors 2026-12-08)
Input variants `PV_INPUT=solfix` (corrected SOLETE) and `solorig` (original arrays, control) in `novel/variant.py`; results in
`*_solfix` / `*_solorig` folders. Done locally:
- A1 baselines (`a1_solorig`, `a1_solfix`): the control reproduces `novel/results/a1` exactly. At SOLETE every closed-form
  baseline gets worse after the fix (A1 target months; e.g. shape 7.75 → 8.33 at 7 days, 7.83 → 8.36 at 30 days), the local
  models gain from 14 days on (lgbm_local 3.69 → 3.24 at 30 days). Because w, lambda and k are chosen by leave-one-plant-out,
  SOLETE's new scores change the chosen variant for 3 other plant-rows (largest change 1.27 points at one plant and L).
- Chronos-2, gap-free (`chronos_gapfree_solfix`): SOLETE 6.60 → 6.87 % at 7 days, 4.96 → 5.31 % at 30 days.
On Colab (`colab/PV_solfix.ipynb`, `pv_solfix.zip` + `pv_a3.zip`): the in-context model (control: pretraining, fine-tuning,
evaluation; corrected: the same trained model evaluated on the corrected arrays, since SOLETE's data never enters its training)
and TabPFN (control and corrected). Then locally: E2 and intervals, and the 29-plant tables with SOLETE replaced.

### 22.3 Stage 2 result, sensor LOSO, seed 0 (2026-12-08)
Colab run copied to `novel/results/solfix_gpu/`; assembled by `novel/solete_fix_stage2.py` →
`novel/results/solete_fix_stage2/` (summary.md, per_plant_{orig,fix}.csv, tests.csv, intervals.csv); SI table
`paper/tables/solete_fix.md`.
- Controls: TabPFN's control reproduces the confirmation run exactly (96 prediction sets, largest hourly difference 0). The
  in-context model's control (fine-tuned with a different random state) differs by at most 0.0009 of capacity per hour; per-L
  nRMSE at SOLETE within 0.0034 points, E2 within 0.0014 points. The rebuilt published 29-plant table matches
  `paper/tables/learning_curve_loso.csv` exactly.
- SOLETE, control → corrected (nRMSE %): E2 5.29 → 5.38 at 7 days, 4.26 → 4.33 at 30 days. TabPFN improves (4.71 → 4.30,
  2.99 → 2.97), the in-context model improves slightly (5.46 → 5.35, 5.42 → 5.28), the shape correction gets worse (7.75 → 8.33,
  7.83 → 8.36) and pulls E2 up. The best baseline at SOLETE gets worse by more, so E2's margin at SOLETE grows.
- 29-plant means, published → SOLETE corrected: E2 7.022 → 7.039 at 7 days, 6.674 → 6.677 at 30 days; E2 minus the best
  baseline −0.523 → −0.569 (7 days) and −0.470 → −0.459 (30 days); plants better 27 → 27 and 25 → 25; Wilcoxon p 1.9e-8 →
  1.9e-8 and 6.0e-6 → 8.0e-6. E2 against Chronos-2: −1.274 → −1.266 (7 days), −1.243 → −1.252 (30 days), same plant counts.
  Leave-one-plant-out choices that move at other plants: SG4 shape lambda at 7 days (0.1 → 0.01; SG4's E2 recomputed from
  the original predictions), DKA7 and SG5 xgb_ft k at 7 days (20 → 50).
- Intervals (plant-level conformal, q_plant): 29-plant mean coverage and worst plant unchanged to three decimals at every L;
  mean width changes by at most 0.01 points; SOLETE's own coverage 0.987 → 0.982 at 7 days.
- No declared test changes (zero-shot gate, E2 against the best baseline at 7 and 30 days, E2 against Chronos-2).
- Not rerun: the other plants' folds (SOLETE's original rows stay in their training), Chronos-2 on the hourly grid (SI run),
  seeds 1-2, LODO and IFS inputs. Given the size of the change, no further stage is planned.

## 23. Day-0 scale: nameplate rescoring (declared 2026-12-08, before any run)

**Issue** (manuscript review, `paper/REVIEW_manuscript_2026-12-08.md` M1). Targets and predictions are in units of the capacity
proxy C = 99.9th percentile of the plant's daytime power over its whole record (`code/harmonize32.py`), test months included.
A zero-shot prediction in kW is therefore p·C, which uses scale information a new plant does not have. A new plant knows its
nameplate N; C/N spans 0.56-1.25 over the 25 core plants with a nameplate (SOLETE and DKA1A/1C/3A/4A have none).

**Design.** Post-hoc rescoring of saved predictions, no retraining, 25 plants with N. A model's output p (fraction of
capacity) is deployed with a day-0 scale S instead of C; in C units the prediction becomes p·S/C. Two day-0 scales:
- (a) raw nameplate, S = N;
- (b) fleet-adjusted nameplate, S = N·ρ, ρ = median C/N over the plants with N that are in the fold's training set (LOSO: the
  other 24; LODO: plants with N in the other datasets). This is what an operator could compute on day 0.
Models: PHOEBUS (gate_const4; `repro_loso`, `repro_lodo3`) and XGBoost (`trees_loso`, `trees_lodo`), LOSO and LODO.
Anchor: the weekly energy rung of Study 3 (`study3_ladder.anchored`, rung 'week', lag 1), applied to the rescaled prediction,
w chosen by leave-one-plant-out over the 25 plants (as Study 3b), on the same scored months as Study 3.
**Metric.** nRMSE in % of C (same units as every table), mean over the 25 plants, for: C scale (as published), (a), (b), and
each anchored. One-sided Wilcoxon over plants for anchored < unanchored at each scale.
**Reporting.** A sensitivity paragraph in the main text (data section and information ladder) and a table in the SI. Main
tables stay as run. Expected direction, written before running: zero-shot error rises under (a) and less under (b); the
weekly anchor recovers most of the difference, so its gain grows. Whatever the result, it is reported.

### 23.1 Result (2026-12-08; `novel/nameplate_rescore.py` → `novel/results/nameplate/`)
Mean nRMSE (% of C) over the 25 plants with a nameplate, zero-shot → after the weekly anchor (w by leave-one-plant-out):

| model, protocol | C (as published) | nameplate × fleet C/N | raw nameplate |
|---|---|---|---|
| PHOEBUS, LOSO | 8.89 → 7.69 (−13 %) | 11.21 → 8.19 (−27 %) | 13.54 → 8.13 (−40 %) |
| PHOEBUS, LODO | 9.78 → 7.92 (−19 %) | 12.15 → 8.34 (−31 %) | 14.66 → 8.51 (−42 %) |
| XGBoost, LOSO | 9.09 → 7.84 (−14 %) | 11.40 → 8.41 (−26 %) | 13.46 → 8.65 (−36 %) |
| XGBoost, LODO | 9.39 → 7.95 (−15 %) | 11.72 → 8.56 (−27 %) | 14.16 → 8.49 (−40 %) |

All anchored < zero-shot with p ≤ 0.002. Fleet ratio ρ = median C/N of the training plants, 0.845-0.870. The mean is driven by
PVOD09 (S/C = 1.53 under the fleet scale: chronic partial outage, C/N = 0.56; zero-shot 38.5 % LOSO, 46.4 % LODO), then
PVDAQ2107 and PVOD06. Median plant, PHOEBUS LOSO: 9.30 (C) vs 9.76 (fleet) zero-shot; 6.69 vs 7.29 anchored. Without PVOD09:
8.62 vs 10.08 zero-shot. As expected before the run: knowing C hides about 2.3-2.4 points of day-0 error (mean, fleet scale),
and one weekly reading recovers all but about 0.4-0.6 points of it, so the information-ladder gain roughly doubles.
Learning-curve results (L ≥ 1 day) use the plant's own power, which reveals its scale; the CSE comparison is unchanged in kind
but was not rescored.

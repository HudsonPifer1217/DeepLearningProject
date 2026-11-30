# Project Plan: Lead I or Twelve?

**Research question:** How much of a 12-lead CNN's ability to tell normal from abnormal ECGs survives when it only sees the 6 limb leads, or only Lead I, and which diagnostic categories account for the loss?

**Hypothesis:** The loss concentrates in MI and HYP (which need the chest leads) and is small for CD (a timing problem, visible from the limb leads).

**Owners:** **H** = Hudson (data, baselines, evaluation) · **P** = Paco (CNN, experiments, noise) · **Both**

---

## Progress at a glance

- [x] Phase 0: Data pipeline (Checkpoint 1)
- [x] Phase 1: Baselines (H)
- [x] Phase 2: Shared evaluation code (H)
- [x] Phase 3: 1D ResNet (P)
- [x] Phase 4: Main experiment, 3 lead sets × 5 CV folds (P)
- [x] Phase 5: Noise robustness (P)
- [x] Phase 6: Error analysis (Both)
- [x] Phase 7: Figures and results table (Both)
- [ ] Phase 8: Slides and rehearsal (Both)

**If time runs short:**
1. **Must have:** Phases 1–4 with one seed, plus the per-category recall chart. That alone answers the research question.
2. **Should have:** all 3 seeds, confidence intervals, and the error analysis.
3. **Nice to have:** the noise experiment. If it gets cut, list it under future work.

---

## Phase 0: Data pipeline ✅ (done in `Checkpoint1_PTBXL.ipynb`)

- [x] Download PTB-XL 1.0.3 at 100 Hz (21,799 recordings, 18,869 patients)
- [x] Build the 5 category labels (NORM / MI / STTC / CD / HYP) and the binary `abnormal` target
- [x] Drop the 411 recordings with no diagnostic label, leaving 21,388
- [x] ~~Split by fold: 1–8 train / 9 validation / 10 test~~ → **replaced** by a patient-level split saved to `data/splits.csv`: first 70 / 15 / 15, now 85% dev in 5 cross-validation folds + the same 15% test (D27):
  train 14,974 · eyeball 1,069 (5%) · black box 2,138 (10%) · test 3,207
- [x] Check in code that no patient appears in more than one split
- [x] Define lead sets A (12 leads), B (6 limb leads) and C (Lead I only)
- [x] Standardize each lead using training-set statistics only (`to_model_input`)
- [x] Extract the hand-made baseline features (76 / 40 / 10 per recording)

**Cleanup left over from Checkpoint 1**
- [x] Fix the "fot" typo in cell 11
- [x] Compute the cell 10 numbers (58% abnormal, 2,111 repeat patients) in code instead of typing them in
- [x] Save the shared loading code (labels, splits, `LEAD_SETS`) as `common.py`, so every notebook loads the data the same way. *(The waveform loading and `mu`/`sd` will be added in Phase 3.)*

---

## Phase 1: Baselines (H, about 1 day) ✅

Notebook: `02_baselines.ipynb`

**How each split is used:** train = fit the models · **black box** = numbers only (tuning, choosing the cutoff) · **eyeball** = look at individual errors by hand · test = Phase 2, used once.

- [x] Build the patient-level split and save it to `data/splits.csv` (first 70 / 15 / 15 with eyeball + black box; now 5-fold CV on 85% dev + 15% test, D27)
- [x] Load the features `F` and pick each lead set's columns with `baseline_features(cfg)`
- [x] Fill missing values with the median, fit on **train only** (`SimpleImputer(strategy="median")`)
- [x] Scale features with `StandardScaler`, fit on train only (the logistic regression needs this)
- [x] Train `LogisticRegression(class_weight="balanced", max_iter=2000)` for A, B and C
- [x] Train `HistGradientBoostingClassifier` for A, B and C (no imputation needed, it handles NaNs)
- [x] Do light tuning by **5-fold CV on dev** (first on the black-box set): the regularization strength `C` for the logistic regression, and the learning rate and max depth for the trees
- [x] Save probabilities for every split to `results/baseline_{model}_{cfg}.npz`
- [x] Preview per-category recall on out-of-fold dev predictions (first on the eyeball set), plus one example error

**Done when:** you have a 2 × 3 table of validation AUROC (models × lead sets). ✅

| black-box AUROC | A, 12 leads | B, limb leads | C, Lead I |
|---|---|---|---|
| Logistic regression | 0.886 | 0.873 | 0.813 |
| Gradient-boosted trees | **0.927** | 0.904 | 0.845 |

---

## Phase 2: Shared evaluation code (H, about 1 day) ✅

Files: `common.py` (labels, split, lead sets) · `evaluate.py` (the protocol) · `test_evaluate.py` (11 tests, run `pytest test_evaluate.py`) · `03_evaluation.ipynb`

- [x] **Threshold:** on the **out-of-fold dev predictions** (first the black-box set), pick the cutoff that gives at least 95% specificity (95% of normal recordings correctly called normal)
- [x] Apply that cutoff to the test set and report:
  - [x] sensitivity at 95% specificity
  - [x] AUROC and AUPRC
  - [x] macro F1
  - [x] confusion matrix
- [x] **Per-category recall:** among test recordings labeled MI (then STTC, CD, HYP), what fraction is flagged abnormal at that cutoff? *This is the test of the hypothesis.*
- [x] **95% confidence intervals:** 1,000 bootstrap resamples of test **patients**, taking the 2.5th and 97.5th percentiles
- [x] **Paired differences** (12 leads − limb, 12 leads − Lead I, limb − Lead I) with confidence intervals, using the same resamples for every model
- [x] Run it on the Phase 1 baseline outputs to make sure it works end to end
- [x] Tests on made-up data where the answer is known, plus 5 deliberately injected bugs to confirm the tests catch them

**Done when:** the baselines have a full results table with confidence intervals and per-category recall. ✅
Outputs: `results/test_metrics_baselines.csv`, `results/test_paired_differences_baselines.csv`, `figures/*.png`

| test set, gradient-boosted trees | AUROC | sensitivity | MI | STTC | CD | HYP |
|---|---|---|---|---|---|---|
| A · 12 leads | 0.937 | 74.6% | 80.8% | 83.2% | 75.9% | 83.3% |
| B · limb leads | 0.909 | 68.1% | 72.8% | 76.9% | 72.7% | 78.0% |
| C · Lead I | 0.853 | 55.0% | 55.9% | 68.6% | 56.7% | 71.7% |

---

## Phase 3: 1D ResNet (P) ✅

Code: `cnn.py` (model, data, training loop), `train_cnn.py` (runs every fold). Notebook: `04_cnn.ipynb`. Trained on a laptop CPU (about 3 hours in total), so the network is slimmer than first planned (DECISIONS D30).

**Data**
- [x] Load the split from `data/splits.csv`, and compute the per-lead `mu`/`sd` on the **4 training folds of each round** (D27, D31)
- [x] Early stopping, the learning-rate schedule and tuning use the held-out fold; the test set isn't touched
- [x] A PyTorch `Dataset` returning the standardized `C × 1000` waveform and a 6-value target `[abnormal, NORM, MI, STTC, CD, HYP]`
- [x] Training `DataLoader` with shuffling; held-out fold and test without

**Model**
- [x] Stem: `Conv1d(C_in → 32, kernel 15, stride 2)`, then BatchNorm and ReLU
- [x] 4 residual stages with 32 → 64 → 96 → 128 channels, each halving the time length (stride 2)
- [x] Global average pooling, then `Linear(128 → 6)`; about 396k parameters
- [x] Loss: `BCEWithLogitsLoss`

**Training (identical for every lead set)**
- [x] Adam, learning rate 1e-3, batch 128, up to 30 epochs
- [x] `ReduceLROnPlateau` (÷10 after 2 epochs without improvement)
- [x] Early stopping on held-out-fold AUROC (patience 5); the best epoch is kept
- [x] Seeds for `torch`, `numpy` and `random` (seed = fold number)

**Tuning**
- [x] Tuned only on **config A**, 3 candidates × 5 folds (`results/cnn_tuning.csv`): base 0.9476, **dropout 0.3: 0.9515**, lr 3e-3: 0.9505
- [x] Final settings, frozen for B and C (`results/cnn_final_hp.json`):

```
lr = 1e-3   batch = 128   epochs ≤ 30 (early stopping, patience 5)   dropout = 0.3   kernel = 15 (stem), 7   channels = 32/64/96/128
```

**Done when:** config A reaches a validation AUROC of roughly 0.9 or higher. ✅ CV AUROC 0.951 ± 0.004.

---

## Phase 4: Main experiment (P) ✅

Only the number of input channels changes between runs. 5 fold models per lead set replace the 3 seeds (D29).

| CV AUROC (mean ± SD over 5 folds) | logistic regression | trees | CNN |
|---|---|---|---|
| A · 12 leads | 0.895 ± 0.007 | 0.935 ± 0.004 | **0.951 ± 0.004** |
| B · 6 limb leads | 0.876 ± 0.008 | 0.908 ± 0.006 | **0.930 ± 0.004** |
| C · Lead I | 0.823 ± 0.012 | 0.853 ± 0.009 | **0.883 ± 0.007** |

- [x] Out-of-fold dev and 5-model test probabilities saved to `results/cnn_{cfg}.npz`
- [x] Every model run through `evaluate.py` (`05_results.ipynb`): `results/results_table.csv`, `results/test_metrics_all.csv`
- [x] Mean ± SD across the fold models reported
- [x] Surprise worth a slide: the Lead-I CNN (sensitivity 63%) matches the 12-lead logistic regression (62%)

---

## Phase 5: Noise robustness (P) ✅

Notebook: `06_noise.ipynb`.

- [x] Downloaded `nstdb` records `bw`, `em`, `ma` (from physionet.org; it isn't on the AWS mirror)
- [x] Resampled from 360 Hz to 100 Hz
- [x] Added noise to **raw** Lead I test recordings at 24, 12 and 6 dB, **before** standardization
- [x] Evaluated the trained config C models; **no retraining**
- [x] Plotted AUROC, sensitivity and specificity against noise level (`figures/fig3_noise.png`)
- Result: AUROC stays at 0.867–0.879; electrode motion at 6 dB drops specificity at the clean cutoff from 96% to 84%.

---

## Phase 6: Error analysis (Both) ✅

Notebook: `07_error_analysis.ipynb` (on the test set, after everything was frozen: D35).

- [x] Confusion matrix for each lead set (`figures/fig_confusion_cnn.png`)
- [x] 4 test recordings that A gets right but C gets wrong: inferior MI, anterior MI, LVH, incomplete RBBB
- [x] Their 12-lead waveforms plotted, with the changes Lead I can't see pointed out
- [x] Recordings every model gets wrong: 241 abnormal (mostly mild, single-finding, less certain labels; noise isn't the cause) and 4 normal
- [x] CNN vs trees: the CNN gains most on Lead I (+11 points of MI and CD recall)
- [x] Takeaways written; plus a per-subclass breakdown (Q5): inferior MI and left fascicular block collapse with Lead I, complete bundle branch blocks survive

---

## Phase 7: Figures and results table (Both) ✅

All in `figures/`, made by `05`–`07`.

- [x] **Fig 1:** `fig1_roc_pr.png`, ROC and precision-recall curves (CNN solid, trees dashed)
- [x] **Fig 2:** `fig2_per_category_recall.png`, per-category recall by lead set ⭐ *the headline figure*
- [x] **Fig 3:** `fig3_noise.png`, performance against noise level
- [x] **Fig 4:** `fig4_example_IMI.png`, an inferior MI the 12-lead CNN catches and the Lead-I CNN misses
- [x] **Fig 5:** `fig5_class_balance.png`, class balance
- [x] **Table:** `results/results_table.csv`, models × lead sets: AUROC, AUPRC, sensitivity at 95% specificity, macro F1, with confidence intervals and fold SDs

---

## Phase 8: Slides and rehearsal (Both, about 2 days)

About 15 minutes of presentation plus 3 minutes of questions. **You both have to speak.** These are the 10 slides the rubric requires, in order:

- [ ] 1. **Title and team:** title, names, one-sentence objective
- [ ] 2. **Problem and motivation:** smartwatches only record Lead I; why deep learning fits
- [ ] 3. **Research question:** the question and hypothesis, word for word
- [ ] 4. **Related work:** Wagner et al. 2020 (PTB-XL), Strodthoff et al. 2021 (benchmarks); how this project differs
- [ ] 5. **Dataset:** source, counts, labels, splits, class imbalance, limitations (1990s hospital recordings, older and sicker patients)
- [ ] 6. **Method and pipeline:** preprocessing, then baselines and CNN, then output; include an architecture diagram
- [ ] 7. **Experimental design:** 3 nested lead sets, fixed hyperparameters, 5-fold CV, 95%-specificity cutoff, how leakage is prevented
- [ ] 8. **Results:** Figs 1–3 and the table
- [ ] 9. **Conclusion:** answer the question directly, without overstating
- [ ] 10. **Limitations and future work:** real wearable noise, population differences, retraining with noise

**Who presents what** (fill in): H: slides ___ · P: slides ___

- [ ] Full timed run-through #1
- [ ] Full timed run-through #2
- [ ] Prepare answers to likely questions (why not a transformer? why 95% specificity? how do you know there's no leakage?)

---

## Final self-check (from the rubric)

- [ ] We can state the research question in one sentence
- [ ] We can explain why the baseline is meaningful
- [x] Every modeling decision used validation data, never test data
- [x] Comparisons are fair and reproducible (same settings, seeds written down)
- [x] The slides show both successes **and failures**
- [x] The conclusion answers the question without overstating the evidence
- [ ] **Both** of us can explain the dataset, model, results and limitations

## Reproducibility checklist

- [x] `requirements.txt` with package versions
- [x] Seeds and hyperparameters written down (Phase 3 box)
- [x] All notebooks run top to bottom without errors
- [ ] Code pushed to a shared repository

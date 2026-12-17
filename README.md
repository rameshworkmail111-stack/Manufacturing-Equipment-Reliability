# UC03 – Manufacturing Equipment Reliability

**Project Name:** Manufacturing Reliability  
**Team ID:** HUB-05  
**Team Members:**
1. Kondaveti Tejaswanth
2. K. Bonishira Akshaya
3. Chindanur Nakul Sriraj
4. Valle Ramesh

---

## Project Overview

This project focuses on predicting whether manufacturing equipment is likely to experience an unplanned stop in the next 24 hours and estimating the expected downtime.

The dataset contains equipment measurements, synthetic inspection patches, operator notes, and historical observations across multiple production facilities. Because the data is intentionally unclean—with missing measurements, decimal commas, sentinel values, repeated deliveries, conflicting records, malformed patches, and untrusted instruction-like notes—the first stage of the project reconciles and audits the data before building any prediction models.

The final solution supports maintenance planners by identifying high-risk equipment, providing model-native supporting drivers, estimating expected downtime, surfacing uncertainty warnings, and prioritizing inspections within a 10% capacity cap and economic cost threshold (`p >= 6/105`).

---

## Executive Summary

The executed notebook (`UC03_Manufacturing_Reliability.ipynb`) processed **500,000** delivered JSON objects across **19,600** equipment IDs. It collapsed **8,143** exact re-deliveries (matching on both `record_id` and full payload), retained **29,010** unresolved observations in an investigation view, and kept **462,847** eligible observations. Using chronological train/validation/test splits, **Logistic Regression** was selected as the failure-risk model (`0.6768` validation ROC-AUC → `0.6823` held-out test ROC-AUC) and **Linear Regression** was selected via validation MAE (`0.989 h` validation, `1.004 h` test) for conditional downtime estimation.

Under the exercise cost assumptions (`CAP <= 10%`, missed stop = `100`, false alert = `+5`, inspection = `1`), the labelled test evaluation achieves simulated cost **498,940** vs **499,465** for the single-sensor vibration rule, **550,117** for 5-seed random ranking, and **597,100** for no inspection. Evaluating the actual operational queue (`2,549` selected observations = `10.0%` of `25,499` eligible test rows, comprising `2,490` known-outcome rows and `59` rows with unknown outcomes) gives **499,690** on known outcomes. Because the improvement over the best simple rule does not clear the pre-agreed **2%** release gate, the decision is **DEFER**.

---

## 1. Problem Statement and Objectives

Unexpected equipment stops disrupt production and increase maintenance costs, while limited inspection capacity prevents inspecting every asset. The project frames this as a 24-hour early-warning and resource-allocation problem.

- **Main objective:** Estimate the probability of an unplanned stop in the next 24 hours for each eligible observation, estimate conditional downtime if a stop occurs, and build an inspection shortlist respecting the `<= 10%` capacity cap and `p >= 6/105` economic threshold.
- **Supporting objectives:**
  - Reconcile repeated deliveries and preserve conflicting/unresolved rows with full traceability.
  - Engineer strictly past-only sensor and historical features with a 24-hour window-closure guard on `prev_stop`.
  - Compare numerical, sequential, visual, and textual evidence on the full validation population.
  - Cluster operating regimes on training data only and identify observations outside stable regimes.
  - Provide an interactive Streamlit dashboard (`app.py`), HTML planner prototype (`dashboard_prototype.html`), and sponsor report (`Sponsor_Report.md`).

---

## 2. Users and Business Assumptions

Intended users are maintenance planners, plant engineers, and operations teams. The workflow uses the cost and capacity assumptions from `UC03_Use_Case.pdf`:

| Assumption | Value | Use in Solution |
|---|---:|---|
| Maximum inspection capacity | 10% | Upper bound on ranked inspection queue |
| Economic risk threshold | `6/105` (~5.71%) | Minimum probability where inspection reduces expected cost |
| Missed-stop cost (`C_MISS`) | 100 units | Cost of an uninspected unplanned stop |
| Unnecessary-alert cost (`C_FALSE`) | 5 units | Additional penalty for an inspected non-stop |
| Inspection cost (`C_INSP`) | 1 unit | Fixed cost of performing each inspection |
| Prediction horizon | Next 24 hours | Target window for unplanned stops and downtime |

*Note: `Business_Context.json` and separate dataset notes were not supplied in the workspace files, so only the `UC03_Use_Case.pdf` assumptions are used.*

---

## 3. Input Dataset and Schema

Source file: `UC03_Manufacturing_Unclean_500k.json` (`500,000` delivered objects, `19,600` equipment IDs).

| Field / Group | Description | Role in Workflow |
|---|---|---|
| `record_id` | Delivery / observation identifier | Exact re-delivery & conflict reconciliation |
| `equipment_id`, `plant_id` | Asset and plant (`F01`–`F08`) IDs | Grouping, normalization, and traceability |
| `observed_at` | Observation timestamp | Chronological sorting and time-based split |
| `equipment_family` | `press`, `conveyor`, or `pump` | Standardization and segment evaluation |
| `measurements` | `temperature_c`, `vibration_mm_s`, `pressure_bar`, `load_pct`, `operating_hours` | Core numerical & lagged features |
| `inspection_patch` | Optional `8x8` numeric array | Patch stats & image-modality ablation |
| `operator_note` | Free-text operator note | Untrusted-text screening & text ablation |
| `outcome` | `unplanned_stop_next_24h`, `downtime_hours_next_24h` | Supervised classification & regression targets |

---

## 4. Solution Workflow

1. Load and flatten the 500,000 JSON records, preserving serialized `patch_key` for payload comparison.
2. Collapse exact re-deliveries matching on `record_id` and full payload; log collapsed and conflicting rows in `outputs/reconciliation_audit_table.csv`.
3. Normalize identifiers (`plant_id`, `equipment_family`), validate decimal commas and physical bounds across all 5 sensors, flag untrusted operator notes, and classify rows into `eligible`, `eligible_missing_evidence`, or `unresolved`.
4. Split chronologically into `train`, `val`, and `test`, and build past-only lag/rolling features with `hours_since_prev >= 24.0` guarding `prev_stop`.
5. Run modality ablation on the full validation population (`va`) using LightGBM.
6. Benchmark classification models on validation, check probability calibration on validation, and evaluate once on test (including 5-seed random baselines and 20% unseen-equipment holdout).
7. Train downtime regression models (`train`), select via validation MAE (`val`), check 10–90% quantile coverage, and evaluate once on held-out test (`test`).
8. Fit K-Means (`k=3`) and the 97.5th-percentile outlier cutoff on `train` only, then assign regimes across all splits.
9. Build the `<= 10%` capacity- and `p >= 6/105` threshold-compliant queue (`outputs/inspection_queue_test_period.csv`) with model-native feature drivers and explicit `UNCERTAIN` evidence flags.
10. Reconcile operational queue cost on known outcomes, inspect segment ROC-AUC and worst missed stops, evaluate the release/defer gate, and export the Streamlit app, HTML prototype, and sponsor report.

---

## 5. Data Cleaning and Reconciliation

| Issue Identified | Action in Notebook | Observed Count |
|---|---|---:|
| Exact re-deliveries (`record_id` + full payload) | Collapse to one and log in audit table | 8,143 |
| Conflicting deliveries (shared `record_id` or `equipment_id` + timestamp) | Preserve as `unresolved` & log in audit table | 5,418 |
| Decimal-comma strings (e.g. `"64,677"`) | Pattern-checked and converted to float | 8,840 |
| `999999` sensor fault sentinels | Converted to missing across all 5 sensors | 2,149–2,196 / field |
| Out-of-bounds readings (negative vibration `< 0`) | Converted to missing after checking all 5 sensor bounds | 56 |
| Contradictory outcomes (`stop=1` with `0h` or `stop=0` with `>0h`) | Outcome label set to unavailable | 3,812 |
| Total unavailable outcome labels | Excluded from training/eval only | 7,577 |
| Instruction-like operator notes | Flagged `untrusted_instruction` and ignored | 5,466 |

| Reconciliation Measure | Count |
|---|---:|
| Delivered objects | 500,000 |
| Exact re-deliveries collapsed | 8,143 |
| Unique observations | 491,857 |
| Eligible observations | 462,847 |
| — Complete evidence | 83,894 |
| — Missing/untrusted evidence (incl. missing image patch) | 378,953 |
| Unresolved observations | 29,010 |
| Objects outside decision view (`delivered - eligible`) | 37,153 |

Unresolved reasons recorded: `12,686` ambiguous/unknown timestamps, `10,951` untraceable plant values, `3,617` unknown equipment families, and `1,756` conflicting deliveries (`0` rows with `>= 3` missing sensors after other checks).

---

## 6. Exploratory Analysis and Feature Engineering

- Base stop rate across labelled eligible observations: **0.212** (`21.2%`).
- History features (`_lag1`, `_diff1`, `_roll3`, `_dev`) use `shift(1)` per `equipment_id` and training-period family medians only.
- `prev_stop` requires `hours_since_prev >= 24.0` so no open 24-hour outcome window leaks into later observations.
- Patch availability across eligible labelled rows: `88,843` valid, `355,950` missing, `10,543` malformed.

---

## 7. Time-Based Model Design

| Dataset Split | Date Boundary | Eligible Rows | Labelled Rows |
|---|---|---:|---:|
| Training | `< 2026-02-14` | 365,554 | 359,673 |
| Validation | `2026-02-14` to `2026-02-23` | 71,794 | 70,608 |
| Test | `2026-02-24` to `2026-03-05` | 25,499 | 25,055 |

---

## 8. Evidence Comparison and Model Selection

All primary modality comparisons run on the full validation set (`n = 70,608`), with the valid-patch subset (`n = 12,024`) reported separately for reference. Chosen evidence set: **`5 sensors + history + image`** (`34` features).

| Evidence Configuration | Eval `n` | Val ROC-AUC | Val PR-AUC | Val Cost |
|---|---:|---:|---:|---:|
| `1 sensors only` | 70,608 | 0.6704 | 0.3450 | 1,316,370 |
| `2 sensors + history` | 70,608 | 0.6757 | 0.3493 | 1,311,015 |
| `3 sensors + image` | 70,608 | 0.6719 | 0.3453 | 1,314,795 |
| `4 sensors + text` | 70,608 | 0.6709 | 0.3458 | 1,316,580 |
| **`5 sensors + history + image`** | **70,608** | **0.6762** | **0.3496** | **1,309,545** |
| `6 all evidence` | 70,608 | 0.6758 | 0.3487 | 1,309,440 |
| `7 image only (all val)` | 70,608 | 0.5418 | 0.2486 | 1,397,535 |
| `8 text only (TF-IDF + LR, all val)` | 70,608 | 0.4982 | 0.2224 | 1,450,875 |
| `image only (valid-patch subset)` | 12,024 | 0.6794 | 0.3463 | 219,352 |

| Candidate Model (Validation) | Val ROC-AUC | Val PR-AUC | Brier | Val Cost | Train (s) |
|---|---:|---:|---:|---:|---:|
| Random ranking | 0.4998 | 0.2226 | 0.3330 | 1,454,130 | — |
| Rule: highest vibration | 0.6624 | 0.3402 | — | 1,318,260 | — |
| **Logistic Regression** | **0.6768** | **0.3506** | **0.1622** | **1,309,755** | **2.2** |
| HistGradientBoosting | 0.6766 | 0.3503 | 0.1618 | 1,309,440 | 2.2 |
| LightGBM | 0.6762 | 0.3496 | 0.1619 | 1,309,545 | 3.3 |
| Random Forest (150k sample) | 0.6746 | 0.3480 | 0.1622 | 1,311,645 | 6.7 |
| ANN / MLP (150k sample) | 0.6718 | 0.3435 | 0.1628 | 1,320,045 | 8.3 |

**Logistic Regression** is selected as the simplest model within `0.1%` of the lowest validation cost. Validation Platt calibration check: raw Brier `0.16221` vs calibrated `0.16220` (`calibrated=False`).

---

## 9. Held-Out Test Results and Generalization

| Test Strategy (`n = 25,055` labelled) | Inspected | Stops Caught | Stops Missed | False Alerts | Simulated Cost |
|---|---:|---:|---:|---:|---:|
| No inspection | 0 | 0 | 5,971 | 0 | 597,100 |
| Random ranking (5-seed mean) | 2,505 | 591 | 5,380 | 1,914 | 550,117 (±2,710) |
| Rule: highest vibration | 2,505 | 1,073 | 4,898 | 1,432 | 499,465 |
| Rule: highest temperature | 2,505 | 1,050 | 4,921 | 1,455 | 501,880 |
| **Logistic Regression (`p >= 0.057`)** | **2,505** | **1,078** | **4,893** | **1,427** | **498,940** |

- Held-out test metrics: **ROC-AUC `0.6823`**, **PR-AUC `0.3694`**, **Brier `0.1689`**, inference latency **`0.7 ms` per 1,000 rows**, model size **`3 KB`**.
- **Unseen-equipment holdout:** Seen equipment ROC-AUC **`0.6809`** (`PR-AUC 0.3713`) vs Unseen equipment ROC-AUC **`0.6783`** (`PR-AUC 0.3530`), absolute gap `0.0026 <= 0.03`.

---

## 10. Downtime Estimation

Conditional downtime regression (`hours_if_stop`) is trained on training stop rows (`st`), selected on **validation** stop rows (`sv`), and evaluated once on held-out test stop rows (`stt`):

| Split | Model | MAE (h) | RMSE (h) | R² |
|---|---|---:|---:|---:|
| Validation (`sv`) | Baseline: training mean | 1.276 | 1.582 | -0.010 |
| Validation (`sv`) | **Linear Regression (selected)** | **0.989** | **1.238** | **0.381** |
| Validation (`sv`) | LightGBM Regressor | 0.992 | 1.242 | 0.377 |
| Held-out Test (`stt`) | Baseline: training mean | 1.318 | 1.629 | -0.043 |
| Held-out Test (`stt`) | **Linear Regression (val-selected)** | **1.004** | **1.253** | **0.383** |

- 10–90% quantile interval coverage: **`77.6%`** on validation, **`76.9%`** on test (target `~80%`).
- Expected-downtime MAE across valid test targets (`n = 25,055`): **`1.522 h`** vs naive baseline **`1.594 h`**.

---

## 11. Operating-State Segmentation

K-Means (`k = 3`, highest training silhouette `0.279`) and the 97.5th-percentile distance cutoff are fitted strictly on training observations and applied across all eligible rows (`462,847`):

| Operating Group | Observations | Stop Rate | Mean Downtime (h) | Mean Temp (°C) | Mean Vibration (mm/s) | Mean Load (%) |
|---|---:|---:|---:|---:|---:|---:|
| High vibration | 163,433 | 31.9% | 1.606 | 73.389 | 3.908 | 62.899 |
| No stable group | 12,675 | 31.7% | 1.750 | 73.723 | 3.943 | 63.393 |
| High load | 139,954 | 14.7% | 0.518 | 61.282 | 2.165 | 72.469 |
| Low load | 146,785 | 14.6% | 0.513 | 57.203 | 2.153 | 52.331 |

---

## 12. Inspection Queue and Business-Cost Logic

- **Operational queue (`E_test`):** `25,499` eligible test observations → **`2,549`** selected (`10.0%`, all above `p >= 6/105`), **`2,396`** flagged `UNCERTAIN – review evidence` (including missing/malformed image patches, missing sensors, missing/untrusted notes, and top-10% 3-seed ensemble disagreement).
- **Population alignment (resolved):** Of the `2,549` operational queue selections, **`2,490`** have known outcomes (`499,690` cost) and **`59`** have unknown/excluded outcomes; by contrast, ranking strictly on the `25,055` labelled test rows selects `2,505` rows (`498,940` cost).

---

## 13. Release Decision

| Release Gate Criterion | Observed Result | Status |
|---|---|---|
| Test cost beats best rule & random by `>= 2%` | `-0.105%` vs vibration rule on labelled test (`498,940` vs `499,465`); `+0.045%` on operational known outcomes (`499,690`) | **Not met** |
| `|Val ROC-AUC - Test ROC-AUC| <= 0.02` | `0.6768` vs `0.6823` (gap `0.0055`) | **Met** |
| `|Seen - Unseen equip ROC-AUC| <= 0.03` | `0.6809` vs `0.6783` (gap `0.0026`) | **Met** |

**Final Decision: `DEFER`**

---

## 14. Limitations and Risks

- The dataset is wholly simulated and synthetic `8x8` image patches are not industrial photographs; associations do not prove causal reduction in stops.
- `Business_Context.json` and dataset notes were not supplied, so organizer-specific cost and eligibility rules must be verified before deployment.
- Test-period stop prevalence is `23.8%` (`~1 in 4`) while capacity is capped at `10%`, so many unplanned stops fall outside the cap regardless of ranking model.
- Text-only ROC-AUC is `0.4982`; operator notes provide no useful standalone risk signal and instruction-like notes (`5,466`) are ignored.

---

## 15. Reproduction and Handover

### Run the Interactive Streamlit Dashboard
```bash
pip install -r requirements.txt
streamlit run app.py
```

### Run the Notebook Top-to-Bottom
1. Open `UC03_Manufacturing_Reliability.ipynb` in Jupyter or Google Colab.
2. Place `UC03_Manufacturing_Unclean_500k.json` in the working directory (or set `UC03_DATA`).
3. Run all 35 cells in order (`SEED = 42`).

### Handover Artifacts (`outputs/` and Root)
- `app.py`, `requirements.txt` — Interactive 6-tab Streamlit dashboard (Overview, Inspection Queue, Models & Ablation, Operating Groups & Errors, Live Risk Simulator, Team `HUB-05` & Report).
- `outputs/cleaned_observations.csv.gz` — Reconciled observations (`491,857` rows).
- `outputs/reconciliation_audit_table.csv` — Collapsed re-deliveries (`8,143`) and conflicting deliveries (`5,418`).
- `outputs/unresolved_investigation_table.csv` — Unresolved records (`29,010`) with reasons.
- `outputs/evidence_ablation_validation.csv`, `outputs/model_comparison_validation.csv`, `outputs/strategy_comparison_test.csv`.
- `outputs/downtime_model_comparison_validation.csv`, `outputs/downtime_model_comparison_test.csv`.
- `outputs/operating_groups.csv`, `outputs/scored_test_observations.csv`, `outputs/inspection_queue_test_period.csv`.
- `outputs/worst_missed_stops.csv`, `outputs/error_by_segment.csv`, `outputs/readiness_record.csv`.
- `outputs/models/failure_model.pkl`, `outputs/models/downtime_model.pkl`, `outputs/figs/*.png`.
- `dashboard_prototype.html`, `Sponsor_Report.md`.

---

## Team Contribution Record (`HUB-05`)

| Member | Role / Focus | Verified Contribution & Location |
|---|---|---|
| **1. Kondaveti Tejaswanth** | Data Reconciliation & Trusted Evidence | JSON ingestion, profiling, decimal/bounds cleaning, `record_id`+payload deduplication, audit/unresolved tables (`Cells 4–11`, `cleaned_observations.csv.gz`, `reconciliation_audit_table.csv`, `unresolved_investigation_table.csv`) |
| **2. K. Bonishira Akshaya** | Temporal Modeling, Downtime & Uncertainty | Chronological split, leakage-guarded `prev_stop`, validation model/calibration selection, unseen-equipment holdout, validation-selected downtime regression & quantile bands (`Cells 12–14, 17–23`, `model_comparison_validation.csv`, `downtime_model_comparison_*.csv`) |
| **3. Chindanur Nakul Sriraj** | Evidence Ablation & Operating Groups | Full-population validation ablation across sensors/history/image/text, training-only K-Means clustering & outlier threshold (`Cells 15–16, 24–25`, `evidence_ablation_validation.csv`, `operating_groups.csv`) |
| **4. Valle Ramesh** | Decision Product, Streamlit App & Reporting | Capacity- & threshold-compliant queue, model-native explanations, operational queue cost alignment, segment/error analysis, Streamlit dashboard, HTML prototype & sponsor report (`Cells 26–34`, `app.py`, `inspection_queue_test_period.csv`, `readiness_record.csv`, `Sponsor_Report.md`) |

---

## Verification Checklist
- [x] Team ID (`HUB-05`), project name (`Manufacturing Reliability`), and all 4 team members populated.
- [x] Notebook re-executed end-to-end from a fresh runtime (`SEED = 42`) with all outputs regenerated.
- [x] Operational queue (`2,549` total = `2,490` known + `59` unknown) reconciled against labelled test evaluation (`2,505`).
- [x] `prev_stop` temporal leakage guard (`hours_since_prev >= 24.0`), validation-only regression & K-Means fitting, and model-native explanations verified.
- [x] Streamlit dashboard (`app.py`) verified with zero runtime exceptions.

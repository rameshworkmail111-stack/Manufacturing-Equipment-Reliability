# UC03 Sponsor Report — Manufacturing Reliability (Team HUB-05)

**Decision: DEFER**
**Team ID:** HUB-05 · Kondaveti Tejaswanth, K. Bonishira Akshaya, Chindanur Nakul Sriraj, Valle Ramesh

## What we did
1. Reconciled 500,000 delivered objects: 8,143 exact re-deliveries (matching `record_id` + full payload) collapsed, 29,010 unresolved records (conflicts, ambiguous times, untraceable identity, ≥3 missing sensors) logged in investigation & audit tables, 462,847 eligible observations.
2. Built past-only lag/rolling features (requiring `hours_since_prev >= 24h` before using `prev_stop`), then trained 24h stop risk (Logistic Regression) and validation-selected downtime (Linear Regression) models.
3. Compared modalities on the full validation set: chosen set = **5 sensors + history + image** (validation cost 1,309,545 vs sensors-only 1,316,370; sensors+image 1,314,795; text-only ROC-AUC 0.498).
4. Grouped operations into 3 K-Means groups fitted on training data only; 12,675 observations fell beyond the training 97.5th-percentile distance cutoff (`No stable group`).

## Results on held-out test period
| Strategy | Simulated cost |
|---|---|
| No inspection | 597,100 |
| Random 10 % (5-seed mean) | 550,117 |
| Best simple rule | 499,465 |
| **Model queue (labelled test, p ≥ 0.057)** | **498,940** |
| **Operational queue on known outcomes (2,490 known / 2,549 total)** | **499,690** |

* ROC-AUC validation 0.677 → test 0.682; unseen equipment 0.678 (seen 0.681).
* 2,549 of 25,499 eligible test observations selected (10.0%, max allowed 10 %, threshold p ≥ 0.057); 2,396 flagged as UNCERTAIN (incl. missing image patches).
* Scoring speed 0.7 ms per 1,000 observations; model size 3 KB — runs on a laptop, no GPU.

## Limitations
* Data is simulated; associations do not prove that an inspection prevents a stop. We assumed an inspected true stop costs only the inspection.
* On the held-out test period, 23.8% of labelled observations (~1 in 4) are followed by a stop while at most 10% can be inspected, so many stops are missed regardless of model quality.
* `Business_Context.json` and dataset notes were not supplied; only PDF cost assumptions were used.
* Timestamps in DD/MM vs MM/DD form were excluded as ambiguous; images are tiny synthetic arrays, mostly missing (`385,010` missing).
* Deep sequence models (LSTM/GRU), CNNs and transformer NLP were not built: the consistent validation ablation shows text-only ROC-AUC is 0.498 and adding image lowers cost slightly (1,316,370 → 1,314,795), so extra complexity is not justified.
* Operator notes containing instructions were flagged and ignored; they never influence a score.

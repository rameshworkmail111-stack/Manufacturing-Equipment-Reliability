# UC03 Sponsor Report — Equipment Inspection Early Warning

**Decision: DEFER**

## What we did
1. Reconciled 500,000 delivered objects: 8,143 re-deliveries collapsed, 29,010 unresolved records (conflicts, ambiguous times, untraceable identity) kept in an investigation table, 462,847 eligible observations.
2. Predicted 24-hour stop risk (Logistic Regression) and expected downtime (Linear Regression), trained on earlier dates and tested once on the last 15 % of dates.
3. Compared evidence: chosen set = **5 sensors + history + image**. Image and text evidence were kept only if they lowered validation cost (see ablation table).
4. Grouped operations into 3 K-Means groups; 11,572 observations fit no stable group.

## Results on held-out test period
| Strategy | Simulated cost |
|---|---|
| No inspection | 597,100 |
| Random 10 % | 550,117 |
| Best simple rule | 499,465 |
| **Model queue (10 %)** | **498,940** |

* ROC-AUC validation 0.677 → test 0.682; unseen equipment 0.678.
* 2,549 of 25,499 eligible test observations selected (10 %); 931 are shown as UNCERTAIN.
* Scoring speed 0.5 ms per 1,000 observations; model size 3 KB — runs on a laptop, no GPU.

## Limitations
* Data is simulated; associations do not prove that an inspection prevents a stop. We assumed an inspected true stop costs only the inspection.
* Around 1 in 5 observations is followed by a stop but only 1 in 10 can be inspected, so many stops are missed regardless of model quality.
* Business_Context.json and dataset notes were not supplied; only PDF cost assumptions were used.
* Timestamps in DD/MM vs MM/DD form were excluded as ambiguous; images are tiny synthetic arrays, mostly missing.
* Deep sequence models (LSTM/GRU), CNNs and transformer NLP were not built: the evidence comparison shows text adds no signal and image adds little, so their extra cost is not justified.
* Operator notes containing instructions were flagged and ignored; they never influence a score.

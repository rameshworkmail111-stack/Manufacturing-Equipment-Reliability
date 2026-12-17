# UC03 · Manufacturing Reliability

**Team ID:** HUB-05  
**Team Members:**
1. Kondaveti Tejaswanth
2. K. Bonishira Akshaya
3. Chindanur Nakul Sriraj
4. Valle Ramesh

## How to run the Streamlit Dashboard
1. Install dependencies (if needed): `pip install -r requirements.txt`
2. Launch the dashboard:
   ```bash
   streamlit run app.py
   ```

## How to run the Notebook
1. Open `UC03_Manufacturing_Reliability.ipynb` in Google Colab or Jupyter.
2. Put `UC03_Manufacturing_Unclean_500k.json` next to the notebook. In Colab, upload the zip and run `!unzip -o 21836364-UC03_Manufacturing.zip`.
3. Run all cells. This takes about 10–15 minutes on a CPU. The seed is fixed at 42.

## Who owns which section
| Member | Sections |
|---|---|
| Member 1 | §1–2: Load, profile, clean, eligible/unresolved view |
| Member 2 | §3, §5, §5b: Features, time split, model comparison, downtime, uncertainty |
| Member 3 | §4, §6: Evidence ablation (sensor/history/image/text), operating groups |
| Member 4 | §7–10: Ranked 10% queue, failure analysis, release/defer, prototype, sponsor report |

## Handover contents (`outputs/`)
| File | What it is |
|---|---|
| `cleaned_observations.csv.gz` | Reconciled observations with status, flags and patch features |
| `unresolved_investigation_table.csv` | Records kept out of the decision view, with the reason for each |
| `evidence_ablation_validation.csv` | What each evidence type contributes |
| `model_comparison_validation.csv` | Baselines, then LR, RF, ANN, HGB and LightGBM on validation |
| `strategy_comparison_test.csv` | Held-out cost of no inspection, random, rules and the model |
| `downtime_model_comparison_test.csv` | Downtime MAE / RMSE / R² |
| `operating_groups.csv` | Group profiles, including "No stable group" |
| `inspection_queue_test_period.csv` | Ranked queue limited to 10% capacity, with UNCERTAIN state |
| `scored_test_observations.csv` | Risk and expected downtime for every eligible test observation |
| `worst_missed_stops.csv`, `error_by_segment.csv` | Error investigation |
| `readiness_record.csv` | Reliability, speed, size, cost and the release/defer decision |
| `app.py`, `requirements.txt` | Interactive Streamlit dashboard (`streamlit run app.py`) |
| `dashboard_prototype.html` | Planner-facing prototype (open in a browser) |
| `Sponsor_Report.md` | Concise sponsor report with limitations |
| `models/` | Saved failure and downtime models |
| `figs/` | All charts |

## Limitations
- The data is simulated. Results do not prove that inspections prevent stops.
- `Business_Context.json` and the dataset notes were not supplied, so only the cost assumptions in the PDF were used.
- Operator notes containing instructions are flagged and ignored. They never affect a score.

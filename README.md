# Fraud Detection & Risk Scoring on Mobile-Money Transactions

End-to-end fraud detection on **6.36M PaySim transactions**: SQL exploration → feature engineering → imbalanced learning → risk score 0–1000 with SHAP reasons → FastAPI service → **monitoring dashboard with drift detection**, tested in CI, packaged with Docker for Google Cloud Run, with every experiment tracked in MLflow.

| On the held-out test period (408k transactions, 4,010 fraud) | Existing rule (`isFlaggedFraud`) | This model |
|---|---|---|
| Fraud caught (recall) | 0.3% | **100%** at REVIEW · **75.7%** at BLOCK |
| Precision | 100% | **91.9%** at REVIEW · **100%** at BLOCK |
| Transactions flagged | 0.003% | 1.07% at REVIEW · 0.74% at BLOCK |
| Fraud amount stopped | 1.1% | **100%** at REVIEW · 92.1% at BLOCK |
| API latency (p95, server-side, incl. SHAP) | – | **14.3 ms** |

> Read the [Limitations](#limitations) before quoting these numbers: PaySim is a simulation and its fraud is easier to spot than real fraud.

## Architecture

```mermaid
flowchart LR
    CSV[(PaySim CSV)] --> EDA[SQL EDA<br/>DuckDB]
    CSV --> FE[Features<br/>stateless + destination history]
    FE --> SPLIT[Time split<br/>70 / 15 / 15]
    SPLIT --> TRAIN[Train & compare<br/>LogReg · IsolationForest · LightGBM<br/>none / scale_pos_weight / SMOTE · Optuna]
    TRAIN --> MLF[(MLflow)]
    TRAIN --> ART[model · iso · thresholds · history snapshot]
    ART --> API[FastAPI /score]
    TX[Incoming transaction] --> API
    API --> OUT[risk_score 0–1000<br/>APPROVE / REVIEW / BLOCK<br/>top-3 SHAP reasons]
    API --> LOG[(Decision log<br/>SQLite)]
    LOG --> STATS["/stats · /decisions · /drift (PSI)"]
    STATS --> DASH[Streamlit dashboard]
```

## What the data says (`sql/eda.sql` → `reports/eda.md`)

1. **Fraud only happens in TRANSFER and CASH_OUT** (8,213 cases, 0 in other types), so the model only scores those 2.77M rows; other types are approved by rule.
2. **The existing rule is almost useless**: `isFlaggedFraud` catches 16 of 8,213 frauds (0.195%).
3. **Fraud drains the account**: 98% of frauds leave the sender at 0, and the median fraud moves exactly 100% of the balance (normal: the ratio is usually large because many senders show a zero balance).
4. **Fraud goes to fresh accounts**: 32.6% of fraud destinations had never been seen before, vs 2.3% for normal transactions.
5. **Fraud happens at night**: 3–6am has a 16–22% fraud rate vs ~0.07% during the day; the number of frauds per hour is flat, but legitimate traffic disappears at night.

## Features

| Group | Features | Why |
|---|---|---|
| Transaction | `amount`, `log_amount`, `is_transfer`, `hour` | Findings 1, 5 |
| Sender | `oldbalanceOrg`, `amount_to_balance` | Finding 3 |
| Destination | `oldbalanceDest` | |
| Destination history (24h window, strictly before the current hour) | `dest_txn_count_24h`, `dest_amount_sum_24h`, `dest_seen_before` | Finding 4. History is per destination because 99.9% of sender IDs appear only once. |
| Anomaly | `iso_score` (Isolation Forest, unsupervised) | Gives the trees an "unusualness" signal |

History features exist in two implementations: a vectorised **batch** version for training (2.8M rows in ~2s) and an **online** version used by the API. A test checks that both produce identical values, so training and serving cannot drift apart.

### Data leakage found and removed

The first full run scored **PR-AUC = 1.0000**, which was too good to be true. An ablation traced it to features built from **post-transaction balances** (`newbalanceOrig`, `newbalanceDest`): in PaySim, legitimate transactions often have balances that don't add up, while fraud transactions add up exactly. That is a simulator artifact, and a real system scoring a *pending* transaction does not know the balance after it. The deployed model therefore uses **only information available before the transaction executes**. The leaky model is still trained as `lgbm_with_post_tx_features`, as evidence.

## Modelling

- **Time-based split** (train steps 1–323, valid 324–377, test 378–743). A random split would leak future behaviour into training.
- **Metric: PR-AUC and Recall@Precision≥0.90.** Accuracy is meaningless here: predicting "never fraud" scores 99.8%.
- **Thresholds chosen on validation, by cost**:
  - **REVIEW**: minimises *missed fraud amount + 50 × false alarms* (manual review cost).
  - **BLOCK**: lowest score with ≥95% precision.
  - The test set was used once, for the final numbers.

### Results on validation (`reports/results.md`)

| Model | valid PR-AUC | valid Recall@P90 |
|---|---|---|
| Rule `isFlaggedFraud` | 0.0014 | 0.000 |
| Logistic regression (balanced) | 0.2361 | 0.000 |
| Isolation Forest (unsupervised) | 0.0115 | 0.000 |
| LightGBM, no rebalancing | 0.9287 | 0.839 |
| LightGBM, `scale_pos_weight` | 0.7921 | 0.000 |
| **LightGBM, SMOTE (10% minority)** | **0.9980** | **1.000** |
| LightGBM + SMOTE, Optuna (30 trials) → **deployed** | 1.0000 | 1.000 |
| *LightGBM with post-transaction features (leaky, not deployed)* | *1.0000* | *1.000* |

Takeaways:
- **SMOTE beat class weighting.** `scale_pos_weight` ≈ 535 over-corrected and hurt ranking.
- **Isolation Forest alone is weak** (fraud here is not "rare-looking", it is patterned), but it is kept as an input feature.
- **The valid PR-AUC of 1.0 is optimistic**, because Optuna tuned on the same set. The test set (untouched) confirms it: PR-AUC 0.9999.

### Debugging story: early stopping kept only one tree

The first LightGBM runs all stopped at **iteration 1**. Training PR-AUC oscillated (0.94 → 0.58 → 0.80) instead of rising, so the cause was optimisation, not overfitting. With 0.19% positives the hessians are tiny, and LightGBM's default `min_child_weight=1e-3` let single leaves take extreme values. Setting `min_child_weight=1` made training converge (train PR-AUC rose monotonically to 0.996). A regression test pins this setting.

### Explainability

![SHAP summary](reports/shap_summary.png)

`amount_to_balance` dominates. Fraud sits at ≈1, moving exactly the whole balance. That is "low" on this axis, because legitimate transactions from zero-balance senders produce huge ratios. Then come the sender balance, the destination's last-24h activity, and night-time hours. Every API response returns the top-3 SHAP reasons for that transaction.

## API

```bash
curl -X POST localhost:8000/score -H "content-type: application/json" -d '{
  "step": 400, "type": "TRANSFER", "amount": 181,
  "nameOrig": "C1", "oldbalanceOrg": 181, "newbalanceOrig": 0,
  "nameDest": "C_new", "oldbalanceDest": 0, "newbalanceDest": 0}'
```
```json
{"risk_score": 991, "probability": 0.9913, "decision": "REVIEW",
 "reasons": [{"feature": "amount_to_balance", "value": 0.9945, "impact": 7.46},
             {"feature": "log_amount", "value": 5.20, "impact": 2.06},
             {"feature": "oldbalanceOrg", "value": 181.0, "impact": 0.51}],
 "latency_ms": 30.2}
```

- Input is validated (`amount > 0`, balances ≥ 0, known `type`), and invalid input returns 422.
- Out-of-scope types → `APPROVE`.
- Missing model → `/health` reports `model_loaded: false` and `/score` returns 503.
- The destination history is warm-started from train+valid (431k accounts), and every scored transaction is added to it *after* scoring.

`scripts/simulate.py` replays the test period in time order against the running API. Over 15,000 transactions it stopped 4/4 frauds, sent 0.05% of legitimate transactions to review, and measured p95 latency of 14.7 ms.

## Monitoring

The API logs every decision: the transaction, score, decision, SHAP reasons, the feature values used and the latency. The Streamlit dashboard (`dashboard/app.py`) reads that log through the API only, so it can run as a separate service. It has four tabs:

- **Overview:** transactions scored, flag rate, BLOCK/REVIEW counts, p95 latency, and flag rate per hour. Refreshes every 5 s.
- **Review queue:** REVIEW/BLOCK transactions, newest first, each with its risk score and top-3 SHAP reasons in plain text. This is what an analyst works from.
- **Try a transaction:** score a hand-made transaction and see its reasons.
- **Drift:** Population Stability Index of recent traffic against a 20,000-row reference sample from the validation period, saved at training time.
  - Covers every model feature **and the model's output probability**.
  - PSI < 0.1 is stable, 0.1–0.25 is worth watching, > 0.25 is drift.
  - Status is always shown with an icon and a word, never by colour alone.

Drift pitfall seen in the demo: replaying 3,000 transactions from the first test hour flags `hour` with PSI 8.6. That is not real drift: the window covers one hour, while the reference spans all 24. Every other feature stayed below 0.06. Drift on features with a daily cycle needs a window of at least 24 hours.

## CI

`.github/workflows/ci.yml` runs on every push and pull request:
1. **test**: Python 3.14, the full pytest suite (67 tests, synthetic data only).
2. **docker**:
   - Trains a small model on synthetic data (`scripts/make_demo_model.py`), since the real dataset is not in the repo, using the image's pinned library versions so the pickles load.
   - Builds the API image, starts it, waits for `/health`, then scores one transaction.

## Deploy (Google Cloud Run)

```bash
gcloud auth login                       # once, with a project that has billing enabled
bash deploy/cloudrun.sh <PROJECT_ID>    # region defaults to asia-southeast1
```

The script does the following:
1. Enables Cloud Run and Artifact Registry.
2. Builds and pushes both images.
3. Deploys `fraud-api` (1 GiB) and `fraud-dashboard`, with the API URL injected into the dashboard.
4. Prints both URLs.

Both services use `--max-instances 1` and scale to zero when idle.

## Run it

```bash
python -m venv .venv && .venv\Scripts\activate      # Python 3.14
pip install -r requirements.txt
# put PS_20174392719_1491204439457_log.csv (Kaggle: "Synthetic Financial Datasets For Fraud Detection") in data/

pytest                                  # 67 tests
cd src
python -m fraud.eda                     # reports/eda.md
python -m fraud.train --trials 30       # models/, reports/results.md, reports/shap_summary.png, mlflow.db
cd ..
docker compose up --build               # API :8000 (/docs), dashboard :8501, MLflow UI :5000
python scripts/simulate.py --n 3000     # then watch the dashboard fill up
```

## Project layout

```
sql/eda.sql              exploratory SQL (DuckDB)
src/fraud/
  data.py                load, filter types, time split
  features.py            stateless features
  history.py             destination history: batch + online + warm start
  evaluate.py            PR-AUC, Recall@P, cost threshold, risk score, decision
  explain.py             SHAP reasons and summary plot
  decision_log.py        SQLite log of every decision
  drift.py               PSI drift report
  synthetic.py           PaySim-shaped synthetic data (tests, CI)
  train.py               model comparison, Optuna, MLflow, artifacts
src/api/main.py          FastAPI service: /score /health /decisions /stats /drift
dashboard/               Streamlit monitoring dashboard + API client
scripts/simulate.py      replay transactions against the API
scripts/make_demo_model.py  tiny model on synthetic data (CI)
deploy/cloudrun.sh       Google Cloud Run deployment
.github/workflows/ci.yml tests + Docker smoke test
tests/                   67 pytest tests
```

## Limitations

- **PaySim is synthetic.** Its fraudsters always move the exact full balance, which makes them far easier to catch than real fraud. Expect much lower numbers on real bank data; the pipeline, not the score, is the point.
- **Distribution shift over time.** Fraud is spread evenly over the month while legitimate volume falls after ~step 400, so the test fraud rate (0.98%) is 5× the training rate (0.19%). Test PR-AUC is not comparable to validation PR-AUC, and the BLOCK threshold (calibrated on valid) catches 76% on test rather than ~100%.
- **State lives in one instance.** The destination history (in memory) and the decision log (local SQLite) are lost on restart beyond the warm-start snapshot, and are not shared across replicas; on Cloud Run the disk is ephemeral. Production would use a feature store (Redis or Feast) and a managed database.
- **Model artifacts are pickles.** They must be loaded with the exact library versions that trained them (`requirements-api.txt` pins them), and only from trusted sources.

## Next steps

- Alerting when drift or the flag rate crosses a threshold.
- Analyst feedback loop: label REVIEW decisions in the dashboard and retrain.
- Probability calibration.
- Anomaly detection on equity trading data (volume/price spikes).

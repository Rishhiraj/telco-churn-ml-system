# Telco Customer Churn: Production ML System

An end-to-end churn-scoring system. It covers leak-free data splitting, a class-imbalance-aware
LightGBM model compared against three baselines, and a business-cost-optimised decision threshold.
The model is served through a **FastAPI REST service** and a **batch CLI**, and the repo includes
latency/throughput benchmarking and a PSI/KS **drift monitor**.

| | |
|---|---|
| **Problem** | Predict whether a subscriber will churn, so that a retention offer can be targeted before the next billing cycle (binary classification, 26.5% positives) |
| **Data** | IBM Telco Customer Churn: 7,043 customers × 19 features, committed in `data/` and SHA-256-verified (downloaded automatically only if missing) |
| **Model** | scikit-learn `Pipeline` (impute → one-hot → LightGBM), tuned with 5-fold CV on train |
| **Test PR-AUC** | **0.641** (95% CI 0.591–0.693) vs 0.265 for the prior-only baseline |
| **Decision rule** | threshold 0.24, chosen on the validation set to minimise expected retention cost |
| **Serving latency** | HTTP `/predict` p50 **12.8 ms**, p95 16.9 ms, p99 20.1 ms (1 worker, 2 vCPU) |
| **Batch throughput** | ~27k records/s end-to-end (with validation), ~106k records/s model-only |

## Requirements

* **Python 3.12 or newer** (tested on 3.12 and 3.13). The pinned NumPy 2.5 / pandas 3.0 wheels do not exist for Python 3.11 or older.
* Wheels are available for Linux x86-64, Windows x64, and macOS 14+ on Apple Silicon.

## Repository layout

```
telco-churn-ml-system/
├── README.md            quickstart, setup, curl / batch examples
├── requirements.txt     pinned dependencies (direct + transitive)
├── data/                raw CSV (auto-downloaded, checksum-verified) + train/val/test splits
├── artifacts/           model.joblib (full fitted Pipeline), baseline_logreg.joblib, metadata.json,
│                        drift_reference.json, and result files (metrics, audit, benchmark, drift)
├── src/
│   ├── data_pipeline.py feature contract, ingestion, cleaning, leakage audit, leak-free split,
│   │                    preprocessing Pipeline, rule-based baseline / fallback scorer
│   ├── train.py         baselines, LightGBM CV tuning, cost-optimal threshold, export
│   └── evaluate.py      metrics, confusion matrix, PR curve, PSI/KS drift monitoring
├── serving/
│   ├── app.py           FastAPI service (/health, /predict, /predict/batch) + batch scoring CLI
│   ├── schemas.py       Pydantic input/output schemas
│   └── benchmark.py     latency / throughput profiling + edge-case probe
└── tests/
    └── test_system.py   25 tests: leakage, schema, inference integrity, API, batch CLI, fallback
```

## Quickstart

```bash
git clone https://github.com/Rishhiraj/telco-churn-ml-system.git
cd telco-churn-ml-system
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run every command from the repository root.

| Step | Command | Output |
|---|---|---|
| 1. Data + split | `python -m src.data_pipeline` | `data/{train,val,test}.csv`, `artifacts/leakage_audit.json` |
| 2. Train | `python -m src.train` (~1 min) | `artifacts/model.joblib`, `metadata.json`, `metrics.json`, ... |
| 3. Evaluate + drift | `python -m src.evaluate` | confusion matrix, PR curve (`artifacts/pr_curve_eval.png`), `artifacts/drift_report.json` |
| 4. Tests | `python -m pytest -q` | 25 passed |
| 5. Serve | `uvicorn serving.app:app --port 8000` | API on :8000, docs at `/docs` |
| 6. Batch score | `python -m serving.app --input data/test.csv --output outputs/scored.csv` | `outputs/scored.csv` (+ `outputs/scored.rejects.csv` if any row is invalid) |
| 7. Benchmark | `python -m serving.benchmark` (~2 min) | `artifacts/benchmark.json` |

The trained artifacts are committed, so steps 3–7 also work without retraining. Retraining
reproduces the committed metrics exactly (fixed seeds, single-threaded LightGBM).

## Calling the API

```bash
curl -s localhost:8000/health
# {"status":"ok","model_loaded":true,"model_version":"churn-lgbm-1.0.0",...}

curl -s -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "customerID": "7590-VHVEG", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
  "Dependents": "No", "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
  "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
  "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
  "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
  "MonthlyCharges": 29.85, "TotalCharges": 29.85}'
# {"customerID":"7590-VHVEG","churn_probability":0.704435,"churn_prediction":true,
#  "threshold":0.24,"scorer":"model","model_version":"churn-lgbm-1.0.0","warnings":[]}
```

Sending the same body with `"tenure": -5` returns HTTP 422
`{"error_code":"INVALID_PAYLOAD","message":"Request failed schema validation","details":[{"field":"tenure",...}]}`.

| Situation | Behaviour |
|---|---|
| Wrong type, negative value, unknown field, impossible value | **422** `INVALID_PAYLOAD` with per-field details |
| Missing numeric value (`null`) | scored; imputed with the train median; `warnings: ["missing:..."]` |
| Unseen category | scored; encoded as all-zeros; `warnings: ["unseen_category:..."]` |
| Value outside the training range | scored; `warnings: ["out_of_training_range:..."]` |
| Model file missing, corrupt, or checksum mismatch | service starts **degraded**; rule-based fallback answers with `scorer: "fallback_heuristic"` |
| Unhandled error | **503** `SCORING_UNAVAILABLE` |

To simulate degradation, run `CHURN_FORCE_FALLBACK=1 uvicorn serving.app:app`
(Windows PowerShell: `$env:CHURN_FORCE_FALLBACK="1"; uvicorn serving.app:app`).

The batch CLI writes the same `warnings` as the API in a `warnings` column. Rows that fail validation go to a `.rejects.csv` file next to the output (`scored.csv` → `scored.rejects.csv`) with the reason. The CLI logs a start line, one line per chunk and a JSON summary, and exits with code 2 if the input is unreadable, has missing columns, or no row could be scored.

## Results summary (held-out test set)

| Model | PR-AUC | ROC-AUC | Recall@P≥0.6 | F1-macro | Brier | Expected cost |
|---|---|---|---|---|---|---|
| Dummy (prior) | 0.265 | 0.500 | 0.000 | 0.424 | 0.195 | $186,500 |
| Heuristic rule | 0.545 | 0.807 | 0.386 | 0.665 | 0.160 | $157,650 |
| LogReg (balanced) | 0.639 | 0.841 | 0.625 | 0.716 | 0.165 | $156,850 |
| **LightGBM (tuned)** | **0.641** | 0.839 | **0.635** | 0.708 | **0.138** | **$156,800** |

Full numbers are in `artifacts/metrics.json`, `artifacts/test_evaluation.json`,
`artifacts/benchmark.json` and `artifacts/drift_report.json`.

## Data licence

`data/Telco-Customer-Churn.csv` is IBM's sample dataset, redistributed under the Apache License 2.0 (copy in
`data/LICENSE-IBM-Telco-dataset.txt`). Source: https://github.com/IBM/telco-customer-churn-on-icp4d

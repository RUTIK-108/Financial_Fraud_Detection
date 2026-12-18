# FraudGuard AI | Financial Fraud Detection System

An end-to-end machine learning prototype for detecting potentially fraudulent credit card transactions. It combines comparative ML experiments, an optimized XGBoost prediction pipeline, a SQLite database, a FastAPI REST backend, and an interactive Streamlit dashboard styled as a "ledger paper" review desk (shared design language with the Financial Document Intelligence Assistant).

> Educational benchmark project. A fraud alert is a recommendation for review, not proof of fraud. This is not a production banking service.

## Features

- Exploratory data analysis, duplicate handling, stratified splitting and feature scaling.
- Nine model configurations: Logistic Regression, Random Forest and XGBoost, each with baseline, SMOTE and class-weighted training.
- XGBoost hyperparameter search, sigmoid probability calibration and cost-based decision threshold selection.
- Single transaction and CSV batch inference (up to 1,000 rows per request).
- SQLite persistence for transactions, predictions and investigations.
- REST API with Pydantic validation and interactive Swagger documentation.
- Dashboard pages: overview, single check, batch scoring, history, fraud alerts, investigations, model performance and analytics.
- Single-service deployment: the dashboard runs the model and SQLite in-process, so it deploys to Streamlit Community Cloud as one app. The FastAPI backend remains available for REST clients.

## Architecture

> For the complete design (training pipeline, model artifact, prediction service, database, API, dashboard, deployment and trade-offs), see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```mermaid
flowchart TD
    A[Streamlit dashboard] -->|in-process, default| D
    A <-.->|HTTP / JSON, if FRAUD_API_URL is set| B[FastAPI backend]
    B --> C[Pydantic validation]
    C --> D[Prediction service]
    D --> E[Saved calibrated XGBoost pipeline]
    E --> F[Optimized threshold]
    F --> G[SQLite database]
    B <-->|Queries and review updates| G
    G --> H[Transactions / Predictions / Investigations]
```

The model accepts original, unscaled benchmark features. Scaling is included in the saved pipeline. SMOTE is a training-only operation and is not applied during inference.

## Dataset

Use the Credit Card Fraud Detection benchmark (`creditcard.csv`, distributed on Kaggle as `mlg-ulb/creditcardfraud`, collected by Worldline and the Machine Learning Group of ULB; Open Database License). The full 150 MB file is not committed; the repository ships `data/demo_transactions.csv`, a 5,000-row sample (all 492 frauds + 4,508 random normal rows) that the dashboard uses when the full file is absent. The standard dataset has 284,807 transactions, including 492 frauds (about 0.173%).

| Column | Description |
|---|---|
| Time | Seconds elapsed since the first recorded transaction |
| V1–V28 | Anonymized PCA-transformed numerical features |
| Amount | Original transaction amount, in dataset units |
| Class | Target: 0 = normal, 1 = fraud |

The model has 30 input features; `Class` is never passed to the classifier. The dataset's PCA transformation is already supplied: the application does not reconstruct those features from card numbers or other raw banking fields. Exact duplicates were intended to be removed as a benchmark-cleaning choice; unusual amounts were retained because they can contain fraud signals. The corrected data split may differ from the initially planned 70/15/15 split. Inspect the saved preprocessing data for actual counts.

## Model evaluation

The following are the actual validation metrics reported during development, at the initial 0.5 decision threshold. They are not final test metrics.

| Model | Precision | Recall | F1 | ROC-AUC | Average Precision |
|---|---:|---:|---:|---:|---:|
| RF Baseline | 0.9600 | 0.7273 | 0.8276 | 0.9754 | **0.8505** |
| RF SMOTE | 0.9298 | 0.8030 | **0.8618** | 0.9815 | 0.8389 |
| RF Weighted | 0.8814 | 0.7879 | 0.8320 | 0.9572 | 0.8167 |
| XGB SMOTE | 0.8125 | 0.7879 | 0.8000 | 0.9788 | 0.8162 |
| XGB Baseline | **0.9804** | 0.7576 | 0.8547 | 0.9732 | 0.8133 |
| XGB Weighted | 0.7162 | 0.8030 | 0.7571 | 0.9701 | 0.8015 |
| LR Baseline | 0.8667 | 0.5909 | 0.7027 | **0.9863** | 0.7363 |
| LR SMOTE | 0.3916 | 0.8485 | 0.5359 | 0.9744 | 0.7180 |
| LR Weighted | 0.0550 | **0.8939** | 0.1036 | 0.9788 | 0.7100 |

RF Baseline led by Average Precision and RF SMOTE by F1. XGBoost Weighted was deliberately selected for further optimization and deployment, not because it won the initial comparison. The search allows different positive-class weights, including 1. The final selected weight, threshold, parameters and test metrics are recorded in `models/final_model_metadata.json`; `reports/final_test_results.csv` contains the final benchmark evaluation. Do not claim an improvement until these outputs have been checked.

### Optimization approach

- RandomizedSearchCV: 5 candidate configurations, 3 stratified folds, Average Precision scoring (15 CV fits plus refit).
- StandardScaler inside the pipeline; only original training observations used for search.
- Three-fold sigmoid calibration using out-of-fold predictions.
- Threshold chosen on validation data by minimizing `100 × FP + 5000 × FN`, with F1 as a tie-breaker. These INR costs are hypothetical, not measured business savings.
- Evaluate the locked model and threshold on the untouched test set. The same training pool is reused for tuning and calibration; a fully nested design would be stricter.

## Project structure

```text
Financial_Fraud_Detection/
├── .streamlit/config.toml
├── app.py
├── requirements.txt
├── README.md
├── data/
│   ├── demo_transactions.csv   (5,000-row sample, committed)
│   ├── creditcard.csv          (full dataset, local only)
│   └── processed/              (local only)
│       ├── preprocessed_data_corrected.pkl
│       └── balanced_training_data_corrected.pkl
├── databases/fraud_detection.db
├── models/
│   ├── final_fraud_model.pkl
│   └── final_model_metadata.json
├── notebooks/
│   ├── 01_data_analysis.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_class_imbalance.ipynb
│   ├── 04_logistic_regression.ipynb
│   ├── 05_random_forest.ipynb
│   ├── 06_xgboost.ipynb
│   ├── 07_model_evaluation.ipynb
│   ├── 08_model_optimization.ipynb
│   ├── 09_database_integration.ipynb
│   └── 10_api_testing.ipynb
├── reports/
│   ├── all_models_comparison.csv
│   ├── final_test_results.csv
│   └── final_confusion_matrix.png
└── src/
    ├── __init__.py
    ├── database.py
    ├── predictor.py
    ├── schemas.py
    └── main.py
```

The tree is the intended organized layout; verify the actual notebook and artifact locations before publishing.

## Installation and local execution (Windows PowerShell)

Use Python 3.10+ and preferably the exact environment used to train the saved model. The application uses Pydantic v2.

```powershell
cd D:\vs_code\Financial_Fraud_Detection
# If a virtual environment does not already exist:
python -m venv .venv
# Install pinned dependencies if requirements.txt is available:
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If no requirements file exists, install dependencies in the training environment and then freeze the versions:

```powershell
.\.venv\Scripts\python.exe -m pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost joblib fastapi uvicorn "pydantic>=2" requests streamlit plotly ipykernel
.\.venv\Scripts\python.exe -m pip freeze > requirements.txt
```

Do not upgrade an existing working ML environment merely to run the app. Serialized models can be version-sensitive. On a fresh installation, retrain with the installed versions if matching trained artifacts are not available. Only load trusted joblib files.

1. Place the dataset in `data/creditcard.csv` (the frontend also accepts `data/credit.csv`).
2. If model artifacts are absent, run the ML notebooks in order, checking the corrected split and output paths. Step 9 must generate the final model and metadata.
3. The API initializes the SQLite tables automatically on startup. The database integration notebook can optionally seed demonstration records. Run seeding only once unless duplicates are intended.

### Dashboard only (recommended)

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The dashboard loads the model and the SQLite database directly. On first run with an empty database it scores and stores a 250-row labelled demo batch so every page has data.

### Optional: dashboard through the REST API

#### Terminal 1: backend

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.main:app --host 127.0.0.1 --port 8000
```

#### Terminal 2: frontend

```powershell
$env:FRAUD_API_URL = "http://127.0.0.1:8000"
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502
```

Keep both terminals running. Open:

- Dashboard: http://127.0.0.1:8502
- Swagger UI: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

Without `FRAUD_API_URL` the dashboard runs in-process and does not need the backend.

## Deployment (Streamlit Community Cloud)

1. Push this repository to GitHub (the `.gitignore` excludes the full dataset, processed pickles, virtual environments and the local database).
2. Go to https://share.streamlit.io, choose **Create app → Deploy a public app from GitHub**, and select this repository, branch `main` and main file `app.py`.
3. Under **Advanced settings**, choose Python **3.13** (the version used to train the model). No secrets are required.
4. Deploy. `requirements.txt` pins the exact library versions used to train `models/final_fraud_model.pkl`; keep them together.

The cloud filesystem is ephemeral: the SQLite ledger resets when the app restarts and is re-seeded with the demo batch.

## REST API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Model and database availability |
| GET | `/model/info` | Threshold, feature names, parameters, test metrics |
| POST | `/predict` | Predict and store one transaction |
| POST | `/predict/batch` | Predict and store 1–1,000 transactions |
| GET | `/transactions` | Paginated prediction history; optional class filter |
| GET | `/alerts` | Fraud alerts ordered by probability |
| GET | `/dashboard` | Aggregate counts and amounts |
| GET | `/analytics/daily` | Prediction activity by date |
| GET | `/analytics/model` | Metrics from labelled stored records |
| GET | `/investigations` | Investigation status counts |
| PATCH | `/investigations/{prediction_id}` | Update review status and notes |

Example request using an authentic benchmark row:

```python
import pandas as pd
import requests

# Select one compatible transaction; do not scale it again.
df = pd.read_csv("data/creditcard.csv")
features = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
row = df.iloc[0]
payload = {name: float(row[name]) for name in features}
payload["actual_class"] = int(row["Class"])
response = requests.post("http://127.0.0.1:8000/predict", json=payload, timeout=60)
response.raise_for_status()
print(response.json())
```

A successful POST returns HTTP 201, IDs, estimated fraud probability, predicted class, threshold, model name and investigation status. Every POST creates new records; do not retry blindly after a timeout. `/health` is a GET request with no request body.

## Database design

```mermaid
erDiagram
    TRANSACTIONS ||--o{ PREDICTIONS : has
    PREDICTIONS ||--o| INVESTIGATIONS : may_trigger
    TRANSACTIONS {
        text transaction_id PK
        real transaction_time
        real amount
        text features_json
        integer actual_class
        text created_at
    }
    PREDICTIONS {
        integer prediction_id PK
        text transaction_id FK
        real fraud_probability
        integer predicted_class
        real threshold
        text model_name
        text predicted_at
    }
    INVESTIGATIONS {
        integer investigation_id PK
        integer prediction_id FK
        text status
        text notes
        text updated_at
    }
```

Transactions use UUIDs; prediction IDs are auto-incrementing. Foreign keys, parameterized queries, constraints, indexes and rollback handling support local consistency. Flagged predictions automatically create a pending investigation. The review workflow supports Pending, Under Review, Confirmed Fraud and False Alarm.

## Dashboard demonstration

1. Open Overview and verify connection status.
2. Select a labelled normal or fraudulent dataset sample and submit a single prediction.
3. Generate or upload a compatible CSV with at most 1,000 rows. Required columns: Time, V1–V28, Amount; Class is optional.
4. Inspect transaction history and download prediction results.
5. Review a flagged transaction and update investigation status.
6. View final benchmark performance separately from stored-record metrics.

Demonstration samples can include training or validation rows and deliberately enriched fraud prevalence. They are not an independent performance test. Daily activity charts reflect prediction timestamps, not original transaction calendar dates.

## Troubleshooting

| Problem | Fix |
|---|---|
| Port 8501 already in use | Stop the old Streamlit process or use `--server.port 8502` |
| Backend offline | Start Uvicorn on port 8000; verify `/health` |
| Blank dashboard | Check correct file/port, save the file, inspect terminal errors, verify final page dispatch |
| HTML tags shown as text | Remove leading indentation inside HTML strings passed to `st.markdown(..., unsafe_allow_html=True)` or use native Streamlit components |
| HTTP 422 | Check all 30 numeric features, nonnegative amount/time and optional label |
| Missing model / scaler errors | Verify final artifact paths and matching package versions; the final pipeline does not need an external scaler |

## Limitations and future work

- Anonymized PCA features prevent direct inference from ordinary card details and limit feature-level business interpretation.
- Stratified random splitting is a benchmark choice; temporal and customer-group validation are preferable when such information is available.
- Calibration and threshold performance may change under distribution drift; monitor and recalibrate on representative data.
- The selected XGBoost model was not the initial AP winner; a larger fair search across algorithms could improve the deployment choice.
- SQLite serializes concurrent writes. Batch requests currently commit per record rather than all-or-nothing across the entire batch.
- Authentication, authorization, rate limiting, idempotency, encryption, audit controls, monitoring and compliance would be required for production.
- Do not publish sensitive transaction records, local database files or credentials. Check dataset redistribution rights and GitHub size limits before adding data or large model artifacts.

## Development status

All eight dashboard pages, single and batch scoring, and investigation updates were verified against a fresh database from a clean checkout (Streamlit AppTest + browser screenshots).



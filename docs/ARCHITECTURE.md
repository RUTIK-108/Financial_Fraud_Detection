# Architecture & Design: FraudGuard, Financial Fraud Detection System

This document explains **what** each part of the system does, **how** it does it, and **why** it was built
that way. It covers the offline machine-learning pipeline, the saved model artifact, the prediction service,
the SQLite case ledger, the FastAPI backend, the Streamlit dashboard and the deployment setup.

> Educational benchmark project. A fraud alert is a recommendation for review, not proof of fraud. All costs
> are hypothetical.

---

## 1. The problem

Card fraud is rare: in the benchmark used here, 492 of 284,807 transactions (0.173%) are fraudulent. That
rarity creates three problems for a classifier:

1. **Accuracy is meaningless.** Predicting "normal" for everything scores 99.83% accuracy and catches no
   fraud.
2. **Errors have unequal costs.** A missed fraud (false negative) loses the transaction value and erodes
   trust. A false alarm (false positive) costs an analyst's review time. Treating both alike chooses the
   wrong operating point.
3. **A score alone isn't a workflow.** Someone has to review the flagged transactions, record a decision,
   and measure how the model performs on real traffic.

### Design goals

| Goal | How the design meets it |
|---|---|
| Learn from very imbalanced data | Compare baseline, SMOTE and class weighting across three model families; tune `scale_pos_weight` |
| Rank by imbalance-aware metrics | Average Precision (PR-AUC) drives model selection and the hyperparameter search |
| Trustworthy probabilities | Sigmoid (Platt) calibration with 3-fold out-of-fold fitting |
| Operating point that reflects business cost | Threshold chosen on validation data to minimise `100 × FP + 5,000 × FN` |
| Honest evaluation | Model and threshold locked before a single evaluation on an untouched test set |
| Usable review workflow | Every prediction stored; every alert opens an investigation case with a status and notes |
| Simple deployment | The whole pipeline (scaler + model + calibration) is one artifact; the dashboard runs it in-process |

---

## 2. System overview

There are two flows: an **offline training flow** (notebooks, run once) that produces the model artifact,
and an **online serving flow** (dashboard or REST API) that scores transactions and manages review cases.

```mermaid
flowchart LR
    subgraph Offline["① Offline training (notebooks 01–08)"]
        A[creditcard.csv<br/>284,807 rows] --> B[EDA + deduplication<br/>283,726 rows]
        B --> C[Stratified split<br/>train / validation / test]
        C --> D[9 model configurations<br/>LR · RF · XGB × baseline / SMOTE / weighted]
        D --> E[RandomizedSearchCV<br/>XGBoost, scored by Average Precision]
        E --> F[Sigmoid calibration<br/>3-fold]
        F --> G[Cost-based threshold<br/>on validation]
        G --> H[Single test-set evaluation]
    end

    subgraph Artifacts["② Artifacts (models/)"]
        H --> M[(final_fraud_model.pkl<br/>Calibrated pipeline)]
        H --> N[(final_model_metadata.json<br/>threshold · features · metrics)]
    end

    subgraph Online["③ Online serving"]
        UI[Streamlit dashboard<br/>app.py] -->|in-process, default| P[Prediction service<br/>src/predictor.py]
        UI -.->|HTTP, if FRAUD_API_URL is set| API[FastAPI<br/>src/main.py]
        API --> V[Pydantic validation<br/>src/schemas.py] --> P
        M --> P
        N --> P
        P --> DB[(SQLite ledger<br/>src/database.py)]
        UI --> DB
        API --> DB
    end
```

### Component map

| Layer | File(s) | Responsibility |
|---|---|---|
| Research & training | `notebooks/notebooks/01–10_*.ipynb` | EDA, preprocessing, imbalance handling, model comparison, tuning, calibration, threshold, DB and API tests |
| Model artifact | `models/final_fraud_model.pkl`, `models/final_model_metadata.json` | Calibrated scaler + XGBoost pipeline, threshold, feature order, test metrics, library versions |
| Experiment outputs | `reports/*.csv`, `reports/final_confusion_matrix.png` | Model comparison, threshold sweep, search results, error analysis, final test results |
| Prediction service | `src/predictor.py` | Load and verify the artifact, validate inputs, score, apply the threshold |
| Persistence | `src/database.py` | SQLite schema, writes, queries, aggregates, investigation updates |
| API contract | `src/schemas.py` | Pydantic v2 request and response models |
| REST backend | `src/main.py` | FastAPI app: 12 endpoints, startup lifecycle, error mapping |
| Dashboard | `app.py` | Streamlit UI (8 pages), backend adapter, demo seeding, design system |
| Demo data | `data/demo_transactions.csv` | 5,000-row sample of the benchmark (all 492 frauds + 4,508 normal) |
| Configuration | `.streamlit/config.toml`, `requirements.txt` | Theme, upload limit; pinned library versions |

---

## 3. Offline ML pipeline

### 3.1 Dataset

The Credit Card Fraud Detection benchmark (Kaggle `mlg-ulb/creditcardfraud`, Worldline and ULB Machine
Learning Group, Open Database License): two days of European card transactions from September 2013.

| Column | Meaning |
|---|---|
| `Time` | Seconds elapsed since the first transaction in the dataset |
| `V1`–`V28` | Anonymised principal components (the original features are confidential) |
| `Amount` | Transaction amount, untransformed |
| `Class` | Target: 1 = fraud, 0 = normal |

**Why it matters:** the PCA features are already supplied, so the system **cannot** score an ordinary
card transaction (card number, merchant, location). It can only score rows in this feature space. That's
a property of the benchmark, not a design choice.

### 3.2 Exploration and cleaning (`01_data_analysis`, `02_preprocessing`)

- **Duplicates:** 1,081 exact duplicate rows removed, leaving 283,726 rows with 473 frauds. Duplicates
  would otherwise leak between train and test and inflate scores.
- **Outliers kept:** unusually large amounts were retained, because extreme values can themselves be a fraud
  signal.
- **No missing values** in the benchmark.

### 3.3 Splitting

Stratified splitting (`random_state=42`) keeps the fraud rate equal across sets. The saved corrected
splits (`data/processed/preprocessed_data_corrected.pkl`) contain:

| Split | Rows | Frauds | Used for |
|---|---:|---:|---|
| Train | 158,886 | 265 | Fitting, cross-validated search, calibration |
| Validation | 39,722 | 66 | Model comparison and threshold selection |
| Test | 42,559 | 71 | One final evaluation of the locked model and threshold |

These three total 241,167 rows. The deduplicated dataset has 283,726, and the notebook comments describe a
70/15/15 split. The test set matches a 15% share. Train and validation together match 70%, which suggests
validation was carved out of the training pool. If so, roughly 15% of rows are in none of the saved splits.
Check notebook 02 before quoting split sizes elsewhere.

**Why stratified random rather than time-based?** It's the common benchmark convention and the data
covers only two days. A production system should validate on later time periods (see §10).

### 3.4 Handling class imbalance (`03_class_imbalance`)

Three strategies, each applied to every model family:

| Strategy | How | Trade-off |
|---|---|---|
| Baseline | Train on the data as-is | Highest precision, tends to miss fraud |
| SMOTE | Synthesise minority samples: training fraud count 265 → 15,862 (174,483 rows) | Higher recall, synthetic points can blur the boundary |
| Class weighting | `class_weight` / `scale_pos_weight` penalises fraud errors more | No synthetic data; shifts the decision boundary |

**SMOTE is training-only.** It's never applied to validation, test or inference data: oversampling
data you evaluate on would make results meaningless.

### 3.5 Model comparison (`04`–`07`)

Nine configurations (Logistic Regression, Random Forest, XGBoost × baseline / SMOTE / weighted) were
evaluated on the validation set at a 0.5 threshold:

| Model | Precision | Recall | F1 | ROC-AUC | Avg. Precision |
|---|---:|---:|---:|---:|---:|
| RF Baseline | 0.960 | 0.727 | 0.828 | 0.975 | **0.851** |
| RF SMOTE | 0.930 | 0.803 | **0.862** | 0.982 | 0.839 |
| RF Weighted | 0.881 | 0.788 | 0.832 | 0.957 | 0.817 |
| XGB SMOTE | 0.813 | 0.788 | 0.800 | 0.979 | 0.816 |
| XGB Baseline | **0.980** | 0.758 | 0.855 | 0.973 | 0.813 |
| XGB Weighted | 0.716 | 0.803 | 0.757 | 0.970 | 0.802 |
| LR Baseline | 0.867 | 0.591 | 0.703 | **0.986** | 0.736 |
| LR SMOTE | 0.392 | 0.849 | 0.536 | 0.974 | 0.718 |
| LR Weighted | 0.055 | **0.894** | 0.104 | 0.979 | 0.710 |

**Why Average Precision is the headline metric:** ROC-AUC barely separates the models (0.957–0.986)
because the huge negative class makes the false-positive rate tiny for everyone. Average Precision
(the area under the precision-recall curve) focuses on the fraud class and spreads the models out.

**Selection:** Random Forest won on the initial comparison. XGBoost was chosen for optimisation and
deployment anyway, for its tunable imbalance handling (`scale_pos_weight`), regularisation, smaller artifact
and fast inference. That choice is recorded openly: XGBoost wasn't the initial winner. A larger, equal
search across all families could change it.

### 3.6 Hyperparameter search (`08_model_optimization`)

- `RandomizedSearchCV`: 5 candidate configurations × 3 stratified folds (15 fits plus a refit), scored by
  Average Precision.
- The search space includes `scale_pos_weight` values down to 1, so "no weighting" was a valid outcome.
- `StandardScaler` sits **inside** the pipeline, so each fold scales on its own training portion (no
  leakage).
- Only original training rows were used (no SMOTE) for the search.

Winning parameters (CV Average Precision 0.850):

| Parameter | Value | | Parameter | Value |
|---|---|---|---|---|
| `n_estimators` | 200 | | `min_child_weight` | 1 |
| `max_depth` | 5 | | `gamma` | 0.1 |
| `learning_rate` | 0.2 | | `reg_lambda` | 10 |
| `subsample` | 1.0 | | `reg_alpha` | 0 |
| `colsample_bytree` | 0.8 | | `scale_pos_weight` | 10 |

### 3.7 Probability calibration

Raw XGBoost scores, especially with `scale_pos_weight`, aren't reliable probabilities. The pipeline is wrapped
in `CalibratedClassifierCV(method="sigmoid", cv=StratifiedKFold(3, shuffle=True, random_state=123))`.
That fits Platt scaling on out-of-fold predictions, so a score of 0.02 really means about a 2% estimated
chance. Test Brier score: **0.00049**.

**Why sigmoid rather than isotonic?** With only 265 training frauds, isotonic regression (non-parametric)
would overfit the few positive points; the two-parameter sigmoid is more stable.

### 3.8 Cost-based threshold selection

A 0.5 threshold implicitly assumes both errors cost the same. Instead, 382 candidate thresholds were swept on
the **validation** set, minimising:

```
Total cost = 100 × FP  +  5,000 × FN          (hypothetical INR; F1 breaks ties)
```

The minimum (validation cost 61,600: 16 FP, 12 FN) was at **threshold = 0.0005**. That is very low, and it
follows directly from two facts. A missed fraud costs 50× a false alarm. And the calibrated probabilities of
genuine transactions are tiny, so even 0.05% marks a transaction as unusual.

### 3.9 Final test evaluation

The locked model and threshold were evaluated once on the untouched test set:

| Metric | Value | | Confusion matrix | Predicted normal | Predicted fraud |
|---|---:|---|---|---:|---:|
| Precision | 0.747 | | **Actual normal** | 42,469 | 19 |
| Recall | 0.789 | | **Actual fraud** | 15 | 56 |
| F1 | 0.767 | | | | |
| ROC-AUC | 0.973 | | | | |
| Average Precision | 0.803 | | | | |
| Accuracy | 0.9992 | | | | |
| Total cost | 76,900 | | | | |

Caveat: the same training pool was reused for tuning and calibration. A fully nested design would be
stricter.

---

## 4. The model artifact

`models/final_fraud_model.pkl` is one serialised object:

```
CalibratedClassifierCV (sigmoid, 3 folds)
└── Pipeline
    ├── StandardScaler        ← fitted on raw training features
    └── XGBClassifier         ← tuned parameters above, eval_metric="aucpr"
```

**Why one artifact:** the caller passes **raw** features; scaling happens inside. There is no separate
scaler to load, version or forget (a classic train/serve skew bug). The older `*_scaler.pkl` and per-model
files in `models/` are experiment outputs and are not used at serving time.

`models/final_model_metadata.json` is the contract between training and serving:

| Key | Purpose |
|---|---|
| `feature_names` | The 30 features in training order |
| `threshold` | 0.0005, applied to the calibrated probability |
| `expects_raw_features`, `scaling_inside_pipeline` | Guards against double scaling |
| `best_parameters`, `cv_average_precision` | Reproducibility |
| `test_metrics` | Shown on the Model performance page |
| `library_versions` | scikit-learn 1.9.1, XGBoost 3.4.1, imbalanced-learn 0.14.2, pandas 3.1.2, NumPy 2.5.5 |

Pickled scikit-learn/XGBoost objects are **version-sensitive**, so `requirements.txt` pins exactly these
versions. Only load trusted `.pkl` files: unpickling executes code.

---

## 5. Prediction service (`src/predictor.py`)

### 5.1 Loading with verification

`load_model()` is cached with `lru_cache(maxsize=1)`, so the artifact is read once per process. On first load it
checks, and refuses to serve if any check fails:

- both files exist;
- `0 ≤ threshold ≤ 1`;
- exactly 30 features, matching `Time, V1…V28, Amount`;
- `expects_raw_features` is true;
- the model's classes are `[0, 1]`.

### 5.2 Input preparation

`prepare_features()` accepts a dict, a list of dicts or a DataFrame, then:

1. rejects empty input and missing features;
2. **reorders columns to the training order** (column order matters to the model);
3. coerces to float, rejecting non-numeric values;
4. rejects NaN or infinity;
5. rejects negative `Amount` or `Time`.

Extra columns (such as `Class`) are dropped, so the label can never leak into the prediction.

### 5.3 Scoring

```python
probabilities = model.predict_proba(X)[:, 1]      # calibrated P(fraud)
predicted     = (probabilities >= threshold)      # 0.0005
```

Outputs are checked to be finite and within [0, 1]. Each result carries `fraud_probability`,
`fraud_probability_percent`, `predicted_class`, `prediction` ("Fraud"/"Normal"), `threshold` and `model_name`.
Batch scoring is vectorised: one `predict_proba` call for up to 1,000 rows.

---

## 6. Data store: the SQLite case ledger (`src/database.py`)

### 6.1 Schema

```mermaid
erDiagram
    TRANSACTIONS ||--o{ PREDICTIONS : "scored by"
    PREDICTIONS ||--o| INVESTIGATIONS : "flag opens"
    TRANSACTIONS {
        text transaction_id PK "UUID4"
        real transaction_time "NOT NULL"
        real amount "CHECK >= 0"
        text features_json "all 30 features"
        integer actual_class "NULL, 0 or 1"
        text created_at "CURRENT_TIMESTAMP"
    }
    PREDICTIONS {
        integer prediction_id PK "AUTOINCREMENT"
        text transaction_id FK "ON DELETE CASCADE"
        real fraud_probability "CHECK 0..1"
        integer predicted_class "CHECK 0 or 1"
        real threshold "CHECK 0..1"
        text model_name
        text predicted_at "CURRENT_TIMESTAMP"
    }
    INVESTIGATIONS {
        integer investigation_id PK
        integer prediction_id FK "UNIQUE, ON DELETE CASCADE"
        text status "Pending | Under Review | Confirmed Fraud | False Alarm"
        text notes
        text updated_at
    }
```

Indexes: `predictions(predicted_class)`, `predictions(transaction_id)`, `predictions(fraud_probability)`,
`investigations(status)`, `transactions(created_at)`. These cover the dashboard's filters and sort orders.

**Why three tables:** a transaction is a fact, a prediction is a model's opinion of it (the schema allows
several predictions per transaction, so a future re-scoring would add rows rather than overwrite), and an investigation is a human decision about an alert.
Keeping them separate preserves history and lets aggregates use "latest prediction per transaction".

**Why store `features_json`:** the exact inputs are kept for audit and for re-scoring with future models.

**Why store `threshold` and `model_name` per prediction:** decisions stay interpretable after the model or
threshold changes.

### 6.2 Connections and integrity

`get_connection()` is a context manager that opens a connection with `foreign_keys = ON` and
`busy_timeout = 30000`. It commits on success, rolls back on any exception and always closes. The database
runs in **WAL** journal mode, so readers aren't blocked by a writer. All queries are parameterised (no SQL
injection), and `CHECK` constraints enforce valid ranges and statuses in the database itself.

### 6.3 Writing a prediction

`save_transaction_prediction()` re-validates the inputs, then inserts **in one transaction**:

1. a `transactions` row (new UUID);
2. a `predictions` row;
3. if `predicted_class == 1`, an `investigations` row with status `Pending`.

So an alert and its case are created together or not at all.

### 6.4 Investigation workflow

```mermaid
stateDiagram-v2
    [*] --> Pending: model flags transaction
    Pending --> UnderReview: analyst picks it up
    UnderReview --> ConfirmedFraud
    UnderReview --> FalseAlarm
    Pending --> ConfirmedFraud
    Pending --> FalseAlarm
    ConfirmedFraud --> UnderReview: reopened
    FalseAlarm --> UnderReview: reopened
```

Any status can be set from any other (no enforced transitions), with notes up to 1,000 characters.
"Open cases" on the dashboard means `Pending` + `Under Review`.

### 6.5 Read queries

| Function | Returns |
|---|---|
| `get_transactions(limit, offset, predicted_class)` | Paginated history (1–1,000 rows), newest first, joined with case status |
| `get_fraud_alerts(limit)` | Flagged predictions with case status and notes, highest probability first |
| `get_dashboard_summary()` | Counts, total and flagged amounts, mean probability, alert rate, open cases (latest prediction per transaction) |
| `get_daily_statistics()` | Predictions and alerts per day of `predicted_at` |
| `get_investigation_statistics()` | Case count per status |
| `get_model_statistics()` | TP/TN/FP/FN, accuracy, precision, recall and F1 over **labelled** stored rows |

---

## 7. REST backend (`src/main.py`, `src/schemas.py`)

### 7.1 Lifecycle

A FastAPI `lifespan` handler initialises the database (creating tables and indexes if missing) and loads the
model **before** accepting requests, so the first request isn't slow and a broken artifact fails at startup.
On shutdown it clears the model cache.

### 7.2 Endpoints

| Method | Path | Purpose | Success |
|---|---|---|---|
| GET | `/` | Service info | 200 |
| GET | `/health` | Model loaded + `SELECT 1` on the database | 200 / 503 |
| GET | `/model/info` | Threshold, features, parameters, test metrics | 200 |
| POST | `/predict` | Score and store one transaction | 201 |
| POST | `/predict/batch` | Score and store 1–1,000 transactions | 201 |
| GET | `/transactions` | `limit`, `offset`, optional `predicted_class` | 200 |
| GET | `/alerts` | Flagged transactions by probability | 200 |
| GET | `/dashboard` | Aggregate summary | 200 |
| GET | `/analytics/daily` | Activity per day | 200 |
| GET | `/analytics/model` | Metrics on labelled stored rows | 200 |
| GET | `/investigations` | Case counts by status | 200 |
| PATCH | `/investigations/{prediction_id}` | Update status and notes | 200 / 404 |

Swagger UI is served at `/docs`.

### 7.3 Validation (Pydantic v2)

- `TransactionInput`: 30 float features; `Time ≥ 0`, `Amount ≥ 0`; optional `actual_class ∈ {0, 1, null}`;
  `extra="forbid"` (unknown fields are rejected); `allow_inf_nan=False`.
- `BatchTransactionInput`: 1–1,000 transactions.
- `InvestigationUpdate`: status restricted to the four literals; notes ≤ 1,000 characters.

Invalid input returns **422** before any model code runs.

### 7.4 Error mapping

| Cause | HTTP status |
|---|---|
| Schema violation | 422 |
| `ValueError` from validation or the database layer | 400 |
| Investigation not found | 404 |
| `sqlite3.Error` | 503 (details logged, not returned) |
| Anything else | 500 (generic message; stack trace only in logs) |

Internal errors aren't echoed to clients.

---

## 8. Dashboard (`app.py`)

### 8.1 Backend adapter

The dashboard talks to a small backend interface with two implementations:

```
                        ┌───────────────────────────┐
  page functions ──────►│  backend interface        │
  (overview, alerts...) │  health · model_info ·    │
                        │  dashboard · transactions │
                        │  alerts · predict ·       │
                        │  predict_batch · ...      │
                        └─────────┬─────────────────┘
               FRAUD_API_URL unset│          │FRAUD_API_URL set
                                  ▼          ▼
                   LocalBackend           ApiBackend
              imports src.predictor    requests → FastAPI
              and src.database         (same JSON shapes)
```

- **`LocalBackend` (default)** calls the prediction service and database directly. Its `predict_batch`
  mirrors the API's: one vectorised scoring call, then one stored record per row.
- **`ApiBackend`** sends the same operations over HTTP to `src/main.py` and turns HTTP errors into readable
  messages.

**Why:** the original design required two processes (Uvicorn + Streamlit), which a single-app host such as
Streamlit Community Cloud can't run. The adapter keeps the REST architecture available while letting the
dashboard deploy as one service. The page code doesn't know which backend it's using.

The backend is created once per server process with `@st.cache_resource`; the demo dataset is cached with
`@st.cache_data`.

### 8.2 Demo data and seeding

- `load_demo_dataset()` uses the full `data/creditcard.csv` when present (local), otherwise the committed
  5,000-row `data/demo_transactions.csv` (deployed).
- `seed_if_empty()` runs once per process. If the ledger is empty (a fresh deployment), it scores and stores a
  labelled batch of 225 normal + 25 fraud rows so every page has data. It never runs against a non-empty
  database or through `ApiBackend`.

Demo rows can overlap the training data, so stored-record metrics are labelled as **not** a substitute for
the test metrics.

### 8.3 Pages

| Page | What it shows | Backend calls |
|---|---|---|
| Overview | Ticker (scored, alerts, flagged amount, open cases), prediction mix, case status, recent rows, top alerts | `dashboard`, `investigations`, `transactions`, `alerts` |
| Single check | Pick a labelled sample or enter 30 features; verdict, probability vs threshold on a log axis | `predict` |
| Batch scoring | Template and sample downloads, CSV upload (≤1,000 rows), mix, confusion table against labels, export | `predict_batch` |
| Transaction history | Filter by class, paginate, search by ID, export | `transactions` |
| Fraud alerts | Probability and status filters, top-15 chart, queue, export | `alerts` |
| Investigations | Status ticker, case selector with chips, status and notes form | `investigations`, `alerts`, `update_investigation` |
| Model performance | Test metrics, confusion matrix, cost, 9-model comparison, hyperparameters, live-ledger metrics | `model_info`, `stored_metrics` |
| Analytics | Amounts, predictions per day, log-probability histogram, amount vs risk, per-class amounts | `dashboard`, `daily`, `transactions` |

**Why a log axis for probabilities:** with a 0.0005 threshold, normal transactions sit around 0.0003 and
frauds near 0.95. On a linear 0–100% axis every normal transaction and the threshold collapse onto zero.

### 8.4 Design system

The UI shares its visual language with the companion *Financial Document Intelligence* project:

| Token | Value | Use |
|---|---|---|
| Paper / card | `#F4EFE6` / `#FBF8F2` | Background with faint ruled lines and paper grain; cards and chart plots |
| Ink | `#1F1B16` | Text, double rules |
| Oxblood | `#8A2D1F` | Accent, primary buttons, **fraud** |
| Olive | `#56602A` | **Normal**, healthy status |
| Ochre / plum | `#9A6A12` / `#6B3A57` | Threshold line, *Pending* / *Under Review* |
| Type | Newsreader (headings, figures), IBM Plex Sans (body), IBM Plex Mono (labels) | |

Reusable pieces: `masthead()` (kicker, title, banknote-style guilloche waves), `ticker()` (stat strip),
`section()`, `note()`, `style_chart()` (applies the palette and fonts to Plotly) and `show_table()` (named
columns and formats). All interpolated text is HTML-escaped (`esc()`), and `$` is escaped so Streamlit doesn't
render amounts as LaTeX.

---

## 9. Request lifecycle: scoring one transaction end to end

```mermaid
sequenceDiagram
    actor U as Analyst
    participant UI as Streamlit (app.py)
    participant B as LocalBackend
    participant P as predictor.py
    participant M as Calibrated pipeline
    participant D as SQLite

    U->>UI: Choose sample, click "Score transaction"
    UI->>B: predict(payload: 30 features + actual_class)
    B->>P: predict_batch([features])   (label removed)
    P->>P: prepare_features: order, numeric, finite, non-negative
    P->>M: predict_proba(X)
    M-->>P: calibrated P(fraud) = 0.9486
    P-->>B: probability, class = 1 (≥ 0.0005), model name
    B->>D: save_transaction_prediction (one transaction)
    D->>D: INSERT transaction, prediction, investigation (Pending)
    D-->>B: transaction_id, prediction_id
    B-->>UI: merged result
    UI-->>U: "Fraud alert: manual review recommended", 1,897× threshold
```

Through the API the path is the same, with FastAPI + Pydantic validation in place of `LocalBackend`.

---

## 10. Key design decisions and trade-offs

| Decision | Why | Cost / risk |
|---|---|---|
| Average Precision as the selection metric | Focuses on the rare class; ROC-AUC barely separates models here | Harder to explain than accuracy |
| XGBoost deployed although RF led initially | Tunable imbalance handling, regularisation, compact and fast | Not the empirical winner of the first comparison |
| Scaler inside the pipeline | No train/serve skew; one artifact | Must pass raw features (enforced by metadata) |
| Sigmoid calibration | Stable with few positives | Assumes a sigmoid-shaped miscalibration |
| Cost-minimising threshold | Matches the asymmetric cost of errors | Costs are hypothetical; drift moves the optimum |
| Single test evaluation | Unbiased estimate | Tuning and calibration share the training pool (not nested) |
| SQLite with WAL | Zero setup, transactional, enough for a prototype | One writer at a time; not for high concurrency |
| Batch stores one transaction per row | A bad row can't roll back good ones | A batch isn't all-or-nothing |
| In-process dashboard backend | Deploys as one app | Dashboard and API don't share state unless both use the same DB file |
| Pinned library versions | Pickles are version-sensitive | Upgrades need retraining |
| Committed 5,000-row sample | GitHub's 100 MB file limit; fast cold start | Not the full distribution |

---

## 11. Deployment

### Streamlit Community Cloud (current)

1. The repository contains the code, the model artifact, reports and the demo sample. The `.gitignore`
   excludes the 150 MB dataset, processed pickles, virtual environments and the local database.
2. The app is created from `RUTIK-108/Financial_Fraud_Detection`, branch `main`, main file `app.py`, on
   Python 3.13.
3. The host installs the pinned `requirements.txt` and runs `streamlit run app.py`.
4. On first start, `LocalBackend` creates the SQLite tables and `seed_if_empty()` stores the demo batch.

The cloud filesystem is **ephemeral**: the ledger resets when the app restarts or redeploys. For persistence,
point the database layer at a hosted database (for example PostgreSQL) instead of a local file.

### Local

```powershell
# Dashboard only (in-process)
.\.venv\Scripts\python.exe -m streamlit run app.py

# Optional: REST API + dashboard through it
.\.venv\Scripts\python.exe -m uvicorn src.main:app --host 127.0.0.1 --port 8000
$env:FRAUD_API_URL = "http://127.0.0.1:8000"
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502
```

---

## 12. Limitations and extending the project

**Limitations**

- Anonymised PCA features: the model can't score real-world card data and its features can't be explained
  in business terms.
- Two days of data and random splitting: no evidence of performance under drift over time.
- The threshold rests on hypothetical costs.
- No authentication, rate limiting, idempotency keys, encryption or audit logging. Every POST creates new
  records, so retries duplicate data.
- The ledger can't be shared between replicas, and it resets on ephemeral hosting.

**Natural next steps**

1. **Time-based validation**: train on earlier periods and test on later ones; monitor score and feature
   drift, then recalibrate.
2. **Explainability**: per-prediction SHAP values on the Single check and Investigations pages.
3. **Feedback loop**: use *Confirmed Fraud* / *False Alarm* decisions as new labels for retraining and
   threshold review.
4. **Fair model search**: tune RF, XGBoost and LightGBM with the same budget and nested CV.
5. **Production hardening**: PostgreSQL, authentication and roles, idempotent POSTs, model registry and
   versioned thresholds, tests in CI.

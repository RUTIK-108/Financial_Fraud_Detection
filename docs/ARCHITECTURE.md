# Architecture: FraudGuard, Financial Fraud Detection System

## System diagram

```mermaid
flowchart LR
    subgraph Training["① Offline training (notebooks)"]
        A[creditcard.csv] --> B[Clean + stratified split]
        B --> C[Compare 9 models<br/>LR · RF · XGBoost]
        C --> D[Tune XGBoost<br/>Average Precision]
        D --> E[Sigmoid calibration]
        E --> F[Cost-based threshold<br/>100 × FP + 5,000 × FN]
    end

    subgraph Artifacts["② Model files (models/)"]
        F --> M[(final_fraud_model.pkl)]
        F --> N[(final_model_metadata.json)]
    end

    subgraph Serving["③ Online serving"]
        UI[Streamlit dashboard<br/>app.py] -->|in-process| P[Prediction service<br/>predictor.py]
        UI -.->|optional HTTP| API[FastAPI<br/>main.py]
        API --> P
        M --> P
        N --> P
        P --> DB[(SQLite<br/>database.py)]
        UI --> DB
        API --> DB
    end
```

## Components

| Component | File | Role |
|---|---|---|
| Training | `notebooks/` | EDA, imbalance handling, model comparison, tuning, calibration, threshold |
| Model | `models/final_fraud_model.pkl` | StandardScaler + XGBoost, wrapped in sigmoid calibration |
| Metadata | `models/final_model_metadata.json` | Threshold (0.0005), feature order, test metrics |
| Prediction | `src/predictor.py` | Validates inputs, scores, applies the threshold |
| Database | `src/database.py` | Stores transactions, predictions and review cases |
| API | `src/main.py`, `src/schemas.py` | REST endpoints with Pydantic validation |
| Dashboard | `app.py` | 8-page Streamlit UI |

## Prediction flow

```mermaid
sequenceDiagram
    actor U as Analyst
    participant UI as Dashboard
    participant P as Predictor
    participant D as SQLite

    U->>UI: Submit transaction (30 features)
    UI->>P: Score
    P-->>UI: Fraud probability + class (≥ 0.0005 = fraud)
    UI->>D: Save transaction + prediction
    D->>D: If fraud, open a Pending review case
    UI-->>U: Verdict
```

## Database

```mermaid
erDiagram
    TRANSACTIONS ||--o{ PREDICTIONS : "scored by"
    PREDICTIONS ||--o| INVESTIGATIONS : "flag opens"
    TRANSACTIONS {
        text transaction_id PK
        real amount
        text features_json
        integer actual_class
    }
    PREDICTIONS {
        integer prediction_id PK
        text transaction_id FK
        real fraud_probability
        integer predicted_class
    }
    INVESTIGATIONS {
        integer investigation_id PK
        integer prediction_id FK
        text status
        text notes
    }
```

Case status: **Pending → Under Review → Confirmed Fraud / False Alarm**.

## Key points

- **Imbalanced data:** 0.17% fraud, so models are compared by Average Precision, not accuracy.
- **One model file:** scaling is inside the pipeline, so raw features go straight in.
- **Low threshold (0.0005):** a missed fraud is assumed to cost 50× a false alarm.
- **Test results:** precision 0.747, recall 0.789, F1 0.767, ROC-AUC 0.973.
- **Deployment:** the dashboard runs the model in-process, so it deploys to Streamlit Cloud as one app.
  Setting `FRAUD_API_URL` routes it through FastAPI instead.

## Tech stack

Python · scikit-learn · XGBoost · imbalanced-learn · SQLite · FastAPI · Pydantic · Streamlit · Plotly

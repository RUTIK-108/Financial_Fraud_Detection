# Architecture and Tech Stack

FraudGuard scores credit card transactions for fraud. A calibrated XGBoost model gives each transaction a fraud
probability, a cost-based threshold turns it into a verdict, and every flagged transaction opens a review case.

## Architecture diagram

```mermaid
flowchart TB
    USER(["Analyst"])
    UI["Streamlit dashboard<br/>app.py"]
    USER --> UI

    subgraph TRAIN["1. Training: once, in notebooks"]
        CSV["Benchmark dataset<br/>creditcard.csv"]
        CLEAN["Remove duplicates<br/>stratified train, validation, test split"]
        COMPARE["Compare 9 models<br/>LR, Random Forest, XGBoost"]
        TUNE["Tune XGBoost<br/>random search, average precision"]
        CALIB["Calibrate probabilities<br/>sigmoid, 3 folds"]
        THRESH["Choose threshold<br/>lowest cost of FP and FN"]
        CSV --> CLEAN --> COMPARE --> TUNE --> CALIB --> THRESH
    end

    subgraph STORE["2. Storage: models and databases folders"]
        MODEL[("final_fraud_model.pkl<br/>scaler + calibrated XGBoost")]
        META[("final_model_metadata.json<br/>threshold, features, metrics")]
        DB[("SQLite database<br/>transactions, predictions, cases")]
    end

    subgraph SCORE["3. Scoring and review"]
        TXN["Transactions<br/>single or CSV, up to 1,000 rows"]
        API["FastAPI + Pydantic<br/>optional REST route"]
        CHECK["Validate inputs<br/>30 numeric features"]
        PROBA["Fraud probability<br/>scaler + calibrated XGBoost"]
        RULE["Apply threshold<br/>0.0005 or higher = fraud"]
        SAVE["Save result<br/>fraud opens a Pending case"]
        TXN -->|"default, in-process"| CHECK
        TXN -.->|"if FRAUD_API_URL is set"| API
        API -.-> CHECK
        CHECK --> PROBA --> RULE --> SAVE
    end

    UI -->|"submit"| TXN
    CALIB --> MODEL
    THRESH --> META
    MODEL --> PROBA
    META --> RULE
    SAVE --> DB
    DB -->|"verdicts, alerts, cases"| UI

    classDef ui fill:#8A2D1F,stroke:#5E1C12,color:#FFFFFF
    classDef step fill:#FBF8F2,stroke:#8A2D1F,color:#1F1B16
    classDef store fill:#E9DDBF,stroke:#9A6A12,color:#1F1B16
    classDef model fill:#DDE2C6,stroke:#56602A,color:#1F1B16
    class USER,UI ui
    class CSV,CLEAN,THRESH,TXN,API,CHECK,RULE,SAVE step
    class MODEL,META,DB store
    class COMPARE,TUNE,CALIB,PROBA model
```

Green boxes train or run a machine learning model, and yellow boxes are saved to disk. Dashed arrows are the
optional REST route.

## How it works

1. **Training:** nine model setups are compared by average precision, because only 0.17% of transactions are fraud.
   XGBoost with class weighting is then tuned and calibrated. The threshold is set on validation data, assuming a
   missed fraud costs 50 times a false alarm.
2. **Storage:** the model file includes the scaler, so it accepts raw features. The threshold and feature order are
   in `final_model_metadata.json`, and results are kept in SQLite.
3. **Scoring:** each transaction is validated, scored and compared with the threshold. The transaction and its
   prediction are then saved.
4. **Review:** an analyst moves each flagged case from Pending to Under Review, then to Confirmed Fraud or False
   Alarm.

On the held-out test set the model reaches precision 0.747, recall 0.789, F1 0.767 and average precision 0.803.

By default the dashboard runs the model in-process, so it deploys as one app. Setting `FRAUD_API_URL` sends
requests through FastAPI instead.

## Tech stack

| Layer | Technology | Used for |
|---|---|---|
| Language | Python | Whole project |
| User interface | Streamlit | Scoring, alerts, case review |
| Charts | Plotly | Dashboard charts |
| Data handling | pandas, NumPy | Loading and preparing transactions |
| Fraud model | XGBoost | Scoring transactions |
| ML pipeline | scikit-learn | Scaling, baseline models, tuning, calibration |
| Class imbalance | imbalanced-learn (SMOTE) | Model comparison during training only |
| Model files | joblib, JSON | Saving the model and its settings |
| Database | SQLite | Transactions, predictions, review cases |
| REST API (optional) | FastAPI, Uvicorn | Scoring and review endpoints |
| API validation | Pydantic | Checking request data |
| Training environment | Jupyter notebooks | Analysis, training, evaluation |
| Hosting | Streamlit Community Cloud | Live app |

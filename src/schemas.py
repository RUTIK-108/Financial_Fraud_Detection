# Import Pydantic validation tools
from pydantic import BaseModel, Field, ConfigDict

# Import typing tools
from typing import Literal


# ======================================================
# 1. TRANSACTION INPUT SCHEMA
# ======================================================

class TransactionInput(BaseModel):

    # Reject unexpected fields and invalid float values
    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False
    )

    # Transaction elapsed time in seconds
    Time: float = Field(
        ge=0,
        description="Elapsed transaction time in seconds"
    )

    # Anonymized PCA-transformed features
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float

    # Transaction amount
    Amount: float = Field(
        ge=0,
        description="Original transaction amount"
    )

    # Optional actual class for labelled dataset transactions
    # None means the actual class is unknown
    actual_class: Literal[0, 1] | None = None


# ======================================================
# 2. BATCH TRANSACTION SCHEMA
# ======================================================

class BatchTransactionInput(BaseModel):

    # Reject unexpected request fields
    model_config = ConfigDict(
        extra="forbid"
    )

    # Accept up to 1000 transactions per request
    transactions: list[TransactionInput] = Field(
        min_length=1,
        max_length=1000
    )


# ======================================================
# 3. SINGLE PREDICTION RESPONSE SCHEMA
# ======================================================

class PredictionResponse(BaseModel):

    # Unique database transaction ID
    transaction_id: str

    # Unique database prediction ID
    prediction_id: int

    # Calibrated fraud probability
    fraud_probability: float

    # Probability represented as a percentage
    fraud_probability_percent: float

    # Final classification
    predicted_class: Literal[0, 1]

    # Human-readable prediction
    prediction: Literal["Normal", "Fraud"]

    # Optimized classification threshold
    threshold: float

    # Name of the machine learning model
    model_name: str

    # Investigation status for fraud alerts
    investigation_status: str | None = None


# ======================================================
# 4. BATCH PREDICTION RESPONSE SCHEMA
# ======================================================

class BatchPredictionResponse(BaseModel):

    # Number of processed transactions
    total_transactions: int

    # Number of normal predictions
    normal_transactions: int

    # Number of fraud alerts
    fraud_alerts: int

    # Percentage of flagged transactions
    fraud_alert_rate: float

    # Individual transaction results
    results: list[PredictionResponse]


# ======================================================
# 5. INVESTIGATION UPDATE SCHEMA
# ======================================================

class InvestigationUpdate(BaseModel):

    # Reject unexpected fields
    model_config = ConfigDict(
        extra="forbid"
    )

    # Allow only predefined investigation statuses
    status: Literal[
        "Pending",
        "Under Review",
        "Confirmed Fraud",
        "False Alarm"
    ]

    # Optional investigation notes
    notes: str = Field(
        default="",
        max_length=1000
    )
# Import FastAPI tools
from fastapi import (
    FastAPI,
    HTTPException,
    Query
)

# Import context manager for application startup
from contextlib import asynccontextmanager

# Import database error handling
import sqlite3

# Import logging
import logging

# Import typing tools
from typing import Literal

# Import machine learning prediction functions
from src.predictor import (
    load_model,
    predict_transaction,
    predict_batch,
    get_model_info
)

# Import request and response schemas
from src.schemas import (
    TransactionInput,
    BatchTransactionInput,
    PredictionResponse,
    BatchPredictionResponse,
    InvestigationUpdate
)

# Import existing SQLite database functions
from src.database import (
    initialize_database,
    get_connection,
    save_transaction_prediction,
    get_transactions,
    get_fraud_alerts,
    get_dashboard_summary,
    get_daily_statistics,
    get_model_statistics,
    get_investigation_statistics,
    update_investigation
)


# ======================================================
# 1. LOGGING CONFIGURATION
# ======================================================

logging.basicConfig(
    level=logging.INFO
)

logger = logging.getLogger(__name__)


# ======================================================
# 2. APPLICATION STARTUP AND SHUTDOWN
# ======================================================

@asynccontextmanager
async def lifespan(app: FastAPI):

    # Initialize SQLite database during server startup
    database_path = initialize_database()

    logger.info(
        "Database initialized: %s",
        database_path
    )

    # Load the final model before accepting requests
    load_model()

    logger.info(
        "Fraud detection backend ready."
    )

    # Application remains active here
    yield

    # Clear cached model during shutdown
    load_model.cache_clear()

    logger.info(
        "Fraud detection backend stopped."
    )


# ======================================================
# 3. CREATE FASTAPI APPLICATION
# ======================================================

app = FastAPI(

    title="Financial Fraud Detection API",

    description=(
        "Machine Learning-Based Financial Fraud "
        "Detection System using optimized XGBoost, "
        "SQLite and probability calibration."
    ),

    version="1.0.0",

    lifespan=lifespan
)


# ======================================================
# 4. ROOT ENDPOINT
# ======================================================

@app.get("/", tags=["System"])
def home():

    return {

        "message": "Financial Fraud Detection API",

        "status": "Running",

        "version": "1.0.0",

        "documentation": "/docs"
    }


# ======================================================
# 5. HEALTH CHECK
# ======================================================

@app.get("/health", tags=["System"])
def health_check():

    try:

        # Check whether the model is available
        load_model()

        # Check database connectivity
        with get_connection() as conn:

            conn.execute("SELECT 1").fetchone()

        return {

            "status": "healthy",

            "model": "loaded",

            "database": "connected"
        }

    except Exception:

        logger.exception("Health check failed.")

        raise HTTPException(

            status_code=503,

            detail="Model or database unavailable."
        )


# ======================================================
# 6. MODEL INFORMATION
# ======================================================

@app.get("/model/info", tags=["Model"])
def model_information():

    # Return model metadata and final test metrics
    return get_model_info()


# ======================================================
# 7. SINGLE TRANSACTION PREDICTION
# ======================================================

@app.post(

    "/predict",

    response_model=PredictionResponse,

    status_code=201,

    tags=["Prediction"]
)
def predict_single(transaction: TransactionInput):

    try:

        # Convert validated Pydantic input into a dictionary
        transaction_data = transaction.model_dump()

        # Remove actual label from model input features
        actual_class = transaction_data.pop(
            "actual_class",
            None
        )

        # Generate machine learning prediction
        prediction_result = predict_transaction(
            transaction_data
        )

        # Store transaction and prediction in SQLite
        database_result = save_transaction_prediction(

            features=transaction_data,

            fraud_probability=prediction_result[
                "fraud_probability"
            ],

            threshold=prediction_result[
                "threshold"
            ],

            model_name=prediction_result[
                "model_name"
            ],

            actual_class=actual_class
        )

        # Combine prediction and database results
        return {

            **prediction_result,

            **database_result
        }

    except ValueError as error:

        # Return an invalid request error
        raise HTTPException(

            status_code=400,

            detail=str(error)
        )

    except sqlite3.Error:

        logger.exception(
            "Failed to store transaction."
        )

        raise HTTPException(

            status_code=503,

            detail="Database operation failed."
        )

    except Exception:

        logger.exception(
            "Prediction failed."
        )

        raise HTTPException(

            status_code=500,

            detail="Transaction prediction failed."
        )


# ======================================================
# 8. BATCH TRANSACTION PREDICTION
# ======================================================

@app.post(

    "/predict/batch",

    response_model=BatchPredictionResponse,

    status_code=201,

    tags=["Prediction"]
)
def predict_multiple(batch: BatchTransactionInput):

    # Track saved records in this batch
    saved_results = []

    try:

        # Create containers for features and actual labels
        feature_records = []
        actual_labels = []

        # Prepare all incoming transactions
        for transaction in batch.transactions:

            # Convert input schema into dictionary
            transaction_data = transaction.model_dump()

            # Extract optional actual class
            actual_class = transaction_data.pop(
                "actual_class",
                None
            )

            # Store input features
            feature_records.append(
                transaction_data
            )

            # Store actual class separately
            actual_labels.append(
                actual_class
            )

        # Generate all predictions in one model call
        predictions = predict_batch(
            feature_records
        )

        # Save individual transaction results
        for features, prediction, actual_class in zip(

            feature_records,

            predictions,

            actual_labels
        ):

            # Store transaction and prediction in database
            stored = save_transaction_prediction(

                features=features,

                fraud_probability=prediction[
                    "fraud_probability"
                ],

                threshold=prediction[
                    "threshold"
                ],

                model_name=prediction[
                    "model_name"
                ],

                actual_class=actual_class
            )

            # Combine model and database results
            saved_results.append({

                **prediction,

                **stored
            })

        # Calculate total processed transactions
        total = len(saved_results)

        # Calculate total fraud alerts
        fraud_count = sum(

            result["predicted_class"]

            for result in saved_results
        )

        # Calculate normal predictions
        normal_count = total - fraud_count

        # Return batch summary and predictions
        return {

            "total_transactions": total,

            "normal_transactions": normal_count,

            "fraud_alerts": fraud_count,

            "fraud_alert_rate": (
                fraud_count / total * 100
            ),

            "results": saved_results
        }

    except ValueError as error:

        raise HTTPException(

            status_code=400,

            detail={

                "message": str(error),

                "saved_transactions": len(saved_results)
            }
        )

    except sqlite3.Error:

        logger.exception(
            "Batch database operation failed."
        )

        raise HTTPException(

            status_code=503,

            detail={

                "message": "Batch storage failed.",

                "saved_transactions": len(saved_results)
            }
        )

    except Exception:

        logger.exception(
            "Batch prediction failed."
        )

        raise HTTPException(

            status_code=500,

            detail={

                "message": "Batch processing failed.",

                "saved_transactions": len(saved_results)
            }
        )


# ======================================================
# 9. TRANSACTION HISTORY
# ======================================================

@app.get("/transactions", tags=["Transactions"])
def transaction_history(

    limit: int = Query(
        default=100,
        ge=1,
        le=1000
    ),

    offset: int = Query(
        default=0,
        ge=0
    ),

    predicted_class: Literal[0, 1] | None = None
):

    # Retrieve filtered transaction history
    records = get_transactions(

        limit=limit,

        offset=offset,

        predicted_class=predicted_class
    )

    return {

        "count": len(records),

        "limit": limit,

        "offset": offset,

        "transactions": records
    }


# ======================================================
# 10. FRAUD ALERTS
# ======================================================

@app.get("/alerts", tags=["Transactions"])
def fraud_alerts(

    limit: int = Query(
        default=100,
        ge=1,
        le=1000
    )
):

    # Retrieve fraudulent transaction predictions
    alerts = get_fraud_alerts(
        limit=limit
    )

    return {

        "count": len(alerts),

        "alerts": alerts
    }


# ======================================================
# 11. DASHBOARD SUMMARY
# ======================================================

@app.get("/dashboard", tags=["Analytics"])
def dashboard_summary():

    # Retrieve database dashboard statistics
    return get_dashboard_summary()


# ======================================================
# 12. DAILY ANALYTICS
# ======================================================

@app.get("/analytics/daily", tags=["Analytics"])
def daily_analytics():

    # Retrieve daily fraud prediction statistics
    return {

        "daily_statistics": get_daily_statistics()
    }


# ======================================================
# 13. STORED MODEL STATISTICS
# ======================================================

@app.get("/analytics/model", tags=["Analytics"])
def model_analytics():

    # Calculate metrics using stored labelled records
    return get_model_statistics()


# ======================================================
# 14. INVESTIGATION STATISTICS
# ======================================================

@app.get("/investigations", tags=["Investigations"])
def investigation_summary():

    # Retrieve investigation status distribution
    return {

        "investigations": (
            get_investigation_statistics()
        )
    }


# ======================================================
# 15. UPDATE INVESTIGATION
# ======================================================

@app.patch(

    "/investigations/{prediction_id}",

    tags=["Investigations"]
)
def change_investigation_status(

    prediction_id: int,

    investigation: InvestigationUpdate
):

    try:

        # Validate prediction ID
        if prediction_id <= 0:

            raise HTTPException(

                status_code=400,

                detail="Invalid prediction ID."
            )

        # Update the database investigation
        result = update_investigation(

            prediction_id=prediction_id,

            status=investigation.status,

            notes=investigation.notes
        )

        # Return updated investigation record
        return result

    except ValueError as error:

        raise HTTPException(

            status_code=404,

            detail=str(error)
        )
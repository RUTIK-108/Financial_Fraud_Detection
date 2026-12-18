# Import libraries
from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np

# Import function for caching the loaded model
from functools import lru_cache


# ======================================================
# 1. MODEL CONFIGURATION
# ======================================================

# Automatically locate the main project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Define the saved model directory
MODEL_DIR = PROJECT_DIR / "models"

# Define the final model file
MODEL_PATH = MODEL_DIR / "final_fraud_model.pkl"

# Define the final model metadata file
METADATA_PATH = (
    MODEL_DIR / "final_model_metadata.json"
)


# ======================================================
# 2. LOAD MODEL AND METADATA
# ======================================================

@lru_cache(maxsize=1)
def load_model():

    # Verify that the saved model exists
    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    # Verify that metadata exists
    if not METADATA_PATH.exists():

        raise FileNotFoundError(
            f"Metadata not found: {METADATA_PATH}"
        )

    # Load the complete trained pipeline
    model = joblib.load(MODEL_PATH)

    # Load saved model metadata
    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    # Retrieve classification threshold
    threshold = float(metadata["threshold"])

    # Validate the saved threshold
    if not 0 <= threshold <= 1:

        raise ValueError(
            "Invalid threshold in model metadata."
        )

    # Verify the expected feature count
    if len(metadata["feature_names"]) != 30:

        raise ValueError(
            "The model must contain 30 input features."
        )

    # Verify expected dataset feature names
    expected = (
        ["Time"]
        + [f"V{i}" for i in range(1, 29)]
        + ["Amount"]
    )

    if set(metadata["feature_names"]) != set(expected):

        raise ValueError(
            "Unexpected feature names in metadata."
        )

    # Verify the model expects original unscaled inputs
    if not metadata.get("expects_raw_features", False):

        raise ValueError(
            "Model must accept unscaled features."
        )

    # Verify that both classification labels exist
    if list(model.classes_) != [0, 1]:

        raise ValueError(
            "Unexpected model class labels."
        )

    print("Final fraud detection model loaded!")

    # Return both model and metadata
    return model, metadata


# ======================================================
# 3. PREPARE INPUT FEATURES
# ======================================================

def prepare_features(transactions):

    # Retrieve model metadata
    _, metadata = load_model()

    # Retrieve required feature names
    feature_names = metadata["feature_names"]

    # Convert a single dictionary into a DataFrame
    if isinstance(transactions, dict):

        df = pd.DataFrame([transactions])

    # Convert a list of dictionaries into a DataFrame
    elif isinstance(transactions, list):

        df = pd.DataFrame(transactions)

    # Copy existing DataFrame input
    elif isinstance(transactions, pd.DataFrame):

        df = transactions.copy()

    else:

        raise ValueError(
            "Unsupported transaction input format."
        )

    # Check whether input contains any rows
    if df.empty:

        raise ValueError(
            "No transactions provided."
        )

    # Identify missing model features
    missing_features = [
        name for name in feature_names
        if name not in df.columns
    ]

    # Raise an error if required features are missing
    if missing_features:

        raise ValueError(
            f"Missing features: {missing_features}"
        )

    # Arrange features in the original training order
    df = df[feature_names].copy()

    # Convert all features into numerical values
    df = df.apply(
        pd.to_numeric,
        errors="raise"
    ).astype(float)

    # Check for missing or infinite numerical values
    if not np.isfinite(df.to_numpy()).all():

        raise ValueError(
            "Transaction contains NaN or infinity."
        )

    # Validate transaction amounts
    if (df["Amount"] < 0).any():

        raise ValueError(
            "Transaction amount cannot be negative."
        )

    # Validate elapsed transaction time
    if (df["Time"] < 0).any():

        raise ValueError(
            "Transaction time cannot be negative."
        )

    # Return validated and ordered features
    return df


# ======================================================
# 4. BATCH PREDICTION
# ======================================================

def predict_batch(transactions):

    # Load the cached model and metadata
    model, metadata = load_model()

    # Validate and prepare transaction features
    X = prepare_features(transactions)

    # Retrieve classification threshold
    threshold = float(metadata["threshold"])

    # Predict calibrated fraud probabilities
    probabilities = model.predict_proba(X)[:, 1]

    # Verify model output
    if not np.isfinite(probabilities).all():

        raise RuntimeError(
            "Model produced invalid probabilities."
        )

    if ((probabilities < 0) | (probabilities > 1)).any():

        raise RuntimeError(
            "Model probability outside valid range."
        )

    # Apply our optimized classification threshold
    predictions = (
        probabilities >= threshold
    ).astype(int)

    # Create a list for prediction results
    results = []

    # Generate result for every transaction
    for probability, prediction in zip(
        probabilities,
        predictions
    ):

        # Convert NumPy values into Python values
        probability = float(probability)
        prediction = int(prediction)

        # Store prediction information
        results.append({

            "fraud_probability": probability,

            "fraud_probability_percent": round(
                probability * 100,
                4
            ),

            "predicted_class": prediction,

            "prediction": (
                "Fraud"
                if prediction == 1
                else "Normal"
            ),

            "threshold": threshold,

            "model_name": metadata["model_name"]
        })

    # Return all prediction results
    return results


# ======================================================
# 5. SINGLE TRANSACTION PREDICTION
# ======================================================

def predict_transaction(transaction):

    # Validate that exactly one transaction is provided
    X = prepare_features(transaction)

    if len(X) != 1:

        raise ValueError(
            "Provide exactly one transaction."
        )

    # Reuse the batch prediction function
    result = predict_batch(X)[0]

    return result


# ======================================================
# 6. MODEL INFORMATION
# ======================================================

def get_model_info():

    # Retrieve the loaded model metadata
    _, metadata = load_model()

    # Return model information for the dashboard
    return {

        "model_name": metadata["model_name"],

        "feature_names": metadata["feature_names"],

        "number_of_features": len(
            metadata["feature_names"]
        ),

        "threshold": float(
            metadata["threshold"]
        ),

        "calibration_method": metadata.get(
            "calibration_method"
        ),

        "test_metrics": metadata.get(
            "test_metrics",
            {}
        ),

        "best_parameters": metadata.get(
            "best_parameters",
            {}
        )
    }


# ======================================================
# 7. DIRECT EXECUTION
# ======================================================

if __name__ == "__main__":

    # Load and verify model
    model, metadata = load_model()

    # Display model information
    print(json.dumps(
        get_model_info(),
        indent=4
    ))
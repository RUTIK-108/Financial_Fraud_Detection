# Import SQLite database library
import sqlite3

# Import JSON for storing transaction features
import json

# Import math for validating numerical values
import math

# Import Path for managing project directories
from pathlib import Path

# Import UUID for generating unique transaction IDs
from uuid import uuid4

# Import context manager for safe database connections
from contextlib import contextmanager


# ======================================================
# 1. DATABASE CONFIGURATION
# ======================================================

# Automatically identify the main project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Define the database directory
DATABASE_DIR = PROJECT_DIR / "databases"

# Create the directory if it does not exist
DATABASE_DIR.mkdir(parents=True, exist_ok=True)

# Define the SQLite database file path
DB_PATH = DATABASE_DIR / "fraud_detection.db"

# Define the expected transaction features
FEATURE_NAMES = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)


# ======================================================
# 2. DATABASE CONNECTION
# ======================================================

@contextmanager
def get_connection():

    # Establish a connection to the SQLite database
    conn = sqlite3.connect(
        DB_PATH,
        timeout=30
    )

    try:

        # Return query results in dictionary-like format
        conn.row_factory = sqlite3.Row

        # Enable foreign key constraints
        conn.execute("PRAGMA foreign_keys = ON")

        # Wait if another connection is writing
        conn.execute("PRAGMA busy_timeout = 30000")

        # Provide the connection to the calling function
        yield conn

        # Save all successful database changes
        conn.commit()

    except Exception:

        # Undo changes if an error occurs
        conn.rollback()

        # Raise the original error
        raise

    finally:

        # Close the database connection
        conn.close()


# ======================================================
# 3. CREATE DATABASE TABLES
# ======================================================

def initialize_database():

    with get_connection() as conn:

        # Enable Write-Ahead Logging for better concurrency
        conn.execute("PRAGMA journal_mode = WAL")

        # Create transactions table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS transactions (

                transaction_id TEXT PRIMARY KEY,

                transaction_time REAL NOT NULL,

                amount REAL NOT NULL
                    CHECK (amount >= 0),

                features_json TEXT NOT NULL,

                actual_class INTEGER
                    CHECK (actual_class IN (0, 1)),

                created_at TEXT NOT NULL
                    DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Create predictions table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (

                prediction_id INTEGER PRIMARY KEY
                    AUTOINCREMENT,

                transaction_id TEXT NOT NULL,

                fraud_probability REAL NOT NULL
                    CHECK (
                        fraud_probability >= 0
                        AND fraud_probability <= 1
                    ),

                predicted_class INTEGER NOT NULL
                    CHECK (predicted_class IN (0, 1)),

                threshold REAL NOT NULL
                    CHECK (
                        threshold >= 0
                        AND threshold <= 1
                    ),

                model_name TEXT NOT NULL,

                predicted_at TEXT NOT NULL
                    DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (transaction_id)
                    REFERENCES transactions(transaction_id)
                    ON DELETE CASCADE
            )
        """)

        # Create investigation table
        conn.execute("""
            CREATE TABLE IF NOT EXISTS investigations (

                investigation_id INTEGER PRIMARY KEY
                    AUTOINCREMENT,

                prediction_id INTEGER NOT NULL UNIQUE,

                status TEXT NOT NULL DEFAULT 'Pending'
                    CHECK (
                        status IN (
                            'Pending',
                            'Under Review',
                            'Confirmed Fraud',
                            'False Alarm'
                        )
                    ),

                notes TEXT DEFAULT '',

                updated_at TEXT NOT NULL
                    DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (prediction_id)
                    REFERENCES predictions(prediction_id)
                    ON DELETE CASCADE
            )
        """)

        # Create indexes for faster queries
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_prediction_class
            ON predictions(predicted_class)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_prediction_transaction
            ON predictions(transaction_id)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_fraud_probability
            ON predictions(fraud_probability)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_investigation_status
            ON investigations(status)
        """)

        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_transaction_created
            ON transactions(created_at)
        """)

    return str(DB_PATH)


# ======================================================
# 4. STORE TRANSACTION AND PREDICTION
# ======================================================

def save_transaction_prediction(
    features,
    fraud_probability,
    threshold,
    model_name,
    actual_class=None
):

    # Identify missing transaction features
    missing_features = [
        name for name in FEATURE_NAMES
        if name not in features
    ]

    # Raise an error if any feature is missing
    if missing_features:

        raise ValueError(
            f"Missing features: {missing_features}"
        )

    # Convert all required features into Python floats
    clean_features = {
        name: float(features[name])
        for name in FEATURE_NAMES
    }

    # Check for NaN and infinite values
    if not all(
        math.isfinite(value)
        for value in clean_features.values()
    ):

        raise ValueError(
            "All transaction features must be finite."
        )

    # Validate transaction amount
    if clean_features["Amount"] < 0:

        raise ValueError(
            "Transaction amount cannot be negative."
        )

    # Convert prediction inputs into Python floats
    fraud_probability = float(fraud_probability)
    threshold = float(threshold)

    # Validate probability and threshold
    if not 0 <= fraud_probability <= 1:

        raise ValueError(
            "Fraud probability must be between 0 and 1."
        )

    if not 0 <= threshold <= 1:

        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    # Validate the actual class when available
    if actual_class is not None:

        if actual_class not in (0, 1):

            raise ValueError(
                "Actual class must be 0, 1 or None."
            )

        actual_class = int(actual_class)

    # Generate a unique transaction ID
    transaction_id = str(uuid4())

    # Calculate final classification
    predicted_class = int(
        fraud_probability >= threshold
    )

    # Convert transaction features into JSON text
    features_json = json.dumps(
        clean_features,
        allow_nan=False
    )

    # Open a database connection
    with get_connection() as conn:

        # Insert original transaction information
        conn.execute("""
            INSERT INTO transactions (
                transaction_id,
                transaction_time,
                amount,
                features_json,
                actual_class
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            transaction_id,
            clean_features["Time"],
            clean_features["Amount"],
            features_json,
            actual_class
        ))

        # Insert machine learning prediction
        cursor = conn.execute("""
            INSERT INTO predictions (
                transaction_id,
                fraud_probability,
                predicted_class,
                threshold,
                model_name
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            transaction_id,
            fraud_probability,
            predicted_class,
            threshold,
            model_name
        ))

        # Retrieve the generated prediction ID
        prediction_id = cursor.lastrowid

        # Create investigation if fraud is predicted
        if predicted_class == 1:

            conn.execute("""
                INSERT INTO investigations (
                    prediction_id,
                    status
                )
                VALUES (?, ?)
            """, (
                prediction_id,
                "Pending"
            ))

    # Return information for the backend
    return {

        "transaction_id": transaction_id,

        "prediction_id": prediction_id,

        "fraud_probability": fraud_probability,

        "predicted_class": predicted_class,

        "threshold": threshold,

        "prediction": (
            "Fraud" if predicted_class == 1
            else "Normal"
        ),

        "investigation_status": (
            "Pending" if predicted_class == 1
            else None
        )
    }


# ======================================================
# 5. RETRIEVE TRANSACTION HISTORY
# ======================================================

def get_transactions(
    limit=100,
    offset=0,
    predicted_class=None
):

    # Restrict the number of returned records
    limit = max(1, min(int(limit), 1000))
    offset = max(0, int(offset))

    # Select transaction and prediction information
    query = """
        SELECT
            t.transaction_id,
            p.prediction_id,
            t.transaction_time,
            t.amount,
            t.actual_class,
            p.fraud_probability,
            p.predicted_class,
            p.threshold,
            p.model_name,
            i.status AS investigation_status,
            t.created_at,
            p.predicted_at

        FROM transactions AS t

        INNER JOIN predictions AS p
            ON t.transaction_id = p.transaction_id

        LEFT JOIN investigations AS i
            ON p.prediction_id = i.prediction_id

        WHERE 1 = 1
    """

    # Create a list of query parameters
    params = []

    # Apply optional classification filter
    if predicted_class is not None:

        if predicted_class not in (0, 1):

            raise ValueError(
                "predicted_class must be 0 or 1."
            )

        query += " AND p.predicted_class = ?"

        params.append(int(predicted_class))

    # Sort newest predictions first
    query += """
        ORDER BY p.prediction_id DESC
        LIMIT ? OFFSET ?
    """

    # Add pagination parameters
    params.extend([limit, offset])

    # Execute the query
    with get_connection() as conn:

        rows = conn.execute(
            query,
            params
        ).fetchall()

    # Convert SQLite rows into Python dictionaries
    return [dict(row) for row in rows]


# ======================================================
# 6. RETRIEVE FRAUD ALERTS
# ======================================================

def get_fraud_alerts(limit=100):

    # Restrict the maximum number of returned records
    limit = max(1, min(int(limit), 1000))

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT
                t.transaction_id,
                p.prediction_id,
                t.amount,
                t.actual_class,
                p.fraud_probability,
                p.threshold,
                p.model_name,
                i.status,
                i.notes,
                p.predicted_at

            FROM predictions AS p

            INNER JOIN transactions AS t
                ON p.transaction_id = t.transaction_id

            INNER JOIN investigations AS i
                ON p.prediction_id = i.prediction_id

            WHERE p.predicted_class = 1

            ORDER BY p.fraud_probability DESC,
                     p.prediction_id DESC

            LIMIT ?
        """, (limit,)).fetchall()

    return [dict(row) for row in rows]


# ======================================================
# 7. UPDATE INVESTIGATION STATUS
# ======================================================

def update_investigation(
    prediction_id,
    status,
    notes=""
):

    # Define permitted investigation statuses
    valid_statuses = {

        "Pending",
        "Under Review",
        "Confirmed Fraud",
        "False Alarm"
    }

    # Validate investigation status
    if status not in valid_statuses:

        raise ValueError(
            "Invalid investigation status."
        )

    with get_connection() as conn:

        # Update investigation information
        cursor = conn.execute("""
            UPDATE investigations

            SET status = ?,
                notes = ?,
                updated_at = CURRENT_TIMESTAMP

            WHERE prediction_id = ?
        """, (
            status,
            notes,
            int(prediction_id)
        ))

        # Check whether a matching investigation exists
        if cursor.rowcount == 0:

            raise ValueError(
                "Investigation not found."
            )

    return {

        "prediction_id": int(prediction_id),

        "status": status,

        "notes": notes
    }


# ======================================================
# 8. DASHBOARD SUMMARY
# ======================================================

def get_dashboard_summary():

    with get_connection() as conn:

        # Select the latest prediction for each transaction
        # to prevent counting a transaction multiple times
        row = conn.execute("""
            WITH latest_predictions AS (

                SELECT
                    transaction_id,
                    MAX(prediction_id) AS prediction_id

                FROM predictions

                GROUP BY transaction_id
            )

            SELECT

                COUNT(*) AS total_transactions,

                COALESCE(
                    SUM(
                        CASE WHEN p.predicted_class = 1
                        THEN 1 ELSE 0 END
                    ), 0
                ) AS fraud_alerts,

                COALESCE(
                    SUM(
                        CASE WHEN p.predicted_class = 0
                        THEN 1 ELSE 0 END
                    ), 0
                ) AS normal_transactions,

                COALESCE(
                    SUM(t.amount), 0
                ) AS total_amount,

                COALESCE(
                    SUM(
                        CASE WHEN p.predicted_class = 1
                        THEN t.amount ELSE 0 END
                    ), 0
                ) AS flagged_amount,

                COALESCE(
                    AVG(p.fraud_probability), 0
                ) AS average_fraud_probability

            FROM latest_predictions AS lp

            INNER JOIN predictions AS p
                ON lp.prediction_id = p.prediction_id

            INNER JOIN transactions AS t
                ON p.transaction_id = t.transaction_id
        """).fetchone()

        # Count transactions awaiting investigation
        pending = conn.execute("""
            SELECT COUNT(*) AS total

            FROM investigations

            WHERE status IN (
                'Pending',
                'Under Review'
            )
        """).fetchone()["total"]

    # Convert summary into a Python dictionary
    summary = dict(row)

    # Add pending investigations
    summary["pending_investigations"] = pending

    # Calculate fraud alert rate
    total = summary["total_transactions"]

    summary["fraud_alert_rate"] = (

        summary["fraud_alerts"] / total * 100

        if total > 0

        else 0.0
    )

    return summary


# ======================================================
# 9. DAILY FRAUD ANALYTICS
# ======================================================

def get_daily_statistics():

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT

                DATE(predicted_at) AS date,

                COUNT(*) AS total_predictions,

                SUM(
                    CASE WHEN predicted_class = 1
                    THEN 1 ELSE 0 END
                ) AS fraud_alerts,

                SUM(
                    CASE WHEN predicted_class = 0
                    THEN 1 ELSE 0 END
                ) AS normal_predictions

            FROM predictions

            GROUP BY DATE(predicted_at)

            ORDER BY date
        """).fetchall()

    return [dict(row) for row in rows]


# ======================================================
# 10. INVESTIGATION STATISTICS
# ======================================================

def get_investigation_statistics():

    with get_connection() as conn:

        rows = conn.execute("""
            SELECT

                status,

                COUNT(*) AS total_cases

            FROM investigations

            GROUP BY status

            ORDER BY total_cases DESC
        """).fetchall()

    return [dict(row) for row in rows]


# ======================================================
# 11. CONFUSION MATRIX FROM STORED LABELLED DATA
# ======================================================

def get_model_statistics():

    with get_connection() as conn:

        row = conn.execute("""
            SELECT

                COUNT(*) AS labelled_transactions,

                COALESCE(SUM(
                    CASE
                        WHEN t.actual_class = 0
                        AND p.predicted_class = 0
                        THEN 1 ELSE 0
                    END
                ), 0) AS TN,

                COALESCE(SUM(
                    CASE
                        WHEN t.actual_class = 0
                        AND p.predicted_class = 1
                        THEN 1 ELSE 0
                    END
                ), 0) AS FP,

                COALESCE(SUM(
                    CASE
                        WHEN t.actual_class = 1
                        AND p.predicted_class = 0
                        THEN 1 ELSE 0
                    END
                ), 0) AS FN,

                COALESCE(SUM(
                    CASE
                        WHEN t.actual_class = 1
                        AND p.predicted_class = 1
                        THEN 1 ELSE 0
                    END
                ), 0) AS TP

            FROM transactions AS t

            INNER JOIN predictions AS p
                ON t.transaction_id = p.transaction_id

            WHERE t.actual_class IS NOT NULL
        """).fetchone()

    # Convert result into a dictionary
    metrics = dict(row)

    # Extract confusion matrix values
    tp = metrics["TP"]
    tn = metrics["TN"]
    fp = metrics["FP"]
    fn = metrics["FN"]

    total = tp + tn + fp + fn

    # Calculate model performance metrics
    metrics["accuracy"] = (
        (tp + tn) / total
        if total else 0.0
    )

    metrics["precision"] = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    metrics["recall"] = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    metrics["f1_score"] = (
        2 * tp / (2 * tp + fp + fn)
        if 2 * tp + fp + fn else 0.0
    )

    return metrics


# ======================================================
# 12. DIRECT EXECUTION
# ======================================================

if __name__ == "__main__":

    # Initialize database when running this file directly
    database_path = initialize_database()

    print("Database initialized successfully!")

    print("Database path:", database_path)
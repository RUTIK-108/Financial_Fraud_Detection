# Import Streamlit
import streamlit as st

# Import requests for backend communication
import requests

# Configure page layout
st.set_page_config(
    page_title="FraudGuard AI",
    layout="wide"
)

# Display test heading
st.title("🛡️ FraudGuard AI")

# Confirm that Streamlit is rendering
st.success("Streamlit is working successfully!")

# Test sidebar
st.sidebar.title("Navigation")

st.sidebar.radio(
    "Select Page",
    ["Overview", "Prediction", "Analytics"]
)

# Check FastAPI backend
try:

    response = requests.get(
        "http://127.0.0.1:8000/health",
        timeout=5
    )

    response.raise_for_status()

    st.success("FastAPI connected successfully!")

    st.json(response.json())

    # Retrieve dashboard statistics
    response = requests.get(
        "http://127.0.0.1:8000/dashboard",
        timeout=10
    )

    response.raise_for_status()

    summary = response.json()

    # Display dashboard metrics
    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Total Transactions",
        summary["total_transactions"]
    )

    c2.metric(
        "Fraud Alerts",
        summary["fraud_alerts"]
    )

    c3.metric(
        "Normal Transactions",
        summary["normal_transactions"]
    )

except Exception as error:

    st.exception(error)
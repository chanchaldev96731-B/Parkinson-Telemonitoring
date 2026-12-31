import streamlit as st
import pandas as pd
import joblib

from pathlib import Path

# Application Configuration
st.set_page_config(
    page_title="Parkinson's Prediction",
    page_icon="🧠",
    layout="wide"
)

st.title("Parkinson's Motor UPDRS Prediction")
st.write("Linear Regression Machine Learning Application")

# Load Model
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "artifacts" / "parkinsons_linear_model.joblib"
)

if not MODEL_PATH.exists():
    st.error("Model file not found. Train and save the model first.")
    st.stop()

package = joblib.load(MODEL_PATH)

model = package["model"]
feature_columns = package["feature_columns"]

st.success("Model Loaded Successfully!")

# Patient Input
st.subheader("Enter Patient Information")

input_data = {}

with st.form("prediction_form"):

    for feature in feature_columns:
        input_data[feature] = st.number_input(
            feature,
            value=0.0,
            format="%.5f"
        )

    submitted = st.form_submit_button("Predict Motor UPDRS")

# Prediction
if submitted:

    patient_df = pd.DataFrame(
        [input_data],
        columns=feature_columns
    )

    prediction = model.predict(patient_df)[0]

    st.subheader("Prediction Result")

    st.metric(
        "Predicted Motor UPDRS",
        f"{prediction:.2f}"
    )

    st.info(
        "Educational machine learning output only. "
        "Not a clinical diagnosis."
    )


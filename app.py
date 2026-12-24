"""Streamlit interface for the trained house-price pipeline."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "house_price_model.joblib"

st.set_page_config(page_title="House Price Prediction", page_icon="🏠")
st.title("House Price Prediction")
st.write("Enter housing-area details to estimate the median house value.")

if not MODEL_PATH.exists():
    st.warning("The trained model was not found. Run `python train_model.py` first.")
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()
feature_names = list(model.feature_names_in_)
defaults = {
    "longitude": -122.23,
    "latitude": 37.88,
    "housing_median_age": 30,
    "total_rooms": 1000,
    "total_bedrooms": 200,
    "population": 500,
    "households": 200,
    "median_income": 3.0,
    "ocean_proximity": "<1H OCEAN",
}

values = {}
for feature in feature_names:
    if feature == "ocean_proximity":
        values[feature] = st.selectbox(
            "Ocean proximity", ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]
        )
    elif feature in defaults:
        default = defaults[feature]
        if isinstance(default, float):
            values[feature] = st.number_input(feature.replace("_", " ").title(), value=default)
        else:
            values[feature] = st.number_input(
                feature.replace("_", " ").title(), min_value=0, value=int(default)
            )
    else:
        st.error(f"The model expects an unsupported input feature: {feature}")
        st.stop()

if st.button("Predict price", type="primary"):
    input_frame = pd.DataFrame([values], columns=feature_names)
    prediction = float(model.predict(input_frame)[0])
    st.success(f"Estimated median house value: ${prediction:,.2f}")
    st.caption("This is a model estimate, not a property valuation or financial appraisal.")

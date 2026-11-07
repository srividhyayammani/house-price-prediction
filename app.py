import pandas as pd
import numpy as np
import streamlit as st
import joblib


model = joblib.load("house_price_model.pkl")

st.title ("House price prediction")
st.write("ఇంటి వివరాలు ఇవ్వండి, అంచనా ధర చూడండి.")

longitude = st.number_input("Longitude", value=-122.23)
latitude = st.number_input("Latitude", value=37.88)
housing_median_age = st.number_input("Housing Median Age", min_value=1, value=30)
total_rooms = st.number_input("Total Rooms", min_value=1, value=1000)
total_bedrooms = st.number_input("Total Bedrooms", min_value=1, value=200)
population = st.number_input("Population", min_value=1, value=500)
households = st.number_input("Households", min_value=1, value=200)
median_income = st.number_input("Median Income", min_value=0.1, value=3.0)
ocean_proximity = st.selectbox(
    "Ocean Proximity",
    ["<1H OCEAN", "INLAND", "ISLAND", "NEAR BAY", "NEAR OCEAN"]
)

if st.button("Predict Price"):
    rooms_per_aera = total_rooms / total_bedrooms
    age_bathrooms = housing_median_age * total_bedrooms

    input_data = pd.DataFrame([{
        "longitude": longitude,
        "latitude": latitude,
        "housing_median_age": housing_median_age,
        "total_rooms": total_rooms,
        "total_bedrooms": total_bedrooms,
        "population": population,
        "households": households,
        "median_income": median_income,
        "rooms_per_aera": rooms_per_aera,
        "age_bathrooms": age_bathrooms,
        "ocean_proximity": ocean_proximity
    }])

    input_data = pd.get_dummies(
        input_data,
        columns=["ocean_proximity"],
        drop_first=True
    )

    input_data = input_data.reindex(
        columns=model.feature_names_in_,
        fill_value=0
    )

    prediction = model.predict(input_data)

    st.success(f"Predicted House Price: ${prediction[0]:,.2f}")
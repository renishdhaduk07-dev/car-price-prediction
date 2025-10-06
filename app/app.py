import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime

# ----------------------------
# Load trained pipeline safely
# ----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_path = os.path.join(BASE_DIR, "models", "car_price_pipeline.pkl")

try:
    model = joblib.load(model_path)
except FileNotFoundError:
    st.error(f"Model file not found at {model_path}")
    st.stop()

current_year = datetime.now().year

st.title("🚗 Car Price Prediction App")
st.write("Enter car details to predict the selling price:")

kms_driven = st.number_input("Kilometers Driven", min_value=0, max_value=1000000, value=30000, step=1000)
owner = st.selectbox("Number of previous owners", options=[0,1,2,3], index=0)

years = list(range(1980, current_year + 1))
year = st.selectbox("Year of Purchase", options=years, index=len(years)-6)
fuel = st.selectbox("Fuel Type", ["Petrol", "Diesel", "CNG"])
seller = st.selectbox("Seller Type", ["Dealer", "Individual"])
trans = st.selectbox("Transmission", ["Manual", "Automatic"])

if st.button("Predict Price"):
    car_age = current_year - year
    sample = pd.DataFrame([{
        'Kms_Driven': kms_driven,
        'kms_log': np.log1p(kms_driven),
        'Owner': owner,
        'car_age': car_age,
        'Fuel_Type': fuel,
        'Seller_Type': seller,
        'Transmission': trans
    }])
    prediction = model.predict(sample)[0]
    st.success(f"Estimated Selling Price: ₹ {round(prediction, 2)} lakhs")

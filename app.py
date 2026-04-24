import streamlit as st
import pickle
import numpy as np
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="✈️",
    layout="centered"
)

# Load model
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

model = load_model()

# App Header
st.title("✈️ Customer Churn Predictor")
st.markdown("**Predict whether a travel customer will churn using Random Forest.**")
st.divider()

# Input form
st.subheader(" Enter Customer Details")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 18, 65, 30)
    frequent_flyer = st.selectbox("Frequent Flyer", ["No", "Yes"])
    annual_income = st.selectbox("Annual Income Class", ["Low Income", "Middle Income", "High Income"])

with col2:
    services_opted = st.slider("Services Opted", 1, 6, 3)
    account_synced = st.selectbox("Account Synced to Social Media", ["No", "Yes"])
    booked_hotel = st.selectbox("Booked Hotel", ["No", "Yes"])

# Encode inputs
frequent_flyer_enc = 1 if frequent_flyer == "Yes" else 0
income_map = {"Low Income": 0, "Middle Income": 2, "High Income": 1}
annual_income_enc = income_map[annual_income]
account_synced_enc = 1 if account_synced == "Yes" else 0
booked_hotel_enc = 1 if booked_hotel == "Yes" else 0

input_data = np.array([[age, frequent_flyer_enc, annual_income_enc,
                         services_opted, account_synced_enc, booked_hotel_enc]])

st.divider()

if st.button(" Predict Churn", type="primary", use_container_width=True):
    prediction = model.predict(input_data)[0]
    proba = model.predict_proba(input_data)[0]

    st.subheader(" Prediction Result")
    if prediction == 1:
        st.error(f" **Customer is likely to CHURN** (Confidence: {proba[1]*100:.1f}%)")
        st.markdown(" **Recommendation:** Offer personalized discounts or loyalty rewards.")
    else:
        st.success(f" **Customer is NOT likely to churn** (Confidence: {proba[0]*100:.1f}%)")
        st.markdown(" **Recommendation:** Continue current engagement strategy.")

    st.metric("Churn Probability", f"{proba[1]*100:.1f}%")
import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("best_dt.pkl")
le = joblib.load("label_encoder.pkl")

# Page configuration
st.set_page_config(
    page_title="Crop Recommendation System",
    page_icon="🌾",
    layout="centered"
)

# Title & description
st.markdown(
    "<h1 style='text-align: center;'>🌾 Crop Recommendation System</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<p style='text-align: center;'>Predict the best crop based on soil and weather conditions</p>",
    unsafe_allow_html=True
)

st.divider()

# -------- Input Section --------
st.subheader("🧪 Enter Soil & Weather Details")

col1, col2, col3 = st.columns(3)

with col1:
    N = st.number_input("Nitrogen (N)", min_value=0, max_value=140, value=90)
    P = st.number_input("Phosphorus (P)", min_value=0, max_value=140, value=40)

with col2:
    K = st.number_input("Potassium (K)", min_value=0, max_value=200, value=40)
    ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=6.5)

with col3:
    temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=25.0)
    humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=80.0)

rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=200.0)

st.divider()

# -------- Prediction --------
if st.button("🌱 Recommend Crop", use_container_width=True):

    # IMPORTANT: Feature names & order must match training
    input_df = pd.DataFrame([{
        "N": N,
        "P": P,
        "K": K,
        "temperature": temperature,
        "humidity": humidity,
        "ph": ph,
        "rainfall": rainfall
    }])

    prediction = model.predict(input_df)
    crop_name = le.inverse_transform(prediction)[0]

    st.success(f"✅ Recommended Crop: **{crop_name.capitalize()}**")



st.divider()

# Footer
st.markdown(
    "<p style='text-align: center; font-size: 12px;'>ML Project | Crop Recommendation 🌱</p>",
    unsafe_allow_html=True
)

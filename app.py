import joblib
import pandas as pd
import streamlit as st

st.title("Weather Condition Prediction System")
st.write("Will it rain tomorrow? Enter today's weather measurements.")

bundle = joblib.load("rain_model.joblib")
model, features = bundle["model"], bundle["features"]

col1, col2 = st.columns(2)
with col1:
    min_temp = st.slider("Min temperature (°C)", -10.0, 35.0, 12.0)
    max_temp = st.slider("Max temperature (°C)", -5.0, 50.0, 23.0)
    rainfall = st.slider("Rainfall today (mm)", 0.0, 120.0, 0.0)
    hum9 = st.slider("Humidity 9am (%)", 0, 100, 70)
    hum3 = st.slider("Humidity 3pm (%)", 0, 100, 50)
with col2:
    gust = st.slider("Wind gust speed (km/h)", 0, 130, 40)
    w9 = st.slider("Wind speed 9am (km/h)", 0, 90, 14)
    w3 = st.slider("Wind speed 3pm (km/h)", 0, 90, 19)
    p9 = st.slider("Pressure 9am (hPa)", 980.0, 1042.0, 1017.0)
    p3 = st.slider("Pressure 3pm (hPa)", 977.0, 1040.0, 1015.0)

if st.button("Predict"):
    x = pd.DataFrame([[min_temp, max_temp, rainfall, hum9, hum3, gust, w9, w3, p9, p3]], columns=features)
    prob = model.predict_proba(x)[0, 1]
    if model.predict(x)[0] == 1:
        st.error(f"Rain expected tomorrow (chance of rain: {prob:.0%})")
    else:
        st.success(f"No rain expected tomorrow (chance of rain: {prob:.0%})")

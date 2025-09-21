import os
import numpy as np
import pandas as pd
import streamlit as st
import joblib

@st.cache_resource(show_spinner=False)
def load_model():
    path = os.path.join("models", "rain_pipeline.joblib")
    bundle = joblib.load(path)
    return bundle["model"], bundle.get("feature_order", None)

model, feature_order = load_model()

st.title("Rain Prediction (Australia)")
st.write("Predict whether it will rain tomorrow based on today’s weather readings.")

# The model was trained on a compact set of features.
# Keep these names exactly as in training:
FEATURES = [
    "MinTemp", "MaxTemp", "Rainfall", "WindGustSpeed",
    "Humidity3pm", "Pressure9am", "Pressure3pm", "Temp3pm",
    "RainToday", "WindGustDir", "WindDir3pm"
]

# Categorical choices used in the dataset (compass points)
COMPASS = [
    "N","NNE","NE","ENE","E","ESE","SE","SSE","S","SSW","SW","WSW","W","WNW","NW","NNW"
]

with st.form("single_input"):
    st.subheader("Enter today’s weather")
    col1, col2, col3 = st.columns(3)

    MinTemp = col1.number_input("MinTemp (°C)", value=12.0, step=0.1)
    MaxTemp = col2.number_input("MaxTemp (°C)", value=22.0, step=0.1)
    Rainfall = col3.number_input("Rainfall (mm)", value=0.0, step=0.1)

    WindGustSpeed = col1.number_input("WindGustSpeed (km/h)", value=35.0, step=1.0)
    Humidity3pm = col2.number_input("Humidity3pm (%)", value=45.0, step=1.0)
    Pressure9am = col3.number_input("Pressure9am (hPa)", value=1015.0, step=0.1)

    Pressure3pm = col1.number_input("Pressure3pm (hPa)", value=1012.0, step=0.1)
    Temp3pm = col2.number_input("Temp3pm (°C)", value=21.0, step=0.1)

    RainToday = col3.selectbox("RainToday", ["No", "Yes"])
    WindGustDir = col1.selectbox("WindGustDir", COMPASS)
    WindDir3pm = col2.selectbox("WindDir3pm", COMPASS)

    submitted = st.form_submit_button("Predict")

if submitted:
    # Build a one-row DataFrame with exact training feature names
    row = pd.DataFrame([[
        MinTemp, MaxTemp, Rainfall, WindGustSpeed,
        Humidity3pm, Pressure9am, Pressure3pm, Temp3pm,
        RainToday, WindGustDir, WindDir3pm
    ]], columns=FEATURES)

    pred = model.predict(row)[0]
    proba = float(model.predict_proba(row)[0, 1])

    st.write("Prediction:", "Yes (Rain Tomorrow)" if pred == 1 else "No (Rain Tomorrow)")
    st.write(f"Probability of rain tomorrow: {proba:.3f}")

st.divider()
st.subheader("Batch prediction (optional)")
st.write("Upload a CSV containing columns exactly named as follows:")
st.code(", ".join(FEATURES))

uploaded = st.file_uploader("Upload CSV for batch predictions", type=["csv"])
if uploaded:
    try:
        df_in = pd.read_csv(uploaded)
        # Keep only known features; missing ones will be handled by the pipeline imputers
        present = [c for c in FEATURES if c in df_in.columns]
        missing = [c for c in FEATURES if c not in df_in.columns]
        if missing:
            st.warning(f"Missing columns will be imputed: {missing}")

        # Reorder/add missing columns so DataFrame matches expected feature set
        for m in missing:
            df_in[m] = np.nan
        df_in = df_in[FEATURES]

        preds = model.predict(df_in)
        probas = model.predict_proba(df_in)[:, 1]
        out = df_in.copy()
        out["RainTomorrow_Pred"] = preds
        out["RainTomorrow_Prob"] = probas
        st.write(out.head(20))
        st.download_button("Download predictions as CSV", out.to_csv(index=False), file_name="rain_predictions.csv")
    except Exception as e:
        st.error(f"Error processing file: {e}")

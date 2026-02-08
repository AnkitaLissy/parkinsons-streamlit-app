import streamlit as st
import numpy as np
import joblib

# Load model and scaler
model = joblib.load('parkinsons_model.pkl')
scaler = joblib.load('scaler.pkl')

# App UI
st.title("🧠 Parkinson's Disease Detection App")
st.write("Enter the patient's voice features to predict Parkinson’s presence.")

# Feature input
features = []
feature_names = [
    "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)",
    "MDVP:Jitter(%)", "MDVP:Jitter(Abs)", "MDVP:RAP", "MDVP:PPQ", "Jitter:DDP",
    "MDVP:Shimmer", "MDVP:Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", "MDVP:APQ",
    "Shimmer:DDA", "NHR", "HNR", "RPDE", "DFA", "spread1", "spread2", "D2", "PPE"
]

for name in feature_names:
    val = st.number_input(name, format="%.6f")
    features.append(val)

# Prediction
if st.button("Predict"):
    input_array = np.array(features).reshape(1, -1)
    input_scaled = scaler.transform(input_array)
    result = model.predict(input_scaled)[0]

    if result == 1:
        st.error("❗ The person is likely to have Parkinson’s disease.")
    else:
        st.success("✅ The person is unlikely to have Parkinson’s disease.")

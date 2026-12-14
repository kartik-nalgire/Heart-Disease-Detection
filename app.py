
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Heart Disease Detection",
    page_icon="❤️",
    layout="wide"
)

st.title("❤️ Heart Disease Detection System")
st.write("Enter patient details for ML-based prediction.")

# Load trained model
model = joblib.load("heart_model.pkl")
columns = joblib.load("model_columns.pkl")

st.subheader("Patient Information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", 1, 120, 25)
    sex = st.selectbox("Sex", [1, 0],format_func=lambda x: "Male (1)" if x==1 else "Female (0)")
    cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3])
    trestbps = st.number_input("Resting Blood Pressure", 0, 250, 120)
    chol = st.number_input("Cholesterol", 0, 600, 200)
    fbs = st.selectbox("Fasting Blood Sugar", [0, 1])
    restecg = st.selectbox("Resting ECG", [0, 1, 2])

with col2:
    thalach = st.number_input("Maximum Heart Rate", 0, 250, 150)
    exang = st.selectbox("Exercise Induced Angina", [0, 1])
    oldpeak = st.number_input("Oldpeak", 0.0, 10.0, 1.0)
    slope = st.selectbox("Slope", [0, 1, 2])
    ca = st.selectbox("Major Vessels (CA)", [0, 1, 2, 3])
    thal = st.selectbox("Thal", [3, 6, 7])

if st.button("Predict"):
    patient = pd.DataFrame(
        [[age, sex, cp, trestbps, chol, fbs,
          restecg, thalach, exang, oldpeak,
          slope, ca, thal]],
        columns=[
            "age", "sex", "cp", "trestbps", "chol",
            "fbs", "restecg", "thalach", "exang",
            "oldpeak", "slope", "ca", "thal"
        ]
    )

    patient = patient[columns]

    prediction = model.predict(patient)[0]

    if prediction == 1:
        st.warning("Model indicates a possible heart disease.")
    else:
        st.success("Model indicates no heart disease.")

    st.caption("Educational prediction only. Not a medical diagnosis.")


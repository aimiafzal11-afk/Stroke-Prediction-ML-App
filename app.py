import streamlit as st
import pandas as pd
import joblib


model = joblib.load("model.pkl")


st.title("Stroke Prediction")

st.write("Enter patient information below.")


age = st.number_input(
    "Age",
    min_value=0,
    max_value=120,
    value=50,
    step=1
)

gender = st.selectbox(
    "Gender",
    ["Male", "Female", "Other"]
)

hypertension = st.selectbox(
    "Hypertension",
    [0, 1]
)

heart_disease = st.selectbox(
    "Heart Disease",
    [0, 1]
)

ever_married = st.selectbox(
    "Ever Married",
    ["Yes", "No"]
)

work_type = st.selectbox(
    "Work Type",
    [
        "Private",
        "Self-employed",
        "Govt_job",
        "children",
        "Never_worked"
    ]
)

residence_type = st.selectbox(
    "Residence Type",
    ["Urban", "Rural"]
)

avg_glucose_level = st.number_input(
    "Average Glucose Level",
    min_value=0.0,
    value=100.0,
    step=0.1
)

bmi = st.number_input(
    "BMI",
    min_value=0.0,
    value=25.0,
    step=0.1
)

smoking_status = st.selectbox(
    "Smoking Status",
    [
        "formerly smoked",
        "never smoked",
        "smokes",
        "Unknown"
    ]
)


if st.button("Predict"):

    input_data = pd.DataFrame({
        "age": [age],
        "gender": [gender],
        "hypertension": [hypertension],
        "heart_disease": [heart_disease],
        "ever_married": [ever_married],
        "work_type": [work_type],
        "Residence_type": [residence_type],
        "avg_glucose_level": [avg_glucose_level],
        "bmi": [bmi],
        "smoking_status": [smoking_status]
    })

    prediction = model.predict(input_data)

    probability = model.predict_proba(input_data)

    if prediction[0] == 1:
        st.error("Prediction: Stroke")
    else:
        st.success("Prediction: No Stroke")
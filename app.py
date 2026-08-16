import streamlit as st
import joblib
import pandas as pd

data = joblib.load("model.pkl")

model = data["model"]
scaler = data["scaler"]
features = data["features"]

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
    ["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
)

Residence_type = st.selectbox(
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
    ["formerly smoked", "never smoked", "smokes", "Unknown"]
)

if st.button("Predict"):

    input_data = pd.DataFrame({
        "age": [age],
        "hypertension": [hypertension],
        "heart_disease": [heart_disease],
        "avg_glucose_level": [avg_glucose_level],
        "bmi": [bmi],
        "gender_Male": [1 if gender == "Male" else 0],
        "gender_Other": [1 if gender == "Other" else 0],
        "ever_married_Yes": [1 if ever_married == "Yes" else 0],
        "work_type_Never_worked": [1 if work_type == "Never_worked" else 0],
        "work_type_Private": [1 if work_type == "Private" else 0],
        "work_type_Self-employed": [1 if work_type == "Self-employed" else 0],
        "work_type_children": [1 if work_type == "children" else 0],
        "Residence_type_Urban": [1 if Residence_type == "Urban" else 0],
        "smoking_status_formerly smoked": [
            1 if smoking_status == "formerly smoked" else 0
        ],
        "smoking_status_never smoked": [
            1 if smoking_status == "never smoked" else 0
        ],
        "smoking_status_smokes": [
            1 if smoking_status == "smokes" else 0
        ]
    })

    input_data = input_data.reindex(columns=features, fill_value=0)

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.error("Prediction: Stroke")
    else:
        st.success("Prediction: No Stroke")
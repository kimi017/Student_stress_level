
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Student Stress Level Prediction",
    page_icon="🧠",
    layout="centered"
)

model = joblib.load("stress_level_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")

st.title("Student Stress Level Prediction")
st.write(
    "This application predicts student stress level based on psychological, academic, "
    "environmental, and social factors."
)

st.subheader("Student Information")

inputs = {}

feature_help = {
    "anxiety_level": "Enter the anxiety level score.",
    "self_esteem": "Enter the self-esteem score.",
    "mental_health_history": "Enter 0 for No and 1 for Yes.",
    "depression": "Enter the depression score.",
    "headache": "Enter the headache frequency score.",
    "blood_pressure": "Enter the blood pressure category score.",
    "sleep_quality": "Enter the sleep quality score.",
    "breathing_problem": "Enter the breathing problem score.",
    "noise_level": "Enter the surrounding noise level score.",
    "living_conditions": "Enter the living condition score.",
    "safety": "Enter the safety score.",
    "basic_needs": "Enter the basic needs score.",
    "academic_performance": "Enter the academic performance score.",
    "study_load": "Enter the study load score.",
    "teacher_student_relationship": "Enter the teacher-student relationship score.",
    "future_career_concerns": "Enter the future career concern score.",
    "social_support": "Enter the social support score.",
    "peer_pressure": "Enter the peer pressure score.",
    "extracurricular_activities": "Enter the extracurricular activities score.",
    "bullying": "Enter the bullying score."
}

for feature in feature_columns:
    inputs[feature] = st.number_input(
        label=feature.replace("_", " ").title(),
        min_value=0.0,
        max_value=30.0,
        value=1.0,
        step=1.0,
        help=feature_help.get(feature, "")
    )

input_df = pd.DataFrame([inputs])

if st.button("Predict Stress Level"):
    prediction = model.predict(input_df)[0]

    label_map = {
        0: "Low Stress",
        1: "Moderate Stress",
        2: "High Stress"
    }

    st.subheader("Prediction Result")
    st.success(f"Predicted Stress Level: {label_map.get(prediction, prediction)}")

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_df)[0]
        probability_df = pd.DataFrame({
            "Stress Level": [label_map.get(i, i) for i in model.classes_],
            "Probability": probabilities
        })
        st.write("Prediction Probability")
        st.dataframe(probability_df, use_container_width=True)

st.caption("This prediction is intended for academic machine learning demonstration only.")

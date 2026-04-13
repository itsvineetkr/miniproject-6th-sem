import streamlit as st
from tensorflow.keras.models import load_model
import joblib
import pandas as pd

# Load models and preprocessors
model_sd = load_model("model_sd.keras")
model_qa = load_model("model_qa.keras")
model_sl = load_model("model_sl.keras")

transformer = joblib.load("transformer.pkl")
le = joblib.load("label_encoder.pkl")
scaler = joblib.load("scaler.pkl")


def predict(gender, age, occupation, sleep_duration, physical_activity_level, bmi_category, systolic, diastolic,
            heart_rate, daily_steps):

    columns = ['Gender', 'Age', 'Occupation', 'Sleep Duration',
               'Physical Activity Level', 'BMI Category', 'Heart Rate', 'Daily Steps',
               'Blood Pressure Systolic', 'Blood Pressure Diastolic']

    data = [[
        gender,
        age,
        occupation,
        sleep_duration,
        physical_activity_level,
        bmi_category,
        heart_rate,
        daily_steps,
        systolic,
        diastolic
    ]]

    X = pd.DataFrame(data, columns=columns)

    data = transformer.transform(X)
    feature_names = transformer.get_feature_names_out()

    X = pd.DataFrame(data, columns=feature_names)
    X.columns = [col.replace("onehot__", "") for col in X.columns]
    X.columns = [col.replace("remainder__", "") for col in X.columns]

    X = scaler.transform(X)

    y_pred_sd = model_sd.predict(X).argmax(axis=1)
    y_pred_qa = model_qa.predict(X).argmax(axis=1)
    y_pred_sl = model_sl.predict(X).argmax(axis=1)

    labels = le.inverse_transform(y_pred_sd)

    return {
        "Sleep Disorder": labels[0],
        "Quality of Sleep": int(y_pred_qa[0]),
        "Stress Level": int(y_pred_sl[0])
    }


# ---------------- STREAMLIT UI ---------------- #

st.title("Sleep Health Prediction App")

# Options
options_occupation = [
    'Lawyer', 'Manager', 'Salesperson', 'Accountant', 'Doctor',
    'Nurse', 'Engineer', 'Software Engineer', 'Teacher',
    'Sales Representative', 'Scientist'
]

options_gender = ['Male', 'Female']
options_bmi = ['Obese', 'Normal Weight', 'Normal', 'Overweight']


# Inputs
gender = st.selectbox("Gender", options_gender)
age = st.slider("Age", 27, 59, 30)

occupation = st.selectbox("Occupation", options_occupation)

sleep_duration = st.slider("Sleep Duration (hours)", 1, 12, 7)

physical_activity_level = st.slider("Physical Activity Level", 0, 100, 50)

bmi_category = st.selectbox("BMI Category", options_bmi)

systolic = st.slider("Systolic BP", 40, 200, 120)
diastolic = st.slider("Diastolic BP", 40, 200, 80)

heart_rate = st.slider("Heart Rate", 40, 200, 75)

daily_steps = st.number_input("Daily Steps", min_value=0, step=1000)


# Prediction button
if st.button("Predict"):
    result = predict(
        gender, age, occupation, sleep_duration,
        physical_activity_level, bmi_category,
        systolic, diastolic, heart_rate, daily_steps
    )

    st.subheader("Results")
    st.write(f"Sleep Disorder: **{result['Sleep Disorder']}**")
    st.write(f"Quality of Sleep: **{result['Quality of Sleep']}**")
    st.write(f"Stress Level: **{result['Stress Level']}**")
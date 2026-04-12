from tensorflow.keras.models import load_model
import joblib
import pandas as pd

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

    data = [
        [
            gender,
            age,
            occupation,
            sleep_duration,
            physical_activity_level,
            bmi_category, heart_rate,
            daily_steps,
            systolic,
            diastolic
        ]
    ]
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

result = predict("Male", 29, "Software Engineer", 7, 40, "Obese", 140, 90, 80, 3000)
print(result)
import streamlit as st
import pandas as pd
import joblib

# Load saved model and feature columns
model = joblib.load("titanic_model.pkl")
feature_columns = joblib.load("feature_columns.pkl")

st.title("Titanic Survival Prediction")
st.write("Enter passenger details to predict survival.")

# User inputs
pclass = st.selectbox("Passenger Class", [1, 2, 3])
age = st.slider("Age", 1, 80, 25)
sibsp = st.slider("Siblings / Spouses", 0, 8, 0)
parch = st.slider("Parents / Children", 0, 6, 0)
fare = st.slider("Ticket Fare", 0.0, 500.0, 32.0)
sex = st.selectbox("Gender", ["Female", "Male"])
embarked = st.selectbox("Port of Embarkation", ["Cherbourg", "Queenstown", "Southampton"])

# Convert inputs into model features
input_data = {
    "pclass": pclass,
    "age": age,
    "sibsp": sibsp,
    "parch": parch,
    "fare": fare,
    "sex_male": 1 if sex == "Male" else 0,
    "embarked_Q": 1 if embarked == "Queenstown" else 0,
    "embarked_S": 1 if embarked == "Southampton" else 0
}

input_df = pd.DataFrame([input_data])[feature_columns]

if st.button("Predict Survival"):
    prediction = model.predict(input_df)[0]

    if prediction == 1:
        st.success("Prediction: Passenger may have survived!")
    else:
        st.error("Prediction: Passenger may not have survived.")

import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

# Load dataset
df = pd.read_csv("dataset/student_data.csv")

# Features and Target
X = df[["Study Hours", "Attendance", "Previous Score", "Assignment Score"]]
y = df["Final Marks"]

# Train model
model = RandomForestRegressor(random_state=42)
model.fit(X, y)

# Title
st.title("🎓 Student Performance Predictor")

st.write("Enter student details to predict final marks")

# Inputs
study_hours = st.slider("Study Hours", 1, 10, 5)
attendance = st.slider("Attendance", 50, 100, 80)
previous_score = st.slider("Previous Score", 0, 100, 70)
assignment_score = st.slider("Assignment Score", 0, 100, 75)

# Prediction Button
if st.button("Predict Marks"):
    student = pd.DataFrame({
        "Study Hours": [study_hours],
        "Attendance": [attendance],
        "Previous Score": [previous_score],
        "Assignment Score": [assignment_score]
    })

    prediction = model.predict(student)

    st.success(f"Predicted Marks: {prediction[0]:.2f}")
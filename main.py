import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Load dataset
df = pd.read_csv("dataset/student_data.csv")

# Show first 5 rows
print(df.head())

# Dataset Information
print("\nDataset Information:")
print(df.info())

# Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# Duplicate Rows
print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nCorrelation Matrix:")
print(df.corr())

# Histogram
plt.figure(figsize=(8,5))
plt.hist(df["Final Marks"], bins=15)

plt.title("Distribution of Final Marks")
plt.xlabel("Final Marks")
plt.ylabel("Number of Students")

plt.show()

# Scatter Plot
plt.figure(figsize=(8,5))

plt.scatter(df["Study Hours"], df["Final Marks"])

plt.title("Study Hours vs Final Marks")
plt.xlabel("Study Hours")
plt.ylabel("Final Marks")

plt.show()

plt.figure(figsize=(8,5))

plt.scatter(df["Attendance"], df["Final Marks"])

plt.title("Attendance vs Final Marks")
plt.xlabel("Attendance")
plt.ylabel("Final Marks")

plt.show()

plt.figure(figsize=(8,5))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title("Correlation Heatmap")

plt.show()

# Features
X = df[["Study Hours", "Attendance", "Previous Score", "Assignment Score"]]

# Target
y = df["Final Marks"]

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training Data:", len(X_train))
print("Testing Data:", len(X_test))

# Create Model
model = RandomForestRegressor(random_state=42)

# Train Model
model.fit(X_train, y_train)

print("Model Trained Successfully!")

# Predict
predictions = model.predict(X_test)

print("\nFirst 10 Predictions:")
print(predictions[:10])

# Evaluation
mae = mean_absolute_error(y_test, predictions)
mse = mean_squared_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nModel Evaluation")
print("MAE :", mae)
print("MSE :", mse)
print("R² Score :", r2)

plt.figure(figsize=(10,5))

plt.plot(y_test.values, label="Actual")
plt.plot(predictions, label="Predicted")

plt.title("Actual vs Predicted Marks")
plt.xlabel("Students")
plt.ylabel("Marks")

plt.legend()

plt.show()

# Predict New Student Performance

new_student = pd.DataFrame({
    "Study Hours": [7],
    "Attendance": [90],
    "Previous Score": [80],
    "Assignment Score": [85]
})

predicted_marks = model.predict(new_student)

print("\nPredicted Marks for New Student:")
print(predicted_marks[0])
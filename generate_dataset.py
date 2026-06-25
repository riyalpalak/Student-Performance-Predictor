import pandas as pd
import numpy as np

# Same result every time
np.random.seed(42)

# Number of students
rows = 300

study_hours = np.random.randint(1, 10, rows)
attendance = np.random.randint(60, 101, rows)
previous_score = np.random.randint(40, 96, rows)
assignment_score = np.random.randint(50, 101, rows)

# Calculate final marks
final_marks = (
    study_hours * 5
    + attendance * 0.3
    + previous_score * 0.4
    + assignment_score * 0.3
    + np.random.randint(-5, 6, rows)
)

# Create DataFrame
df = pd.DataFrame({
    "Study Hours": study_hours,
    "Attendance": attendance,
    "Previous Score": previous_score,
    "Assignment Score": assignment_score,
    "Final Marks": final_marks
})

# Save CSV
df.to_csv("dataset/student_data.csv", index=False)

print("Dataset created successfully!")
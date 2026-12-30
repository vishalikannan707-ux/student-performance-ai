
# predict.py

import pandas as pd
import joblib

# 1. Load saved model
model = joblib.load("student_model.pkl")

# 2. Enter new student information
new_student = pd.DataFrame({
    "Study_Hours": [7],
    "Attendance": [85],
    "Assignments": [8],
    "Previous_Marks": [75]
})

# 3. Make prediction
prediction = model.predict(new_student)

# 4. Get prediction probability
probability = model.predict_proba(new_student)

# 5. Display result
if prediction[0] == 1:
    print("Student Result: PASS")
else:
    print("Student Result: FAIL")

print(
    "Pass probability:",
    round(probability[0][1] * 100, 2),
    "%"
)

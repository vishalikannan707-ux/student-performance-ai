"""Adds student information columns to student_data.csv.

Names, classes, sections and departments are SAMPLE values. Replace them in the
CSV with real records when you have them. Existing values are never overwritten.
None of these columns are used by the ML model.
"""
from pathlib import Path

import numpy as np
import pandas as pd

INFO_COLUMNS = ["Student_ID", "Student_Name", "Class_Year", "Section", "Department"]

FIRST = ["Aarav", "Diya", "Kabir", "Meera", "Rohan", "Sara", "Arjun", "Nila", "Daniel", "Fatima",
         "Vikram", "Ananya", "Joel", "Priya", "Imran", "Kavya", "Rahul", "Sneha", "Adil", "Maya"]
LAST = ["Kumar", "Sharma", "Iyer", "Khan", "Thomas", "Reddy", "Nair", "Das",
        "Patel", "Joseph", "Menon", "Singh", "Rao", "Ali", "Bose"]


def add_student_info(df, seed=7):
    df = df.copy()
    rng = np.random.default_rng(seed)
    n = len(df)
    sample = {
        "Student_ID": [f"STU-{i:03d}" for i in range(1, n + 1)],
        # 20 first names x 15 last names = 300 unique combinations
        "Student_Name": [f"{FIRST[i % 20]} {LAST[(i // 20) % 15]}" for i in range(n)],
        "Class_Year": rng.choice(["1st Year", "2nd Year", "3rd Year", "4th Year"], n),
        "Section": rng.choice(["A", "B", "C"], n),
        "Department": rng.choice(
            ["Computer Science", "Information Technology", "Electronics",
             "Mechanical", "Civil"], n),
    }
    for column, values in sample.items():
        if column not in df.columns:
            df[column] = values
    return df[INFO_COLUMNS + [c for c in df.columns if c not in INFO_COLUMNS]]


if __name__ == "__main__":
    path = Path(__file__).resolve().parent / "student_data.csv"
    add_student_info(pd.read_csv(path)).to_csv(path, index=False)
    print("Updated", path)
# train_model.py

import numpy as np
import pandas as pd
import joblib
import json

from pathlib import Path
from student_info import add_student_info

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report
)


# ==========================================
# 1. PROJECT FILE PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "student_data.csv"
MODEL_PATH = BASE_DIR / "student_model.pkl"
METRICS_PATH = BASE_DIR / "model_metrics.json"


# ==========================================
# 2. GENERATE SYNTHETIC STUDENT DATA
# ==========================================

np.random.seed(42)

n = 300

study_hours = np.random.uniform(1, 10, n)
attendance = np.random.uniform(40, 100, n)
assignments = np.random.randint(1, 11, n)
previous_marks = np.random.uniform(25, 95, n)

score = (
    study_hours * 5
    + attendance * 0.25
    + assignments * 2
    + previous_marks * 0.25
    + np.random.normal(0, 8, n)
)

threshold = np.median(score)

result = (score >= threshold).astype(int)

df = pd.DataFrame({
    "Study_Hours": study_hours,
    "Attendance": attendance,
    "Assignments": assignments,
    "Previous_Marks": previous_marks,
    "Result": result
})

# Add missing values
df.loc[[5, 20, 45], "Study_Hours"] = np.nan
df.loc[[12, 55], "Attendance"] = np.nan

# Keep any student details already saved in the CSV, then fill in the rest
if DATA_PATH.exists():
    old = pd.read_csv(DATA_PATH)
    if len(old) == len(df):
        for column in ["Student_ID", "Student_Name", "Class_Year", "Section", "Department"]:
            if column in old.columns:
                df[column] = old[column]
df = add_student_info(df)
df.to_csv(DATA_PATH, index=False)

print("\nDATASET CREATED SUCCESSFULLY")
print("--------------------------------")
print("Dataset shape:", df.shape)
print("\nFirst five rows:")
print(df.head())

print("\nTarget distribution:")
print(df["Result"].value_counts().sort_index())

print("\nMissing values:")
print(df.isnull().sum())


# ==========================================
# 3. FEATURES AND TARGET
# ==========================================

# Only academic features: never names, class, section or department
X = df[["Study_Hours", "Attendance", "Assignments", "Previous_Marks"]]
y = df["Result"]

print("\nFeatures:", list(X.columns))
print("Target: Result")


# ==========================================
# 4. TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# ==========================================
# 5. BUILD PIPELINE
# ==========================================

pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])


# ==========================================
# 6. MODEL COMPARISON AND TUNING
# ==========================================

parameters = [
    {
        "model": [
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced"
            )
        ],
        "model__C": [0.1, 1, 10, 100]
    },
    {
        "model": [
            RandomForestClassifier(
                random_state=42,
                class_weight="balanced"
            )
        ],
        "model__n_estimators": [100, 200],
        "model__max_depth": [3, 5, None],
        "model__min_samples_split": [2, 5]
    }
]

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

grid = GridSearchCV(
    estimator=pipeline,
    param_grid=parameters,
    cv=cv,
    scoring="f1",
    n_jobs=-1,
    verbose=1
)

print("\nTRAINING AND COMPARING MODELS...")

grid.fit(X_train, y_train)

best_model = grid.best_estimator_

algorithm = type(
    best_model.named_steps["model"]
).__name__

print("\nBEST MODEL")
print("--------------------------------")
print("Algorithm:", algorithm)
print("Best parameters:", grid.best_params_)
print("Best CV F1:", round(grid.best_score_, 4))


# ==========================================
# 7. TEST SET EVALUATION
# ==========================================

y_pred = best_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)

balanced_acc = balanced_accuracy_score(
    y_test,
    y_pred
)

matrix = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
)

print("\nTEST SET EVALUATION")
print("--------------------------------")

print(f"Accuracy:          {accuracy:.4f}")
print(f"Precision:         {precision:.4f}")
print(f"Recall:            {recall:.4f}")
print(f"F1-score:          {f1:.4f}")
print(f"Balanced Accuracy: {balanced_acc:.4f}")

print("\nCONFUSION MATRIX")
print(matrix)

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Fail", "Pass"],
        zero_division=0
    )
)


# ==========================================
# 8. SAVE MODEL
# ==========================================

joblib.dump(best_model, MODEL_PATH)

print("\nMODEL SAVED SUCCESSFULLY")
print(MODEL_PATH)


# ==========================================
# 9. SAVE MODEL EVALUATION METRICS
# ==========================================

model_metrics = {
    "algorithm": algorithm,
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1": float(f1),
    "balanced_accuracy": float(balanced_acc),
    "cv_f1": float(grid.best_score_),
    "confusion_matrix": matrix.tolist(),
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test)),
    "total_records": int(len(df)),
    "best_parameters": {
        key: str(value)
        for key, value in grid.best_params_.items()
    }
}

with open(METRICS_PATH, "w") as file:
    json.dump(
        model_metrics,
        file,
        indent=4
    )

print("\nMODEL METRICS SAVED SUCCESSFULLY")
print(METRICS_PATH)

print("\nPROJECT TRAINING COMPLETED!")
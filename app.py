import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import db
import manage

# =========================================================
# 1. PAGE CONFIGURATION AND FILES
# =========================================================

st.set_page_config(
    page_title="Student Performance AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "student_model.pkl"
DATA_PATH = BASE_DIR / "student_data.csv"
METRICS_PATH = BASE_DIR / "model_metrics.json"

FEATURES = ["Study_Hours", "Attendance", "Assignments", "Previous_Marks"]
REQUIRED_COLUMNS = FEATURES + ["Result"]

# =========================================================
# 2. LOAD PROJECT FILES
# =========================================================

@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None


@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        try:
            with open(METRICS_PATH, "r", encoding="utf-8") as file:
                return json.load(file)
        except (OSError, json.JSONDecodeError):
            return {}
    return {}


model = load_model()
db.init_db()
df = db.load_students()
metrics = load_metrics()

if model is None:
    st.error("Model file not found. Run `python train_model.py` first.")
    st.stop()

if not hasattr(model, "predict"):
    st.error("The saved model does not have a predict() method.")
    st.stop()

df["Result_Label"] = df["Result"].map({1: "Pass", 0: "Fail"}).fillna("Unknown")
for column in ["Class", "Year", "Section", "Department"]:
    df[column] = df[column].fillna("Not set")
df["Student_Name"] = df["Student_Name"].fillna("")
df["Predicted_Label"] = ""
if len(df):
    df["Predicted_Label"] = pd.Series(
        model.predict(df[FEATURES]), index=df.index).map({1: "Pass", 0: "Fail"})

algorithm = (
    type(model.named_steps["model"]).__name__
    if hasattr(model, "named_steps") and "model" in model.named_steps
    else type(model).__name__
)

# =========================================================
# 3. DESIGN SYSTEM
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #F4F7FC;
    color: #101B35;
}

[data-testid="stSidebar"] {
    background: #101B35;
    border-right: 1px solid #223657;
}

[data-testid="stSidebar"] * {
    color: #F4F7FC;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 8px 10px;
    border-radius: 9px;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

h1, h2, h3 {
    color: #101B35;
    font-weight: 800;
}

.page-title {
    font-size: 31px;
    font-weight: 800;
    color: #101B35;
    letter-spacing: -0.8px;
}

.page-subtitle {
    color: #718096;
    margin-top: -5px;
    margin-bottom: 24px;
    font-size: 14px;
}

.section-title {
    font-size: 18px;
    font-weight: 800;
    color: #101B35;
    margin: 8px 0 14px 0;
}

.stat-card {
    background: #FFFFFF;
    border: 1px solid #E7ECF4;
    border-radius: 16px;
    padding: 18px 19px;
    min-height: 125px;
    box-shadow: 0 4px 16px rgba(16,27,53,.035);
}

.stat-label {
    color: #718096;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: .7px;
}

.stat-value {
    color: #101B35;
    font-size: 28px;
    font-weight: 800;
    margin-top: 8px;
}

.stat-note {
    color: #94A3B8;
    font-size: 11px;
    margin-top: 3px;
}

.panel {
    background: #FFFFFF;
    border: 1px solid #E7ECF4;
    border-radius: 16px;
    padding: 18px;
    box-shadow: 0 4px 16px rgba(16,27,53,.035);
}

.small-muted {
    color: #718096;
    font-size: 12px;
}

div.stButton > button,
div.stDownloadButton > button,
button[kind="primary"] {
    background: #397BFF;
    color: white;
    border: 0;
    border-radius: 10px;
    font-weight: 700;
    min-height: 42px;
}

div.stButton > button:hover,
div.stDownloadButton > button:hover {
    background: #245EDB;
    color: white;
    border: 0;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #E7ECF4;
    border-radius: 14px;
    padding: 13px;
}

hr {
    border-color: #E7ECF4;
}
</style>
""", unsafe_allow_html=True)

# =========================================================
# 4. REUSABLE FUNCTIONS
# =========================================================

def header(title, subtitle):
    st.markdown(
        f'<div class="page-title">{title}</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        f'<div class="page-subtitle">{subtitle}</div>',
        unsafe_allow_html=True
    )


def stat_card(label, value, note, accent="#397BFF"):
    st.markdown(f"""
    <div class="stat-card">
      <div style="width:34px;height:4px;border-radius:5px;background:{accent};margin-bottom:13px;"></div>
      <div class="stat-label">{label}</div>
      <div class="stat-value">{value}</div>
      <div class="stat-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def panel_title(title, subtitle=None):
    st.markdown(
        f'<div class="section-title">{title}</div>',
        unsafe_allow_html=True
    )
    if subtitle:
        st.markdown(
            f'<div class="small-muted">{subtitle}</div>',
            unsafe_allow_html=True
        )


def plot_layout(fig, height=330):
    fig.update_layout(
        height=height,
        margin=dict(l=15, r=15, t=45, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="DM Sans", color="#52627A"),
        title_font=dict(size=15, color="#101B35"),
        legend_title_text="",
    )
    fig.update_xaxes(showgrid=False, linecolor="#E7ECF4")
    fig.update_yaxes(gridcolor="#EDF1F7", zeroline=False)
    return fig


def pass_probability(input_frame):
    if not hasattr(model, "predict_proba"):
        return None

    probabilities = model.predict_proba(input_frame)[0]
    classes = list(model.classes_) if hasattr(model, "classes_") else [0, 1]

    return (
        float(probabilities[classes.index(1)] * 100)
        if 1 in classes else 0.0
    )


COLORS = {"Pass": "#397BFF", "Fail": "#E9B949"}
TABLE_COLUMNS = {
    "Student_ID": "Student ID", "Student_Name": "Student Name",
    "Class": "Class", "Year": "Year", "Section": "Section", "Department": "Department",
    "Study_Hours": "Study Hours", "Attendance": "Attendance (%)",
    "Assignments": "Assignments Completed", "Previous_Marks": "Previous Marks",
    "Result_Label": "Actual Result", "Predicted_Label": "Predicted Result",
}


def academic_filters(frame, key):
    fields = [("Department", "Department"), ("Class", "Class"),
              ("Year", "Year"), ("Section", "Section")]
    for box, (label, column) in zip(st.columns(4), fields):
        options = sorted(df[column].dropna().astype(str).unique())
        choice = box.selectbox(label, ["All"] + options, key=f"{key}_{column}")
        if choice != "All":
            frame = frame[frame[column].astype(str) == choice]
    return frame


def donut(title, labels, values, colors=None):
    fig = go.Figure(go.Pie(
        labels=labels, values=values, hole=.6, sort=False,
        textinfo="percent", textposition="inside",
        marker=dict(colors=colors or px.colors.qualitative.Safe),
    ))
    fig.update_layout(
        title=title, height=340, margin=dict(t=50, b=10, l=10, r=10),
        paper_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h"),
    )
    st.plotly_chart(fig, width="stretch")


def performance(frame, column):
    return frame.groupby(column).agg(
        Students=("Result", "size"),
        Pass_Rate=("Result", "mean"),
        Attendance=("Attendance", "mean"),
        Previous_Marks=("Previous_Marks", "mean"),
    ).assign(Pass_Rate=lambda g: g["Pass_Rate"] * 100).reset_index()


def rate_chart(frame, column, title):
    fig = px.bar(performance(frame, column), x=column, y="Pass_Rate",
                 text="Pass_Rate", hover_data=["Students"], title=title,
                 labels={"Pass_Rate": "Pass %", column: ""})
    fig.update_traces(texttemplate="%{text:.1f}%", marker_color="#397BFF")
    fig.update_yaxes(range=[0, 105])
    st.plotly_chart(plot_layout(fig), width="stretch")


total_students = len(df)
passed = int((df["Result"] == 1).sum())
failed = int((df["Result"] == 0).sum())

pass_rate = passed / (passed + failed) * 100 if passed + failed else 0
fail_rate = failed / (passed + failed) * 100 if passed + failed else 0

# =========================================================
# 5. SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:
    st.markdown("# 🎓 Student AI")
    st.caption("PERFORMANCE ANALYTICS")
    st.divider()

    page = st.radio(
        "MAIN MENU",
        [
            "Overview",
            "AI Prediction",
            "Analytics",
            "Students",
            "Dataset Explorer",
            "Model Insights",
            "Manage Data"
        ],
        label_visibility="visible",
    )

    st.divider()
    st.markdown("**PROJECT STATUS**")
    st.caption(f"Model: {algorithm}")
    st.caption(f"Dataset: {total_students} student records")
    st.caption("Python · Pandas · Scikit-learn · Plotly")

    st.markdown("---")
    st.caption("Student Performance AI · v1.0")

# =========================================================
# 6. OVERVIEW
# =========================================================

if page == "Manage Data":
    manage.render()

elif df.empty and page not in ["AI Prediction", "Model Insights"]:
    st.info("No students yet. Open Manage Data to add or upload some.")

elif page == "Overview":

    header("Student Performance Overview",
           "Filter by class, section or department to update every figure below.")

    view = academic_filters(df, "dash")

    if view.empty:
        st.info("No students match these filters. Set one of them back to All.")
    else:
        n_pass = int((view["Result"] == 1).sum())
        n_fail = int((view["Result"] == 0).sum())
        cards = [
            ("TOTAL STUDENTS", f"{len(view):,}", "In current filter", "#397BFF"),
            ("PASS RATE", f"{n_pass / (n_pass + n_fail) * 100:.1f}%" if n_pass + n_fail else "No data", "Actual results", "#22C77A"),
            ("PASSED STUDENTS", n_pass, "Actual results", "#8CCF54"),
            ("FAILED STUDENTS", n_fail, "Need academic support", "#F07878"),
        ]
        for box, card in zip(st.columns(4), cards):
            with box:
                stat_card(*card)

        attendance_avg = view["Attendance"].mean()
        # Assignments are scored out of 10 in this dataset
        completion = view["Assignments"].mean() * 10
        departments = view["Department"].value_counts().sort_index()

        left, right = st.columns(2)
        with left:
            donut("Pass vs fail", ["Pass", "Fail"], [n_pass, n_fail],
                  [COLORS["Pass"], COLORS["Fail"]])
            if pd.notna(completion):
                donut("Assignment completion", ["Completed", "Not completed"],
                  [completion, 100 - completion], ["#397BFF", "#DCE3EF"])
        with right:
            if pd.notna(attendance_avg):
                donut("Average attendance", ["Attended", "Absent"],
                  [attendance_avg, 100 - attendance_avg], ["#22C77A", "#DCE3EF"])
            donut("Students by department", departments.index, departments.values)

        panel_title("Department-wise performance")
        left, right = st.columns(2)
        with left:
            fig = px.bar(departments.rename_axis("Department").reset_index(name="Students"),
                         x="Department", y="Students", text="Students",
                         title="Student count")
            st.plotly_chart(plot_layout(fig), width="stretch")
        with right:
            rate_chart(view, "Department", "Pass percentage")

        panel_title("Class and section performance")
        left, right = st.columns(2)
        with left:
            rate_chart(view, "Class", "Pass percentage by class")
            rate_chart(view, "Year", "Pass percentage by year")
        with right:
            rate_chart(view, "Section", "Pass percentage by section")

        summary = performance(view, ["Class", "Year", "Section"]).rename(columns={
            "Class": "Class", "Year": "Year", "Pass_Rate": "Pass %",
            "Attendance": "Avg attendance %", "Previous_Marks": "Avg previous marks"})
        st.dataframe(summary.round(1), width="stretch", hide_index=True)

# =========================================================
# 7. AI PREDICTION
# =========================================================

elif page == "AI Prediction":

    header(
        "AI Student Prediction",
        "Enter student details to estimate their academic result."
    )

    left, right = st.columns([1.05, .95], gap="large")

    with left:

        panel_title(
            "Student information",
            "Provide the four features used by the trained model."
        )

        with st.form("prediction_form"):

            a, b = st.columns(2)

            with a:
                study_hours = st.number_input(
                    "Study hours per day",
                    0.0, 24.0, 5.0, .5
                )

                attendance = st.number_input(
                    "Attendance (%)",
                    0.0, 100.0, 75.0, 1.0
                )

            with b:
                assignments = st.number_input(
                    "Assignments completed",
                    0, 100, 8, 1
                )

                previous_marks = st.number_input(
                    "Previous marks",
                    0.0, 100.0, 65.0, 1.0
                )

            submitted = st.form_submit_button(
                "Predict student result",
                width="stretch"
            )

        st.markdown("**Try a sample scenario**")

        samples = {
            "Strong performance": [8.0, 95.0, 10, 90.0],
            "Average performance": [5.0, 75.0, 7, 65.0],
            "Needs support": [2.0, 45.0, 3, 35.0],
            "Mixed performance": [7.0, 60.0, 9, 50.0],
        }

        chosen = st.selectbox(
            "Load example inputs",
            ["Choose an example"] + list(samples.keys())
        )

        if chosen != "Choose an example":
            st.info(
                "Example values: "
                + ", ".join(str(v) for v in samples[chosen])
            )
            st.caption(
                "Enter these values in the form above and submit."
            )

        if submitted:

            input_frame = pd.DataFrame(
                [[
                    study_hours,
                    attendance,
                    assignments,
                    previous_marks
                ]],
                columns=FEATURES
            )

            prediction = int(model.predict(input_frame)[0])
            probability = pass_probability(input_frame)

            st.session_state["last_prediction"] = prediction
            st.session_state["last_probability"] = probability
            st.session_state["last_inputs"] = input_frame.iloc[0].to_dict()

    with right:

        panel_title(
            "Prediction result",
            "Your model's latest prediction appears here."
        )

        if "last_prediction" not in st.session_state:

            st.markdown("""
            <div class="panel" style="text-align:center;padding:45px 20px;">
              <div style="font-size:42px;">🎯</div>
              <h3 style="margin:12px 0 5px;">Ready to predict</h3>
              <p style="color:#718096;font-size:13px;">
                Enter student details and submit the form.
              </p>
            </div>
            """, unsafe_allow_html=True)

        else:

            prediction = st.session_state["last_prediction"]
            probability = st.session_state["last_probability"]

            if prediction == 1:
                st.success("PREDICTED RESULT: PASS")
            else:
                st.error("PREDICTED RESULT: FAIL")

            if probability is not None:

                gauge = go.Figure(
                    go.Indicator(
                        mode="gauge+number",
                        value=probability,
                        number={
                            "suffix": "%",
                            "font": {
                                "size": 34,
                                "color": "#101B35"
                            }
                        },
                        title={
                            "text": "Estimated pass probability"
                        },
                        gauge={
                            "axis": {"range": [0, 100]},
                            "bar": {"color": "#397BFF"},
                            "bgcolor": "#E9EEF7",
                            "steps": [
                                {
                                    "range": [0, 50],
                                    "color": "#FCE8E8"
                                },
                                {
                                    "range": [50, 100],
                                    "color": "#EAF5E6"
                                }
                            ]
                        },
                    )
                )

                gauge.update_layout(
                    height=260,
                    margin=dict(t=45, b=10, l=20, r=20),
                    paper_bgcolor="rgba(0,0,0,0)"
                )

                st.plotly_chart(
                    gauge,
                    width="stretch"
                )

                x, y = st.columns(2)

                x.metric(
                    "Pass probability",
                    f"{probability:.1f}%"
                )

                y.metric(
                    "Fail probability",
                    f"{100-probability:.1f}%"
                )

            else:
                st.info(
                    "This model does not provide probability estimates."
                )

            st.caption(
                "Predictions are estimates from a model trained on "
                "synthetic project data, not guaranteed outcomes."
            )

# =========================================================
# 8. ANALYTICS
# =========================================================

elif page == "Analytics":

    header(
        "Student Analytics",
        "Explore distributions, relationships and academic performance patterns."
    )

    tabs = st.tabs([
        "Distributions",
        "Relationships",
        "Correlation"
    ])

    with tabs[0]:

        selected_feature = st.selectbox(
            "Choose a feature",
            FEATURES,
            key="distribution_feature"
        )

        hist = px.histogram(
            df,
            x=selected_feature,
            color="Result_Label",
            nbins=18,
            barmode="overlay",
            opacity=.78,
            color_discrete_map={
                "Pass": "#397BFF",
                "Fail": "#B8F36B"
            }
        )

        st.plotly_chart(
            plot_layout(hist, 390),
            width="stretch"
        )

        st.caption(
            "The chart shows how values for the selected feature "
            "are distributed across pass and fail records."
        )

    with tabs[1]:

        x_feature = st.selectbox(
            "X-axis feature",
            FEATURES,
            index=0
        )

        y_feature = st.selectbox(
            "Y-axis feature",
            FEATURES,
            index=3
        )

        scatter = px.scatter(
            df,
            x=x_feature,
            y=y_feature,
            color="Result_Label",
            hover_data=["Student_ID"],
            color_discrete_map={
                "Pass": "#397BFF",
                "Fail": "#E9B949"
            }
        )

        st.plotly_chart(
            plot_layout(scatter, 410),
            width="stretch"
        )

    with tabs[2]:

        corr = df[FEATURES + ["Result"]].corr(
            numeric_only=True
        )

        heat = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="Blues",
            zmin=-1,
            zmax=1,
            aspect="auto"
        )

        st.plotly_chart(
            plot_layout(heat, 480),
            width="stretch"
        )

        st.dataframe(
            corr.style.format("{:.2f}"),
            width="stretch"
        )

# =========================================================
# 9. STUDENTS
# =========================================================

elif page == "Students":

    header("Students", "Search, filter and export student records.")

    search_text = st.text_input("Search by student name or ID").strip()
    students = academic_filters(df, "students")
    status = st.selectbox("Actual result (Pass / Fail)", ["All", "Pass", "Fail"])

    if search_text:
        match = (
            students["Student_ID"].astype(str).str.contains(search_text, case=False, regex=False)
            | students["Student_Name"].astype(str).str.contains(search_text, case=False, regex=False)
        )
        students = students[match]
    if status != "All":
        students = students[students["Result_Label"] == status]

    table = students[list(TABLE_COLUMNS)].rename(columns=TABLE_COLUMNS)

    for box, (label, value) in zip(st.columns(3), [
        ("Students shown", len(students)),
        ("Passed", int((students["Result"] == 1).sum())),
        ("Failed", int((students["Result"] == 0).sum())),
    ]):
        box.metric(label, value)

    if table.empty:
        st.info("No students match. Clear the search or set a filter back to All.")
    else:
        st.dataframe(
            table, width="stretch", height=460, hide_index=True,
            column_config={
                "Study Hours": st.column_config.NumberColumn(format="%.1f"),
                "Attendance (%)": st.column_config.NumberColumn(format="%.1f"),
                "Previous Marks": st.column_config.NumberColumn(format="%.1f"),
            })
        st.download_button(
            "Download CSV", data=table.to_csv(index=False).encode("utf-8"),
            file_name="student_records.csv", mime="text/csv")

    st.caption("Predicted results for these records include data the model was "
               "trained on, so agreement with actual results is not a test of accuracy.")

# =========================================================
# 10. DATASET EXPLORER
# =========================================================

elif page == "Dataset Explorer":

    header(
        "Dataset Explorer",
        "Inspect, filter and export the stored student records."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        stat_card(
            "ROWS",
            f"{len(df):,}",
            "Student records"
        )

    with c2:
        stat_card(
            "COLUMNS",
            str(len(REQUIRED_COLUMNS)),
            "Model data columns",
            "#22C77A"
        )

    with c3:
        stat_card(
            "MISSING VALUES",
            str(int(df[REQUIRED_COLUMNS].isna().sum().sum())),
            "Empty cells",
            "#E9B949"
        )

    st.write("")

    panel_title("Filter dataset")

    f1, f2 = st.columns([1, 2])

    with f1:
        result_filter = st.selectbox(
            "Result filter",
            ["All", "Pass", "Fail"]
        )

    with f2:
        query = st.text_input(
            "Search across dataset",
            placeholder="Type a value to search..."
        )

    filtered = df.copy()

    if result_filter != "All":
        filtered = filtered[
            filtered["Result_Label"] == result_filter
        ]

    if query:

        mask = filtered.astype(str).apply(
            lambda col: col.str.contains(
                query,
                case=False,
                na=False
            )
        ).any(axis=1)

        filtered = filtered[mask]

    st.caption(
        f"Showing {len(filtered)} of {len(df)} records"
    )

    st.dataframe(
        filtered[
            ["Student_ID"] + FEATURES + ["Result", "Result_Label"]
        ],
        width="stretch",
        height=390,
        hide_index=True
    )

    st.download_button(
        "Download filtered CSV",
        data=filtered[
            ["Student_ID"] + FEATURES + ["Result"]
        ].to_csv(index=False).encode("utf-8"),
        file_name="student_performance_filtered.csv",
        mime="text/csv",
    )

    st.write("")

    panel_title("Dataset quality report")

    quality = pd.DataFrame({
        "Column": REQUIRED_COLUMNS,
        "Data type": [
            str(df[col].dtype)
            for col in REQUIRED_COLUMNS
        ],
        "Missing values": [
            int(df[col].isna().sum())
            for col in REQUIRED_COLUMNS
        ],
        "Unique values": [
            int(df[col].nunique(dropna=True))
            for col in REQUIRED_COLUMNS
        ],
    })

    st.dataframe(
        quality,
        width="stretch",
        hide_index=True
    )

# =========================================================
# 11. MODEL INSIGHTS
# =========================================================

elif page == "Model Insights":

    header(
        "Model Insights",
        "Understand the trained model, evaluation results and prediction pipeline."
    )

    c1, c2 = st.columns(2)

    with c1:
        stat_card(
            "SELECTED ALGORITHM",
            algorithm,
            "Loaded trained estimator",
            "#397BFF"
        )

    with c2:
        stat_card(
            "MODEL SELECTION",
            "GridSearchCV",
            "Training workflow used in this project",
            "#22C77A"
        )

    st.write("")

    panel_title(
        "Model performance",
        "Evaluation values loaded from model_metrics.json."
    )

    metric_keys = [
        ("Accuracy", "accuracy"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1 Score", "f1")
    ]

    if all(key in metrics for _, key in metric_keys):

        cols = st.columns(4)

        for col, (label, key) in zip(cols, metric_keys):

            with col:
                st.metric(
                    label,
                    f"{float(metrics[key]) * 100:.1f}%"
                )

    else:

        st.info(
            "Performance metrics are not available. Check that "
            "train_model.py creates model_metrics.json with "
            "accuracy, precision, recall and f1."
        )

    st.write("")

    panel_title("Confusion matrix")

    if "confusion_matrix" in metrics:

        matrix = np.array(
            metrics["confusion_matrix"]
        )

        if matrix.shape == (2, 2):

            cm = px.imshow(
                matrix,
                text_auto=True,
                x=["Predicted Fail", "Predicted Pass"],
                y=["Actual Fail", "Actual Pass"],
                color_continuous_scale="Blues",
                aspect="auto"
            )

            cm.update_layout(
                height=330,
                margin=dict(t=20, b=15, l=15, r=15),
                paper_bgcolor="rgba(0,0,0,0)"
            )

            st.plotly_chart(
                cm,
                width="stretch"
            )

        else:
            st.warning(
                "The confusion matrix in model_metrics.json is not 2 × 2."
            )

    else:

        st.info(
            "Confusion matrix is not available in model_metrics.json."
        )

    st.write("")

    panel_title("Machine learning pipeline")

    steps = [
        (
            "01",
            "Student input",
            "Study hours, attendance, assignments and previous marks."
        ),
        (
            "02",
            "Missing value handling",
            "SimpleImputer fills missing numeric values using the median."
        ),
        (
            "03",
            "Feature scaling",
            "StandardScaler scales input features when included in the saved pipeline."
        ),
        (
            "04",
            "Machine learning model",
            algorithm
        ),
        (
            "05",
            "Prediction output",
            "PASS or FAIL, with probability when supported."
        ),
    ]

    for number, title, description in steps:

        st.markdown(f"""
        <div style="background:#FFFFFF;border:1px solid #E7ECF4;border-radius:13px;padding:14px 17px;margin:8px 0;display:flex;gap:16px;align-items:center;">
          <div style="background:#EAF1FF;color:#397BFF;border-radius:10px;padding:10px 12px;font-weight:800;">{number}</div>
          <div>
            <b style="color:#101B35;">{title}</b>
            <div style="font-size:12px;color:#718096;margin-top:3px;">
                {description}
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    if hasattr(model, "named_steps"):

        st.write("")
        panel_title("Pipeline components")

        for step_name, step_object in model.named_steps.items():
            st.write(
                f"**{step_name}** — {type(step_object).__name__}"
            )

        if (
            "model" in model.named_steps
            and hasattr(model.named_steps["model"], "get_params")
        ):

            with st.expander("View model parameters"):
                st.json(
                    model.named_steps["model"].get_params()
                )

    st.warning(
        "This project uses synthetic student data. Results are for "
        "learning and demonstration, not real-world academic decisions."
    )

# =========================================================
# 12. FOOTER
# =========================================================

st.divider()

st.markdown("""
<div style="text-align:center;padding:14px 0 4px;color:#8793A6;font-size:12px;">
  <b style="color:#101B35;">Student Performance AI</b><br>
  Turn student data into insights · Built with Python, Scikit-learn, Pandas and Streamlit
</div>
""", unsafe_allow_html=True)
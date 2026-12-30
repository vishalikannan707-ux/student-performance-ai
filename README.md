# 🎓 Student Performance AI

An interactive Machine Learning application designed to analyze student academic performance and predict Pass/Fail outcomes.

Built using Python, Scikit-learn, Streamlit, and Plotly.

## 🌐 Live Application

**[Open Student Performance AI](https://student-performance-ai-vishali707.streamlit.app/)**

## 📌 Project Overview

Student Performance AI demonstrates how Machine Learning can be used to analyze academic data and predict student outcomes.

The application provides an interactive dashboard where users can explore student records, visualize academic performance, and generate predictions using a trained ML model.

## ✨ Features

- **Overview Dashboard:** Student statistics and performance summaries.
- **AI Prediction:** Predict student Pass/Fail outcomes.
- **Analytics:** Explore academic data through interactive visualizations.
- **Students:** View student performance records.
- **Dataset Explorer:** Explore, filter, and download sample data.
- **Model Insights:** Understand model performance and evaluation metrics.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| Streamlit | Web application |
| Plotly | Interactive charts |
| SQLite | Local database |
| Joblib | Model persistence |

## 🤖 Machine Learning

**Prediction Target:** Result (Pass/Fail)

**Input Features:**
- Study Hours
- Attendance
- Assignments
- Previous Marks

**Model Development:**
- Data preprocessing
- Missing value handling
- Feature scaling
- Train-test splitting
- Model comparison
- Hyperparameter tuning
- Model evaluation

The trained model is saved and reused by the application for predictions.

## 📂 Project Structure

```text
student-performance-ai/
│
├── app.py
├── train_model.py
├── predict.py
├── db.py
├── manage.py
├── student_info.py
│
├── student_data.csv
├── student_model.pkl
├── model_metrics.json
├── requirements.txt
│
└── README.md
```

## ⚙️ Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/vishalikannan707-ux/student-performance-ai.git
```

### 2. Navigate to the project

```bash
cd student-performance-ai
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

## 📊 Dataset Information

This project currently uses a sample synthetic dataset containing 300 student records for demonstration and Machine Learning experimentation.

The dataset does not contain real student personal information.

## 🎯 Future Improvements

- Multi-department college management system
- Department, class, and section management
- Improved student record management
- Historical academic performance tracking
- Hosted database integration
- Enhanced analytics and reporting

## 👩‍💻 Developer

**Vishali Kannan**

Third-Year Engineering Student | AI & ML

[GitHub](https://github.com/vishalikannan707-ux)

[LinkedIn](ADD_YOUR_LINKEDIN_URL)

---

⭐ If you find this project interesting, feel free to explore the repository!

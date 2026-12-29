# AI-Powered Student Skill Assessment App

An interactive, locally runnable web application that evaluates student competencies across technical and soft-skill dimensions, predicts readiness levels using machine learning, and generates benchmark-based learning roadmaps. Built with 100% free, open-source Python libraries—no paid API keys required.

## Features

- **Cohort Overview Dashboard:** Filterable analytics across 250 synthetic student records with KPI cards, average skill charts, readiness distribution, and a sortable data explorer.
- **Individual Skill Assessment:** Enter custom skill scores or load an existing student to predict readiness (`Beginner`, `Intermediate`, `Advanced`) via a locally trained Random Forest model.
- **Benchmark Gap Analysis & Radar Chart:** Visual comparison against target career tracks (*Data Science & AI*, *Full-Stack Development*, *Cloud & DevOps*, *Cybersecurity*, and *Product Analytics*) with prioritized recommendations.
- **Interactive Diagnostic Quiz:** Built-in 8-question offline quiz covering core competencies with instant scoring and review feedback.
- **Model Insights:** View hold-out test accuracy and feature importance rankings from the `scikit-learn` Random Forest classifier.

## Tech Stack

- **Language:** Python 3.9+
- **Web Framework:** Streamlit
- **Data Processing:** pandas, NumPy
- **Machine Learning:** scikit-learn (`RandomForestClassifier`)
- **Visualization:** Plotly, Matplotlib

## Project Structure

```text
student_skill_assessment_app/
├── app.py                  # Main Streamlit web application
├── utils.py                # ML training, quiz bank, and gap analysis logic
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
└── data/
    └── student_skills.csv  # Pre-generated synthetic dataset (250 students)
```

## Setup & Run Locally

1. **Extract the `.zip` archive** and open a terminal inside the project folder:
   ```bash
   cd student_skill_assessment_app
   ```

2. **(Optional) Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS / Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
   Your browser will automatically open the app at `http://localhost:8501`.

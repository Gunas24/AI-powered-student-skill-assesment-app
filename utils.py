"""
utils.py - Core ML, scoring, and recommendation utilities for the
AI-Powered Student Skill Assessment App.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

SKILL_COLUMNS = [
    "Python",
    "SQL",
    "Machine_Learning",
    "DSA",
    "Web_Dev",
    "Cloud_DevOps",
    "Communication",
    "Problem_Solving",
]

TRACK_BENCHMARKS = {
    "Data Science & AI": {
        "Python": 82, "SQL": 78, "Machine_Learning": 80, "DSA": 68,
        "Web_Dev": 50, "Cloud_DevOps": 60, "Communication": 72, "Problem_Solving": 80,
    },
    "Full-Stack Development": {
        "Python": 72, "SQL": 74, "Machine_Learning": 48, "DSA": 78,
        "Web_Dev": 84, "Cloud_DevOps": 65, "Communication": 70, "Problem_Solving": 78,
    },
    "Cloud & DevOps": {
        "Python": 70, "SQL": 62, "Machine_Learning": 45, "DSA": 65,
        "Web_Dev": 55, "Cloud_DevOps": 85, "Communication": 68, "Problem_Solving": 74,
    },
    "Cybersecurity": {
        "Python": 74, "SQL": 65, "Machine_Learning": 52, "DSA": 68,
        "Web_Dev": 60, "Cloud_DevOps": 76, "Communication": 72, "Problem_Solving": 80,
    },
    "Product Analytics": {
        "Python": 68, "SQL": 84, "Machine_Learning": 62, "DSA": 58,
        "Web_Dev": 48, "Cloud_DevOps": 50, "Communication": 84, "Problem_Solving": 76,
    },
}

RESOURCE_LIBRARY = {
    "Python": "Practice Python data structures, list comprehensions, and OOP via mini automation scripts.",
    "SQL": "Master JOINs, CTEs, and window functions using sample e-commerce or analytics schemas.",
    "Machine_Learning": "Build end-to-end scikit-learn pipelines covering preprocessing, cross-validation, and evaluation.",
    "DSA": "Solve 3–5 problems weekly on arrays, hash maps, trees, graphs, and dynamic programming.",
    "Web_Dev": "Create a responsive full-stack CRUD app with REST APIs and clean frontend state management.",
    "Cloud_DevOps": "Containerize an app with Docker, write CI/CD workflows, and deploy to a free cloud tier.",
    "Communication": "Document projects clearly with READMEs, architecture diagrams, and 3-minute demo pitches.",
    "Problem_Solving": "Break open-ended case studies into structured hypotheses, edge cases, and measurable steps.",
}

# Built-in diagnostic quiz bank (100% offline, no API needed)
QUIZ_BANK = [
    {
        "skill": "Python",
        "question": "What is the time complexity of looking up a key in a Python dictionary on average?",
        "options": ["O(n)", "O(log n)", "O(1)", "O(n log n)"],
        "answer": "O(1)",
    },
    {
        "skill": "SQL",
        "question": "Which SQL clause is used to filter aggregated group results?",
        "options": ["WHERE", "HAVING", "ORDER BY", "GROUP BY"],
        "answer": "HAVING",
    },
    {
        "skill": "Machine_Learning",
        "question": "Which technique helps reduce overfitting in a Decision Tree?",
        "options": ["Increasing max depth", "Pruning / limiting max_depth", "Removing validation split", "Adding duplicate rows"],
        "answer": "Pruning / limiting max_depth",
    },
    {
        "skill": "DSA",
        "question": "Which data structure operates on a Last-In, First-Out (LIFO) principle?",
        "options": ["Queue", "Stack", "Linked List", "Heap"],
        "answer": "Stack",
    },
    {
        "skill": "Web_Dev",
        "question": "Which HTTP status code indicates that a resource was successfully created?",
        "options": ["200", "201", "400", "404"],
        "answer": "201",
    },
    {
        "skill": "Cloud_DevOps",
        "question": "What is the primary purpose of a Dockerfile?",
        "options": [
            "To monitor live server CPU usage",
            "To define instructions for building a container image",
            "To encrypt database passwords",
            "To configure DNS routing rules",
        ],
        "answer": "To define instructions for building a container image",
    },
    {
        "skill": "Communication",
        "question": "When presenting model results to non-technical stakeholders, what should you lead with?",
        "options": [
            "Hyperparameter tuning logs",
            "Raw confusion matrix values",
            "Business impact and clear actionable takeaways",
            "Full source code walkthrough",
        ],
        "answer": "Business impact and clear actionable takeaways",
    },
    {
        "skill": "Problem_Solving",
        "question": "Before jumping into coding a complex problem, what is the best first step?",
        "options": [
            "Start writing code immediately",
            "Clarify requirements, constraints, and edge cases",
            "Optimize memory usage first",
            "Pick the newest framework available",
        ],
        "answer": "Clarify requirements, constraints, and edge cases",
    },
]


def load_data(csv_path: str = "data/student_skills.csv") -> pd.DataFrame:
    """Load the student skill dataset."""
    return pd.read_csv(csv_path)


def train_readiness_model(df: pd.DataFrame):
    """
    Train a RandomForestClassifier to predict student Readiness_Level
    ('Beginner', 'Intermediate', 'Advanced') from skill scores and study habits.
    """
    feature_cols = SKILL_COLUMNS + ["Weekly_Study_Hours", "Projects_Completed", "Quiz_Average"]
    X = df[feature_cols]
    y = df["Readiness_Level"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))

    importances = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    return model, acc, feature_cols, importances


def analyze_skill_gaps(student_scores: dict, target_track: str) -> pd.DataFrame:
    """Compare a student's skill scores against target career track benchmarks."""
    benchmarks = TRACK_BENCHMARKS[target_track]
    rows = []
    for skill in SKILL_COLUMNS:
        score = float(student_scores.get(skill, 0))
        bench = float(benchmarks[skill])
        gap = bench - score
        if gap <= 0:
            status = "Meets/Exceeds"
            priority = "Low"
        elif gap <= 12:
            status = "Developing"
            priority = "Medium"
        else:
            status = "Needs Focus"
            priority = "High"
        rows.append({
            "Skill": skill.replace("_", " "),
            "Raw_Key": skill,
            "Your_Score": round(score, 1),
            "Benchmark": round(bench, 1),
            "Gap": round(gap, 1),
            "Status": status,
            "Priority": priority,
            "Recommendation": RESOURCE_LIBRARY[skill],
        })
    return pd.DataFrame(rows).sort_values("Gap", ascending=False).reset_index(drop=True)

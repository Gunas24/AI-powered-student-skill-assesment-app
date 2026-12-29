"""
AI-Powered Student Skill Assessment App
=======================================
Summary:
An interactive Streamlit application that evaluates student skills across
8 core technical & soft-skill dimensions using a locally trained Random Forest
classifier (scikit-learn), an interactive diagnostic quiz, benchmark-based
skill gap analysis, personalized learning roadmaps, and cohort analytics.
Runs 100% locally with open-source libraries and zero paid APIs.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px

from utils import (
    SKILL_COLUMNS,
    TRACK_BENCHMARKS,
    QUIZ_BANK,
    load_data,
    train_readiness_model,
    analyze_skill_gaps,
)

# --- Page Configuration ---
st.set_page_config(
    page_title="AI Student Skill Assessment",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom Styling ---
st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.1rem;
        font-weight: 700;
        color: #1E3A5F;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1rem;
        color: #556677;
        margin-bottom: 1.2rem;
    }
    .metric-card {
        background-color: #F4F7FA;
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #2E86AB;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def get_dataset():
    return load_data("data/student_skills.csv")


@st.cache_resource
def get_model(df: pd.DataFrame):
    return train_readiness_model(df)


# Load data and train model once (cached)
df = get_dataset()
model, model_acc, feature_cols, importances = get_model(df)

# --- Sidebar Navigation ---
st.sidebar.title("🎓 SkillAssess AI")
st.sidebar.caption("Local ML-Powered Assessment Platform")
page = st.sidebar.radio(
    "Navigate",
    [
        "📊 Cohort Overview",
        "🧠 Individual Assessment",
        "📝 Interactive Quiz",
        "🎯 Model Insights",
    ],
)

st.sidebar.divider()
st.sidebar.info(
    f"**Dataset:** {len(df)} students\n\n"
    f"**ML Model:** Random Forest\n\n"
    f"**Test Accuracy:** {model_acc:.1%}"
)

# --- Header ---
st.markdown('<div class="main-title">AI-Powered Student Skill Assessment</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Evaluate competencies, detect skill gaps against career benchmarks, and generate personalized learning plans.</div>',
    unsafe_allow_html=True,
)

# ==========================================
# PAGE 1: COHORT OVERVIEW
# ==========================================
if page == "📊 Cohort Overview":
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        selected_tracks = st.multiselect(
            "Filter by Target Track",
            options=sorted(df["Target_Track"].unique()),
            default=sorted(df["Target_Track"].unique()),
        )
    with col_f2:
        selected_years = st.multiselect(
            "Filter by Academic Year",
            options=sorted(df["Academic_Year"].unique()),
            default=sorted(df["Academic_Year"].unique()),
        )

    filtered = df[
        df["Target_Track"].isin(selected_tracks)
        & df["Academic_Year"].isin(selected_years)
    ]

    if filtered.empty:
        st.warning("No student records match the selected filters.")
        st.stop()

    # KPI Row
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Students", len(filtered))
    k2.metric("Avg Overall Score", f"{filtered['Overall_Score'].mean():.1f} / 100")
    k3.metric("Avg Study Hours/Wk", f"{filtered['Weekly_Study_Hours'].mean():.1f} hrs")
    adv_pct = (filtered["Readiness_Level"] == "Advanced").mean() * 100
    k4.metric("Advanced Readiness", f"{adv_pct:.1f}%")

    st.divider()

    # Charts Row
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Average Skill Scores Across Cohort")
        avg_skills = filtered[SKILL_COLUMNS].mean().sort_values(ascending=True)
        fig_bar = px.bar(
            x=avg_skills.values,
            y=[s.replace("_", " ") for s in avg_skills.index],
            orientation="h",
            labels={"x": "Average Score (0–100)", "y": "Skill"},
            color=avg_skills.values,
            color_continuous_scale="Tealgrn",
        )
        fig_bar.update_layout(height=360, showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig_bar, use_container_width=True)

    with c2:
        st.subheader("Readiness Level Distribution")
        level_counts = filtered["Readiness_Level"].value_counts().reindex(
            ["Beginner", "Intermediate", "Advanced"], fill_value=0
        )
        fig_pie = px.pie(
            names=level_counts.index,
            values=level_counts.values,
            hole=0.45,
            color=level_counts.index,
            color_discrete_map={
                "Beginner": "#E07A5F",
                "Intermediate": "#F2CC8F",
                "Advanced": "#3D9970",
            },
        )
        fig_pie.update_layout(height=360)
        st.plotly_chart(fig_pie, use_container_width=True)

    st.subheader("Cohort Data Explorer")
    st.dataframe(
        filtered.sort_values("Overall_Score", ascending=False),
        use_container_width=True,
        height=300,
    )

# ==========================================
# PAGE 2: INDIVIDUAL ASSESSMENT
# ==========================================
elif page == "🧠 Individual Assessment":
    st.subheader("Predict Readiness & Generate Personalized Skill Roadmap")
    mode = st.radio(
        "Input Mode",
        ["Manual Skill Entry", "Select Existing Student"],
        horizontal=True,
    )

    if mode == "Select Existing Student":
        chosen = st.selectbox(
            "Choose a Student",
            df["Student_ID"] + " - " + df["Name"] + " (" + df["Target_Track"] + ")",
        )
        sid = chosen.split(" - ")[0]
        rec = df[df["Student_ID"] == sid].iloc[0]
        default_track = rec["Target_Track"]
        default_skills = {s: float(rec[s]) for s in SKILL_COLUMNS}
        default_hours = float(rec["Weekly_Study_Hours"])
        default_projects = int(rec["Projects_Completed"])
        default_quiz = float(rec["Quiz_Average"])
    else:
        default_track = "Data Science & AI"
        default_skills = {s: 65.0 for s in SKILL_COLUMNS}
        default_hours = 12.0
        default_projects = 2
        default_quiz = 68.0

    target_track = st.selectbox(
        "Target Career Track",
        list(TRACK_BENCHMARKS.keys()),
        index=list(TRACK_BENCHMARKS.keys()).index(default_track),
    )

    st.markdown("**Adjust Skill Scores (0–100):**")
    sc1, sc2, sc3, sc4 = st.columns(4)
    student_scores = {}
    cols = [sc1, sc2, sc3, sc4]
    for idx, skill in enumerate(SKILL_COLUMNS):
        with cols[idx % 4]:
            student_scores[skill] = st.slider(
                skill.replace("_", " "),
                0.0,
                100.0,
                default_skills[skill],
                step=1.0,
            )

    h1, h2, h3 = st.columns(3)
    with h1:
        study_hours = st.slider("Weekly Study Hours", 1.0, 40.0, default_hours, step=0.5)
    with h2:
        projects = st.number_input("Projects Completed", 0, 20, default_projects)
    with h3:
        quiz_avg = st.slider("Recent Quiz Average (%)", 0.0, 100.0, default_quiz, step=1.0)

    # Build model input vector
    input_dict = dict(student_scores)
    input_dict["Weekly_Study_Hours"] = study_hours
    input_dict["Projects_Completed"] = projects
    input_dict["Quiz_Average"] = quiz_avg
    input_df = pd.DataFrame([input_dict])[feature_cols]

    # Predict readiness
    pred_label = model.predict(input_df)[0]
    pred_probs = model.predict_proba(input_df)[0]
    classes = list(model.classes_)
    confidence = max(pred_probs) * 100
    overall_avg = np.mean(list(student_scores.values()))

    st.divider()
    r1, r2, r3 = st.columns(3)
    r1.metric("Predicted Readiness", pred_label)
    r2.metric("Model Confidence", f"{confidence:.1f}%")
    r3.metric("Overall Skill Average", f"{overall_avg:.1f} / 100")

    # Radar Chart vs Track Benchmark
    gap_df = analyze_skill_gaps(student_scores, target_track)
    categories = [s.replace("_", " ") for s in SKILL_COLUMNS]
    student_vals = [student_scores[s] for s in SKILL_COLUMNS]
    bench_vals = [TRACK_BENCHMARKS[target_track][s] for s in SKILL_COLUMNS]

    col_rad, col_gap = st.columns([1.1, 1.2])
    with col_rad:
        st.subheader(f"Profile vs. {target_track}")
        fig_radar = go.Figure()
        fig_radar.add_trace(
            go.Scatterpolar(
                r=student_vals + [student_vals[0]],
                theta=categories + [categories[0]],
                fill="toself",
                name="Student",
                line_color="#2E86AB",
            )
        )
        fig_radar.add_trace(
            go.Scatterpolar(
                r=bench_vals + [bench_vals[0]],
                theta=categories + [categories[0]],
                fill="toself",
                name="Track Benchmark",
                line_color="#E07A5F",
            )
        )
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            height=400,
            showlegend=True,
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    with col_gap:
        st.subheader("Skill Gap Analysis & Action Plan")
        st.dataframe(
            gap_df[["Skill", "Your_Score", "Benchmark", "Gap", "Status", "Priority"]],
            use_container_width=True,
            height=240,
        )
        top_gaps = gap_df[gap_df["Gap"] > 0].head(3)
        if not top_gaps.empty:
            st.markdown("**Top Recommended Focus Areas:**")
            for _, row in top_gaps.iterrows():
                st.markdown(f"- **{row['Skill']}** (Gap: `{row['Gap']:.1f}` pts): {row['Recommendation']}")
        else:
            st.success("Great job! All skills meet or exceed the benchmark for this track.")

# ==========================================
# PAGE 3: INTERACTIVE QUIZ
# ==========================================
elif page == "📝 Interactive Quiz":
    st.subheader("Quick 8-Question Diagnostic Skill Check")
    st.caption("Answer one question per core competency to receive instant feedback and a skill breakdown.")

    with st.form("skill_quiz_form"):
        responses = {}
        for i, q in enumerate(QUIZ_BANK):
            st.markdown(f"**Q{i+1}. [{q['skill'].replace('_', ' ')}]** {q['question']}")
            responses[i] = st.radio(
                f"Select answer for Q{i+1}",
                q["options"],
                key=f"quiz_q_{i}",
                label_visibility="collapsed",
            )
            st.write("")
        submitted = st.form_submit_button("Submit & Score Quiz", type="primary")

    if submitted:
        correct_count = 0
        results = []
        for i, q in enumerate(QUIZ_BANK):
            is_correct = responses[i] == q["answer"]
            if is_correct:
                correct_count += 1
            results.append({
                "Skill": q["skill"].replace("_", " "),
                "Your Answer": responses[i],
                "Correct Answer": q["answer"],
                "Result": "✅ Correct" if is_correct else "❌ Review",
            })

        score_pct = (correct_count / len(QUIZ_BANK)) * 100
        st.divider()
        st.metric("Diagnostic Score", f"{correct_count} / {len(QUIZ_BANK)} ({score_pct:.0f}%)")
        if score_pct >= 80:
            st.success("Strong fundamentals! Try tackling an end-to-end capstone project next.")
        elif score_pct >= 50:
            st.info("Solid baseline. Focus on the skills marked 'Review' below.")
        else:
            st.warning("Good starting point—use the Individual Assessment tab to build a weekly study plan.")

        st.dataframe(pd.DataFrame(results), use_container_width=True)

# ==========================================
# PAGE 4: MODEL INSIGHTS
# ==========================================
elif page == "🎯 Model Insights":
    st.subheader("Machine Learning Model Performance & Feature Importance")
    st.write(
        "A **Random Forest Classifier** (`scikit-learn`) is trained automatically on startup "
        "using the local synthetic dataset to classify students into **Beginner**, **Intermediate**, "
        "or **Advanced** readiness levels."
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Algorithm", "RandomForestClassifier")
    m2.metric("Hold-Out Accuracy (20% test)", f"{model_acc:.2%}")
    m3.metric("Features Used", len(feature_cols))

    st.subheader("Feature Importance Ranking")
    imp_df = pd.DataFrame({
        "Feature": [f.replace("_", " ") for f in importances.index],
        "Importance": importances.values,
    }).sort_values("Importance", ascending=True)

    fig_imp = px.bar(
        imp_df,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale="Blues",
    )
    fig_imp.update_layout(height=420, coloraxis_showscale=False)
    st.plotly_chart(fig_imp, use_container_width=True)

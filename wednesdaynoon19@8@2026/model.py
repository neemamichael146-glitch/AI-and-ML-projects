import pandas as pt
import streamlit as st
import warnings
import plotly.express as px
 
warnings.filterwarnings("ignore")
 
# -----------------------------------------------------------------------
# PAGE CONFIG
# -----------------------------------------------------------------------
st.set_page_config(
    page_title="Student Performance Factors Dashboard",
    page_icon="🎓",
    layout="wide",
)
 
# -----------------------------------------------------------------------
# DATA LOADING & CLEANING (mirrors the cleaning steps in School_BI.ipynb)
# -----------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pt.read_csv("/home/missney/AI & ML BootCamp/wednesdaynoon19@8@2026/StudentPerformanceFactors(1).csv")
 
    # 1. Missing values -> fill with mode (same approach used in the notebook)
    for col in ["Teacher_Quality", "Parental_Education_Level", "Distance_from_Home"]:
        df[col] = df[col].fillna(df[col].mode()[0])
 
    # 2. Fix incorrect Exam_Score values above the 100 max
    df.loc[df["Exam_Score"] > 100, "Exam_Score"] = 100
 
    # 3. Derived column used across the dashboard
    df["Performance_Level"] = pt.cut(
        df["Exam_Score"],
        bins=[0, 59, 69, 79, 100],
        labels=["Fail", "Average", "Good", "Excellent"],
    )
    return df
 
 
df = load_data()
 
# -----------------------------------------------------------------------
# SIDEBAR FILTERS
# -----------------------------------------------------------------------
st.sidebar.header("🔎 Filter Students")
 
school_type = st.sidebar.multiselect(
    "School Type", options=sorted(df["School_Type"].unique()), default=list(df["School_Type"].unique())
)
gender = st.sidebar.multiselect(
    "Gender", options=sorted(df["Gender"].unique()), default=list(df["Gender"].unique())
)
parental_involvement = st.sidebar.multiselect(
    "Parental Involvement", options=sorted(df["Parental_Involvement"].unique()),
    default=list(df["Parental_Involvement"].unique())
)
teacher_quality = st.sidebar.multiselect(
    "Teacher Quality", options=sorted(df["Teacher_Quality"].unique()),
    default=list(df["Teacher_Quality"].unique())
)
motivation_level = st.sidebar.multiselect(
    "Motivation Level", options=sorted(df["Motivation_Level"].unique()),
    default=list(df["Motivation_Level"].unique())
)
peer_influence = st.sidebar.multiselect(
    "Peer Influence", options=sorted(df["Peer_Influence"].unique()),
    default=list(df["Peer_Influence"].unique())
)
 
attendance_range = st.sidebar.slider(
    "Attendance (%)",
    int(df["Attendance"].min()), int(df["Attendance"].max()),
    (int(df["Attendance"].min()), int(df["Attendance"].max()))
)
hours_range = st.sidebar.slider(
    "Hours Studied (weekly)",
    int(df["Hours_Studied"].min()), int(df["Hours_Studied"].max()),
    (int(df["Hours_Studied"].min()), int(df["Hours_Studied"].max()))
)
 
# Apply filters
mask = (
    df["School_Type"].isin(school_type)
    & df["Gender"].isin(gender)
    & df["Parental_Involvement"].isin(parental_involvement)
    & df["Teacher_Quality"].isin(teacher_quality)
    & df["Motivation_Level"].isin(motivation_level)
    & df["Peer_Influence"].isin(peer_influence)
    & df["Attendance"].between(*attendance_range)
    & df["Hours_Studied"].between(*hours_range)
)
fdf = df[mask]
 
# -----------------------------------------------------------------------
# HEADER & KPIs
# -----------------------------------------------------------------------
st.title("🎓 Student Performance Factors Dashboard")
st.caption("Explore how attendance, study habits, teacher quality, motivation and more relate to exam performance.")
 
if fdf.empty:
    st.warning("No students match the current filter selection. Please widen your filters.")
    st.stop()
 
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Students", f"{len(fdf):,}")
k2.metric("Avg Exam Score", f"{fdf['Exam_Score'].mean():.2f}")
k3.metric("Pass Rate (≥60)", f"{(fdf['Exam_Score'] >= 60).mean() * 100:.2f}%")
k4.metric("Avg Attendance", f"{fdf['Attendance'].mean():.2f}%")
k5.metric("Avg Study Hours", f"{fdf['Hours_Studied'].mean():.2f} hrs")
 
st.divider()
 
# -----------------------------------------------------------------------
# TABS
# -----------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Overview", "📈 Relationships", "🧑‍🏫 School & Teacher Factors", "🔬 Correlation"]
)
 
# ---- TAB 1: Overview ----
with tab1:
    c1, c2 = st.columns(2)
 
    with c1:
        fig = px.histogram(
            fdf, x="Exam_Score", nbins=25,
            title="Distribution of Exam Scores",
            color_discrete_sequence=["#4C78A8"]
        )
        st.plotly_chart(fig, use_container_width=True)
 
    with c2:
        perf_counts = fdf["Performance_Level"].value_counts().reindex(
            ["Fail", "Average", "Good", "Excellent"]
        ).reset_index()
        perf_counts.columns = ["Performance_Level", "Count"]
        fig = px.bar(
            perf_counts, x="Performance_Level", y="Count",
            title="Student Performance Levels",
            color="Performance_Level",
            category_orders={"Performance_Level": ["Fail", "Average", "Good", "Excellent"]}
        )
        st.plotly_chart(fig, use_container_width=True)
 
    c3, c4 = st.columns(2)
    with c3:
        fig = px.pie(
            fdf, names="Gender", title="Gender Distribution", hole=0.4
        )
        st.plotly_chart(fig, use_container_width=True)
    with c4:
        fig = px.box(
            fdf, x="School_Type", y="Exam_Score", color="School_Type",
            title="Exam Score Spread by School Type"
        )
        st.plotly_chart(fig, use_container_width=True)
 
# ---- TAB 2: Relationships ----
with tab2:
    c1, c2 = st.columns(2)
 
    with c1:
        attendance_score = fdf.groupby("Attendance")["Exam_Score"].mean().reset_index()
        fig = px.line(
            attendance_score, x="Attendance", y="Exam_Score", markers=True,
            title="Average Exam Score by Attendance"
        )
        st.plotly_chart(fig, use_container_width=True)
 
    with c2:
        hours_score = fdf.groupby("Hours_Studied")["Exam_Score"].mean().reset_index()
        fig = px.line(
            hours_score, x="Hours_Studied", y="Exam_Score", markers=True,
            title="Average Exam Score by Hours Studied"
        )
        st.plotly_chart(fig, use_container_width=True)
 
    c3, c4 = st.columns(2)
    with c3:
        fig = px.scatter(
            fdf, x="Hours_Studied", y="Exam_Score", color="Performance_Level",
            trendline=None, opacity=0.6,
            title="Hours Studied vs Exam Score (by Performance Level)"
        )
        st.plotly_chart(fig, use_container_width=True)
 
    with c4:
        fig = px.scatter(
            fdf, x="Previous_Scores", y="Exam_Score", color="Motivation_Level",
            opacity=0.6, title="Previous Scores vs Exam Score (by Motivation)"
        )
        st.plotly_chart(fig, use_container_width=True)
 
# ---- TAB 3: School & Teacher Factors ----
with tab3:
    factor_options = {
        "Teacher_Quality": "Teacher Quality",
        "Motivation_Level": "Motivation Level",
        "Parental_Involvement": "Parental Involvement",
        "Access_to_Resources": "Access to Resources",
        "Peer_Influence": "Peer Influence",
        "Family_Income": "Family Income",
        "Distance_from_Home": "Distance from Home",
        "Parental_Education_Level": "Parental Education Level",
        "Internet_Access": "Internet Access",
        "Extracurricular_Activities": "Extracurricular Activities",
    }
    chosen_factor = st.selectbox(
        "Choose a factor to compare against Exam Score", options=list(factor_options.keys()),
        format_func=lambda x: factor_options[x]
    )
    factor_score = fdf.groupby(chosen_factor)["Exam_Score"].mean().reset_index()
    fig = px.bar(
        factor_score, x=chosen_factor, y="Exam_Score", color=chosen_factor,
        title=f"Average Exam Score by {factor_options[chosen_factor]}"
    )
    st.plotly_chart(fig, use_container_width=True)
 
    c1, c2 = st.columns(2)
    with c1:
        fig = px.bar(
            fdf.groupby("Teacher_Quality")["Exam_Score"].mean().reset_index(),
            x="Teacher_Quality", y="Exam_Score", color="Teacher_Quality",
            title="Teacher Quality vs Exam Score"
        )
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.bar(
            fdf.groupby("Tutoring_Sessions")["Exam_Score"].mean().reset_index(),
            x="Tutoring_Sessions", y="Exam_Score",
            title="Tutoring Sessions vs Exam Score"
        )
        st.plotly_chart(fig, use_container_width=True)
 
# ---- TAB 4: Correlation ----
with tab4:
    numeric_cols = [
        "Hours_Studied", "Attendance", "Sleep_Hours", "Previous_Scores",
        "Tutoring_Sessions", "Physical_Activity", "Exam_Score"
    ]
    corr = fdf[numeric_cols].corr()
    fig = px.imshow(
        corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
        title="Correlation Between Numeric Factors and Exam Score"
    )
    st.plotly_chart(fig, use_container_width=True)
 
    st.markdown(
        "Values close to **1** indicate a strong positive relationship, values close to **-1** "
        "indicate a strong negative relationship, and values near **0** indicate little to no relationship."
    )
 
# -----------------------------------------------------------------------
# RAW DATA
# -----------------------------------------------------------------------
with st.expander("📄 View filtered data"):
    st.dataframe(fdf, use_container_width=True)
 



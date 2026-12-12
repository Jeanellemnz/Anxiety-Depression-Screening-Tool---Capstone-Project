import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st


# Page Setup & Deck-Matched Color Palette

st.set_page_config(
    page_title="Youth Mental Health Risk Screener | BDA 650",
    page_icon="📊",
    layout="wide",
)

PEACH_BG = "#FDECE0"  # Soft peachy-orange deck background
PLUM = "#9B2697"      # Anxiety
ORANGE = "#E06D2B"    # Depression
NAVY = "#1B365D"      # Screen Time / Gen Z
TEAL = "#1F7A8C"      # Gen Alpha / Secondary Accent

st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {PEACH_BG};
        color: #111827;
    }}
    [data-testid="stHeader"] {{
        background-color: {PEACH_BG};
    }}
    h1 {{
        font-size: 2.8rem !important;
        font-weight: 900 !important;
        color: #111827 !important;
        letter-spacing: -0.02em;
    }}
    h2, h3 {{
        font-size: 1.75rem !important;
        font-weight: 800 !important;
        color: #111827 !important;
    }}
    h4 {{
        font-size: 1.35rem !important;
        font-weight: 800 !important;
        color: #111827 !important;
    }}
    p, .stMarkdown, .stMarkdown p {{
        font-size: 1.12rem !important;
        color: #111827 !important;
    }}
    [data-testid="stWidgetLabel"] p {{
        font-size: 1.15rem !important;
        font-weight: 700 !important;
        color: #111827 !important;
    }}
    [data-testid="stCaptionContainer"] p {{
        font-size: 1.02rem !important;
        font-weight: 600 !important;
        color: #334155 !important;
    }}
    div[role="radiogroup"] label p {{
        font-size: 1.08rem !important;
        font-weight: 700 !important;
        color: #111827 !important;
    }}
    div[data-baseweb="select"] > div {{
        font-size: 1.08rem !important;
        font-weight: 600 !important;
        background-color: #FFFFFF !important;
        border-color: #F3CBB0 !important;
    }}
    [data-testid="stExpander"] {{
        background-color: #FFFFFF;
        border-radius: 10px;
        border: 1px solid #F3CBB0;
    }}
    [data-testid="stExpander"] summary p {{
        font-size: 1.1rem !important;
        font-weight: 700 !important;
        color: #111827 !important;
    }}
    .preset-desc {{
        background-color: #FFFFFF;
        border-left: 6px solid {NAVY};
        border-top: 1px solid #F3CBB0;
        border-right: 1px solid #F3CBB0;
        border-bottom: 1px solid #F3CBB0;
        border-radius: 10px;
        padding: 12px 18px;
        margin-top: 8px;
        font-size: 1.08rem;
        line-height: 1.45;
        color: #111827;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.05);
    }}
    .risk-card {{
        background-color: #FFFFFF;
        border: 1px solid #F3CBB0;
        border-radius: 12px;
        padding: 20px 22px;
        margin-bottom: 12px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06);
    }}
    .anx-card {{ border-top: 6px solid {PLUM}; }}
    .dep-card {{ border-top: 6px solid {ORANGE}; }}
    .card-title {{
        font-size: 1.2rem;
        font-weight: 800;
        color: #111827;
        margin-bottom: 4px;
    }}
    .big-num-anx {{
        font-size: 3.1rem;
        font-weight: 900;
        color: {PLUM};
        line-height: 1.1;
        margin: 6px 0;
    }}
    .big-num-dep {{
        font-size: 3.1rem;
        font-weight: 900;
        color: {ORANGE};
        line-height: 1.1;
        margin: 6px 0;
    }}
    .status-line {{
        font-size: 1.1rem;
        font-weight: 700;
        color: #111827;
        margin: 6px 0;
    }}
    .sub-meta {{
        font-size: 1.02rem;
        font-weight: 600;
        color: #334155;
        margin: 2px 0;
    }}
    .job1-card {{
        border-left: 6px solid {NAVY};
        background-color: #FFFFFF;
        padding: 18px 20px;
        border-radius: 10px;
        font-size: 1.08rem;
        line-height: 1.5;
        color: #111827;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.05);
    }}
    .job2-card {{
        border-left: 6px solid {TEAL};
        background-color: #FFFFFF;
        padding: 18px 20px;
        border-radius: 10px;
        font-size: 1.08rem;
        line-height: 1.5;
        color: #111827;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.05);
    }}
    hr {{
        border-color: #F3CBB0 !important;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# Load Trained Model 4 Tier 2 Clinical Bundle

bundle = joblib.load("model4_clinic_bundle.joblib")
CUT_ANX = bundle["cut_anx"] * 100.0
CUT_DEP = bundle["cut_dep"] * 100.0
BASE_ANX = 17.59
BASE_DEP = 8.24
SURVEY_YEAR = 2025


# Survey Option Maps & 1-Click Panel Demo Scenarios

SEX_MAP = {"Male": 0.0, "Female": 1.0}

SCREEN_MAP = {
    "Less than 1 hour/day": 1.0,
    "1 hour/day": 2.0,
    "2 hours/day": 3.0,
    "3 hours/day": 4.0,
    "4+ hours/day (Guardrail Zone)": 5.0,
}

FRIEND_MAP = {
    "No difficulty": 1.0,
    "A little difficulty": 2.0,
    "A lot of difficulty": 3.0,
}

BULLIED_MAP = {
    "Never": 1.0,
    "1–2 times per year": 2.0,
    "1–2 times per month": 3.0,
    "1–2 times per week": 4.0,
    "Almost every day": 5.0,
}

YN_MAP = {"No": 0.0, "Yes": 1.0}

PHYS_MAP = {
    "0 days/week": 1.0,
    "1–3 days/week": 2.0,
    "4–6 days/week": 3.0,
    "Every day": 4.0,
}

SLEEP_MAP = {
    "Less than 6 hours": 1.0,
    "6 hours": 2.0,
    "7 hours": 3.0,
    "8 hours": 4.0,
    "9 hours": 5.0,
    "10 hours": 6.0,
    "11 or more hours": 7.0,
}

BMI_MAP = {
    "Underweight": 1.0,
    "Healthy weight": 2.0,
    "Overweight": 3.0,
    "Obese": 4.0,
}

COHORT_MAP = {
    1: "Gen Z (Born 1997–2012)",
    0: "Gen Alpha (Born 2013–2025)",
}

TIER_MAP = {
    0: "🟢 Below Screening Cutoff (Low Risk)",
    1: "🟡 Flagged — Screen at Routine Checkup",
    2: "🔴 High Priority — Clinical Follow-Up",
}

PRESETS = {
    "Healthy Baseline (Age 10)": {
        "age": 10, "sex_idx": 0, "screen_idx": 1, "friend_idx": 0,
        "bullied_idx": 0, "behav_idx": 0, "learn_idx": 0,
        "desc": (
            "10-year-old boy (Gen Alpha) with 1 hr/day of screen time and no social or clinical risk factors — "
            "serves as the low-risk baseline anchor."
        ),
    },
    "Screen-Heavy Teen (4+ hrs, No Other Risks)": {
        "age": 15, "sex_idx": 1, "screen_idx": 4, "friend_idx": 0,
        "bullied_idx": 0, "behav_idx": 0, "learn_idx": 0,
        "desc": (
            "15-year-old girl (Gen Z) with 4+ hrs/day of screen time, but strong friendships, no bullying, and no "
            "clinical history — isolates screen exposure alone (triggers Job 1 teen guardrails)."
        ),
    },
    "Social & Clinical Risk (<1 hr Screen)": {
        "age": 15, "sex_idx": 1, "screen_idx": 0, "friend_idx": 2,
        "bullied_idx": 3, "behav_idx": 1, "learn_idx": 0,
        "desc": (
            "15-year-old girl (Gen Z) with under 1 hr/day of screen time, but severe difficulty making friends, "
            "weekly bullying, and behavioral/conduct history — shows why social & clinical clues drive Job 2 screening."
        ),
    },
    "High-Risk Teen (All Risk Factors)": {
        "age": 16, "sex_idx": 1, "screen_idx": 4, "friend_idx": 2,
        "bullied_idx": 3, "behav_idx": 1, "learn_idx": 1,
        "desc": (
            "16-year-old girl (Gen Z) combining 4+ hrs/day of screen time with peer isolation, weekly bullying, "
            "behavioral issues, and a learning disability — triggers both Job 1 guardrails and Job 2 high-priority follow-up."
        ),
    },
}


# Header & 1-Click Panel Demo Selector

st.title("Youth Mental Health Risk Screener")
st.caption(
    "BDA 650 Capstone Prototype | Powered by Model 4 Tier 2 Clinical Gradient Boosting "
    "(NSCH 2018–2025, N = 222,338 | Val AUC: 80.9% Anxiety / 87.4% Depression) | "
    "Jeanelle Zabula & Delysia McAllister"
)

preset_name = st.radio(
    "1-Click Panel Demo Scenarios (pick a profile, or adjust any answer on the left):",
    list(PRESETS.keys()),
    horizontal=True,
)
p = PRESETS[preset_name]

st.markdown(
    f'<div class="preset-desc"><strong>Selected Scenario:</strong> {p["desc"]}</div>',
    unsafe_allow_html=True,
)

st.divider()


# Main Layout: Survey Inputs (Left) | Live Dashboard (Right)

left_col, right_col = st.columns([1.0, 1.55], gap="large")

with left_col:
    st.subheader("Quick Intake Survey (Top 7 Clues)")

    age = st.slider(
        "Child Age (years)",
        min_value=6,
        max_value=17,
        value=p["age"],
        key=f"age_{preset_name}",
    )
    birth_year = int(SURVEY_YEAR - age)
    genz_bin = int(birth_year <= 2012)
    st.caption(f"Cohort: **{COHORT_MAP[genz_bin]}** (Birth Year: {birth_year})")

    sex_label = st.radio(
        "Biological Sex",
        list(SEX_MAP.keys()),
        index=p["sex_idx"],
        horizontal=True,
    )
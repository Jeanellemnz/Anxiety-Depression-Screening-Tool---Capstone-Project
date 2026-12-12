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


# Survey Option Maps & 1-Click Panel Demo Scenarios (Boys & Girls)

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
    "Healthy Baseline (Age 10 — Boy)": {
        "age": 10, "sex_idx": 0, "screen_idx": 1, "friend_idx": 0,
        "bullied_idx": 0, "behav_idx": 0, "learn_idx": 0,
        "desc": (
            "10-year-old boy (Gen Alpha) with 1 hr/day of screen time and no social or clinical risk factors."
        ),
    },
    "Healthy Baseline (Age 10 — Girl)": {
        "age": 10, "sex_idx": 1, "screen_idx": 1, "friend_idx": 0,
        "bullied_idx": 0, "behav_idx": 0, "learn_idx": 0,
        "desc": (
            "10-year-old girl (Gen Alpha) with 1 hr/day of screen time and no social or clinical risk factors."
        ),
    },
    "Screen-Heavy Teen (4+ hrs, No Other Risks — Boy)": {
        "age": 15, "sex_idx": 0, "screen_idx": 4, "friend_idx": 0,
        "bullied_idx": 0, "behav_idx": 0, "learn_idx": 0,
        "desc": (
            "15-year-old boy (Gen Z) with 4+ hrs/day of screen time, but strong friendships, no bullying, and no "
            "clinical history."
        ),
    },
    "Screen-Heavy Teen (4+ hrs, No Other Risks — Girl)": {
        "age": 15, "sex_idx": 1, "screen_idx": 4, "friend_idx": 0,
        "bullied_idx": 0, "behav_idx": 0, "learn_idx": 0,
        "desc": (
            "15-year-old girl (Gen Z) with 4+ hrs/day of screen time, but strong friendships, no bullying, and no "
            "clinical history."
        ),
    },
    "Social & Clinical Risk (<1 hr Screen — Boy)": {
        "age": 15, "sex_idx": 0, "screen_idx": 0, "friend_idx": 2,
        "bullied_idx": 3, "behav_idx": 1, "learn_idx": 0,
        "desc": (
            "15-year-old boy (Gen Z) with under 1 hr/day of screen time, but severe difficulty making friends, "
            "weekly bullying, and behavioral/conduct history."
        ),
    },
    "Social & Clinical Risk (<1 hr Screen — Girl)": {
        "age": 15, "sex_idx": 1, "screen_idx": 0, "friend_idx": 2,
        "bullied_idx": 3, "behav_idx": 1, "learn_idx": 0,
        "desc": (
            "15-year-old girl (Gen Z) with under 1 hr/day of screen time, but severe difficulty making friends, "
            "weekly bullying, and behavioral/conduct history."
        ),
    },
    "High-Risk Teen (All Risk Factors — Boy)": {
        "age": 16, "sex_idx": 0, "screen_idx": 4, "friend_idx": 2,
        "bullied_idx": 3, "behav_idx": 1, "learn_idx": 1,
        "desc": (
            "16-year-old boy (Gen Z) combining 4+ hrs/day of screen time with peer isolation, weekly bullying, "
            "behavioral issues, and a learning disability."
        ),
    },
    "High-Risk Teen (All Risk Factors — Girl)": {
        "age": 16, "sex_idx": 1, "screen_idx": 4, "friend_idx": 2,
        "bullied_idx": 3, "behav_idx": 1, "learn_idx": 1,
        "desc": (
            "16-year-old girl (Gen Z) combining 4+ hrs/day of screen time with peer isolation, weekly bullying, "
            "behavioral issues, and a learning disability."
        ),
    },
}


# Header & 1-Click Panel Demo Selector

st.title("Youth Mental Health Risk Screener")
st.caption(
    "BDA 650 Capstone Prototype | Powered by Model 4 Tier 2 Clinical Gradient Boosting "
    "(NSCH 2018–2025 | Screening Accuracy (AUC): 80.9% Anxiety / 87.4% Depression) | "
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
        key=f"sex_{preset_name}",
    )

    st.markdown("**Social Clues (Top Predictors)**")
    friend_label = st.selectbox(
        "Trouble Making or Keeping Friends",
        list(FRIEND_MAP.keys()),
        index=p["friend_idx"],
        key=f"friend_{preset_name}",
    )

    bullied_label = st.selectbox(
        "Being Bullied (Past 12 Months)",
        list(BULLIED_MAP.keys()),
        index=p["bullied_idx"],
        key=f"bullied_{preset_name}",
    )

    st.markdown("**Clinical History Clues**")
    c1, c2 = st.columns(2)
    with c1:
        behav_label = st.radio(
            "Behavioral / Conduct Problems?",
            list(YN_MAP.keys()),
            index=p["behav_idx"],
            horizontal=True,
            key=f"behav_{preset_name}",
        )
    with c2:
        learn_label = st.radio(
            "Learning Disability?",
            list(YN_MAP.keys()),
            index=p["learn_idx"],
            horizontal=True,
            key=f"learn_{preset_name}",
        )

    st.markdown("**Digital Exposure**")
    screen_label = st.selectbox(
        "Daily Recreational Screen Time",
        list(SCREEN_MAP.keys()),
        index=p["screen_idx"],
        key=f"screen_{preset_name}",
    )

    with st.expander("Optional: Adjust Background Factors (U.S. Median Defaults)", expanded=False):
        phys_label = st.selectbox(
            "Physical Activity (Days/Week with 1+ Hr Exercise)",
            list(PHYS_MAP.keys()),
            index=2,
            key=f"phys_{preset_name}",
        )
        sleep_label = st.selectbox(
            "Hours of Sleep per Night",
            list(SLEEP_MAP.keys()),
            index=4,
            key=f"sleep_{preset_name}",
        )
        bmi_label = st.selectbox(
            "BMI Category",
            list(BMI_MAP.keys()),
            index=1,
            key=f"bmi_{preset_name}",
        )
        repeated_label = st.radio(
            "Ever Repeated a Grade?",
            list(YN_MAP.keys()),
            index=0,
            horizontal=True,
            key=f"rep_{preset_name}",
        )


# Map All 13 Inputs & Run Full Model 4 Tier 2 Clinical Inference

female = SEX_MAP[sex_label]
screentime = SCREEN_MAP[screen_label]
makefriend = FRIEND_MAP[friend_label]
bullied = BULLIED_MAP[bullied_label]
behav_prob = YN_MAP[behav_label]
learn_dis = YN_MAP[learn_label]
physactiv = PHYS_MAP[phys_label]
hoursleep = SLEEP_MAP[sleep_label]
bmiclass = BMI_MAP[bmi_label]
repeated = YN_MAP[repeated_label]

row_full = pd.DataFrame([{
    "SCREENTIME": screentime,
    "PHYSACTIV": physactiv,
    "HOURSLEEP": hoursleep,
    "BMICLASS": bmiclass,
    "BULLIED_R": bullied,
    "MAKEFRIEND": makefriend,
    "REPEATED_BIN": repeated,
    "FEMALE_BIN": female,
    "AGE": int(age),
    "GENZ_BIN": int(genz_bin),
    "SURVEY_YEAR": int(SURVEY_YEAR),
    "LEARN_DIS_BIN": learn_dis,
    "BEHAV_PROB_BIN": behav_prob,
}])[bundle["clinic_features"]]

anx_prob = float(bundle["anx_full"].predict_proba(row_full)[0, 1] * 100.0)
dep_prob = float(bundle["dep_full"].predict_proba(row_full)[0, 1] * 100.0)

anx_status = TIER_MAP[int(anx_prob >= CUT_ANX) + int(anx_prob >= CUT_ANX * 1.5)]
dep_status = TIER_MAP[int(dep_prob >= CUT_DEP) + int(dep_prob >= CUT_DEP * 1.5)]


# Live Dashboard Output (Right Column)

with right_col:
    st.subheader("Estimated Risk")

    m1, m2 = st.columns(2)
    with m1:
        st.markdown(
            f"""
            <div class="risk-card anx-card">
                <div class="card-title">Estimated Anxiety Risk</div>
                <div class="big-num-anx">{anx_prob:.1f}%</div>
                <div class="status-line">{anx_status}</div>
                <div class="sub-meta">vs. U.S. avg ({BASE_ANX:.1f}%): <strong>{anx_prob - BASE_ANX:+.1f} pp</strong> | Screening Cutoff: {CUT_ANX:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(max(int(round(anx_prob)), 0), 100))

    with m2:
        st.markdown(
            f"""
            <div class="risk-card dep-card">
                <div class="card-title">Estimated Depression Risk</div>
                <div class="big-num-dep">{dep_prob:.1f}%</div>
                <div class="status-line">{dep_status}</div>
                <div class="sub-meta">vs. U.S. avg ({BASE_DEP:.1f}%): <strong>{dep_prob - BASE_DEP:+.1f} pp</strong> | Screening Cutoff: {CUT_DEP:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(max(int(round(dep_prob)), 0), 100))

    # Live Chart: Full Model 4 Risk vs. Screening Cutoff
    st.markdown("#### Predicted Risk vs. Clinical Screening Cutoff")
    fig_bar, ax_bar = plt.subplots(figsize=(8.6, 3.0), dpi=150)
    fig_bar.patch.set_facecolor("#FFFFFF")
    ax_bar.set_facecolor("#FFFFFF")

    y_pos = np.array([1.0, 0.0])
    bar_h = 0.48

    ax_bar.barh(y_pos, [anx_prob, dep_prob], height=bar_h, color=[PLUM, ORANGE], zorder=3)

    ax_bar.vlines(CUT_ANX, 0.65, 1.35, colors=NAVY, linestyles="--", linewidth=2.2, zorder=4)
    ax_bar.vlines(CUT_DEP, -0.35, 0.35, colors=NAVY, linestyles="--", linewidth=2.2, zorder=4)

    ax_bar.text(
        CUT_ANX, 1.38, f"Cutoff: {CUT_ANX:.1f}%",
        ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=NAVY,
    )
    ax_bar.text(
        CUT_DEP, -0.38, f"Cutoff: {CUT_DEP:.1f}%",
        ha="center", va="top", fontsize=10.5, fontweight="bold", color=NAVY,
    )

    ax_bar.text(
        anx_prob + 1.5, 1.0, f"{anx_prob:.1f}%",
        va="center", fontsize=13, fontweight="bold", color=PLUM, zorder=6,
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.85),
    )
    ax_bar.text(
        dep_prob + 1.5, 0.0, f"{dep_prob:.1f}%",
        va="center", fontsize=13, fontweight="bold", color=ORANGE, zorder=6,
        bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.85),
    )

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(["Anxiety", "Depression"], fontsize=13, fontweight="bold", color="#111827")
    ax_bar.set_ylim(-0.68, 1.68)
    ax_bar.tick_params(axis="x", labelsize=11, colors="#111827")
    ax_bar.set_xlim(0, min(115, max(anx_prob, dep_prob, CUT_ANX, 25) + 18))
    ax_bar.set_xlabel("Predicted Risk (%) — Dashed Line = Model 4 Optimal Screening Cutoff (Youden's J)", fontsize=11, fontweight="bold", color="#111827", labelpad=8)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    fig_bar.tight_layout()
    st.pyplot(fig_bar, use_container_width=True)
    plt.close(fig_bar)

    # Tailored Two-Job Action Plan
    st.markdown("#### Recommended Two-Job Action Plan")
    j1, j2 = st.columns(2)

    job1_code = int(age >= 12) + int((age >= 12) and (screentime >= 4))
    job1_messages = {
        0: (
            "<strong>Job 1 — Preventing Harm (Early Habit Building):</strong> "
            "Under age 12, screen time shows smaller immediate risk slopes. Focus on healthy sleep, "
            "offline play, and family screen boundaries ahead of the teen transition."
        ),
        1: (
            "<strong>Job 1 — Preventing Harm (Teen On Track):</strong> "
            "Screen use is currently below the 4-hour daily threshold. Maintain evening screen "
            "guardrails and physical activity habits through adolescence."
        ),
        2: (
            "<strong>Job 1 — Preventing Harm (4+ Hr Guardrail Active):</strong> "
            "Teen is at or approaching the 4-hour daily threshold where our causal model shows sharp "
            "Gen Z anxiety (+6.4 pts) and depression (+5.1 pts) jumps. Apply default 4-hour teen guardrails."
        ),
    }

    flag_checks = pd.Series({
        "trouble making friends": makefriend >= 2,
        "bullying exposure": bullied >= 2,
        "behavioral/conduct history": behav_prob == 1,
        "learning disability": learn_dis == 1,
    })
    active_flag_text = ", ".join(flag_checks[flag_checks].index.tolist()) or "age and baseline profile"

    job2_code = int((anx_prob >= CUT_ANX) or (dep_prob >= CUT_DEP))
    job2_messages = {
        0: (
            "<strong>Job 2 — Spotting Risk (Below Cutoff):</strong> "
            "Social and clinical clues currently point to low risk. Continue routine well-child checkups "
            "monitoring friendships, bullying, and emotional well-being."
        ),
        1: (
            f"<strong>Job 2 — Spotting Risk (Flagged Above Cutoff):</strong> "
            f"Elevated risk is driven primarily by <strong>{active_flag_text}</strong>. "
            "Recommend a proactive pediatric mental-health screen and early counseling support."
        ),
    }

    with j1:
        st.markdown(f'<div class="job1-card">{job1_messages[job1_code]}</div>', unsafe_allow_html=True)
    with j2:
        st.markdown(f'<div class="job2-card">{job2_messages[job2_code]}</div>', unsafe_allow_html=True)

st.divider()
st.caption(
    "Disclaimer: This Capstone prototype is for panel demonstration only. It is not a clinical diagnostic tool. "
    "Probabilities reflect calibrated Model 4 Tier 2 Gradient Boosting scores trained on U.S. Census NSCH (2018–2025)."
)
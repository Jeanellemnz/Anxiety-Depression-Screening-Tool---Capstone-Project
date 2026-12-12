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

PLUM = "#9B2697"      # Anxiety
ORANGE = "#E06D2B"    # Depression
NAVY = "#1B365D"      # Screen Time / Gen Z
TEAL = "#1F7A8C"      # Gen Alpha / Secondary Accent
GRAY = "#A6A6A6"      # Without Screen Time

st.markdown(
    f"""
    <style>
    .stApp {{ background-color: #FFFFFF; color: #111827; }}
    .risk-card {{
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }}
    .anx-card {{ border-top: 5px solid {PLUM}; }}
    .dep-card {{ border-top: 5px solid {ORANGE}; }}
    .job1-card {{ border-left: 5px solid {NAVY}; background-color: #F8FAFC; padding: 14px 16px; border-radius: 8px; }}
    .job2-card {{ border-left: 5px solid {TEAL}; background-color: #F8FAFC; padding: 14px 16px; border-radius: 8px; }}
    .big-num-anx {{ font-size: 2.3rem; font-weight: 800; color: {PLUM}; margin: 2px 0; }}
    .big-num-dep {{ font-size: 2.3rem; font-weight: 800; color: {ORANGE}; margin: 2px 0; }}
    .sub-meta {{ font-size: 0.88rem; color: #475569; margin: 2px 0; }}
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


# Survey Option Maps & 1-Click Panel Demo 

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
    },
    "Screen-Heavy Teen (4+ hrs, No Flags)": {
        "age": 15, "sex_idx": 1, "screen_idx": 4, "friend_idx": 0,
        "bullied_idx": 0, "behav_idx": 0, "learn_idx": 0,
    },
    "Social & Clinical Risk (<1 hr Screen)": {
        "age": 15, "sex_idx": 1, "screen_idx": 0, "friend_idx": 2,
        "bullied_idx": 3, "behav_idx": 1, "learn_idx": 0,
    },
    "High-Risk Flagged Teen (All Clues)": {
        "age": 16, "sex_idx": 1, "screen_idx": 4, "friend_idx": 2,
        "bullied_idx": 3, "behav_idx": 1, "learn_idx": 1,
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

st.divider()


# Main Layout: Survey Inputs (Left) | Live Dashboard (Right)

left_col, right_col = st.columns([1.0, 1.65], gap="large")

with left_col:
    st.subheader("Quick Intake Survey (Top 7 Clues)")

    age = st.slider(
        "Child Age (years)",
        min_value=6,
        max_value=17,
        value=p["age"],
        key=f"age_{preset_name}",
    )
    cohort_box = st.empty()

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
            "Physical Activity (60+ min/day)",
            list(PHYS_MAP.keys()),
            index=2,
            key=f"phys_{preset_name}",
        )
        hoursleep = st.slider(
            "Nightly Sleep Bracket (1 = Lowest / <6 hrs, 7 = Highest / 11+ hrs)",
            min_value=1,
            max_value=7,
            value=5,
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
        survey_year = st.slider(
            "Survey Year",
            min_value=2018,
            max_value=2025,
            value=2025,
            key=f"year_{preset_name}",
        )


# Map All 13 Inputs & Run Model 4 Tier 2 Clinical Inference

birth_year = int(survey_year - age)
genz_bin = int(birth_year <= 2012)
cohort_box.caption(f"Cohort: **{COHORT_MAP[genz_bin]}** (Birth Year: {birth_year})")

female = SEX_MAP[sex_label]
screentime = SCREEN_MAP[screen_label]
makefriend = FRIEND_MAP[friend_label]
bullied = BULLIED_MAP[bullied_label]
behav_prob = YN_MAP[behav_label]
learn_dis = YN_MAP[learn_label]
physactiv = PHYS_MAP[phys_label]
bmiclass = BMI_MAP[bmi_label]
repeated = YN_MAP[repeated_label]

row_full = pd.DataFrame([{
    "SCREENTIME": screentime,
    "PHYSACTIV": physactiv,
    "HOURSLEEP": float(hoursleep),
    "BMICLASS": bmiclass,
    "BULLIED_R": bullied,
    "MAKEFRIEND": makefriend,
    "REPEATED_BIN": repeated,
    "FEMALE_BIN": female,
    "AGE": int(age),
    "GENZ_BIN": int(genz_bin),
    "SURVEY_YEAR": int(survey_year),
    "LEARN_DIS_BIN": learn_dis,
    "BEHAV_PROB_BIN": behav_prob,
}])[bundle["clinic_features"]]

row_noscr = row_full[bundle["clinic_noscreen"]]

anx_prob = float(bundle["anx_full"].predict_proba(row_full)[0, 1] * 100.0)
dep_prob = float(bundle["dep_full"].predict_proba(row_full)[0, 1] * 100.0)

anx_noscr = float(bundle["anx_noscr"].predict_proba(row_noscr)[0, 1] * 100.0)
dep_noscr = float(bundle["dep_noscr"].predict_proba(row_noscr)[0, 1] * 100.0)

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
                <div class="sub-meta"><strong>Estimated Anxiety Risk</strong></div>
                <div class="big-num-anx">{anx_prob:.1f}%</div>
                <div class="sub-meta">{anx_status}</div>
                <div class="sub-meta">vs. U.S. avg ({BASE_ANX:.1f}%): <strong>{anx_prob - BASE_ANX:+.1f} pp</strong> | Cutoff: {CUT_ANX:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(max(int(round(anx_prob)), 0), 100))

    with m2:
        st.markdown(
            f"""
            <div class="risk-card dep-card">
                <div class="sub-meta"><strong>Estimated Depression Risk</strong></div>
                <div class="big-num-dep">{dep_prob:.1f}%</div>
                <div class="sub-meta">{dep_status}</div>
                <div class="sub-meta">vs. U.S. avg ({BASE_DEP:.1f}%): <strong>{dep_prob - BASE_DEP:+.1f} pp</strong> | Cutoff: {CUT_DEP:.1f}%</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(max(int(round(dep_prob)), 0), 100))

    # Live Chart 1: With vs. Without Screen Time
    st.markdown("#### Live Screening Check: With vs. Without Screen Time")
    fig_bar, ax_bar = plt.subplots(figsize=(8.2, 2.3), dpi=140)
    y_pos = np.array([1.0, 0.0])
    bar_h = 0.32

    ax_bar.barh(y_pos + bar_h / 2, [anx_prob, dep_prob], height=bar_h, color=[PLUM, ORANGE], label="With Screen Time")
    ax_bar.barh(y_pos - bar_h / 2, [anx_noscr, dep_noscr], height=bar_h, color=GRAY, label="Without Screen Time")

    ax_bar.text(anx_prob + 1.2, 1.0 + bar_h / 2, f"{anx_prob:.1f}% (With)", va="center", fontsize=8.8, fontweight="bold", color=PLUM)
    ax_bar.text(anx_noscr + 1.2, 1.0 - bar_h / 2, f"{anx_noscr:.1f}% (Without)", va="center", fontsize=8.8, fontweight="bold", color="#64748B")
    ax_bar.text(dep_prob + 1.2, 0.0 + bar_h / 2, f"{dep_prob:.1f}% (With)", va="center", fontsize=8.8, fontweight="bold", color=ORANGE)
    ax_bar.text(dep_noscr + 1.2, 0.0 - bar_h / 2, f"{dep_noscr:.1f}% (Without)", va="center", fontsize=8.8, fontweight="bold", color="#64748B")

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(["Anxiety", "Depression"], fontsize=10, fontweight="bold")
    ax_bar.set_xlim(0, min(115, max(anx_prob, dep_prob, anx_noscr, dep_noscr, 25) + 22))
    ax_bar.set_xlabel("Predicted Risk (%) — Dropping Screen Time Barely Shifts Screening Scores")
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)
    ax_bar.grid(axis="x", linestyle="--", alpha=0.35)
    fig_bar.tight_layout()
    st.pyplot(fig_bar, use_container_width=True)
    plt.close(fig_bar)

    # Live Chart 2: What-If Screen-Time Curve
    st.markdown("#### What-If Curve: How Daily Screen Hours Shift This Child's Risk")
    hours_grid = np.array([1, 2, 3, 4, 5])
    hour_labels = ["<1 hr", "1 hr", "2 hrs", "3 hrs", "4+ hrs"]

    curve_df = pd.concat([row_full] * 5, ignore_index=True)
    curve_df["SCREENTIME"] = [1.0, 2.0, 3.0, 4.0, 5.0]
    anx_curve = bundle["anx_full"].predict_proba(curve_df)[:, 1] * 100.0
    dep_curve = bundle["dep_full"].predict_proba(curve_df)[:, 1] * 100.0

    fig_line, ax = plt.subplots(figsize=(8.2, 3.3), dpi=140)
    ax.axvspan(4, 5.2, color="#FEF3C7", alpha=0.55, label="4+ hr Guardrail Zone")
    ax.plot(hours_grid, anx_curve, marker="o", linewidth=2.5, color=PLUM, label="Anxiety Risk (%)")
    ax.plot(hours_grid, dep_curve, marker="s", linewidth=2.5, color=ORANGE, label="Depression Risk (%)")

    ax.axhline(CUT_ANX, linestyle=":", linewidth=1.2, color=PLUM, alpha=0.65)
    ax.axhline(CUT_DEP, linestyle=":", linewidth=1.2, color=ORANGE, alpha=0.65)

    ax.scatter([screentime], [anx_prob], s=110, color=PLUM, edgecolor="black", zorder=5)
    ax.scatter([screentime], [dep_prob], s=110, color=ORANGE, edgecolor="black", zorder=5)

    ax.annotate(f"{anx_curve[0]:.1f}%", (1, anx_curve[0]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color=PLUM)
    ax.annotate(f"{anx_curve[1]:.1f}%", (2, anx_curve[1]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color=PLUM)
    ax.annotate(f"{anx_curve[2]:.1f}%", (3, anx_curve[2]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color=PLUM)
    ax.annotate(f"{anx_curve[3]:.1f}%", (4, anx_curve[3]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color=PLUM)
    ax.annotate(f"{anx_curve[4]:.1f}%", (5, anx_curve[4]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color=PLUM)

    ax.annotate(f"{dep_curve[0]:.1f}%", (1, dep_curve[0]), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, fontweight="bold", color=ORANGE)
    ax.annotate(f"{dep_curve[1]:.1f}%", (2, dep_curve[1]), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, fontweight="bold", color=ORANGE)
    ax.annotate(f"{dep_curve[2]:.1f}%", (3, dep_curve[2]), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, fontweight="bold", color=ORANGE)
    ax.annotate(f"{dep_curve[3]:.1f}%", (4, dep_curve[3]), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, fontweight="bold", color=ORANGE)
    ax.annotate(f"{dep_curve[4]:.1f}%", (5, dep_curve[4]), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, fontweight="bold", color=ORANGE)

    ax.set_xticks(hours_grid)
    ax.set_xticklabels(hour_labels)
    ax.set_xlim(0.7, 5.3)
    top_y = max(float(np.max(anx_curve)), float(np.max(dep_curve))) + 14
    ax.set_ylim(0, min(105, max(30, top_y)))
    ax.set_ylabel("Predicted Risk (%)")
    ax.set_xlabel("Daily Recreational Screen Time (Dotted Lines = Model 4 Screening Cutoffs)")
    ax.legend(frameon=True, facecolor="white", loc="upper left", fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig_line.tight_layout()
    st.pyplot(fig_line, use_container_width=True)
    plt.close(fig_line)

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
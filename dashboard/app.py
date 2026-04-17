"""
Streamlit dashboard - BRFSS 2023 Frequent Mental Distress stacking ensemble.

Run:  streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"

st.set_page_config(
    page_title="Mental-Health Distress Predictor | BRFSS 2023",
    layout="wide",
    page_icon="🧠",
)

st.title("Predicting Frequent Mental Distress")
st.caption(
    "LLM + Gradient Boosting stacking ensemble on the CDC BRFSS 2023 "
    "survey (433K adult respondents, released Feb 2025)"
)

# ---------- Load artefacts ----------
@st.cache_data(show_spinner=False)
def load_all():
    df = pd.read_parquet(DATA_DIR / "brfss_sample_with_llm.parquet")
    preds = pd.read_parquet(OUT_DIR / "test_predictions.parquet")
    roc = pd.read_parquet(OUT_DIR / "roc_stacked.parquet")
    imp = pd.read_parquet(OUT_DIR / "feature_importance.parquet")
    metrics = json.loads((OUT_DIR / "metrics.json").read_text())
    return df, preds, roc, imp, metrics


df, preds, roc, importance, metrics = load_all()

# ---------- Sidebar ----------
AGE_ORDER = [
    "18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54",
    "55-59", "60-64", "65-69", "70-74", "75-79", "80+",
]

with st.sidebar:
    st.header("Filters")
    sex = st.multiselect(
        "Sex", sorted(df["sex"].unique()), default=list(df["sex"].unique())
    )
    emp = st.multiselect(
        "Employment",
        sorted(df["employment"].unique()),
        default=list(df["employment"].unique()),
    )
    age = st.multiselect(
        "Age group",
        [a for a in AGE_ORDER if a in df["age_group"].unique()],
        default=[a for a in AGE_ORDER if a in df["age_group"].unique()],
    )
    st.markdown("---")
    st.caption(
        "**Business framing.** An employer-benefits provider wants to "
        "identify employees most likely to benefit from its EAP "
        "(Employee Assistance Program). Scoring is used for *opt-in* "
        "outreach only - not for any employment decision."
    )

df_f = df[
    df["sex"].isin(sex)
    & df["employment"].isin(emp)
    & df["age_group"].isin(age)
]

# ---------- KPIs ----------
col1, col2, col3, col4 = st.columns(4)
col1.metric("Respondents (sample)", f"{len(df):,}")
col2.metric("After filters", f"{len(df_f):,}")
col3.metric(
    "FMD rate (filtered)",
    f"{df_f['fmd'].mean():.1%}" if len(df_f) else "–",
)
col4.metric(
    "Stacked model AUC",
    f"{metrics['Stacked GBM + LLM feature']['roc_auc']:.3f}",
)

st.markdown("---")

# ---------- Tabs ----------
t_overview, t_llm, t_models, t_score = st.tabs(
    ["Survey overview", "LLM feature", "Model comparison", "Score a respondent"]
)

# =====================================================================
with t_overview:
    st.subheader("Who reports frequent mental distress?")

    c1, c2 = st.columns(2)
    with c1:
        if len(df_f):
            order = [a for a in AGE_ORDER if a in df_f["age_group"].unique()]
            rate = (
                df_f.groupby("age_group")["fmd"].mean().reindex(order).reset_index()
            )
            fig = px.bar(
                rate,
                x="age_group",
                y="fmd",
                title="FMD rate by age group",
                color="fmd",
                color_continuous_scale="Reds",
            )
            fig.update_layout(yaxis_tickformat=".0%", yaxis_title="P(FMD)")
            st.plotly_chart(fig, use_container_width=True)

    with c2:
        if len(df_f):
            rate = (
                df_f.groupby("employment")["fmd"]
                .agg(["mean", "size"])
                .query("size >= 20")
                .sort_values("mean", ascending=True)
                .rename(columns={"mean": "fmd_rate", "size": "n"})
            )
            fig = px.bar(
                rate,
                x="fmd_rate",
                y=rate.index,
                orientation="h",
                title="FMD rate by employment status",
                hover_data={"n": True},
                color="fmd_rate",
                color_continuous_scale="Reds",
            )
            fig.update_layout(xaxis_tickformat=".0%", yaxis_title=None)
            st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        if len(df_f):
            gh_order = ["Excellent", "Very good", "Good", "Fair", "Poor"]
            sub = df_f[df_f["general_health"].isin(gh_order)]
            rate = (
                sub.groupby("general_health")["fmd"]
                .mean()
                .reindex(gh_order)
                .reset_index()
            )
            fig = px.bar(
                rate,
                x="general_health",
                y="fmd",
                title="FMD rate by self-rated general health",
                color="fmd",
                color_continuous_scale="Reds",
            )
            fig.update_layout(yaxis_tickformat=".0%", yaxis_title="P(FMD)")
            st.plotly_chart(fig, use_container_width=True)

    with c4:
        if len(df_f):
            cross = (
                df_f.groupby(["sex", "ever_depression_dx"])["fmd"]
                .mean()
                .reset_index()
            )
            cross["ever_depression_dx"] = cross["ever_depression_dx"].map(
                {0: "Never told", 1: "Prior depression Dx"}
            )
            fig = px.bar(
                cross,
                x="sex",
                y="fmd",
                color="ever_depression_dx",
                barmode="group",
                title="FMD rate by sex × prior depression diagnosis",
            )
            fig.update_layout(yaxis_tickformat=".0%", yaxis_title="P(FMD)")
            st.plotly_chart(fig, use_container_width=True)

# =====================================================================
with t_llm:
    st.subheader("LLM probability as a stacking feature")
    st.markdown(
        "The zero-shot **`typeform/distilbert-base-uncased-mnli`** model reads a "
        "natural-language paragraph describing each respondent and outputs a "
        "probability of frequent mental distress. The distribution is well "
        "spread across `[0, 1]`, making it a strong feature for the GBM."
    )

    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(
            df_f,
            x="llm_prob_distress",
            color="fmd",
            barmode="overlay",
            nbins=40,
            opacity=0.65,
            title="LLM P(distress) by actual FMD label",
            color_discrete_map={0: "#5B8FF9", 1: "#F08650"},
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.box(
            df_f,
            x="fmd",
            y="llm_prob_distress",
            color="fmd",
            title="LLM probability by actual FMD label",
            color_discrete_map={0: "#5B8FF9", 1: "#F08650"},
        )
        fig.update_xaxes(tickvals=[0, 1], ticktext=["No FMD", "FMD"])
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Sample of survey paragraphs and LLM scores")
    sample = df_f.sample(min(8, len(df_f)), random_state=1)[
        ["survey_text", "fmd", "llm_prob_distress"]
    ].reset_index(drop=True)
    st.dataframe(sample, use_container_width=True)

# =====================================================================
with t_models:
    st.subheader("How much does the LLM feature help?")

    metrics_df = (
        pd.DataFrame(metrics)
        .T[["accuracy", "precision", "recall", "f1", "roc_auc"]]
        .round(3)
    )
    st.dataframe(metrics_df, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        long = metrics_df.reset_index().melt(
            id_vars="index", var_name="metric", value_name="score"
        )
        fig = px.bar(
            long, x="metric", y="score", color="index",
            barmode="group", title="Model comparison on held-out test set",
        )
        fig.update_layout(legend_title_text="Model")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=roc["fpr"], y=roc["tpr"], mode="lines",
                name=f"Stacked GBM (AUC={metrics['Stacked GBM + LLM feature']['roc_auc']:.3f})",
            )
        )
        fig.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], name="Chance", line=dict(dash="dash"))
        )
        fig.update_layout(
            title="ROC curve – stacked ensemble",
            xaxis_title="False positive rate",
            yaxis_title="True positive rate",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Feature importance (permutation, top 15)")
    top = importance.head(15).sort_values("importance_mean")
    fig = px.bar(
        top, x="importance_mean", y="feature", orientation="h",
        error_x="importance_std",
        title="Mean drop in ROC-AUC when a feature is shuffled",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Reliability diagram - stacked model")
    bins = pd.cut(preds["proba_stacked"], bins=10)
    cal = (
        preds.groupby(bins, observed=True)
        .agg(pred=("proba_stacked", "mean"),
             actual=("fmd", "mean"), n=("fmd", "size"))
        .reset_index(drop=True)
    )
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cal["pred"], y=cal["actual"],
                             mode="markers+lines", name="Stacked"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash"),
                             name="Perfectly calibrated"))
    fig.update_layout(
        title="Calibration: predicted vs observed FMD rate",
        xaxis_title="Predicted P(FMD)", yaxis_title="Observed rate",
    )
    st.plotly_chart(fig, use_container_width=True)

# =====================================================================
with t_score:
    st.subheader("Interactive respondent scoring")
    st.caption(
        "Adjust a respondent profile and see the stacked model's FMD "
        "probability. For the LLM column we look up the nearest-neighbour "
        "average in the training sample."
    )

    c1, c2, c3 = st.columns(3)
    age_g = c1.selectbox("Age group", AGE_ORDER, index=AGE_ORDER.index("35-39"))
    sex_i = c2.selectbox("Sex", sorted(df["sex"].unique()))
    gen_h = c3.selectbox(
        "General health",
        ["Excellent", "Very good", "Good", "Fair", "Poor"], index=2,
    )

    c4, c5, c6 = st.columns(3)
    emp_i = c4.selectbox("Employment", sorted(df["employment"].unique()))
    mar_i = c5.selectbox("Marital status", sorted(df["marital_status"].unique()))
    edu_i = c6.selectbox("Education", sorted(df["education"].unique()))

    c7, c8, c9 = st.columns(3)
    inc_i = c7.selectbox("Income", sorted(df["income"].unique()))
    bmi_i = c8.selectbox("BMI category", sorted(df["bmi_category"].unique()))
    phy = c9.slider("Poor physical health days (last 30)", 0, 30, 3)

    c10, c11, c12, c13 = st.columns(4)
    smk = c10.checkbox("Ever smoked ≥100 cigarettes")
    exr = c11.checkbox("Exercised in last 30 days", value=True)
    drk = c12.checkbox("Drank alcohol last 30 days")
    dep = c13.checkbox("Told has depressive disorder")

    if st.button("Score this respondent", type="primary"):
        import pickle

        with open(ROOT / "models" / "stacked_gbm.pkl", "rb") as f:
            model = pickle.load(f)

        neighbours = df[
            (df["age_group"] == age_g)
            & (df["sex"] == sex_i)
            & (df["general_health"] == gen_h)
        ]
        if not len(neighbours):
            neighbours = df[df["sex"] == sex_i]
        llm_prob = float(neighbours["llm_prob_distress"].mean())

        row = pd.DataFrame(
            [
                {
                    "general_health": gen_h, "age_group": age_g, "sex": sex_i,
                    "race": df["race"].mode().iloc[0], "education": edu_i,
                    "income": inc_i, "employment": emp_i,
                    "marital_status": mar_i, "bmi_category": bmi_i,
                    "state": df["state"].mode().iloc[0],
                    "checkup": df["checkup"].mode().iloc[0],
                    "physhlth_days": phy,
                    "smoked_100": int(smk), "exercise_30d": int(exr),
                    "drink_30d": int(drk),
                    "ever_depression_dx": int(dep),
                    "children": 0,
                    "poor_general_health": int(gen_h in ("Fair", "Poor")),
                    "is_unemployed": int(emp_i in ("Out of work >=1 year",
                                                     "Out of work <1 year")),
                    "low_income": int(inc_i in ("<$10K", "$10-15K",
                                                  "$15-20K", "$20-25K")),
                    "any_physical_distress": int(phy >= 14),
                    "college_grad": int(edu_i == "College graduate"),
                    "veteran": 0,
                    "llm_prob_distress": llm_prob,
                }
            ]
        )
        p = float(model.predict_proba(row)[0, 1])
        st.metric("Predicted P(FMD)", f"{p:.1%}")
        st.progress(min(max(p, 0.0), 1.0))
        if p >= 0.5:
            st.warning(
                "**Elevated distress risk.** In a production deployment "
                "this respondent would be surfaced for opt-in outreach about "
                "EAP services. They would *not* be flagged to any manager."
            )
        else:
            st.info("Below the 0.5 outreach threshold.")

st.markdown("---")
st.caption(
    "Data: CDC BRFSS 2023 public-use file (released Feb 2025). "
    "Level-0 learner: `typeform/distilbert-base-uncased-mnli` zero-shot. "
    "Level-1 learner: scikit-learn HistGradientBoostingClassifier. "
    "For research/education use only - not a clinical screening tool."
)

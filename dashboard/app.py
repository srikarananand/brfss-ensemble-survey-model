"""
Predicting Frequent Mental Distress: KPI report on the CDC BRFSS 2023 survey.
LLM feature stacked into a gradient-boosting model, framed as an opt-in EAP outreach question.

Run:  streamlit run dashboard/app.py
"""
from __future__ import annotations

import html
import json
import pickle
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATA_DIR, OUT_DIR = ROOT / "data", ROOT / "outputs"

st.set_page_config(
    page_title="Predicting Frequent Mental Distress | BRFSS 2023",
    page_icon="◼",
    layout="wide",
    initial_sidebar_state="collapsed",
)

INK, INK_2, MUTED = "#1b1b1a", "#45443f", "#64635e"
GRID, RULE, PANEL, SURFACE = "#ecebe7", "#dcdad3", "#f6f5f2", "#ffffff"
ACCENT, GREY = "#1c5cab", "#cfcdc6"
GOOD, WATCH = "#0b7a3b", "#b4540a"
PORTFOLIO = "https://srikarananand.github.io/"
REPO = "https://github.com/srikarananand/brfss-ensemble-survey-model"
FONT = "Inter, -apple-system, 'Segoe UI', Roboto, sans-serif"
BASE, LLM, STACK = "Baseline GBM (no LLM)", "LLM alone (threshold=0.50)", "Stacked GBM + LLM feature"
AGE_ORDER = ["18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54",
             "55-59", "60-64", "65-69", "70-74", "75-79", "80+"]
HEALTH_ORDER = ["Excellent", "Very good", "Good", "Fair", "Poor"]

st.markdown(
    f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
  html, body, [class*="css"], .stMarkdown, p, li, td, th, label {{font-family: {FONT};}}
  #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {{display: none;}}
  header[data-testid="stHeader"] {{height: 0; background: transparent;}}
  .block-container {{max-width: 1200px; padding-top: 2.6rem; padding-bottom: 4rem;}}
  p, li {{font-size: 1rem; line-height: 1.6; color: {INK};}}
  li {{margin-bottom: .35rem;}}
  h1 {{font-size: 2.35rem !important; font-weight: 700 !important; letter-spacing: -0.02em; color: {INK};
       padding: 0 0 .35rem 0 !important;}}
  .eyebrow {{font-size: .8rem; font-weight: 600; letter-spacing: .1em; text-transform: uppercase; color: {ACCENT};}}
  .lede {{font-size: 1.1rem; color: {INK_2}; line-height: 1.6; max-width: 900px; margin: 0 0 1rem 0;}}
  .facts {{display: grid; grid-template-columns: repeat(5, auto); gap: .2rem 2.2rem; justify-content: start;
           border-top: 1px solid {RULE}; border-bottom: 1px solid {RULE}; padding: .75rem 0; margin-bottom: 1.1rem;}}
  .facts .k {{font-size: .72rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: {MUTED};}}
  .facts .v {{font-size: .95rem; color: {INK}; margin-top: .1rem;}}
  .facts a {{color: {ACCENT}; text-decoration: none; font-weight: 500;}}
  .section {{font-size: .78rem; font-weight: 600; letter-spacing: .1em; text-transform: uppercase; color: {MUTED};
             border-bottom: 1px solid {RULE}; padding-bottom: .4rem; margin: 1.8rem 0 .9rem 0;}}
  .exhibit {{font-size: 1.05rem; font-weight: 600; color: {INK}; margin: .2rem 0 .1rem 0;}}
  .source {{font-size: .82rem; color: {MUTED}; margin: .1rem 0 .8rem 0;}}
  .kpi {{background: {SURFACE}; border: 1px solid {RULE}; border-radius: 8px; padding: 1.05rem 1.15rem 1rem 1.15rem;
         min-height: 215px; border-top: 3px solid {ACCENT};}}
  .kpi .k {{font-size: .74rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: {MUTED};
            white-space: nowrap; overflow: hidden; text-overflow: ellipsis;}}
  .kpi .v {{font-size: 2.3rem; font-weight: 700; line-height: 1.1; margin: .45rem 0 .35rem 0; color: {INK};
            font-variant-numeric: tabular-nums;}}
  .kpi .d {{display: inline-block; font-size: .82rem; font-weight: 600; padding: .12rem .5rem; border-radius: 99px;}}
  .kpi .d.good {{background: #e6f4ec; color: {GOOD};}}
  .kpi .d.neutral {{background: #e8f0fb; color: {ACCENT};}}
  .kpi .d.watch {{background: #fbeee3; color: {WATCH};}}
  .kpi .c {{font-size: .9rem; color: {INK_2}; line-height: 1.45; margin-top: .55rem;}}
  .finding {{display: grid; grid-template-columns: 2.2rem 1fr; gap: .2rem 1rem; padding: .85rem 0;
             border-bottom: 1px solid {GRID};}}
  .finding .n {{font-size: 1.05rem; font-weight: 700; color: {ACCENT};}}
  .finding .h {{font-size: 1.02rem; font-weight: 600; color: {INK};}}
  .finding .b {{grid-column: 2; font-size: .98rem; color: {INK_2}; line-height: 1.55;}}
  .takeaway {{background: {PANEL}; border-left: 3px solid {ACCENT}; border-radius: 0 6px 6px 0;
              padding: .8rem 1rem; margin: .6rem 0 1.2rem 0; font-size: .98rem; line-height: 1.55; color: {INK};}}
  .takeaway .k {{display: block; font-size: .72rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase;
                 color: {ACCENT}; margin-bottom: .2rem;}}
  .takeaway.watch {{border-left-color: {WATCH};}}
  .takeaway.watch .k {{color: {WATCH};}}
  table.rpt {{width: 100%; border-collapse: collapse; font-size: .93rem; margin: .3rem 0 1rem 0; border: none !important;
              font-variant-numeric: tabular-nums;}}
  table.rpt th, table.rpt td {{font-family: {FONT} !important; border-left: none !important; border-right: none !important;
              border-top: none !important; background: transparent !important;}}
  table.rpt tr:hover td {{background: {PANEL} !important;}}
  table.rpt th {{text-align: left; font-size: .72rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase;
                 color: {MUTED}; border-bottom: 1.5px solid {INK}; padding: .5rem .6rem; white-space: nowrap;}}
  table.rpt td {{padding: .5rem .6rem; border-bottom: 1px solid {GRID}; color: {INK}; vertical-align: top;}}
  table.rpt td.num, table.rpt th.num {{text-align: right; white-space: nowrap;}}
  table.rpt tr.hl td {{font-weight: 600; background: #f1f6fc !important;}}
  .note {{font-size: .88rem; color: {MUTED}; line-height: 1.5; margin: .2rem 0 .8rem 0;}}
  [data-testid="stMetricLabel"] p {{font-size: .78rem !important; font-weight: 600; letter-spacing: .06em;
                                    text-transform: uppercase; color: {MUTED} !important;}}
  [data-testid="stMetricValue"] {{font-size: 1.75rem; font-weight: 700; color: {INK};}}
  .stTabs [data-baseweb="tab-list"] {{gap: 1.8rem; border-bottom: 1px solid {RULE};}}
  .stTabs [data-baseweb="tab"] {{padding: .6rem 0;}}
  .stTabs [data-baseweb="tab"] p {{font-size: 1rem; font-weight: 500;}}
  .foot {{font-size: .85rem; color: {MUTED}; border-top: 1px solid {RULE}; padding-top: .8rem; margin-top: 2.5rem;}}
  .foot a {{color: {ACCENT}; text-decoration: none;}}
  @media (max-width: 900px) {{ .facts {{grid-template-columns: repeat(2, auto);}} }}
</style>
""",
    unsafe_allow_html=True,
)


def md(s):
    st.markdown(s, unsafe_allow_html=True)


def section(label):
    md(f'<div class="section">{label}</div>')


def exhibit(n, title, source):
    md(f'<div class="exhibit">Exhibit {n}. {title}</div><div class="source">Source: {source}</div>')


def kpi(label, value, badge, kind, context):
    md(f'<div class="kpi"><div class="k">{label}</div><div class="v">{value}</div>'
       f'<span class="d {kind}">{badge}</span><div class="c">{context}</div></div>')


def takeaway(text, label="So what", kind=""):
    md(f'<div class="takeaway {kind}"><span class="k">{label}</span>{text}</div>')


def table(df, num=(), raw=(), highlight=None):
    head = "".join(f'<th class="{"num" if c in num else ""}">{html.escape(str(c))}</th>' for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cls = ' class="hl"' if highlight is not None and r[df.columns[0]] == highlight else ""
        cells = "".join(
            f'<td class="{"num" if c in num else ""}">{r[c] if c in raw else html.escape(str(r[c]))}</td>'
            for c in df.columns)
        rows.append(f"<tr{cls}>{cells}</tr>")
    md(f'<table class="rpt"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>')


def style(fig, height=340, legend=False):
    fig.update_layout(
        height=height, margin=dict(l=8, r=16, t=40 if legend else 16, b=8),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, font=dict(family=FONT, size=14, color=INK_2),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None, font=dict(size=13, color=INK)),
        hoverlabel=dict(bgcolor="white", bordercolor=RULE, font=dict(color=INK, size=13, family=FONT)),
        bargap=0.35,
    )
    for ax in (fig.update_xaxes, fig.update_yaxes):
        ax(gridcolor=GRID, linecolor=RULE, zeroline=False, ticks="",
           tickfont=dict(size=13, color=INK_2), title_font=dict(size=13, color=MUTED))
    return fig


def show(fig):
    st.plotly_chart(fig, config={"displayModeBar": False})


@st.cache_data(show_spinner="Loading survey sample…")
def load_all():
    df = pd.read_parquet(DATA_DIR / "brfss_sample_with_llm.parquet")
    preds = pd.read_parquet(OUT_DIR / "test_predictions.parquet")
    roc = pd.read_parquet(OUT_DIR / "roc_stacked.parquet")
    imp = pd.read_parquet(OUT_DIR / "feature_importance.parquet")
    metrics = json.loads((OUT_DIR / "metrics.json").read_text())
    return df, preds, roc, imp, metrics


df, preds, roc, importance, metrics = load_all()
b, l, s = metrics[BASE], metrics[LLM], metrics[STACK]
n_test = int(sum(sum(r) for r in s["confusion"]))
pos_rate = df["fmd"].mean()
(tn_b, fp_b), (fn_b, tp_b) = b["confusion"]
(tn_s, fp_s), (fn_s, tp_s) = s["confusion"]
flag_b, flag_s = fp_b + tp_b, fp_s + tp_s
d_prec, d_f1, d_auc = s["precision"] - b["precision"], s["f1"] - b["f1"], s["roc_auc"] - b["roc_auc"]

# ---------------------------------------------------------------- header
md('<div class="eyebrow">Health analytics · KPI report · Oklahoma State University coursework</div>')
st.title("Predicting Frequent Mental Distress")
md(
    f'<p class="lede">An employee-benefits provider wants to offer its Employee Assistance Program (EAP) to the people '
    f'most likely to use it, without screening everyone. On the CDC 2023 survey, adding a language-model score to a '
    f'standard gradient-boosting model raised precision from {b["precision"]:.0%} to {s["precision"]:.0%}. '
    f'It remains a modest model on a small test set, so it should guide <b>opt-in outreach only</b>.</p>'
)
md(
    '<div class="facts">'
    '<div><div class="k">Data</div><div class="v">CDC BRFSS 2023 · 433,323 adults</div></div>'
    f'<div><div class="k">Modeled on</div><div class="v">{len(df):,}-row stratified sample</div></div>'
    f'<div><div class="k">Hold-out test</div><div class="v">n = {n_test:,} (25%)</div></div>'
    '<div><div class="k">Target</div><div class="v">Frequent mental distress (14+ bad days)</div></div>'
    f'<div><div class="k">Links</div><div class="v"><a href="{PORTFOLIO}">Portfolio</a> · '
    f'<a href="{REPO}">Code</a></div></div>'
    '</div>'
)

tabs = st.tabs(["Summary", "Who is affected", "Does the LLM help", "Model detail", "Score a profile", "Method & limits"])

# ================================================================ 1. SUMMARY
with tabs[0]:
    section("Headline KPIs")
    c = st.columns(4, gap="medium")
    with c[0]:
        kpi("Precision", f"{s['precision']:.1%}", f"▲ {d_prec * 100:.1f} pts vs. baseline", "good",
            f"Of people the model flags, this share truly report frequent distress. Baseline: {b['precision']:.1%}.")
    with c[1]:
        kpi("F1 score", f"{s['f1']:.3f}", f"▲ {d_f1 * 100:.1f} pts vs. baseline", "good",
            f"Balance of precision and recall. Baseline: {b['f1']:.3f}.")
    with c[2]:
        kpi("ROC-AUC", f"{s['roc_auc']:.3f}", f"▲ {d_auc * 100:.1f} pt vs. baseline", "neutral",
            f"Ranking quality across all thresholds. Baseline: {b['roc_auc']:.3f}. A small, steady gain.")
    with c[3]:
        kpi("Cases found", f"{s['recall']:.0%}", f"{tp_s} of {tp_s + fn_s} in the test set", "watch",
            "Recall is still below half. Most people with frequent distress are not flagged.")

    section("Executive summary")
    findings = [
        ("The LLM adds signal, mainly as a feature rather than a predictor.",
         f"Used alone, the language model reaches an AUC of {l['roc_auc']:.2f}, well below the baseline's "
         f"{b['roc_auc']:.2f}. Fed into the gradient-boosting model as one extra column, it lifts AUC to {s['roc_auc']:.2f}."),
        ("Outreach becomes slightly more efficient.",
         f"The stacked model flags {flag_s} people and reaches {tp_s} true cases, versus {flag_b} flagged for {tp_b} "
         f"before. That is {flag_s / tp_s:.1f} contacts per true case instead of {flag_b / tp_b:.1f}."),
        ("The gain is modest and the test set is small.",
         f"The test set holds {tp_s + fn_s} true cases. A change of a few people moves precision by points, so the "
         "improvement is directional, not proven. A repeat on more rows would settle it."),
        ("Recall, not precision, is the open problem.",
         f"{fn_s} of {tp_s + fn_s} people with frequent distress are missed. This tool supports opt-in outreach and "
         "cannot serve as a screening test."),
    ]
    md("".join(f'<div class="finding"><div class="n">{i:02d}</div><div class="h">{h}</div>'
               f'<div class="b">{t}</div></div>' for i, (h, t) in enumerate(findings, 1)))

    section("Recommendations")
    recs = pd.DataFrame({
        "#": ["1", "2", "3", "4"],
        "Action": [
            "<b>Pilot opt-in outreach only.</b> Use scores to decide who sees an invitation to the EAP. Never use them "
            "for employment, promotion or insurance decisions.",
            "<b>Re-train on the full survey.</b> Retest the lift on all 433K responses before any production claim.",
            "<b>Test a different LLM.</b> The current zero-shot model is small. A stronger one may lift recall.",
            "<b>Measure what matters to the client.</b> Track invitation take-up and EAP use, not only model scores.",
        ],
        "Owner": ["Benefits lead + privacy officer", "Data science", "Data science", "Analytics + EAP vendor"],
        "Timing": ["Before any pilot", "Next iteration", "Next iteration", "During pilot"],
    })
    table(recs, raw=("Action",))

# ================================================================ 2. WHO IS AFFECTED
with tabs[1]:
    section("Who reports frequent mental distress")
    f1, f2, f3 = st.columns(3)
    sex = f1.multiselect("Sex", sorted(df["sex"].unique()), default=list(df["sex"].unique()))
    emp = f2.multiselect("Employment", sorted(df["employment"].unique()), default=list(df["employment"].unique()))
    present = [a for a in AGE_ORDER if a in df["age_group"].unique()]
    age = f3.multiselect("Age group", present, default=present)
    d = df[df["sex"].isin(sex) & df["employment"].isin(emp) & df["age_group"].isin(age)]
    m = st.columns(3)
    m[0].metric("Respondents in view", f"{len(d):,}")
    m[1].metric("Distress rate in view", f"{d['fmd'].mean():.1%}" if len(d) else "n/a")
    m[2].metric("Distress rate, all", f"{pos_rate:.1%}")

    if len(d):
        left, right = st.columns(2, gap="large")
        with left:
            exhibit(1, "Distress is highest among 18–24 year olds and lower in older groups",
                    "CDC BRFSS 2023, stratified sample")
            r = d.groupby("age_group")["fmd"].mean().reindex([a for a in AGE_ORDER if a in d["age_group"].unique()])
            fig = go.Figure(go.Bar(x=r.index, y=r.values, marker_color=ACCENT,
                                   hovertemplate="%{x}: %{y:.1%}<extra></extra>"))
            fig.update_yaxes(tickformat=".0%", title="Share with frequent distress")
            show(style(fig, 320))
        with right:
            exhibit(2, "Distress rate by self-rated general health", "CDC BRFSS 2023, stratified sample")
            sub = d[d["general_health"].isin(HEALTH_ORDER)]
            r = sub.groupby("general_health")["fmd"].mean().reindex(HEALTH_ORDER).dropna()
            fig = go.Figure(go.Bar(x=r.index, y=r.values, marker_color=ACCENT,
                                   hovertemplate="%{x}: %{y:.1%}<extra></extra>"))
            fig.update_yaxes(tickformat=".0%", title="Share with frequent distress")
            show(style(fig, 320))
        takeaway("Distress varies strongly with age, so age-based and health-based features carry signal. Small groups swing "
                 "widely, so read narrow filters with care.")

        left, right = st.columns(2, gap="large")
        with left:
            exhibit(3, "Employment status", "CDC BRFSS 2023, groups of 20+ respondents")
            r = (d.groupby("employment")["fmd"].agg(["mean", "size"]).query("size >= 20")
                 .sort_values("mean"))
            fig = go.Figure(go.Bar(y=r.index, x=r["mean"], orientation="h", marker_color=ACCENT,
                                   customdata=r["size"],
                                   hovertemplate="%{y}: %{x:.1%} (n=%{customdata})<extra></extra>"))
            fig.update_xaxes(tickformat=".0%")
            show(style(fig, 320))
        with right:
            exhibit(4, "Prior depression diagnosis, by sex", "CDC BRFSS 2023, stratified sample")
            x = d.groupby(["sex", "ever_depression_dx"])["fmd"].mean().reset_index()
            x["Diagnosis"] = x["ever_depression_dx"].map({0: "No prior diagnosis", 1: "Prior diagnosis"})
            fig = px.bar(x, x="sex", y="fmd", color="Diagnosis", barmode="group",
                         color_discrete_map={"No prior diagnosis": GREY, "Prior diagnosis": ACCENT})
            fig.update_yaxes(tickformat=".0%", title="Share with frequent distress")
            fig.update_xaxes(title=None)
            show(style(fig, 320, legend=True))
    else:
        st.info("No respondents match these filters.")

# ================================================================ 3. DOES THE LLM HELP
with tabs[2]:
    section("What the language model adds")
    md('<p class="note">Each respondent is turned into a short paragraph. A zero-shot language model '
       '(<code>typeform/distilbert-base-uncased-mnli</code>) reads it and returns a probability of frequent '
       'distress. That probability becomes one more column for the gradient-boosting model.</p>')
    left, right = st.columns(2, gap="large")
    with left:
        exhibit(5, "Stacking lifts precision and F1 without hurting accuracy", "Hold-out test set, 25% of sample")
        rows = [("Precision", "precision"), ("Recall", "recall"), ("F1", "f1")]
        fig = go.Figure()
        for name, color, key in [("Baseline GBM", GREY, BASE), ("LLM alone", "#9a998f", LLM), ("Stacked", ACCENT, STACK)]:
            fig.add_bar(x=[r[0] for r in rows], y=[metrics[key][r[1]] for r in rows], name=name, marker_color=color,
                        text=[f"{metrics[key][r[1]]:.2f}" for r in rows], textposition="outside", cliponaxis=False,
                        hovertemplate="%{x}: %{y:.3f}<extra>" + name + "</extra>")
        fig.update_layout(barmode="group", bargap=0.25)
        fig.update_yaxes(range=[0, 0.65], title="Score")
        show(style(fig, 340, legend=True))
    with right:
        exhibit(6, "The LLM score separates the two groups, but with heavy overlap", "BRFSS sample, LLM probability")
        fig = go.Figure()
        for val, name, color in [(0, "No frequent distress", GREY), (1, "Frequent distress", ACCENT)]:
            fig.add_trace(go.Box(y=df.loc[df["fmd"] == val, "llm_prob_distress"], name=name,
                                 marker_color=color, boxpoints=False))
        fig.update_yaxes(title="LLM probability of distress")
        show(style(fig, 340))
    takeaway(f"The LLM alone is a weak classifier (AUC {l['roc_auc']:.2f}). Its value is as a second opinion that the "
             "tree model can weigh against survey answers. That is why the gain is real but small.")

    exhibit(7, "Outreach efficiency at the 0.50 threshold", "Hold-out test set, confusion matrices")
    eff = pd.DataFrame({
        "Model": ["Baseline GBM", "Stacked GBM + LLM"],
        "People flagged": [flag_b, flag_s],
        "True cases found": [tp_b, tp_s],
        "False alarms": [fp_b, fp_s],
        "Contacts per true case": [f"{flag_b / tp_b:.1f}", f"{flag_s / tp_s:.1f}"],
    })
    table(eff, num=tuple(eff.columns[1:]), highlight="Stacked GBM + LLM")
    with st.expander("Example survey paragraphs and their LLM scores"):
        smp = df.sample(min(6, len(df)), random_state=1)[["survey_text", "fmd", "llm_prob_distress"]]
        smp.columns = ["Paragraph sent to the LLM", "Actual (1 = distress)", "LLM probability"]
        st.dataframe(smp.reset_index(drop=True), hide_index=True)

# ================================================================ 4. MODEL DETAIL
with tabs[3]:
    section("Full test-set results")
    exhibit(8, "All three models on the same 750 held-out respondents", "Hold-out test set; threshold 0.50")
    mt = pd.DataFrame(metrics).T[["accuracy", "precision", "recall", "f1", "roc_auc"]]
    mt.index = ["Baseline GBM", "LLM alone", "Stacked GBM + LLM"]
    mt = mt.round(3).reset_index().rename(columns={
        "index": "Model", "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
        "f1": "F1", "roc_auc": "ROC-AUC"})
    for c_ in mt.columns[1:]:
        mt[c_] = mt[c_].map(lambda v: f"{v:.3f}")
    table(mt, num=tuple(mt.columns[1:]), highlight="Stacked GBM + LLM")
    left, right = st.columns(2, gap="large")
    with left:
        exhibit(9, "Ranking quality: stacked model ROC curve", "Hold-out test set")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", line=dict(color=ACCENT, width=2.5),
                                 name=f"Stacked (AUC {s['roc_auc']:.3f})"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=MUTED, dash="dash"), name="Chance"))
        fig.update_xaxes(title="False positive rate")
        fig.update_yaxes(title="True positive rate")
        show(style(fig, 340, legend=True))
    with right:
        exhibit(10, "What drives the predictions", "Permutation importance, drop in ROC-AUC")
        top = importance.head(12).sort_values("importance_mean")
        fig = go.Figure(go.Bar(y=top["feature"], x=top["importance_mean"], orientation="h", marker_color=ACCENT,
                               error_x=dict(type="data", array=top["importance_std"], color=MUTED)))
        fig.update_xaxes(title="Mean drop in AUC when shuffled")
        show(style(fig, 340))
    exhibit(11, "Calibration: predicted risk vs. what happened", "Hold-out test set, ten equal-width bins")
    cal = (preds.groupby(pd.cut(preds["proba_stacked"], bins=10), observed=True)
           .agg(pred=("proba_stacked", "mean"), actual=("fmd", "mean"), n=("fmd", "size")).reset_index(drop=True))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cal["pred"], y=cal["actual"], mode="markers+lines", name="Stacked model",
                             line=dict(color=ACCENT), customdata=cal["n"],
                             hovertemplate="Predicted %{x:.0%}, observed %{y:.0%} (n=%{customdata})<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=MUTED, dash="dash"),
                             name="Perfect calibration"))
    fig.update_xaxes(title="Predicted probability", tickformat=".0%")
    fig.update_yaxes(title="Observed rate", tickformat=".0%")
    show(style(fig, 320, legend=True))
    takeaway("Bins with few respondents are noisy. Treat the curve as a rough check, not proof that scores can be read as "
             "exact probabilities.", kind="watch", label="Read with care")

# ================================================================ 5. SCORE A PROFILE
with tabs[4]:
    section("Score a hypothetical profile")
    md('<p class="note">For illustration only. Pick a profile and the stacked model returns a probability. '
       'The LLM column is filled with the average score of similar respondents in the sample. Do not enter '
       'real people.</p>')
    c1, c2, c3 = st.columns(3)
    age_g = c1.selectbox("Age group", AGE_ORDER, index=AGE_ORDER.index("35-39"))
    sex_i = c2.selectbox("Sex ", sorted(df["sex"].unique()))
    gen_h = c3.selectbox("General health", HEALTH_ORDER, index=2)
    c4, c5, c6 = st.columns(3)
    emp_i = c4.selectbox("Employment ", sorted(df["employment"].unique()))
    mar_i = c5.selectbox("Marital status", sorted(df["marital_status"].unique()))
    edu_i = c6.selectbox("Education", sorted(df["education"].unique()))
    c7, c8, c9 = st.columns(3)
    inc_i = c7.selectbox("Income", sorted(df["income"].unique()))
    bmi_i = c8.selectbox("BMI category", sorted(df["bmi_category"].unique()))
    phy = c9.slider("Poor physical health days (last 30)", 0, 30, 3)
    c10, c11, c12, c13 = st.columns(4)
    smk = c10.checkbox("Ever smoked 100+ cigarettes")
    exr = c11.checkbox("Exercised in last 30 days", value=True)
    drk = c12.checkbox("Drank alcohol last 30 days")
    dep = c13.checkbox("Told has depressive disorder")

    if st.button("Score this profile", type="primary"):
        with open(ROOT / "models" / "stacked_gbm.pkl", "rb") as f:
            model = pickle.load(f)
        nb = df[(df["age_group"] == age_g) & (df["sex"] == sex_i) & (df["general_health"] == gen_h)]
        if not len(nb):
            nb = df[df["sex"] == sex_i]
        row = pd.DataFrame([{
            "general_health": gen_h, "age_group": age_g, "sex": sex_i,
            "race": df["race"].mode().iloc[0], "education": edu_i, "income": inc_i, "employment": emp_i,
            "marital_status": mar_i, "bmi_category": bmi_i, "state": df["state"].mode().iloc[0],
            "checkup": df["checkup"].mode().iloc[0], "physhlth_days": phy,
            "smoked_100": int(smk), "exercise_30d": int(exr), "drink_30d": int(drk),
            "ever_depression_dx": int(dep), "children": 0,
            "poor_general_health": int(gen_h in ("Fair", "Poor")),
            "is_unemployed": int(emp_i in ("Out of work >=1 year", "Out of work <1 year")),
            "low_income": int(inc_i in ("<$10K", "$10-15K", "$15-20K", "$20-25K")),
            "any_physical_distress": int(phy >= 14), "college_grad": int(edu_i == "College graduate"),
            "veteran": 0, "llm_prob_distress": float(nb["llm_prob_distress"].mean()),
        }])
        p = float(model.predict_proba(row)[0, 1])
        k1, k2 = st.columns(2)
        k1.metric("Modeled probability", f"{p:.1%}")
        k2.metric("Sample average", f"{pos_rate:.1%}")
        st.progress(min(max(p, 0.0), 1.0))
        if p >= 0.5:
            takeaway("A profile like this would be eligible for an <b>opt-in invitation</b> to EAP services. "
                     "The result is never shared with a manager or HR.", label="What would happen")
        else:
            takeaway("Below the 0.50 outreach threshold. No invitation would be sent on the basis of this score.",
                     label="What would happen")

# ================================================================ 6. METHOD & LIMITS
with tabs[5]:
    section("Method")
    left, right = st.columns(2, gap="large")
    with left:
        md(
            "<ul>"
            f"<li><b>Data.</b> CDC BRFSS 2023 public-use file, 433,323 adult respondents. Modeled on a stratified "
            f"sample of {len(df):,} rows.</li>"
            f"<li><b>Target.</b> Frequent mental distress, about {pos_rate:.1%} of the sample.</li>"
            "<li><b>Baseline.</b> scikit-learn HistGradientBoostingClassifier with balanced class weights.</li>"
            "<li><b>Stack.</b> A zero-shot <code>distilbert-base-uncased-mnli</code> probability is added as one more "
            "feature to the same model.</li>"
            f"<li><b>Evaluation.</b> 25% hold-out (n = {n_test}), threshold 0.50.</li>"
            "</ul>"
        )
    with right:
        section("Limits")
        md(
            "<ul>"
            f"<li><b>Small test set.</b> {tp_s + fn_s} true cases. Differences of a few people change the headline metrics.</li>"
            "<li><b>One split.</b> No repeated cross-validation, so there is no confidence interval on the lift.</li>"
            "<li><b>Sample, not the full survey.</b> The 433K responses were not all used for training.</li>"
            "<li><b>Self-reported labels.</b> The target comes from survey answers, not clinical assessment.</li>"
            "<li><b>Not a screening tool.</b> Research and education use only.</li>"
            "</ul>"
        )
    section("Ethical guardrails")
    takeaway("Scores support <b>opt-in EAP outreach only</b>. They are never used for hiring, promotion or insurance "
             "decisions, and never shared with managers or HR.", label="Rule of use")

md(
    f'<div class="foot">Built by Srikaran Anand · <a href="{PORTFOLIO}">Portfolio</a> · <a href="{REPO}">Source code</a>'
    ' · Data: CDC BRFSS 2023 public-use file. For research and education use only.</div>'
)

# Survey + LLM Stacking Ensemble — Predicting Frequent Mental Distress (BRFSS 2023)

An end-to-end machine-learning pipeline that predicts **Frequent Mental Distress (FMD)** — 14 or more poor mental-health days in the past 30 days — from the **CDC Behavioral Risk Factor Surveillance System (BRFSS) 2023** public-use survey. A local HuggingFace zero-shot LLM reads each respondent's survey as natural-language prose and outputs a distress probability, which is then stacked as an extra input to a gradient-boosted classifier.

[DASHBOARD](https://brfss-ensemble-survey-model.streamlit.app/)

**Outreach plan:** [docs/outreach-plan.md](docs/outreach-plan.md): stakeholders, outreach rules, what the model saves, and a pilot design.

## Business problem

A U.S. employer-benefits provider offers an **Employee Assistance Program (EAP)** with free confidential counseling, stress coaching, and referrals. Fewer than 10% of eligible employees ever use it, and most sign up long after symptoms have escalated. The company wants to identify employees most likely to benefit from EAP services so it can send **opt-in outreach** ("we noticed many people with a similar benefits profile find our stress-management coach helpful — here's a link") instead of generic emails nobody opens.

**Ethical guard-rails baked into this project**
- Predictions are used **only** for opt-in wellness outreach — never for employment, promotion, or insurance decisions.
- Output is **never** shared with managers or HR.
- Mental-health predictions are always imperfect — the model is a targeting aid, not a diagnosis.
- BRFSS is a consented, de-identified CDC public-use survey, which makes it the right training source.

## Dataset

- **CDC BRFSS 2023** — Behavioral Risk Factor Surveillance System, annual landline + cell telephone survey.
- Public-use file `LLCP2023.XPT` released February 2025 (433,323 adult respondents across all U.S. states and territories).
- Download URL: https://www.cdc.gov/brfss/annual_data/2023/files/LLCP2023XPT.zip
- **Target**: `fmd = 1` if `MENTHLTH >= 14` else `0`. This is CDC's standard Frequent Mental Distress definition.
- **Positive rate in cleaned data**: ~13.7%.
- For tractable local LLM inference on CPU a stratified 3,000-row sample is used (preserving FMD prevalence).

## Method

1. **Parse** the BRFSS SAS transport file, decode codebook categoricals (age bands, race, education, income, employment, marital, BMI category, state, smoking, exercise, alcohol, depression diagnosis, veteran status, children in household, general health, check-up recency).
2. **Engineer features** and a plain-English "survey prose" block per respondent — e.g. *"This respondent is a 35–39 year old female living in California. She has a college degree and reports good general health. She has had 10 poor physical-health days in the past 30 days. She has been told by a doctor that she has depression..."*
3. **LLM feature**: a local zero-shot classifier (`typeform/distilbert-base-uncased-mnli`, ~260 MB) scores each prose block against six hypotheses covering frequent distress vs. good mental health. A softmax over the distress hypotheses becomes the new column `llm_prob_distress`.
4. **Stacking**: a `HistGradientBoostingClassifier` is trained on the tabular features **plus** `llm_prob_distress` as an additional input. Class imbalance is handled with `class_weight='balanced'` via sample weights.
5. **Compare** three models on a 25% hold-out: baseline GBM (no LLM), LLM-alone at threshold 0.50, stacked GBM + LLM.

## Results (25% hold-out, n = 750)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Baseline GBM (no LLM) | 0.837 | 0.406 | 0.422 | 0.413 | 0.769 |
| LLM alone (threshold 0.50) | 0.840 | 0.395 | 0.333 | 0.362 | 0.682 |
| **Stacked GBM + LLM** | **0.860** | **0.484** | **0.431** | **0.456** | **0.779** |

The stacked ensemble beats the tabular baseline by **+7.8 pp precision**, **+4.2 pp F1**, and **+1.0 pp ROC-AUC**, and the `llm_prob_distress` column appears in the top permutation-importance ranks. In the EAP-outreach use case, higher precision directly translates to **less outreach fatigue** — fewer wasted sends for the same number of true positives surfaced.

## Repository layout

```
survey_llm_ensemble/
├── data/
│   ├── brfss2023/LLCP2023.XPT            # raw BRFSS file (gitignored, ~1.2 GB)
│   ├── brfss_sample.parquet              # 3,000-row stratified sample
│   └── brfss_sample_with_llm.parquet     # same + llm_prob_distress column
├── src/
│   ├── data_pipeline.py                  # XPT parser, cleaning, prose generator, sampler
│   ├── llm_features.py                   # zero-shot LLM scoring
│   └── modeling.py                       # 3-way model comparison + artefacts
├── models/
│   ├── baseline_gbm.pkl
│   └── stacked_gbm.pkl
├── outputs/
│   ├── metrics.json
│   ├── test_predictions.parquet
│   ├── roc_stacked.parquet
│   └── feature_importance.parquet
├── notebooks/
│   └── survey_llm_ensemble.ipynb         # executed end-to-end walk-through
├── dashboard/
│   └── app.py                            # Streamlit multi-tab dashboard
├── report/
│   ├── Project_Report.pdf                # 6-page PDF report
│   ├── make_report.py
│   └── make_report_figures.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Reproduce

```bash
# 1. Install
pip install -r requirements.txt

# 2. Download BRFSS 2023 raw data (one-time, ~93 MB compressed → ~1.2 GB)
mkdir -p data/brfss2023
curl -L https://www.cdc.gov/brfss/annual_data/2023/files/LLCP2023XPT.zip \
    -o data/brfss2023/LLCP2023XPT.zip
unzip -o data/brfss2023/LLCP2023XPT.zip -d data/brfss2023/

# 3. Build stratified 3,000-row sample
python src/data_pipeline.py

# 4. Run the LLM to add the llm_prob_distress column (~10 min on CPU)
python src/llm_features.py

# 5. Train and evaluate baseline + LLM-alone + stacked ensemble
python src/modeling.py

# 6. Explore
jupyter notebook notebooks/survey_llm_ensemble.ipynb
streamlit run dashboard/app.py
```

## Deliverables

- **Notebook** — `notebooks/survey_llm_ensemble.ipynb`: full walk-through from raw BRFSS to stacked predictions.
- **Dashboard** — `dashboard/app.py`: 4-tab Streamlit app (Overview, LLM features, Model comparison, Score-a-respondent).
- **Report** — `report/Project_Report.pdf`: 6-page project write-up including the business framing, methodology, results and responsible-use notes.

## Responsible-use notes

Mental health is sensitive. The model is designed for **opt-in, benefit-recommendation outreach only**, where a false positive costs one extra email and a true positive puts a helpful resource in front of somebody who might benefit. It is **not** suitable for employment decisions, insurance underwriting, or any non-voluntary intervention. Predictions should always be accompanied by a clear opt-out, and any production deployment should be reviewed by clinicians, privacy counsel, and an ethics board.

## Data citation

Centers for Disease Control and Prevention (CDC). *Behavioral Risk Factor Surveillance System Survey Data, 2023.* U.S. Department of Health and Human Services, CDC. Available at https://www.cdc.gov/brfss/annual_data/annual_2023.html

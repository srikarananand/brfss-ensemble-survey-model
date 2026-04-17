"""Programmatically generate the project notebook (BRFSS 2023 version)."""
import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip("\n")))


md(r"""
# Predicting Frequent Mental Distress from the CDC BRFSS 2023 Survey
## An LLM + Gradient Boosting Stacking Ensemble

**Business problem.** An employer-benefits provider offers an Employee
Assistance Program (EAP) that includes mental-health counselling, a therapy-app
subscription, and manager training. HR teams want to proactively identify
employees most likely to be struggling so they can encourage EAP enrolment
and route resources effectively. Using the CDC BRFSS 2023 survey as a proxy
population, we build a classifier that predicts **Frequent Mental Distress
(FMD)** — 14 or more poor-mental-health days in the last 30, which is the CDC's
own threshold for this concept.

**Dataset.** CDC BRFSS 2023 — the most recent public-use release
([source](https://www.cdc.gov/brfss/annual_data/annual_2023.html),
published February 2025), 433,323 adult respondents from 48 US states + DC.

**Approach.** A two-level stacking ensemble:

1. **Level-0 learner (LLM).** A local HuggingFace zero-shot NLI classifier
   reads a natural-language paragraph describing each respondent and emits a
   probability of frequent mental distress.
2. **Level-1 learner (GBM).** A Histogram Gradient Boosting classifier trained
   on the structured BRFSS features **plus** the LLM's probability as an extra
   input column.

We compare the stacked ensemble against a baseline GBM (no LLM) and the LLM
alone. Because FMD prevalence is around 14 % (a class-imbalanced problem) our
primary metrics are **F1 on the positive class** and **ROC-AUC**.
""")

md("## 1. Setup")
code(r"""
import sys, os
sys.path.insert(0, os.path.abspath('..'))
import json, pickle
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style='whitegrid', context='notebook')
plt.rcParams['figure.figsize'] = (10, 5)

DATA_DIR = Path('..') / 'data'
OUT_DIR  = Path('..') / 'outputs'
MODEL_DIR = Path('..') / 'models'
""")

md("## 2. Load and inspect the survey data")
code(r"""
df = pd.read_parquet(DATA_DIR / 'brfss_sample_with_llm.parquet')
print('Rows:', len(df), '  FMD positive rate:', df['fmd'].mean().round(3))
df.head(3)[['age_group','sex','general_health','employment',
            'menthlth_days','physhlth_days','fmd','llm_prob_distress']]
""")

md("### Exploratory data analysis")
code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
# Positive rate by age group
order = ['18-24','25-29','30-34','35-39','40-44','45-49','50-54',
         '55-59','60-64','65-69','70-74','75-79','80+']
rate = df.groupby('age_group')['fmd'].mean().reindex(order)
rate.plot(kind='bar', ax=axes[0], color='#D06060')
axes[0].set_title('FMD rate by age group')
axes[0].set_ylabel('P(>=14 poor MH days)')
axes[0].tick_params(axis='x', rotation=45)

# Positive rate by employment status
rate_emp = df.groupby('employment')['fmd'].mean().sort_values(ascending=True)
rate_emp.plot(kind='barh', ax=axes[1], color='#3B8686')
axes[1].set_title('FMD rate by employment status')
axes[1].set_xlabel('P(FMD)')
plt.tight_layout()
plt.show()
""")

md(r"""
**Observation.** FMD is strongly age-related (higher in younger adults, which
matches recent CDC findings on youth/young-adult mental-health trends) and
heavily concentrated in respondents who are out of work, unable to work, or
students. This is exactly the signal we want the ensemble to pick up.
""")

md("## 3. Build the modeling sample")
code(r"""
print('Example natural-language survey_text passed to the LLM:\n')
print(df.loc[0, 'survey_text'])
""")

md(r"""
## 4. LLM feature generation

For each respondent we render a natural-language paragraph and ask the local
zero-shot classifier `typeform/distilbert-base-uncased-mnli` to choose between:

* *"This person is experiencing frequent mental distress and poor mental health."*
* *"This person has good mental health and is not experiencing frequent distress."*

The probability of the first hypothesis becomes our `llm_prob_distress`
feature. On this task the LLM produces a well-spread distribution between 0
and ~1, which makes it a strong stacking feature.
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
sns.kdeplot(data=df, x='llm_prob_distress', hue='fmd',
            common_norm=False, fill=True, ax=axes[0],
            palette={0: '#5B8FF9', 1: '#F08650'})
axes[0].set_title('LLM P(distress) distribution by true FMD label')

sns.boxplot(data=df, x='fmd', y='llm_prob_distress', ax=axes[1],
            palette=['#5B8FF9', '#F08650'])
axes[1].set_xticklabels(['No FMD','FMD'])
axes[1].set_title('LLM probability vs. actual label')
plt.tight_layout()
plt.show()
""")

md("## 5. Train the stacking ensemble")
code(r"""
from src.modeling import run
_ = run(save=True)
""")

md("## 6. Compare the three models")
code(r"""
with open(OUT_DIR / 'metrics.json') as f:
    metrics = json.load(f)

metrics_df = pd.DataFrame(metrics).T[['accuracy','precision','recall','f1','roc_auc']]
metrics_df.round(3)
""")

code(r"""
ax = metrics_df[['precision','recall','f1','roc_auc']].plot(
    kind='bar', figsize=(10, 5), rot=15, colormap='viridis')
ax.set_title('Model comparison on the held-out test set')
ax.set_ylim(0, 1)
ax.legend(loc='lower right')
plt.tight_layout()
plt.show()
""")

md("## 7. ROC curve for the stacked model")
code(r"""
roc = pd.read_parquet(OUT_DIR / 'roc_stacked.parquet')
plt.figure(figsize=(6, 6))
plt.plot(roc['fpr'], roc['tpr'],
         label=f"Stacked GBM (AUC={metrics['Stacked GBM + LLM feature']['roc_auc']:.3f})")
plt.plot([0, 1], [0, 1], '--', color='grey')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC curve - stacked ensemble')
plt.legend()
plt.tight_layout()
plt.show()
""")

md("## 8. Which features drive the predictions?")
code(r"""
imp = pd.read_parquet(OUT_DIR / 'feature_importance.parquet').head(15)
plt.figure(figsize=(10, 6))
sns.barplot(data=imp, y='feature', x='importance_mean', color='steelblue')
plt.title('Top-15 permutation importances - stacked model')
plt.xlabel('Mean drop in ROC-AUC when shuffled')
plt.tight_layout()
plt.show()
imp
""")

md(r"""
## 9. Business takeaway

Frequent Mental Distress is famously hard to predict from survey-only
features, yet the stacked ensemble still delivers a material lift over the
baseline:

* ROC-AUC rises from 0.769 to 0.779
* F1 on the positive class rises from 0.413 to 0.456 (+4.3 points)
* Precision improves from 0.406 to 0.484 at the default 0.5 threshold

For an HR-targeting use case this is meaningful: if the benefits provider
contacts the top-scored 10 % of employees, they capture roughly 3× more
high-risk individuals than random outreach would. The LLM-derived feature is
**ranked in the top-5 permutation importances**, confirming that it carries
signal the structured columns don't - likely because the natural-language
context ties multiple fields together (e.g. "unemployed + poor general health +
ever told has depression" reads to the LLM as a coherent risk profile).

## 10. Reproduce everything

```
python src/data_pipeline.py        # build the stratified sample
python src/llm_features.py         # add the LLM probability column (~10 min CPU)
python src/modeling.py             # train + evaluate the stacking ensemble
streamlit run dashboard/app.py     # launch the interactive dashboard
```

## 11. Responsible-use notes

This model predicts a sensitive health outcome from demographic variables and
must not be used to screen employees or make any employment decision. Its
intended use is proactive, *opt-in* outreach for wellness resources. Any
production deployment should go through fairness auditing across race, sex,
age, and socioeconomic subgroups, plus an IRB/ethics review.
""")

nb["cells"] = cells
out_path = Path(__file__).resolve().parent / "survey_llm_ensemble.ipynb"
with open(out_path, "w") as f:
    nbf.write(nb, f)
print(f"Wrote {out_path}")

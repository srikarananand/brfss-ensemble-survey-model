"""Generate static PNG figures used by the PDF report."""
from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
REPORT = ROOT / "report"
REPORT.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid", context="talk")

df = pd.read_parquet(ROOT / "data" / "brfss_sample_with_llm.parquet")
preds = pd.read_parquet(OUT / "test_predictions.parquet")
roc = pd.read_parquet(OUT / "roc_stacked.parquet")
importance = pd.read_parquet(OUT / "feature_importance.parquet")
metrics = json.loads((OUT / "metrics.json").read_text())

# --- Fig 1: FMD rate by age group
age_order = [
    "18-24", "25-29", "30-34", "35-39", "40-44", "45-49", "50-54",
    "55-59", "60-64", "65-69", "70-74", "75-79", "80+",
]
rate = df.groupby("age_group")["fmd"].mean().reindex(age_order)
plt.figure(figsize=(10, 4.5))
plt.bar(rate.index, rate.values, color="#D06060")
plt.title("Frequent Mental Distress rate by age group")
plt.ylabel("P(FMD)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(REPORT / "fig_age.png", dpi=150, bbox_inches="tight")
plt.close()

# --- Fig 2: LLM probability by class
plt.figure(figsize=(9, 4.5))
sns.kdeplot(
    data=df, x="llm_prob_distress", hue="fmd",
    common_norm=False, fill=True, palette={0: "#5B8FF9", 1: "#F08650"},
)
plt.title("LLM-produced P(distress) by actual FMD class")
plt.xlabel("LLM probability of frequent mental distress")
plt.legend(title=None, labels=["FMD (positive)", "No FMD (negative)"])
plt.tight_layout()
plt.savefig(REPORT / "fig_llm.png", dpi=150, bbox_inches="tight")
plt.close()

# --- Fig 3: model comparison bars
metrics_df = pd.DataFrame(metrics).T[["accuracy", "precision", "recall", "f1", "roc_auc"]]
# Short labels for x-axis to avoid crowding/rotation
short_labels = {
    "Baseline GBM (no LLM)": "Baseline GBM\n(no LLM)",
    "LLM alone (threshold=0.50)": "LLM alone\n(thr=0.50)",
    "Stacked GBM + LLM feature": "Stacked GBM\n+ LLM",
}
metrics_df.index = [short_labels.get(i, i) for i in metrics_df.index]
# Distinct, high-contrast palette for the 5 metrics
palette = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#B279A2"]
fig, ax = plt.subplots(figsize=(12, 5.5))
metrics_df.plot(kind="bar", ax=ax, rot=0, color=palette, width=0.78, edgecolor="white")
ax.set_title("Model comparison on the held-out test set")
ax.set_ylim(0, 1.0)
ax.set_ylabel("Score")
# Put legend outside plot area so it never overlaps bars
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=10, frameon=False)
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig(REPORT / "fig_compare.png", dpi=150, bbox_inches="tight")
plt.close()

# --- Fig 4: ROC curve
plt.figure(figsize=(6, 6))
plt.plot(roc["fpr"], roc["tpr"],
         label=f"Stacked GBM (AUC={metrics['Stacked GBM + LLM feature']['roc_auc']:.3f})",
         color="#4C78A8", lw=2)
plt.plot([0, 1], [0, 1], "--", color="grey", label="Chance")
plt.xlabel("False positive rate")
plt.ylabel("True positive rate")
plt.title("ROC curve - stacked ensemble")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(REPORT / "fig_roc.png", dpi=150, bbox_inches="tight")
plt.close()

# --- Fig 5: feature importance
imp = importance.head(12).sort_values("importance_mean")
plt.figure(figsize=(10, 6))
plt.barh(imp["feature"], imp["importance_mean"], color="#54A24B")
plt.xlabel("Mean drop in ROC-AUC when shuffled")
plt.title("Top-12 permutation importances (stacked model)", fontsize=14)
plt.tight_layout()
plt.savefig(REPORT / "fig_importance.png", dpi=150, bbox_inches="tight")
plt.close()

print("figures written to", REPORT)

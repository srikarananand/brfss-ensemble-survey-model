"""
Stacking ensemble trainer for the BRFSS 2023 Frequent Mental Distress task.

Design
------
Base learner (level-0, external): zero-shot DistilBERT-MNLI produces
    llm_prob_distress  in [0, 1]
This column is written by src.llm_features and joins the structured features.

Level-1 learner: Gradient Boosted Trees (scikit-learn's
HistGradientBoostingClassifier) trained on:
    structured features  +  llm_prob_distress

We compare three settings:
    1. Baseline GBM  (no LLM feature)
    2. LLM alone     (threshold on llm_prob_distress)
    3. Stacked GBM   (structured + LLM feature)  <-- the ensemble
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
MODEL_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

CAT_COLS = [
    "general_health",
    "age_group",
    "sex",
    "race",
    "education",
    "income",
    "employment",
    "marital_status",
    "bmi_category",
    "state",
    "checkup",
]
NUM_COLS = [
    "physhlth_days",
    "smoked_100",
    "exercise_30d",
    "drink_30d",
    "ever_depression_dx",
    "children",
    "poor_general_health",
    "is_unemployed",
    "low_income",
    "any_physical_distress",
    "college_grad",
]
# veteran is optional
OPTIONAL_NUM = ["veteran"]
LLM_COL = "llm_prob_distress"
TARGET = "fmd"


def _num_cols(df: pd.DataFrame, use_llm_feature: bool) -> list[str]:
    cols = list(NUM_COLS)
    for c in OPTIONAL_NUM:
        if c in df.columns:
            cols.append(c)
    if use_llm_feature:
        cols.append(LLM_COL)
    return cols


def build_pipeline(df_sample: pd.DataFrame, use_llm_feature: bool) -> Pipeline:
    num_cols = _num_cols(df_sample, use_llm_feature)
    pre = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False),
                CAT_COLS,
            ),
            ("num", "passthrough", num_cols),
        ]
    )
    model = HistGradientBoostingClassifier(
        max_iter=500,
        learning_rate=0.05,
        max_depth=None,
        max_leaf_nodes=31,
        l2_regularization=0.5,
        class_weight="balanced",  # helps on the 13.7% positive rate
        random_state=42,
    )
    return Pipeline([("pre", pre), ("clf", model)])


@dataclass
class EvalResult:
    name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    confusion: list

    def as_dict(self) -> dict:
        return asdict(self)


def evaluate(name: str, y_true, y_pred, y_proba) -> EvalResult:
    return EvalResult(
        name=name,
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        roc_auc=float(roc_auc_score(y_true, y_proba)),
        confusion=confusion_matrix(y_true, y_pred).tolist(),
    )


def run(save: bool = True, seed: int = 42) -> dict:
    df = pd.read_parquet(DATA_DIR / "brfss_sample_with_llm.parquet")

    train_df, test_df = train_test_split(
        df, test_size=0.25, stratify=df[TARGET], random_state=seed
    )

    y_train = train_df[TARGET].values
    y_test = test_df[TARGET].values

    results: list[EvalResult] = []

    # --- 1) Baseline GBM without LLM feature ---
    base = build_pipeline(df, use_llm_feature=False)
    base.fit(train_df, y_train)
    proba_base = base.predict_proba(test_df)[:, 1]
    pred_base = (proba_base >= 0.5).astype(int)
    results.append(evaluate("Baseline GBM (no LLM)", y_test, pred_base, proba_base))

    # --- 2) LLM alone ---
    llm_thresh = 0.5
    pred_llm = (test_df[LLM_COL].values >= llm_thresh).astype(int)
    results.append(
        evaluate(
            f"LLM alone (threshold={llm_thresh:.2f})",
            y_test,
            pred_llm,
            test_df[LLM_COL].values,
        )
    )

    # --- 3) Stacked: GBM + LLM probability as an input feature ---
    stack = build_pipeline(df, use_llm_feature=True)
    stack.fit(train_df, y_train)
    proba_stack = stack.predict_proba(test_df)[:, 1]
    pred_stack = (proba_stack >= 0.5).astype(int)
    results.append(evaluate("Stacked GBM + LLM feature", y_test, pred_stack, proba_stack))

    # ROC curve points for the stacked model
    fpr, tpr, _ = roc_curve(y_test, proba_stack)
    roc_points = pd.DataFrame({"fpr": fpr, "tpr": tpr})

    # Feature importance via permutation on stacked model
    from sklearn.inspection import permutation_importance

    feature_names = stack.named_steps["pre"].get_feature_names_out()
    test_preprocessed = stack.named_steps["pre"].transform(test_df)
    perm = permutation_importance(
        stack.named_steps["clf"],
        test_preprocessed,
        y_test,
        n_repeats=5,
        random_state=seed,
        n_jobs=-1,
        scoring="roc_auc",
    )
    importance_df = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance_mean": perm.importances_mean,
                "importance_std": perm.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .reset_index(drop=True)
    )

    # --- Save everything ---
    if save:
        with open(MODEL_DIR / "baseline_gbm.pkl", "wb") as f:
            pickle.dump(base, f)
        with open(MODEL_DIR / "stacked_gbm.pkl", "wb") as f:
            pickle.dump(stack, f)

        preds = test_df[[TARGET, LLM_COL]].copy()
        preds["proba_baseline"] = proba_base
        preds["proba_stacked"] = proba_stack
        preds["pred_baseline"] = pred_base
        preds["pred_stacked"] = pred_stack
        preds.to_parquet(OUT_DIR / "test_predictions.parquet", index=False)

        roc_points.to_parquet(OUT_DIR / "roc_stacked.parquet", index=False)
        importance_df.head(30).to_parquet(OUT_DIR / "feature_importance.parquet", index=False)

        results_dict = {r.name: r.as_dict() for r in results}
        with open(OUT_DIR / "metrics.json", "w") as f:
            json.dump(results_dict, f, indent=2)

    print("\n=== Results ===")
    for r in results:
        print(f"\n{r.name}")
        print(
            f"  acc={r.accuracy:.3f}  prec={r.precision:.3f}  "
            f"rec={r.recall:.3f}  f1={r.f1:.3f}  auc={r.roc_auc:.3f}"
        )
        print(f"  confusion={r.confusion}")

    return {"results": [r.as_dict() for r in results]}


if __name__ == "__main__":
    run()

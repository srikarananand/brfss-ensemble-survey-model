"""
LLM feature generator.

We use a zero-shot NLI classifier (a local HuggingFace model, no API key needed)
to read each respondent's natural-language survey paragraph and emit a
probability that the respondent is experiencing frequent mental distress
(>=14 poor-mental-health days in the last 30). That probability becomes an
additional input feature for the downstream classical ML model -> a
stacking-style ensemble where the "base learner" is a transformer LM.

Model: typeform/distilbert-base-uncased-mnli (~260MB, CPU-friendly)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import pipeline

MODEL_NAME = "typeform/distilbert-base-uncased-mnli"

HYPOTHESES = [
    "This person is experiencing frequent mental distress and poor mental health.",
    "This person has good mental health and is not experiencing frequent distress.",
]


def build_classifier():
    device = 0 if torch.cuda.is_available() else -1
    return pipeline(
        "zero-shot-classification",
        model=MODEL_NAME,
        device=device,
    )


def llm_predict_probabilities(
    texts: list[str],
    classifier=None,
    batch_size: int = 16,
) -> np.ndarray:
    """Return an array of shape (n,) with P(income > 50K) per text."""
    if classifier is None:
        classifier = build_classifier()

    probs: list[float] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        results = classifier(
            batch,
            candidate_labels=HYPOTHESES,
            multi_label=False,
        )
        if isinstance(results, dict):
            results = [results]
        for r in results:
            score_map = dict(zip(r["labels"], r["scores"]))
            probs.append(float(score_map[HYPOTHESES[0]]))
    return np.array(probs, dtype=np.float32)


def add_llm_feature(
    df: pd.DataFrame,
    text_col: str = "survey_text",
    out_col: str = "llm_prob_distress",
    batch_size: int = 16,
    verbose: bool = True,
) -> pd.DataFrame:
    classifier = build_classifier()
    if verbose:
        print(f"Scoring {len(df)} rows with {MODEL_NAME}...")

    probs = llm_predict_probabilities(
        df[text_col].tolist(),
        classifier=classifier,
        batch_size=batch_size,
    )
    out = df.copy()
    out[out_col] = probs
    out["llm_pred_distress"] = (probs >= 0.5).astype(int)
    return out


if __name__ == "__main__":
    data_path = Path(__file__).resolve().parent.parent / "data" / "brfss_sample.parquet"
    df = pd.read_parquet(data_path)
    df = add_llm_feature(df, out_col="llm_prob_distress", batch_size=16)
    out_path = data_path.parent / "brfss_sample_with_llm.parquet"
    df.to_parquet(out_path, index=False)

    print(f"Saved to {out_path}")
    print("LLM prob stats:")
    print(df["llm_prob_distress"].describe())
    y = df["fmd"]
    yhat = df["llm_pred_distress"]
    acc = (y == yhat).mean()
    print(f"LLM stand-alone accuracy: {acc:.3f}")

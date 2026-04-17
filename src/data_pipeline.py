"""
Data loading and transformation pipeline for the CDC BRFSS 2023 survey.

Business problem
----------------
An employer-benefits provider offers an Employee Assistance Program (EAP) that
includes mental-health counselling, a therapy-app subscription, and manager
training.  HR teams at client companies want to proactively identify employees
who are most likely to be struggling so they can encourage EAP enrolment and
route resources effectively.  Using anonymized CDC BRFSS 2023 responses as a
proxy population, we build a classifier that predicts which adults report 14+
poor-mental-health days in the last 30 days ("frequent mental distress" - the
CDC's own threshold).

Why BRFSS 2023
--------------
The Behavioral Risk Factor Surveillance System is the largest continuously
conducted health survey in the world.  The 2023 release (published by CDC in
February 2025) contains 433,323 adult respondents from 48 US states + DC and
is the most recent full public-use file available.

Target
------
MENTHLTH is the number of days in the last 30 when the respondent's mental
health was not good.  Per CDC guidance we binarize at >=14 days to flag
"Frequent Mental Distress" (FMD).  Codes 77/99 (don't know / refused) and NaN
are dropped; code 88 means "None" and maps to 0.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
XPT = DATA_DIR / "brfss2023" / "LLCP2023.XPT"

# Columns we need from the 350-column file.  Names are taken from the BRFSS
# 2023 codebook (https://www.cdc.gov/brfss/annual_data/2023/pdf/codebook23_llcp-v2-508.pdf).
NEEDED = [
    "MENTHLTH",  # target source
    "PHYSHLTH",  # physical-health days
    "GENHLTH",   # general health self-rating (1 excellent ... 5 poor)
    "_AGEG5YR",  # age group (1-13)
    "SEXVAR",    # 1 male, 2 female
    "_RACE",     # race code
    "EDUCA",     # education
    "INCOME3",   # income bucket
    "EMPLOY1",   # employment status
    "MARITAL",   # marital status
    "_BMI5CAT",  # BMI category
    "SMOKE100",  # smoked >=100 cigarettes ever
    "EXERANY2",  # any exercise last 30d
    "_STATE",    # FIPS state code
    "CHILDREN",  # children in household
    "DRNKANY5",  # any drinks last 30d (try this name first)
    "DRNKANY6",
    "ADDEPEV3",  # ever told had depressive disorder
    "CHECKUP1",  # last routine checkup
    "VETERAN3",
    "RENTHOM1",
]

# Value mappings taken from the 2023 codebook.
GENHLTH_MAP = {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"}
SEX_MAP = {1: "Male", 2: "Female"}
RACE_MAP = {
    1: "White non-Hispanic",
    2: "Black non-Hispanic",
    3: "American Indian / Alaska Native",
    4: "Asian non-Hispanic",
    5: "Native Hawaiian / Pacific Islander",
    6: "Other race non-Hispanic",
    7: "Multiracial non-Hispanic",
    8: "Hispanic",
    9: "Unknown",
}
EDU_MAP = {
    1: "Never attended school",
    2: "Grades 1-8",
    3: "Grades 9-11",
    4: "High school graduate",
    5: "Some college",
    6: "College graduate",
}
INCOME_MAP = {
    1: "<$10K", 2: "$10-15K", 3: "$15-20K", 4: "$20-25K", 5: "$25-35K",
    6: "$35-50K", 7: "$50-75K", 8: "$75-100K", 9: "$100-150K",
    10: "$150-200K", 11: ">$200K",
}
EMPLOY_MAP = {
    1: "Employed for wages", 2: "Self-employed", 3: "Out of work >=1 year",
    4: "Out of work <1 year", 5: "Homemaker", 6: "Student",
    7: "Retired", 8: "Unable to work",
}
MARITAL_MAP = {
    1: "Married", 2: "Divorced", 3: "Widowed", 4: "Separated",
    5: "Never married", 6: "Unmarried couple",
}
BMI_MAP = {1: "Underweight", 2: "Normal", 3: "Overweight", 4: "Obese"}
AGE_GROUPS = {
    1: "18-24", 2: "25-29", 3: "30-34", 4: "35-39", 5: "40-44",
    6: "45-49", 7: "50-54", 8: "55-59", 9: "60-64", 10: "65-69",
    11: "70-74", 12: "75-79", 13: "80+",
}
CHECKUP_MAP = {
    1: "Within last year", 2: "1-2 years ago",
    3: "2-5 years ago", 4: ">5 years ago", 8: "Never",
}
STATE_MAP = {
    1: "AL", 2: "AK", 4: "AZ", 5: "AR", 6: "CA", 8: "CO", 9: "CT", 10: "DE",
    11: "DC", 12: "FL", 13: "GA", 15: "HI", 16: "ID", 17: "IL", 18: "IN",
    19: "IA", 20: "KS", 22: "LA", 23: "ME", 24: "MD", 25: "MA", 26: "MI",
    27: "MN", 28: "MS", 29: "MO", 30: "MT", 31: "NE", 32: "NV", 33: "NH",
    34: "NJ", 35: "NM", 36: "NY", 37: "NC", 38: "ND", 39: "OH", 40: "OK",
    41: "OR", 44: "RI", 45: "SC", 46: "SD", 47: "TN", 48: "TX", 49: "UT",
    50: "VT", 51: "VA", 53: "WA", 54: "WV", 55: "WI", 56: "WY", 66: "GU",
    72: "PR", 78: "VI",
}


def _map_days(v):
    """MENTHLTH / PHYSHLTH: 1-30 days, 88 = none (0), 77/99 = missing."""
    if pd.isna(v):
        return np.nan
    v = int(v)
    if v == 88:
        return 0
    if 1 <= v <= 30:
        return v
    return np.nan


def load_raw(nrows: int | None = None) -> pd.DataFrame:
    """Stream the XPT file and keep only needed columns."""
    chunks = []
    total = 0
    it = pd.read_sas(XPT, format="xport", encoding="latin-1", chunksize=20000)
    for chunk in it:
        keep = [c for c in NEEDED if c in chunk.columns]
        chunks.append(chunk[keep])
        total += len(chunk)
        if nrows and total >= nrows:
            break
    df = pd.concat(chunks, ignore_index=True)
    if nrows:
        df = df.head(nrows)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()

    # Target
    out["menthlth_days"] = df["MENTHLTH"].apply(_map_days)
    out["physhlth_days"] = df["PHYSHLTH"].apply(_map_days)

    # Map categorical codes to readable strings
    out["general_health"] = df["GENHLTH"].map(GENHLTH_MAP)
    out["age_group"] = df["_AGEG5YR"].map(AGE_GROUPS)
    out["sex"] = df["SEXVAR"].map(SEX_MAP)
    out["race"] = df["_RACE"].map(RACE_MAP)
    out["education"] = df["EDUCA"].map(EDU_MAP)
    out["income"] = df["INCOME3"].map(INCOME_MAP)
    out["employment"] = df["EMPLOY1"].map(EMPLOY_MAP)
    out["marital_status"] = df["MARITAL"].map(MARITAL_MAP)
    out["bmi_category"] = df["_BMI5CAT"].map(BMI_MAP)
    out["state"] = df["_STATE"].map(STATE_MAP)
    out["checkup"] = df["CHECKUP1"].map(CHECKUP_MAP)

    # Binary-ish behaviours (1=yes, 2=no in BRFSS)
    out["smoked_100"] = df["SMOKE100"].map({1: 1, 2: 0})
    out["exercise_30d"] = df["EXERANY2"].map({1: 1, 2: 0})
    drink_col = "DRNKANY5" if "DRNKANY5" in df.columns else "DRNKANY6"
    out["drink_30d"] = df[drink_col].map({1: 1, 2: 0})
    out["ever_depression_dx"] = df["ADDEPEV3"].map({1: 1, 2: 0})
    if "VETERAN3" in df.columns:
        out["veteran"] = df["VETERAN3"].map({1: 1, 2: 0})
    out["children"] = df.get("CHILDREN").apply(
        lambda v: 0 if v == 88 else (np.nan if pd.isna(v) or v in (77, 99) else int(v))
    )

    # Drop rows with missing target or key demographics
    out = out.dropna(subset=[
        "menthlth_days", "age_group", "sex", "general_health",
        "education", "employment", "marital_status",
    ])

    # Target: Frequent Mental Distress = >=14 poor-mental-health days / 30
    out["fmd"] = (out["menthlth_days"] >= 14).astype(int)

    # Fill remaining categorical NaNs with "Unknown" and numeric with median
    for col in ["race", "income", "bmi_category", "state", "checkup"]:
        out[col] = out[col].fillna("Unknown")
    for col in ["smoked_100", "exercise_30d", "drink_30d",
                "ever_depression_dx", "veteran", "children", "physhlth_days"]:
        if col in out.columns:
            out[col] = out[col].fillna(out[col].median())
    out = out.reset_index(drop=True)
    return out


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["poor_general_health"] = out["general_health"].isin(["Fair", "Poor"]).astype(int)
    out["is_unemployed"] = out["employment"].isin(
        ["Out of work >=1 year", "Out of work <1 year"]
    ).astype(int)
    out["low_income"] = out["income"].isin(["<$10K", "$10-15K", "$15-20K", "$20-25K"]).astype(int)
    out["any_physical_distress"] = (out["physhlth_days"] >= 14).astype(int)
    out["college_grad"] = (out["education"] == "College graduate").astype(int)
    return out


def stratified_sample(df: pd.DataFrame, n: int = 3000, seed: int = 42) -> pd.DataFrame:
    pos = df[df["fmd"] == 1]
    neg = df[df["fmd"] == 0]
    p = len(pos) / len(df)
    n_pos = int(round(n * p))
    n_neg = n - n_pos
    out = pd.concat([
        pos.sample(n_pos, random_state=seed),
        neg.sample(n_neg, random_state=seed),
    ]).sample(frac=1, random_state=seed).reset_index(drop=True)
    return out


def row_to_survey_prose(row: pd.Series) -> str:
    """Render a respondent as a short first-person-ish paragraph for the LLM."""
    parts = [
        f"Respondent is a {row['age_group']}-year-old {row['sex'].lower()} "
        f"living in {row['state']}.",
        f"Self-rated general health: {row['general_health']}.",
        f"Education: {row['education']}. "
        f"Employment: {row['employment']}. "
        f"Marital status: {row['marital_status']}. "
        f"Household income: {row['income']}.",
        f"BMI category: {row['bmi_category']}. "
        f"Reports {int(row['physhlth_days'])} poor-physical-health days in the last 30.",
    ]
    behaviours = []
    if row.get("smoked_100") == 1:
        behaviours.append("has smoked at least 100 cigarettes in lifetime")
    if row.get("exercise_30d") == 1:
        behaviours.append("exercised in the last 30 days")
    else:
        behaviours.append("did not exercise in the last 30 days")
    if row.get("drink_30d") == 1:
        behaviours.append("consumed alcohol in the last 30 days")
    if row.get("ever_depression_dx") == 1:
        behaviours.append("has previously been told by a doctor they have a depressive disorder")
    if behaviours:
        parts.append("Behaviours: " + "; ".join(behaviours) + ".")
    parts.append(f"Last routine checkup: {row['checkup']}.")
    return " ".join(parts)


def build_dataset(n_sample: int = 3000, seed: int = 42,
                  nrows: int | None = None) -> pd.DataFrame:
    df = load_raw(nrows=nrows)
    df = clean(df)
    df = engineer_features(df)
    df = stratified_sample(df, n=n_sample, seed=seed)
    df["survey_text"] = df.apply(row_to_survey_prose, axis=1)
    return df


if __name__ == "__main__":
    df = build_dataset()
    out = DATA_DIR / "brfss_sample.parquet"
    df.to_parquet(out, index=False)
    print(f"Saved {len(df)} rows to {out}")
    print(df.head(3)[[
        "age_group", "sex", "general_health", "employment",
        "menthlth_days", "fmd",
    ]])
    print("\nFMD positive rate:", df["fmd"].mean().round(3))
    print("\nExample survey_text:")
    print(df.loc[0, "survey_text"])

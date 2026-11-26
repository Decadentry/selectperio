"""Self-reported oral health (SROH) items and feature engineering.

The eight items are the CDC/AAP self-report periodontal questions (Eke et al.), in the order used by
Stamatelou et al. 2026 (Table 1):

q1 think you might have gum disease (1 yes, 0 no)
q2 rate the health of your teeth and gums (1 excellent, 2 very good, 3 good, 4 fair, 5 poor)
q3 ever had treatment for gum disease (1/0)
q4 ever had teeth become loose on their own (1/0)
q5 ever been told you lost bone around your teeth (1/0)
q6 noticed a tooth that does not look right (1/0)
q7 days in the past week you used dental floss (0-7)
q8 days in the past week you used mouthwash (0-7)

plus ``age`` (years) and ``sex`` (0 female, 1 male).
"""

from __future__ import annotations

import pandas as pd

QUESTION_COLUMNS: list[str] = ["q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8"]
INPUT_COLUMNS: list[str] = [*QUESTION_COLUMNS, "age", "sex"]
BINARY_ITEMS: list[str] = ["q1", "q3", "q4", "q5", "q6", "sex"]

#: Features given to both classifiers (Q2 kept ordinal and as a "poor" indicator).
MODEL_FEATURES: list[str] = [
    "q1adj", "q2", "q2_poor", "q3", "q4", "q5", "q6", "q7", "q8", "age", "sex",
]

#: "Unreliability level" feature set used to find non-similar label duplicates (age excluded).
UL1_FEATURES: list[str] = ["q1adj", "q3", "q4", "q5", "q6", "q7", "q8", "sex"]


def validate_sroh(df: pd.DataFrame) -> pd.DataFrame:
    """Check that ``df`` holds complete, in-range SROH inputs and return a numeric copy.

    Raises ``ValueError`` with a readable message on missing columns, missing values or values
    outside the documented coding.
    """
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    out = df.copy()
    for col in INPUT_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    if out[INPUT_COLUMNS].isna().any().any():
        bad = out[INPUT_COLUMNS].columns[out[INPUT_COLUMNS].isna().any()].tolist()
        raise ValueError(f"missing or non-numeric values in columns: {bad}")
    checks = {c: (0, 1) for c in BINARY_ITEMS}
    checks.update({"q2": (1, 5), "q7": (0, 7), "q8": (0, 7), "age": (0, 120)})
    for col, (lo, hi) in checks.items():
        if ((out[col] < lo) | (out[col] > hi)).any():
            raise ValueError(f"column {col!r} has values outside [{lo}, {hi}]")
    for col in [*BINARY_ITEMS, "q2", "q7", "q8"]:
        if (out[col] % 1 != 0).any():
            raise ValueError(f"column {col!r} must hold whole numbers")
    return out


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of validated inputs with the engineered features added.

    * ``q1adj``: q1 recoded to 1 when the person reports past gum treatment (q3 = 1).
    * ``q2_poor``: 1 when q2 is "poor" (5).
    """
    out = validate_sroh(df)
    out["q1adj"] = ((out["q1"] == 1) | (out["q3"] == 1)).astype(int)
    out["q2_poor"] = (out["q2"] == 5).astype(int)
    return out

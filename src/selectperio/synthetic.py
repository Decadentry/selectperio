"""Synthetic SROH data for tests and demos (no real people)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic(n: int = 600, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """Generate ``n`` synthetic respondents and NP/MP/SP categories with a learnable signal."""
    rng = np.random.default_rng(seed)
    cat = rng.choice(["NP", "MP", "SP"], size=n, p=[0.4, 0.4, 0.2])
    sev = np.select([cat == "NP", cat == "MP"], [0.0, 1.0], 2.0)

    def yes(base: float, slope: float) -> np.ndarray:
        return (rng.random(n) < np.clip(base + slope * sev, 0, 1)).astype(int)

    df = pd.DataFrame(
        {
            "q1": yes(0.08, 0.30),
            "q2": np.clip(np.round(2.6 + 0.8 * sev + rng.normal(0, 0.7, n)), 1, 5).astype(int),
            "q3": yes(0.05, 0.30),
            "q4": yes(0.08, 0.25),
            "q5": yes(0.08, 0.20),
            "q6": yes(0.10, 0.12),
            "q7": rng.integers(0, 8, n),
            "q8": rng.integers(0, 8, n),
            "age": np.clip(np.round(45 + 6 * sev + rng.normal(0, 12, n)), 30, 85).astype(int),
            "sex": rng.integers(0, 2, n),
        }
    )
    return df, pd.Series(cat, name="category")

"""Non-similar label duplicates (nSLDs): identical feature patterns with conflicting labels."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd


def find_nslds(
    df: pd.DataFrame, columns: Sequence[str], label_col: str, mode: str = "all"
) -> pd.Series:
    """Return a boolean mask (True = remove) of non-similar label duplicates.

    ``mode="all"`` (as in Stamatelou et al. 2026) flags every row of a feature pattern that occurs with
    more than one label. ``mode="minority"`` flags only rows whose label differs from the pattern's
    single most frequent label (all rows of a pattern are flagged when the top labels tie).
    ``mode="none"`` flags nothing.
    """
    if mode not in {"all", "minority", "none"}:
        raise ValueError("mode must be 'all', 'minority' or 'none'")
    if mode == "none" or len(df) == 0:
        return pd.Series(False, index=df.index)
    key = df[list(columns)].astype(str).agg("|".join, axis=1)
    labels = df[label_col].astype(str)
    if mode == "all":
        n_labels = labels.groupby(key).transform("nunique")
        return n_labels > 1
    counts = pd.crosstab(key, labels)
    top = counts.max(axis=1)
    n_top = counts.eq(top, axis=0).sum(axis=1)
    majority = counts.idxmax(axis=1).where(n_top == 1)
    maj = key.map(majority)
    return maj.isna() | (maj != labels)

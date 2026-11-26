"""Build an SROH + CPITN-like analysis set from public NHANES 2009-2014 files.

NHANES data are produced by the US National Center for Health Statistics (CDC/NCHS) and are in the
public domain. Files needed per cycle: OHQ (oral health questionnaire), OHXPER (full-mouth periodontal
exam) and DEMO (demographics). See scripts/download_nhanes.py.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .labels import category_from_max_depth

CYCLES: dict[str, str] = {"F": "2009-2010", "G": "2011-2012", "H": "2013-2014"}
ITEM_MAP: dict[str, str] = {
    "q1": "OHQ835", "q2": "OHQ845", "q3": "OHQ850", "q4": "OHQ855",
    "q5": "OHQ860", "q6": "OHQ865", "q7": "OHQ870", "q8": "OHQ875",
}


def _yes_no(x: pd.Series) -> pd.Series:
    return x.map({1.0: 1, 2.0: 0})


def recode_ohq(ohq: pd.DataFrame) -> pd.DataFrame:
    """Recode NHANES OHQ items to the selectperio coding (refused / don't know -> NaN)."""
    r = ohq.round(0)
    out = pd.DataFrame({"SEQN": r["SEQN"].astype(int)})
    for q in ("q1", "q3", "q4", "q5", "q6"):
        out[q] = _yes_no(r[ITEM_MAP[q]])
    out["q2"] = r["OHQ845"].where(r["OHQ845"].between(1, 5))
    for q in ("q7", "q8"):
        out[q] = r[ITEM_MAP[q]].where(r[ITEM_MAP[q]].between(0, 7))
    return out


def max_probing_depth(per: pd.DataFrame) -> pd.Series:
    """Deepest valid probing depth (mm) per person from OHXPER (99 = not assessed)."""
    cols = [c for c in per.columns if len(c) == 8 and c.startswith("OHX") and c[5:7] == "PC"]
    v = per[cols].round(0)
    v = v.where(v < 99)
    return v.max(axis=1, skipna=True)


def build_cycle(raw_dir: str | Path, letter: str) -> pd.DataFrame:
    """Analysis rows for one cycle: adults 30+, complete periodontal exam, complete SROH items."""
    raw = Path(raw_dir)
    ohq = pd.read_sas(raw / f"OHQ_{letter}.xpt")
    per = pd.read_sas(raw / f"OHXPER_{letter}.xpt")
    demo = pd.read_sas(raw / f"DEMO_{letter}.xpt")
    per = per[per["OHDPDSTS"].round(0) == 1].copy()
    per["max_pd"] = max_probing_depth(per)
    per["SEQN"] = per["SEQN"].astype(int)
    d = pd.DataFrame(
        {
            "SEQN": demo["SEQN"].astype(int),
            "age": demo["RIDAGEYR"].round(0),
            "sex": demo["RIAGENDR"].round(0).map({1.0: 1, 2.0: 0}),
        }
    )
    df = recode_ohq(ohq).merge(d, on="SEQN").merge(per[["SEQN", "max_pd"]], on="SEQN")
    df = df[df["age"] >= 30].dropna()
    df["category"] = df["max_pd"].map(category_from_max_depth)
    df["cycle"] = CYCLES[letter]
    cols = ["SEQN", "cycle", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "age", "sex"]
    df[cols[2:]] = df[cols[2:]].astype(int)
    return df[[*cols, "max_pd", "category"]].reset_index(drop=True)


def build_cohort(raw_dir: str | Path, letters: str = "FGH") -> pd.DataFrame:
    """Concatenate :func:`build_cycle` over the requested cycles."""
    return pd.concat([build_cycle(raw_dir, c) for c in letters], ignore_index=True)


def flow_counts(raw_dir: str | Path, letter: str) -> dict:
    """Participant counts at each inclusion step for one cycle (for the flow diagram)."""
    raw = Path(raw_dir)
    ohq = recode_ohq(pd.read_sas(raw / f"OHQ_{letter}.xpt"))
    per = pd.read_sas(raw / f"OHXPER_{letter}.xpt")
    demo = pd.read_sas(raw / f"DEMO_{letter}.xpt")
    age = demo.set_index(demo["SEQN"].astype(int))["RIDAGEYR"]
    per_ok = per[per["OHDPDSTS"].round(0) == 1]
    seq_per = set(per_ok["SEQN"].astype(int))
    mpd = max_probing_depth(per_ok)
    seq_pd = set(per_ok["SEQN"].astype(int)[mpd.notna().to_numpy()])
    adults = set(age[age >= 30].index)
    complete = set(ohq.dropna()["SEQN"])
    return {
        "cycle": CYCLES[letter],
        "periodontal_exam_complete": len(seq_per),
        "age_30_plus": len(seq_per & adults),
        "with_probing_depth": len(seq_pd & adults),
        "complete_sroh": len(seq_pd & adults & complete),
    }


__all__ = ["CYCLES", "ITEM_MAP", "build_cohort", "build_cycle", "flow_counts", "max_probing_depth",
           "recode_ohq"]

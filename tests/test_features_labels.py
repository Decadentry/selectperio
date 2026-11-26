import math

import pandas as pd
import pytest

from selectperio import add_engineered, category_from_cpitn, category_from_max_depth, validate_sroh


def row(**kw):
    base = dict(q1=0, q2=3, q3=0, q4=0, q5=0, q6=0, q7=3, q8=0, age=50, sex=1)
    base.update(kw)
    return pd.DataFrame([base])


def test_q1_adjusted_by_gum_treatment():
    out = add_engineered(pd.concat([row(q1=0, q3=1), row(q1=0, q3=0), row(q1=1, q3=0)]))
    assert out["q1adj"].tolist() == [1, 0, 1]


def test_q2_poor_indicator():
    out = add_engineered(pd.concat([row(q2=5), row(q2=4)]))
    assert out["q2_poor"].tolist() == [1, 0]


@pytest.mark.parametrize("col,val", [("q2", 6), ("q2", 0), ("q7", 8), ("q1", 2), ("sex", -1), ("age", 130)])
def test_out_of_range_rejected(col, val):
    with pytest.raises(ValueError, match=col):
        validate_sroh(row(**{col: val}))


def test_missing_column_and_value():
    with pytest.raises(ValueError, match="missing required columns"):
        validate_sroh(row().drop(columns=["q5"]))
    with pytest.raises(ValueError, match="missing or non-numeric"):
        validate_sroh(row(q4=None))
    with pytest.raises(ValueError, match="whole numbers"):
        validate_sroh(row(q7=2.5))


def test_validate_does_not_mutate_input():
    df = row()
    df["q1"] = df["q1"].astype(str)
    validate_sroh(df)
    assert df["q1"].tolist() == ["0"]


@pytest.mark.parametrize("code,cat", [(0, "NP"), (1, "NP"), (2, "NP"), (3, "MP"), (4, "SP")])
def test_cpitn_categories(code, cat):
    assert category_from_cpitn(code) == cat


def test_cpitn_invalid_and_missing():
    assert category_from_cpitn(math.nan) is None
    with pytest.raises(ValueError):
        category_from_cpitn(5)


@pytest.mark.parametrize("pd_mm,cat", [(1, "NP"), (3, "NP"), (4, "MP"), (5, "MP"), (6, "SP"), (12, "SP")])
def test_depth_categories(pd_mm, cat):
    assert category_from_max_depth(pd_mm) == cat


def test_depth_invalid():
    assert category_from_max_depth(math.nan) is None
    with pytest.raises(ValueError):
        category_from_max_depth(-1)

import numpy as np
import pandas as pd
import pytest

from selectperio import find_nslds
from selectperio.evaluate import risk_coverage, selective_metrics, threshold_for_risk, wilson_ci


def frame():
    return pd.DataFrame({"a": [1, 1, 1, 2, 2, 3], "b": [0, 0, 0, 1, 1, 1],
                         "y": ["NP", "NP", "SP", "SP", "SP", "MP"]})


def test_nsld_all_removes_whole_conflicting_pattern():
    assert find_nslds(frame(), ["a", "b"], "y", "all").tolist() == [True, True, True, False, False, False]


def test_nsld_minority_keeps_majority():
    got = find_nslds(frame(), ["a", "b"], "y", "minority").tolist()
    assert got == [False, False, True, False, False, False]


def test_nsld_minority_tie_removes_all():
    df = pd.DataFrame({"a": [1, 1], "y": ["NP", "SP"]})
    assert find_nslds(df, ["a"], "y", "minority").tolist() == [True, True]


def test_nsld_none_and_bad_mode():
    assert not find_nslds(frame(), ["a"], "y", "none").any()
    with pytest.raises(ValueError):
        find_nslds(frame(), ["a"], "y", "drop")


def test_selective_metrics_counts():
    truth = pd.Series(["NP", "NP", "SP", "SP", "MP", "MP"])
    lab = pd.Series(["NP", "abstain", "SP", "NP", "abstain", "SP"])
    m = selective_metrics(truth, lab)
    assert m["n_np_sp"] == 4 and m["n_labelled"] == 3
    assert m["coverage"] == pytest.approx(0.75)
    assert m["accuracy"] == pytest.approx(2 / 3)
    assert m["errors"] == 1
    assert m["sensitivity"] == pytest.approx(0.5)
    assert m["specificity"] == pytest.approx(1.0)
    assert m["mp_leak"] == pytest.approx(0.5)


def test_selective_metrics_all_abstain():
    m = selective_metrics(pd.Series(["NP", "SP"]), pd.Series(["abstain", "abstain"]))
    assert m["coverage"] == 0 and m["accuracy"] is None and m["accuracy_ci95"] is None


def test_selective_metrics_length_mismatch():
    with pytest.raises(ValueError):
        selective_metrics(pd.Series(["NP"]), pd.Series(["NP", "SP"]))


def test_wilson():
    lo, hi = wilson_ci(10, 10)
    assert hi == pytest.approx(1.0) and 0.65 < lo < 0.75
    assert all(np.isnan(wilson_ci(0, 0)))


def test_risk_coverage_monotone_inputs():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.01, 0.4, 0.6, 0.99])
    rc = risk_coverage(y, p)
    assert rc["risk"].iloc[-1] == 0 and rc["coverage"].iloc[-1] == 1
    p2 = np.array([0.01, 0.6, 0.4, 0.99])
    rc2 = risk_coverage(y, p2)
    assert rc2["risk"].iloc[-1] == pytest.approx(0.5)
    assert threshold_for_risk(y, p2, 0.0) == pytest.approx(0.99)
    assert threshold_for_risk(y, p2, 0.5) == pytest.approx(0.6)


def test_threshold_for_risk_never_splits_ties():
    y = np.array([1, 1, 1, 0])
    p = np.array([0.9, 0.9, 0.9, 0.9])
    assert threshold_for_risk(y, p, 0.0) == pytest.approx(1.01)
    assert threshold_for_risk(y, p, 0.25) == pytest.approx(0.9)


def test_f1_zero_and_population_shares():
    m = selective_metrics(pd.Series(["NP", "SP", "SP"]), pd.Series(["SP", "NP", "abstain"]))
    assert m["f1_sp"] == 0.0
    assert m["sp_labelled_share"] == 0.0 and m["np_labelled_share"] == 0.0

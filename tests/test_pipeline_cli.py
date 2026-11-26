import numpy as np
import pandas as pd
import pytest

from selectperio import SelectiveLabeler
from selectperio.cli import main
from selectperio.pipeline import derive_interval, rule_label
from selectperio.synthetic import make_synthetic


@pytest.fixture(scope="module")
def data():
    return make_synthetic(900, seed=1)


def fitted(data, **kw):
    df, y = data
    kw.setdefault("backend", "sklearn")
    return SelectiveLabeler(**kw).fit(df.iloc[:600], y.iloc[:600])


def test_fit_predict_shapes_and_labels(data):
    df, _ = data
    m = fitted(data)
    out = m.predict(df.iloc[600:])
    assert len(out) == 300
    assert set(out["label"]) <= {"NP", "SP", "abstain"}
    assert ((out["conf_a"] >= 0.5) & (out["conf_a"] <= 1)).all()
    lab = out[out["label"] != "abstain"]
    lo, hi = m.interval_
    assert ((lab["conf_z"] >= lo) & (lab["conf_z"] <= hi)).all()
    assert (lab["conf_a"] >= 0.85).all()


def test_gate_enforces_rule_patterns(data):
    df, _ = data
    out = fitted(data, z_interval=(0.5, 1.0)).predict(df.iloc[600:])
    implied = rule_label(df.iloc[600:]["q1"], df.iloc[600:]["q3"])
    lab = out["label"] != "abstain"
    assert (out.loc[lab, "label"] == implied[lab]).all()


def test_deterministic(data):
    df, _ = data
    a = fitted(data, seed=3).predict(df.iloc[600:])
    b = fitted(data, seed=3).predict(df.iloc[600:])
    pd.testing.assert_frame_equal(a, b)


def test_full_interval_labels_more_than_paper_interval(data):
    df, _ = data
    wide = fitted(data, z_interval=(0.5, 1.0), consistency_gate=False).predict(df.iloc[600:])
    narrow = fitted(data, consistency_gate=False).predict(df.iloc[600:])
    assert (wide["label"] != "abstain").sum() >= (narrow["label"] != "abstain").sum()


def test_derive_mode_runs(data):
    m = fitted(data, z_interval="derive", nsld_mode="none", use_rules=False,
               consistency_gate=False, max_risk=0.1, max_mp_leak=0.2)
    lo, hi = m.interval_
    assert (lo <= hi) or (lo, hi) == (1.0, 0.0)


def test_invalid_inputs(data):
    df, y = data
    with pytest.raises(ValueError):
        SelectiveLabeler(backend="sklearn").fit(df, y.replace("NP", "XX"))
    with pytest.raises(ValueError):
        SelectiveLabeler(backend="sklearn", z_interval=(0.9, 0.8)).fit(df, y)
    with pytest.raises(ValueError):
        SelectiveLabeler(backend="sklearn", z_interval="auto").fit(df, y)
    with pytest.raises(ValueError):
        SelectiveLabeler(backend="nope").fit(df, y)
    with pytest.raises(RuntimeError):
        SelectiveLabeler().predict(df)
    only_np = y.where(y != "SP", "NP")
    with pytest.raises(ValueError, match="both NP and SP"):
        SelectiveLabeler(backend="sklearn").fit(df, only_np)


def test_derive_interval_logic():
    conf = np.array([0.95, 0.9, 0.85, 0.7])
    correct = np.array([True, True, False, True])
    lo, hi = derive_interval(np.array([0.6]), conf, correct)
    assert lo > 0.85 and hi >= 0.95
    assert derive_interval(np.array([]), conf, np.zeros(4, bool)) == (1.0, 0.0)
    lo2, hi2 = derive_interval(np.array([0.6]), conf, correct, max_risk=0.34)
    assert lo2 <= 0.85
    with pytest.raises(ValueError):
        derive_interval(np.array([]), conf, correct, max_risk=2)


def test_catboost_backend_if_installed(data):
    pytest.importorskip("catboost")
    df, _ = data
    out = fitted(data, backend="catboost").predict(df.iloc[600:])
    assert len(out) == 300


def test_cli_demo_and_label(tmp_path, data, capsys):
    assert main(["demo", "--n", "600", "--backend", "sklearn"]) == 0
    assert "research and education use only" in capsys.readouterr().out
    df, y = data
    train = df.iloc[:600].assign(category=y.iloc[:600].values)
    train.to_csv(tmp_path / "train.csv", index=False)
    df.iloc[600:].to_csv(tmp_path / "new.csv", index=False)
    rc = main(["label", "--train", str(tmp_path / "train.csv"), "--input", str(tmp_path / "new.csv"),
               "--out", str(tmp_path / "out.csv"), "--backend", "sklearn", "--z-interval", "0.6,1.0"])
    assert rc == 0
    out = pd.read_csv(tmp_path / "out.csv")
    assert {"label", "reason", "p_sp_z"} <= set(out.columns) and len(out) == 300


def test_cli_errors(tmp_path, data, capsys):
    df, y = data
    df.iloc[:50].to_csv(tmp_path / "t.csv", index=False)
    rc = main(["label", "--train", str(tmp_path / "t.csv"), "--input", str(tmp_path / "t.csv"),
               "--out", str(tmp_path / "o.csv"), "--backend", "sklearn"])
    assert rc == 2 and "label column" in capsys.readouterr().err
    rc = main(["label", "--train", str(tmp_path / "missing.csv"), "--input", "x", "--out", "y"])
    assert rc == 2
    with pytest.raises(SystemExit):
        main(["demo", "--z-interval", "abc"])


def test_labels_aligned_by_position(data):
    df, y = data
    d = df.iloc[:600].copy()
    d.index = d.index + 10_000
    a = SelectiveLabeler(backend="sklearn").fit(d, y.iloc[:600])
    b = SelectiveLabeler(backend="sklearn").fit(df.iloc[:600], y.iloc[:600].to_numpy())
    assert a.n_nsld_removed_ == b.n_nsld_removed_
    with pytest.raises(ValueError, match="one value per row"):
        SelectiveLabeler(backend="sklearn").fit(df.iloc[:10], y.iloc[:9])
    with pytest.raises(ValueError, match="a_threshold"):
        SelectiveLabeler(backend="sklearn", a_threshold=5).fit(df.iloc[:600], y.iloc[:600])


def test_cli_output_errors_and_clashes(tmp_path, data, capsys):
    df, y = data
    train = df.iloc[:600].assign(category=y.iloc[:600].values)
    train.to_csv(tmp_path / "train.csv", index=False)
    df.iloc[600:].assign(label="x").to_csv(tmp_path / "clash.csv", index=False)
    base = ["label", "--train", str(tmp_path / "train.csv"), "--backend", "sklearn"]
    assert main([*base, "--input", str(tmp_path / "clash.csv"), "--out", str(tmp_path / "o.csv")]) == 2
    assert "output column" in capsys.readouterr().err
    assert not (tmp_path / "o.csv").exists()
    df.iloc[600:].to_csv(tmp_path / "new.csv", index=False)
    rc = main([*base, "--input", str(tmp_path / "new.csv"), "--out", str(tmp_path / "no" / "dir" / "o.csv")])
    assert rc == 2

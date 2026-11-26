"""Metrics for selective labelling: coverage, accuracy on labelled cases, MP leakage."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score 95% interval for a proportion k/n ((nan, nan) when n = 0)."""
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def selective_metrics(truth: pd.Series, label: pd.Series) -> dict:
    """Summarise selective labels against reference NP/MP/SP categories.

    ``label`` holds "NP", "SP" or "abstain". Accuracy, sensitivity (SP), specificity (NP) and F1 are
    computed on the NP/SP cases that received a label ("among labelled"); ``sp_labelled_share`` and
    ``np_labelled_share`` give the share of ALL reference SP / NP cases that received a correct label;
    ``mp_leak`` is the share of MP cases that
    received an NP or SP label (lower is better).
    """
    t = pd.Series(truth).astype(str).to_numpy()
    lab = pd.Series(label).astype(str).to_numpy()
    if len(t) != len(lab):
        raise ValueError("truth and label must have the same length")
    is_bin = t != "MP"
    given = lab != "abstain"
    n_bin = int(is_bin.sum())
    sel = is_bin & given
    n_sel = int(sel.sum())
    correct = int((lab[sel] == t[sel]).sum())
    tp = int(((lab == "SP") & (t == "SP")).sum())
    fn_sel = int(((lab == "NP") & (t == "SP")).sum())
    tn = int(((lab == "NP") & (t == "NP")).sum())
    fp = int(((lab == "SP") & (t == "NP")).sum())
    n_mp = int((t == "MP").sum())
    mp_given = int(((t == "MP") & given).sum())

    def ratio(a: int, b: int) -> float | None:
        return None if b == 0 else a / b

    prec = ratio(tp, tp + fp)
    sens = ratio(tp, tp + fn_sel)
    if prec is None or sens is None:
        f1 = None
    else:
        f1 = 0.0 if prec + sens == 0 else 2 * prec * sens / (prec + sens)
    lo, hi = wilson_ci(correct, n_sel)
    return {
        "n_np_sp": n_bin,
        "n_labelled": n_sel,
        "n_labelled_np": int((sel & (lab == "NP")).sum()),
        "n_labelled_sp": int((sel & (lab == "SP")).sum()),
        "coverage": ratio(n_sel, n_bin),
        "accuracy": ratio(correct, n_sel),
        "accuracy_ci95": None if n_sel == 0 else [lo, hi],
        "errors": n_sel - correct,
        "sensitivity": sens,
        "specificity": ratio(tn, tn + fp),
        "ppv_sp": prec,
        "f1_sp": f1,
        "sp_labelled_share": ratio(tp, int((t == "SP").sum())),
        "np_labelled_share": ratio(tn, int((t == "NP").sum())),
        "n_mp": n_mp,
        "n_mp_labelled": mp_given,
        "mp_leak": ratio(mp_given, n_mp),
    }


def auroc(truth_sp: np.ndarray, score: np.ndarray) -> float | None:
    """AUROC, or None when only one class is present."""
    truth_sp = np.asarray(truth_sp).astype(int)
    if len(np.unique(truth_sp)) < 2:
        return None
    return float(roc_auc_score(truth_sp, score))


def risk_coverage(truth_sp: np.ndarray, p_sp: np.ndarray) -> pd.DataFrame:
    """Risk-coverage curve: error rate among the most confident k cases, for every k."""
    truth_sp = np.asarray(truth_sp).astype(int)
    p_sp = np.asarray(p_sp, float)
    conf = np.maximum(p_sp, 1 - p_sp)
    order = np.argsort(-conf, kind="stable")
    wrong = ((p_sp >= 0.5).astype(int) != truth_sp)[order]
    k = np.arange(1, len(order) + 1)
    return pd.DataFrame(
        {"coverage": k / len(order), "risk": np.cumsum(wrong) / k, "min_confidence": conf[order]}
    )


def threshold_for_risk(truth_sp: np.ndarray, p_sp: np.ndarray, max_risk: float) -> float:
    """Smallest confidence threshold whose selective risk on (truth, p) is at most ``max_risk``.

    Use with out-of-fold training probabilities so the threshold is fixed before any test data are
    seen. Returns 1.01 (label nothing) when no threshold qualifies.
    """
    truth_sp = np.asarray(truth_sp).astype(int)
    p_sp = np.asarray(p_sp, float)
    conf = np.maximum(p_sp, 1 - p_sp)
    wrong = (p_sp >= 0.5).astype(int) != truth_sp
    # Evaluate only at distinct confidence values so tied cases are never split.
    best = 1.01
    for c in np.unique(conf)[::-1]:
        sel = conf >= c
        if wrong[sel].mean() <= max_risk + 1e-12:
            best = float(c)
    return best

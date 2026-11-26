"""Two-stage selective labeller (Separator-A -> rules -> Separator-Z -> probability interval).

Re-implementation of the pipeline described by Stamatelou et al. 2026 from the published text.
Where the text leaves a choice open, the choice made here is documented in the docstrings and in
docs/SPEC.md. Every decision that uses reference labels is made on training data only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .features import MODEL_FEATURES, UL1_FEATURES, add_engineered
from .models import make_classifier
from .noise import find_nslds

#: (q1, q3) answer patterns kept for Separator-Z training, with the label they must carry.
RULE_PATTERNS: dict[tuple[int, int], str] = {(0, 0): "NP", (1, 1): "SP", (0, 1): "SP"}


def _confidence(p_sp: np.ndarray) -> np.ndarray:
    return np.maximum(p_sp, 1.0 - p_sp)


def rule_label(q1: pd.Series, q3: pd.Series) -> pd.Series:
    """Label implied by the (raw q1, q3) rule pattern, or NaN when the pattern has no rule."""
    keys = list(zip(q1.astype(int), q3.astype(int), strict=True))
    return pd.Series([RULE_PATTERNS.get(k, np.nan) for k in keys], index=q1.index, dtype=object)


def derive_interval(
    conf_mp: np.ndarray,
    conf_np_sp: np.ndarray,
    correct_np_sp: np.ndarray,
    max_risk: float = 0.0,
    max_mp_leak: float = 0.0,
    grid: np.ndarray | None = None,
) -> tuple[float, float]:
    """Choose a confidence interval [lo, hi] from training data only.

    Picks the interval that keeps the most correctly labelled NP/SP training cases while
    (a) the error rate among NP/SP cases inside the interval is at most ``max_risk`` and
    (b) the share of moderate (MP) training cases inside the interval is at most ``max_mp_leak``.
    With the defaults (0, 0) this mirrors the paper's aim: no errors and no MP case labelled.
    Ties go to the wider interval. Returns (1.0, 0.0) (an empty interval) when none qualifies.
    """
    if not (0.0 <= max_risk <= 1.0 and 0.0 <= max_mp_leak <= 1.0):
        raise ValueError("max_risk and max_mp_leak must be in [0, 1]")
    grid = np.round(np.arange(0.50, 1.0001, 0.01), 2) if grid is None else np.asarray(grid)
    conf_mp = np.asarray(conf_mp, float)
    conf_np_sp = np.asarray(conf_np_sp, float)
    correct_np_sp = np.asarray(correct_np_sp, bool)
    n_mp = len(conf_mp)
    best: tuple[int, float, float, float] = (0, -1.0, 1.0, 0.0)
    for i, lo in enumerate(grid):
        for hi in grid[i:]:
            mp_in = int(np.sum((conf_mp >= lo) & (conf_mp <= hi)))
            if n_mp and mp_in / n_mp > max_mp_leak + 1e-12:
                continue
            if not n_mp and mp_in:
                continue
            inside = (conf_np_sp >= lo) & (conf_np_sp <= hi)
            n_in = int(inside.sum())
            if n_in == 0:
                continue
            wrong = int(np.sum(inside & ~correct_np_sp))
            if wrong / n_in > max_risk + 1e-12:
                continue
            cand = (n_in - wrong, float(hi - lo), float(lo), float(hi))
            if cand[:2] > best[:2]:
                best = cand
    return (best[2], best[3])


@dataclass
class SelectiveLabeler:
    """Selective NP/SP labeller from SROH questionnaire answers, age and sex.

    Parameters
    ----------
    a_threshold:
        Separator-A confidence (max class probability) needed to continue (paper: 0.85).
    z_interval:
        Separator-Z confidence interval in which a label is given (paper: (0.80, 0.94)), or ``"derive"``
        to choose it from training data with :func:`derive_interval`.
    nsld_mode:
        ``"all"`` (paper), ``"minority"`` or ``"none"``; applied to training data only.
    use_rules:
        Build Separator-Z's training set from the (q1, q3) rule patterns (paper: yes).
    consistency_gate:
        At labelling time, give a label only when Separator-Z agrees with the label implied by the
        person's own (q1, q3) pattern. This is the label-free counterpart of the paper's rules.
    max_risk, max_mp_leak:
        Tolerances used only when ``z_interval="derive"`` (see :func:`derive_interval`).
    oof_folds:
        Folds for the out-of-fold Separator-A probabilities used to select Separator-Z's training rows.
    """

    a_threshold: float = 0.85
    z_interval: tuple[float, float] | str = (0.80, 0.94)
    nsld_mode: str = "all"
    use_rules: bool = True
    consistency_gate: bool = True
    backend: str = "auto"
    seed: int = 0
    max_risk: float = 0.0
    max_mp_leak: float = 0.0
    oof_folds: int = 10
    a_params: dict[str, Any] = field(default_factory=dict)
    z_params: dict[str, Any] = field(default_factory=dict)

    def fit(self, df: pd.DataFrame, labels: pd.Series) -> SelectiveLabeler:
        """Fit on SROH inputs and reference categories ("NP", "MP", "SP")."""
        arr = np.asarray(labels, dtype=object)
        if arr.ndim != 1 or len(arr) != len(df):
            raise ValueError("labels must be one-dimensional with one value per row of df")
        y3 = pd.Series(arr, index=df.index).astype(str)  # aligned by position, not index
        found = set(y3.unique())
        if not found <= {"NP", "MP", "SP"}:
            raise ValueError(f"labels must be 'NP', 'MP' or 'SP'; found {sorted(found - {'NP', 'MP', 'SP'})}")
        if not 0.5 <= self.a_threshold <= 1.0:
            raise ValueError("a_threshold must be in [0.5, 1.0]")
        X = add_engineered(df)
        X["_y"] = y3.values
        nsld = find_nslds(X, UL1_FEATURES, "_y", self.nsld_mode)
        clean = X[~nsld]
        self.n_train_ = len(X)
        self.n_nsld_removed_ = int(nsld.sum())
        mp = clean[clean["_y"] == "MP"]
        bin_ = clean[clean["_y"] != "MP"]
        if bin_["_y"].nunique() < 2:
            raise ValueError("training data need both NP and SP cases after nSLD removal")
        yb = (bin_["_y"] == "SP").astype(int).to_numpy()
        Xa = bin_[MODEL_FEATURES].to_numpy(float)
        self.sep_a_ = make_classifier(self.backend, self.a_params, self.seed).fit(Xa, yb)

        # Out-of-fold Separator-A probabilities on the training NP/SP rows.
        n_splits = int(min(self.oof_folds, np.bincount(yb).min()))
        if n_splits >= 2:
            oof = np.zeros(len(yb))
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
            for tr, te in skf.split(Xa, yb):
                m = make_classifier(self.backend, self.a_params, self.seed).fit(Xa[tr], yb[tr])
                oof[te] = m.predict_proba(Xa[te])[:, 1]
        else:
            oof = self.sep_a_.predict_proba(Xa)[:, 1]
        keep = _confidence(oof) >= self.a_threshold
        if self.use_rules:
            implied = rule_label(bin_["q1"], bin_["q3"]).to_numpy()
            keep &= implied == bin_["_y"].to_numpy()
        z_rows = bin_[keep]
        self.n_sep_a_train_ = len(bin_)
        self.n_sep_z_train_ = len(z_rows)
        if z_rows["_y"].nunique() < 2:
            raise ValueError("Separator-Z training subset has a single class; relax the settings")
        yz = (z_rows["_y"] == "SP").astype(int).to_numpy()
        self.sep_z_ = make_classifier(self.backend, self.z_params, self.seed).fit(
            z_rows[MODEL_FEATURES].to_numpy(float), yz
        )
        if isinstance(self.z_interval, str):
            if self.z_interval != "derive":
                raise ValueError("z_interval must be a (lo, hi) pair or 'derive'")
            # Separator-Z probabilities on training NP/SP rows: out-of-fold for rows Z was
            # trained on, ordinary predictions for the rest (Z never saw them).
            Fb = bin_[MODEL_FEATURES].to_numpy(float)
            cz = self.sep_z_.predict_proba(Fb)[:, 1]
            idx = np.flatnonzero(keep)
            nz = int(min(self.oof_folds, np.bincount(yz).min()))
            if nz >= 2:
                skf = StratifiedKFold(n_splits=nz, shuffle=True, random_state=self.seed)
                for tr, te in skf.split(idx, yz):
                    m = make_classifier(self.backend, self.z_params, self.seed).fit(Fb[idx[tr]], yz[tr])
                    cz[idx[te]] = m.predict_proba(Fb[idx[te]])[:, 1]
            correct = (cz >= 0.5).astype(int) == yb
            cm = (
                _confidence(self.sep_z_.predict_proba(mp[MODEL_FEATURES].to_numpy(float))[:, 1])
                if len(mp)
                else np.array([])
            )
            # Only rows that would pass Separator-A (and the gate, when on) reach the interval.
            passed = _confidence(oof) >= self.a_threshold
            if self.consistency_gate:
                implied = rule_label(bin_["q1"], bin_["q3"]).to_numpy()
                passed &= implied == np.where(cz >= 0.5, "SP", "NP")
            if len(mp):
                pa_mp = self.sep_a_.predict_proba(mp[MODEL_FEATURES].to_numpy(float))[:, 1]
                mp_pass = _confidence(pa_mp) >= self.a_threshold
                cm = np.where(mp_pass, cm, -1.0)
            self.interval_ = derive_interval(
                cm, _confidence(cz)[passed], correct[passed], self.max_risk, self.max_mp_leak
            )
        else:
            lo, hi = self.z_interval
            if not 0.0 <= lo <= hi <= 1.0:
                raise ValueError("z_interval must satisfy 0 <= lo <= hi <= 1")
            self.interval_ = (float(lo), float(hi))
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Label each row "NP", "SP" or "abstain"; returns probabilities and the reason."""
        if not hasattr(self, "sep_z_"):
            raise RuntimeError("call fit() first")
        X = add_engineered(df)
        F = X[MODEL_FEATURES].to_numpy(float)
        pa = self.sep_a_.predict_proba(F)[:, 1]
        pz = self.sep_z_.predict_proba(F)[:, 1]
        ca, cz = _confidence(pa), _confidence(pz)
        zlab = np.where(pz >= 0.5, "SP", "NP")
        lo, hi = self.interval_
        reason = np.full(len(X), "labelled", dtype=object)
        reason[(cz < lo) | (cz > hi)] = "separator_z_outside_interval"
        if self.consistency_gate:
            implied = rule_label(X["q1"], X["q3"]).to_numpy()
            reason[implied != zlab] = "inconsistent_with_q1_q3"
        reason[ca < self.a_threshold] = "separator_a_low_confidence"
        label = np.where(reason == "labelled", zlab, "abstain")
        return pd.DataFrame(
            {"p_sp_a": pa, "conf_a": ca, "p_sp_z": pz, "conf_z": cz, "label": label, "reason": reason},
            index=df.index,
        )

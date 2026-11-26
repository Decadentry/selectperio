"""Gradient-boosted tree back-ends for Separator-A and Separator-Z."""

from __future__ import annotations

from typing import Any

#: Separator-A hyperparameters reported by Stamatelou et al. 2026 (Separator-Z's are not reported;
#: the same values are used for both by default).
PAPER_PARAMS: dict[str, Any] = {"iterations": 13, "learning_rate": 0.70, "depth": 5}


def catboost_available() -> bool:
    """True when the optional ``catboost`` package can be imported."""
    try:
        import catboost  # noqa: F401
    except ImportError:
        return False
    return True


def make_classifier(backend: str = "auto", params: dict[str, Any] | None = None, seed: int = 0):
    """Create a binary classifier with ``fit`` / ``predict_proba``.

    ``backend``: ``"catboost"`` (as in the paper), ``"sklearn"`` (HistGradientBoostingClassifier with the
    same number of trees, learning rate and depth) or ``"auto"`` (CatBoost when installed).
    """
    p = dict(PAPER_PARAMS)
    p.update(params or {})
    if backend == "auto":
        backend = "catboost" if catboost_available() else "sklearn"
    if backend == "catboost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            iterations=int(p["iterations"]),
            learning_rate=float(p["learning_rate"]),
            depth=int(p["depth"]),
            random_seed=seed,
            verbose=0,
            allow_writing_files=False,
            thread_count=1,
        )
    if backend == "sklearn":
        from sklearn.ensemble import HistGradientBoostingClassifier

        return HistGradientBoostingClassifier(
            max_iter=int(p["iterations"]),
            learning_rate=float(p["learning_rate"]),
            max_depth=int(p["depth"]),
            random_state=seed,
            early_stopping=False,
        )
    raise ValueError("backend must be 'auto', 'catboost' or 'sklearn'")

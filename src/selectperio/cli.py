"""Command-line interface: ``selectperio {label,demo,nhanes-build}``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from . import __version__
from .evaluate import selective_metrics
from .pipeline import SelectiveLabeler
from .synthetic import make_synthetic

NOTICE = "selectperio: research and education use only; not a medical device, not for diagnosis."


def _interval(text: str):
    if text == "derive":
        return "derive"
    try:
        lo, hi = (float(x) for x in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use 'lo,hi' (e.g. 0.80,0.94) or 'derive'") from exc
    return (lo, hi)


def _labeler(a: argparse.Namespace) -> SelectiveLabeler:
    return SelectiveLabeler(
        a_threshold=a.a_threshold,
        z_interval=a.z_interval,
        nsld_mode=a.nsld,
        consistency_gate=not a.no_gate,
        backend=a.backend,
        seed=a.seed,
    )


def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--a-threshold", type=float, default=0.85, help="Separator-A confidence")
    p.add_argument("--z-interval", type=_interval, default=(0.80, 0.94), help="lo,hi or derive")
    p.add_argument("--nsld", choices=["all", "minority", "none"], default="all")
    p.add_argument("--no-gate", action="store_true", help="disable the q1/q3 consistency gate")
    p.add_argument("--backend", choices=["auto", "catboost", "sklearn"], default="auto")
    p.add_argument("--seed", type=int, default=0)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="selectperio", description=NOTICE)
    ap.add_argument("--version", action="version", version=f"selectperio {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("label", help="fit on a labelled CSV and label another CSV")
    p.add_argument("--train", required=True, help="CSV with q1..q8, age, sex and a label column")
    p.add_argument("--label-col", default="category", help="column with NP/MP/SP (default category)")
    p.add_argument("--input", required=True, help="CSV with q1..q8, age, sex")
    p.add_argument("--out", required=True, help="output CSV")
    _add_model_args(p)

    p = sub.add_parser("demo", help="run on synthetic data and print metrics")
    p.add_argument("--n", type=int, default=800)
    _add_model_args(p)

    p = sub.add_parser("nhanes-build", help="build the NHANES 2009-2014 analysis CSV")
    p.add_argument("--raw", default="data/raw", help="folder with OHQ/OHXPER/DEMO .xpt files")
    p.add_argument("--out", default="data/nhanes_sroh.csv")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    try:
        if a.cmd == "label":
            train = pd.read_csv(a.train)
            if a.label_col not in train.columns:
                raise ValueError(f"label column {a.label_col!r} not found in {a.train}")
            new = pd.read_csv(a.input)
            clash = [c for c in ("p_sp_a", "conf_a", "p_sp_z", "conf_z", "label", "reason") if c in new]
            if clash:
                raise ValueError(f"input already has output column(s) {clash}; rename them first")
            model = _labeler(a).fit(train, train[a.label_col])
            out = pd.concat([new, model.predict(new)], axis=1)
            out.to_csv(a.out, index=False)
            counts = out["label"].value_counts().to_dict()
            print(f"{NOTICE}\nprocessed {len(out)} rows -> {a.out}; outcome counts: {counts}")
        elif a.cmd == "demo":
            df, y = make_synthetic(a.n, seed=a.seed)
            half = len(df) // 2
            model = _labeler(a).fit(df.iloc[:half], y.iloc[:half])
            pred = model.predict(df.iloc[half:])
            print(NOTICE)
            print(json.dumps(selective_metrics(y.iloc[half:], pred["label"]), indent=2))
        elif a.cmd == "nhanes-build":
            from .nhanes import build_cohort

            df = build_cohort(a.raw)
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(a.out, index=False)
            print(f"{len(df)} rows -> {a.out}; {df['category'].value_counts().to_dict()}")
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # e.g. CatBoostError on degenerate training data
        print(f"error: model fitting failed: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

"""External check of the selective labelling pipeline on NHANES 2009-2014.

Run:  python scripts/download_nhanes.py && python experiments/run_nhanes.py
Writes results/*.json, results/risk_coverage_holdout.csv and docs/figures/*.png.
Design (fixed before looking at hold-out results):
  development = NHANES 2009-2010 + 2011-2012, split 83% train / 17% internal test (stratified, seed 0);
  hold-out    = NHANES 2013-2014 (temporal, never used for fitting or threshold choice).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from selectperio import UL1_FEATURES, SelectiveLabeler, add_engineered, find_nslds  # noqa: E402
from selectperio.evaluate import (  # noqa: E402
    auroc,
    risk_coverage,
    selective_metrics,
    threshold_for_risk,
)
from selectperio.features import MODEL_FEATURES  # noqa: E402
from selectperio.models import make_classifier  # noqa: E402
from selectperio.nhanes import build_cohort, flow_counts  # noqa: E402
from selectperio.pipeline import RULE_PATTERNS, rule_label  # noqa: E402

RAW = ROOT / "data" / "raw"
RES = ROOT / "results"
FIG = ROOT / "docs" / "figures"
BACKEND = "catboost"
N_REPEATS = 20

CONFIGS: dict[str, dict] = {
    "paper_settings": {},
    "paper_settings_nsld_minority": {"nsld_mode": "minority"},
    "paper_settings_no_nsld": {"nsld_mode": "none"},
    "paper_settings_no_gate": {"consistency_gate": False},
    "paper_settings_no_rules_no_gate": {"use_rules": False, "consistency_gate": False},
    "rederived_strict": {"z_interval": "derive"},
    "rederived_5pct": {
        "nsld_mode": "none", "use_rules": False, "consistency_gate": False,
        "z_interval": "derive", "max_risk": 0.05, "max_mp_leak": 0.10,
    },
}


def single_model_selective(train: pd.DataFrame, max_risk: float, seed: int):
    """Baseline: one CatBoost model (paper hyperparameters), threshold from out-of-fold risk."""
    b = train[train["category"] != "MP"]
    X = add_engineered(b)[MODEL_FEATURES].to_numpy(float)
    y = (b["category"] == "SP").astype(int).to_numpy()
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(10, shuffle=True, random_state=seed).split(X, y):
        oof[te] = make_classifier(BACKEND, seed=seed).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    thr = threshold_for_risk(y, oof, max_risk)
    model = make_classifier(BACKEND, seed=seed).fit(X, y)

    def label(df: pd.DataFrame) -> pd.Series:
        p = model.predict_proba(add_engineered(df)[MODEL_FEATURES].to_numpy(float))[:, 1]
        conf = np.maximum(p, 1 - p)
        return pd.Series(np.where(conf >= thr, np.where(p >= 0.5, "SP", "NP"), "abstain"), index=df.index)

    return label, thr, model


def a_auroc(model, df: pd.DataFrame) -> float | None:
    b = df[df["category"] != "MP"]
    p = model.predict_proba(add_engineered(b)[MODEL_FEATURES].to_numpy(float))[:, 1]
    return auroc((b["category"] == "SP").astype(int).to_numpy(), p)


def paper_protocol_subset(df: pd.DataFrame) -> pd.DataFrame:
    """Evaluation subset built the way the paper describes (uses the reference labels):
    nSLDs removed within the set, and NP/SP rows kept only when they match the (q1, q3) rules."""
    X = add_engineered(df)
    X["_y"] = df["category"].values
    keep = ~find_nslds(X, UL1_FEATURES, "_y", "all")
    implied = rule_label(df["q1"], df["q3"])
    rule_ok = (df["category"] == "MP") | (implied == df["category"])
    return df[keep & rule_ok]


def run_split(train, test, hold, seed: int) -> dict:
    out = {}
    for name, cfg in CONFIGS.items():
        m = SelectiveLabeler(backend=BACKEND, seed=seed, **cfg).fit(train, train["category"])
        row = {
            "settings": cfg,
            "interval": list(m.interval_),
            "n_train": m.n_train_,
            "n_nsld_removed": m.n_nsld_removed_,
            "n_separator_a_train": m.n_sep_a_train_,
            "n_separator_z_train": m.n_sep_z_train_,
            "separator_a_auroc_test": a_auroc(m.sep_a_, test),
            "separator_a_auroc_holdout": a_auroc(m.sep_a_, hold),
        }
        for split, d in (("test", test), ("holdout", hold)):
            row[split] = selective_metrics(d["category"], m.predict(d)["label"])
        if name == "paper_settings":
            for split, d in (("test", test), ("holdout", hold)):
                sub = paper_protocol_subset(d)
                row[f"{split}_paper_protocol"] = {
                    "n_rows_after_label_aware_filtering": int(len(sub)),
                    **selective_metrics(sub["category"], m.predict(sub)["label"]),
                }
        out[name] = row
    label, thr, model = single_model_selective(train, 0.05, seed)
    out["single_model_5pct"] = {
        "settings": {"model": "one CatBoost, paper hyperparameters, no nSLD removal", "max_risk": 0.05},
        "confidence_threshold": thr,
        "separator_a_auroc_test": a_auroc(model, test),
        "separator_a_auroc_holdout": a_auroc(model, hold),
        "test": selective_metrics(test["category"], label(test)),
        "holdout": selective_metrics(hold["category"], label(hold)),
    }
    return out


def pattern_table(df: pd.DataFrame) -> list[dict]:
    rows = []
    for (q1, q3), g in df.groupby(["q1", "q3"]):
        c = g["category"].value_counts()
        npc, mpc, spc = (int(c.get(k, 0)) for k in ("NP", "MP", "SP"))
        rows.append({
            "q1": int(q1), "q3": int(q3), "n": int(len(g)), "NP": npc, "MP": mpc, "SP": spc,
            "rule_label": RULE_PATTERNS.get((int(q1), int(q3))),
            "share_sp_among_np_sp": spc / (npc + spc) if npc + spc else None,
        })
    return rows


def make_figures(rc: pd.DataFrame, main: dict, patterns: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(rc["coverage"], rc["risk"], color="#2f6f8f", lw=1.6, label="single model, all thresholds")
    marks = {
        "paper_settings": ("o", "#c0392b", "paper settings"),
        "paper_settings_no_nsld": ("s", "#e67e22", "paper settings, no nSLD removal"),
        "rederived_5pct": ("^", "#27ae60", "re-derived on NHANES (5% target)"),
        "single_model_5pct": ("D", "#2f6f8f", "single model (5% target)"),
    }
    for k, (mk, col, lab) in marks.items():
        h = main[k]["holdout"]
        if h["n_labelled"]:
            ax.scatter(h["coverage"], 1 - h["accuracy"], marker=mk, color=col, s=36, zorder=3, label=lab)
    ax.set_xlabel("coverage (share of NP/SP cases given a label)")
    ax.set_ylabel("error rate among labelled cases")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, max(0.5, ax.get_ylim()[1]))
    ax.set_title("NHANES 2013-2014 hold-out (NP vs SP)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "risk_coverage_holdout.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    names = [f"q1={p['q1']}, q3={p['q3']}" for p in patterns]
    bottoms = np.zeros(len(patterns))
    for cat, col in (("NP", "#9ecae1"), ("MP", "#fdd0a2"), ("SP", "#e6550d")):
        vals = np.array([p[cat] / p["n"] for p in patterns])
        ax.bar(names, vals, bottom=bottoms, color=col, label=cat, width=0.6)
        bottoms += vals
    for i, p in enumerate(patterns):
        ax.text(i, 1.02, f"rule: {p['rule_label'] or '-'}\nn={p['n']}", ha="center", fontsize=8)
    ax.set_ylim(0, 1.18)
    ax.set_ylabel("share of participants")
    ax.set_title("Reference category by (q1, q3) answer pattern, NHANES 2009-2014", fontsize=8)
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    fig.savefig(FIG / "rule_patterns.png", dpi=200)
    plt.close(fig)


def main() -> None:
    RES.mkdir(exist_ok=True)
    df = build_cohort(RAW)
    dev = df[df["cycle"] != "2013-2014"].reset_index(drop=True)
    hold = df[df["cycle"] == "2013-2014"].reset_index(drop=True)
    cohort = {
        "source": "NHANES 2009-2010, 2011-2012, 2013-2014 (CDC/NCHS, public domain)",
        "inclusion": "age >= 30, complete periodontal exam (OHDPDSTS = 1), all 8 SROH items, age, sex",
        "reference": "CPITN-like proxy from deepest probing depth: <4 mm NP, 4-5 mm MP, >=6 mm SP",
        "flow": [flow_counts(RAW, c) for c in "FGH"],
        "n_total": int(len(df)),
        "by_cycle": {c: g["category"].value_counts().to_dict() for c, g in df.groupby("cycle")},
        "rule_patterns_all_cycles": pattern_table(df),
        "survey_weights_used": False,
    }
    X = add_engineered(dev)
    X["_y"] = dev["category"].values
    cohort["nsld_share_development"] = {
        m: float(find_nslds(X, UL1_FEATURES, "_y", m).mean()) for m in ("all", "minority")
    }
    (RES / "cohort.json").write_text(json.dumps(cohort, indent=2))

    train, test = train_test_split(dev, test_size=0.17, random_state=0, stratify=dev["category"])
    main_res = run_split(train, test, hold, seed=0)
    main_res["_design"] = {
        "train": int(len(train)), "test": int(len(test)), "holdout": int(len(hold)),
        "backend": BACKEND, "seed": 0,
    }
    (RES / "main.json").write_text(json.dumps(main_res, indent=2))

    reps: dict[str, dict[str, list]] = {}
    for s in range(N_REPEATS):
        tr, te = train_test_split(dev, test_size=0.17, random_state=s, stratify=dev["category"])
        r = run_split(tr, te, hold, seed=s)
        for k, v in r.items():
            d = reps.setdefault(k, {"coverage": [], "accuracy": [], "n_labelled_sp": [],
                                    "n_labelled_np": [], "mp_leak": []})
            for f in d:
                d[f].append(v["holdout"][f])

    def summ(x):
        a = np.array([np.nan if v is None else v for v in x], float)
        ok = a[~np.isnan(a)]
        if not len(ok):
            return {"n_runs_defined": 0}
        return {"mean": float(ok.mean()), "sd": float(ok.std(ddof=1)) if len(ok) > 1 else 0.0,
                "min": float(ok.min()), "max": float(ok.max()), "n_runs_defined": int(len(ok))}

    repeats = {k: {f: summ(v) for f, v in d.items()} for k, d in reps.items()}
    repeats["_design"] = {"repeats": N_REPEATS, "evaluated_on": "holdout 2013-2014",
                          "varies": "development train/test split and model seed"}
    (RES / "repeats.json").write_text(json.dumps(repeats, indent=2))

    label, thr, model = single_model_selective(train, 0.05, 0)
    hb = hold[hold["category"] != "MP"]
    p = model.predict_proba(add_engineered(hb)[MODEL_FEATURES].to_numpy(float))[:, 1]
    rc = risk_coverage((hb["category"] == "SP").astype(int).to_numpy(), p)
    rc.to_csv(RES / "risk_coverage_holdout.csv", index=False)
    # SP enrichment: the hold-out people with the highest predicted SP probability (MP included).
    ph = model.predict_proba(add_engineered(hold)[MODEL_FEATURES].to_numpy(float))[:, 1]
    order = np.argsort(-ph, kind="stable")
    enrich = {"base_rates_holdout": hold["category"].value_counts(normalize=True).to_dict(), "top_k": []}
    for k in (25, 50, 100, 200, 400):
        c = hold["category"].to_numpy()[order[:k]]
        enrich["top_k"].append({"k": k, "SP": int((c == "SP").sum()), "MP": int((c == "MP").sum()),
                                "NP": int((c == "NP").sum()), "share_sp": float((c == "SP").mean()),
                                "min_p_sp": float(ph[order[k - 1]])})
    (RES / "sp_enrichment_holdout.json").write_text(json.dumps(enrich, indent=2))
    make_figures(rc, main_res, cohort["rule_patterns_all_cycles"])
    print(json.dumps({k: v["holdout"] for k, v in main_res.items() if k != "_design"}, indent=1)[:4000])


if __name__ == "__main__":
    main()

# selectperio specification

## Problem
Population cohorts often have self-reported oral health (SROH) answers but no periodontal exam.
Stamatelou et al. (Sci Rep 2026;16:13422, doi:10.1038/s41598-026-43934-6) proposed a *selective* labeller that
assigns "severe periodontitis" (SP) or "no periodontitis" (NP) only to people it is very sure about,
and abstains for everyone else, to help build case-control sets. Their code and data (n = 498, Dutch)
are not public, and the authors call for (a) sensitivity analysis with and without nSLD removal,
(b) validation in other populations, (c) pre-specified thresholds.

## The paper's method, as implemented here
1. Inputs: eight CDC/AAP SROH items (q1-q8), age, sex. Reference: highest CPITN code -> NP (<3), MP (3), SP (4).
2. Feature engineering: q1adj = q1 OR q3; q2 ordinal plus a "poor" indicator.
3. nSLD removal: rows whose (q1adj, q3-q8, sex) pattern occurs with more than one label are removed.
4. Separator-A: CatBoost (13 iterations, learning rate 0.70, depth 5) on NP vs SP.
5. Separator-Z training subset: training rows with Separator-A confidence >= 0.85 that match the rules
   (q1=0,q3=0 -> NP), (q1=1,q3=1 -> SP), (q1=0,q3=1 -> SP).
6. Separator-Z: CatBoost on that subset (same hyperparameters; the paper does not report Z's).
7. Output a label only when Separator-Z confidence lies in [0.80, 0.94].

## Choices where the paper's text is open (documented, configurable)
- Confidence = max(p, 1 - p).
- Separator-A probabilities used to pick Separator-Z's rows are out-of-fold (10-fold), not in-sample.
- The rules use the reference label, so they cannot be applied to new people. At labelling time we use
  a label-free "consistency gate": a label is given only when Separator-Z agrees with the label implied
  by the person's own (q1, q3) pattern. A "paper protocol" evaluation that applies the label-aware
  filtering to the evaluation sets, as the paper did, is reported separately.
- nSLD removal is applied to training data only (it needs labels).

## What we add (edges)
- Open, typed, tested Python package + CLI (`selectperio label`, `demo`, `nhanes-build`).
- External, temporal check on NHANES (public domain): development 2009-2012, hold-out 2013-2014;
  CPITN-like proxy from the deepest full-mouth probing depth (<4 mm NP, 4-5 mm MP, >=6 mm SP).
- Ablations: nSLD all / minority / none; rules and gate on / off.
- `z_interval="derive"`: interval chosen on training data only with explicit risk and MP-leak targets.
- Baseline: one model with a confidence threshold fixed on out-of-fold training risk (5%).
- Risk-coverage curve, Wilson intervals, 20 repeated development splits, SP-enrichment table.

## Metrics
Coverage (share of NP/SP cases labelled), accuracy / error count on labelled cases with Wilson 95% CI,
sensitivity, specificity, PPV for SP, MP leak (share of MP cases that receive any label), AUROC of
Separator-A on all NP/SP cases.

## Acceptance criteria
Tests pass on Python 3.10-3.12 in CI; ruff clean; every number in README and the technical note is
traceable to results/*.json; README states research and education use only.

## Repository
Name `selectperio`; MIT; topics: dental-ai, oral-health, periodontitis, selective-classification,
nhanes, reproducibility, epidemiology, machine-learning.

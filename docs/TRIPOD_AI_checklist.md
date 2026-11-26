# TRIPOD+AI checklist (abridged, for the NHANES external check)

| Item | Where |
|---|---|
| Title / abstract: identifies a selective labelling model evaluation | README title, technical note abstract |
| Background and objectives | README "What it does"; docs/SPEC.md "Problem" |
| Data source and dates | NHANES 2009-2010, 2011-2012, 2013-2014; README "External check" |
| Participants, eligibility | Age 30+, complete periodontal exam, all SROH items (results/cohort.json flow) |
| Outcome definition | CPITN-like proxy from deepest probing depth (labels.py; README) |
| Predictors | q1-q8, age, sex; engineered q1adj, q2_poor (features.py) |
| Sample size | 10,336 (6,805 development, 3,531 hold-out) |
| Missing data | Complete-case; refused / don't know treated as missing (nhanes.py) |
| Model building | CatBoost, paper hyperparameters, out-of-fold probabilities (pipeline.py) |
| Thresholds | Fixed (paper) or derived on training data only (derive_interval) |
| Validation | Internal 17% test split; temporal hold-out; 20 repeated splits |
| Performance measures | Coverage, accuracy with Wilson CI, sensitivity, specificity, PPV, MP leak, AUROC |
| Results | results/*.json; README table |
| Fairness / subgroups | Not assessed (limitation) |
| Limitations | README "Limitations" |
| Intended use | Research and education only (MODEL_CARD.md) |
| Code and data availability | This repository (MIT); NHANES public domain via scripts/download_nhanes.py |
| Funding / conflicts | None |

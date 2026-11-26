# Model card: selectperio SelectiveLabeler

**Intended use.** Research only: proposing NP / SP proxy labels for a small, high-confidence subset of
a research cohort that has self-reported oral health answers but no periodontal exam, *after* the
pipeline has been re-derived and checked on labelled data from the same population.
**Not for** diagnosis, screening, triage or any decision about an individual. Not a medical device.

**Model.** Two gradient-boosted tree classifiers (CatBoost by default; scikit-learn fallback) with an
abstention rule; see docs/SPEC.md. No pretrained weights are shipped: the model is always fitted on the
user's own labelled data.

**Inputs.** Eight CDC/AAP self-report items (q1-q8), age, sex. **Output.** NP, SP or abstain, with
probabilities and the reason for abstaining.

**Evaluation data.** NHANES 2009-2014 adults 30+ (public domain, CDC/NCHS), reference = deepest probing
depth proxy for CPITN. Development 2009-2012 (n = 6,805), temporal hold-out 2013-2014 (n = 3,531).

**Performance (hold-out, results/main.json).** Paper settings: 158 labels, accuracy 0.108.
Re-derived with 5% risk target: 272 labels (all NP), accuracy 0.971 (95% CI 0.943-0.985), coverage 0.108.
Baseline single model, 5% target: 491 labels (all NP), accuracy 0.974. Separator-A AUROC 0.73-0.75.
No configuration produced reliable SP labels in NHANES.

**Known failure modes.** Rules and fixed thresholds from one population can fail badly in another;
nSLD removal discards most rows in large samples; SP labels are unreliable when SP is rare;
MP (moderate) people can receive NP labels (MP leak 4-14% depending on settings).

**Fairness.** Not assessed by subgroup in v1.0.0 (sex, age, ethnicity, income); survey weights not used.

**Data licences.** NHANES public domain; files downloaded by script, never redistributed.

**Contact.** GitHub issues at https://github.com/Decadentry/selectperio.

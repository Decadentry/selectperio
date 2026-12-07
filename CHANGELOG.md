# Changelog

## 1.0.1 - 2026-12-07
- README and technical note: context paragraph from the original authors (the q1/q3 rule was designed for
  labelling in cohorts without a clinical periodontal examination; Stamatelou et al., Clin Proteomics 2026,
  doi:10.1186/s12014-026-09637-w). The NHANES result is now framed as a check outside that intended use.
  No code or results changed.
- README, CITATION.cff and technical note: Zenodo DOIs added (software 10.5281/zenodo.24569301; technical note 10.5281/zenodo.24569329).

## 1.0.0 - 2026-11-26
- First public release: selective NP/SP labeller re-implemented from Stamatelou et al. (Sci Rep 2026),
  CLI (`label`, `demo`, `nhanes-build`), training-only interval derivation, consistency gate.
- External temporal check on NHANES 2009-2014 with ablations, baseline, repeated splits and figures.
- 48 tests; CI on Python 3.10-3.12; model card, TRIPOD+AI checklist, technical note.

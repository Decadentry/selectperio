"""selectperio: selective questionnaire-based labelling of severe vs no periodontitis.

Open re-implementation and external check of the two-stage selective labelling pipeline described by
Stamatelou et al. (Sci Rep 2026, doi:10.1038/s41598-026-43934-6). Research and education use only;
not a medical device and not for diagnosis or screening of individuals.
"""

from .features import MODEL_FEATURES, QUESTION_COLUMNS, UL1_FEATURES, add_engineered, validate_sroh
from .labels import category_from_cpitn, category_from_max_depth
from .noise import find_nslds
from .pipeline import SelectiveLabeler

__all__ = [
    "MODEL_FEATURES",
    "QUESTION_COLUMNS",
    "UL1_FEATURES",
    "SelectiveLabeler",
    "add_engineered",
    "category_from_cpitn",
    "category_from_max_depth",
    "find_nslds",
    "validate_sroh",
]
__version__ = "1.0.0"

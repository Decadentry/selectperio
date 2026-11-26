"""Reference categories: no (NP), moderate (MP) and severe (SP) periodontitis from CPITN.

NP: highest CPITN code < 3; MP: highest code 3; SP: highest code 4 (Stamatelou et al. 2026).
For data with probing depths but no CPITN, :func:`category_from_max_depth` gives a CPITN-like
proxy from the deepest pocket in whole millimetres: code 3 = 4-5 mm, code 4 = 6 mm or more.
Bleeding and calculus (codes 1-2) are not needed because codes 0-2 all map to NP.
"""

from __future__ import annotations

import math

import pandas as pd

CATEGORIES = ("NP", "MP", "SP")


def _missing(x) -> bool:
    if x is None or x is pd.NA:
        return True
    try:
        return math.isnan(float(x))
    except (TypeError, ValueError):
        return False


def category_from_cpitn(max_code: float) -> str | None:
    """Map the highest CPITN code (0-4) to NP/MP/SP; ``None`` for missing values."""
    if _missing(max_code):
        return None
    if max_code not in (0, 1, 2, 3, 4):
        raise ValueError(f"CPITN code must be 0-4, got {max_code!r}")
    if max_code < 3:
        return "NP"
    return "MP" if max_code == 3 else "SP"


def category_from_max_depth(max_depth_mm: float) -> str | None:
    """Map the deepest probing depth (whole mm) to a CPITN-like NP/MP/SP category."""
    if _missing(max_depth_mm):
        return None
    if max_depth_mm < 0:
        raise ValueError("probing depth cannot be negative")
    if max_depth_mm >= 6:
        return "SP"
    if max_depth_mm >= 4:
        return "MP"
    return "NP"

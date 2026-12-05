"""Selectivity ratio, as defined in Lute's post: share of bad data caught / share of good data removed."""
from __future__ import annotations

import numpy as np
import pandas as pd


def selectivity_table(good: np.ndarray, bad: np.ndarray, thresholds) -> pd.DataFrame:
    rows = []
    for t in thresholds:
        g = float((good > t).mean())
        b = float((bad > t).mean())
        rows.append(dict(threshold=t, good_rejected=g, bad_rejected=b,
                         ratio=(b / g) if g > 0 else np.inf))
    return pd.DataFrame(rows)


def threshold_at_good_rate(good: np.ndarray, rate: float) -> float:
    """Threshold that rejects `rate` of the good data (for fair comparison across filters)."""
    return float(np.quantile(good, 1 - rate))

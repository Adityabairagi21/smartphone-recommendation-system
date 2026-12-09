"""SAW: Simple Additive Weighting (also called the Weighted Sum Model).

Steps:
  1. Min-max normalise each criterion to [0, 1]:
       benefit:  n_ij = (x_ij - min_j) / (max_j - min_j)
       cost:     n_ij = (max_j - x_ij) / (max_j - min_j)     (lower raw value -> higher n)
     If max_j == min_j the criterion does not separate alternatives: n_ij = 1.
  2. Weighted score:  V_i = sum_j w_j * n_ij      (0 to 1, higher is better)
  3. Rank by V_i descending.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.criteria import CRITERIA, CRITERIA_KEYS
from src.topsis import validate_weights


def normalise_minmax(df: pd.DataFrame, keys: list[str] | None = None) -> pd.DataFrame:
    keys = list(keys or CRITERIA_KEYS)
    crit = {c.key: c for c in CRITERIA}
    out = pd.DataFrame(index=df.index)
    for k in keys:
        col = crit[k].column
        x = df[col].astype(float)
        lo, hi = x.min(), x.max()
        if hi == lo:
            out[k] = 1.0
        elif crit[k].kind == "benefit":
            out[k] = (x - lo) / (hi - lo)
        else:
            out[k] = (hi - x) / (hi - lo)
    return out


def saw(df: pd.DataFrame, weights: dict[str, float], keys: list[str] | None = None) -> pd.DataFrame:
    """Rank the rows of `df` with SAW. Returns score (0-1), rank (1 = best)."""
    keys = list(keys or CRITERIA_KEYS)
    if df.empty:
        raise ValueError("SAW needs at least one alternative")
    w = validate_weights(weights, keys)
    n = normalise_minmax(df, keys).to_numpy(dtype=float)
    if np.isnan(n).any():
        raise ValueError("SAW input contains missing values; filter them out first")
    score = n @ w
    out = pd.DataFrame({"score": score}, index=df.index)
    out["rank"] = out["score"].rank(ascending=False, method="min").astype(int)
    return out.sort_values(["rank"])

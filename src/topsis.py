"""TOPSIS: Technique for Order Preference by Similarity to Ideal Solution.

Steps (Hwang & Yoon, 1981):
  1. Vector-normalise each column:      r_ij = x_ij / sqrt(sum_i x_ij^2)
  2. Weight:                            v_ij = w_j * r_ij
  3. Ideal best / worst per criterion:  benefit -> (max, min), cost -> (min, max)
  4. Separation from each ideal:        S+_i = sqrt(sum_j (v_ij - A+_j)^2)
                                        S-_i = sqrt(sum_j (v_ij - A-_j)^2)
  5. Closeness coefficient:             C_i = S-_i / (S+_i + S-_i)   in [0, 1]
  Higher C_i = closer to the ideal = better. Rank by C_i descending.

Edge case: if every alternative is identical, S+ + S- = 0 and no ranking is
possible. Those alternatives all get C = 0.5 and are reported as tied.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.criteria import CRITERIA, CRITERIA_KEYS


def _matrix(df: pd.DataFrame, keys: list[str]) -> np.ndarray:
    cols = [c.column for c in CRITERIA if c.key in keys]
    return df[cols].to_numpy(dtype=float)


def validate_weights(weights: dict[str, float], keys: list[str]) -> np.ndarray:
    missing = set(keys) - set(weights)
    if missing:
        raise ValueError(f"missing weights for: {sorted(missing)}")
    w = np.array([float(weights[k]) for k in keys])
    if np.any(w < 0) or not np.isfinite(w).all():
        raise ValueError("weights must be finite and non-negative")
    total = w.sum()
    if total <= 0:
        raise ValueError("weights must not all be zero")
    return w / total  # re-normalise so the caller may pass any positive scale


def topsis(df: pd.DataFrame, weights: dict[str, float], keys: list[str] | None = None) -> pd.DataFrame:
    """Rank the rows of `df` (the alternatives) with TOPSIS.

    Returns a DataFrame with the original index, the closeness score `score`,
    `d_best` (S+), `d_worst` (S-), and `rank` (1 = best).
    """
    keys = list(keys or CRITERIA_KEYS)
    if df.empty:
        raise ValueError("TOPSIS needs at least one alternative")
    crit = {c.key: c for c in CRITERIA}
    x = _matrix(df, keys)
    if np.isnan(x).any():
        raise ValueError("TOPSIS input contains missing values; filter them out first")
    w = validate_weights(weights, keys)

    norms = np.sqrt((x ** 2).sum(axis=0))
    norms[norms == 0] = 1.0  # an all-zero column contributes nothing; avoid divide-by-zero
    r = x / norms
    v = r * w

    is_benefit = np.array([crit[k].kind == "benefit" for k in keys])
    best = np.where(is_benefit, v.max(axis=0), v.min(axis=0))
    worst = np.where(is_benefit, v.min(axis=0), v.max(axis=0))

    d_best = np.sqrt(((v - best) ** 2).sum(axis=1))
    d_worst = np.sqrt(((v - worst) ** 2).sum(axis=1))
    denom = d_best + d_worst
    score = np.where(denom > 0, d_worst / np.where(denom > 0, denom, 1.0), 0.5)

    out = pd.DataFrame(
        {"score": score, "d_best": d_best, "d_worst": d_worst},
        index=df.index,
    )
    out["rank"] = out["score"].rank(ascending=False, method="min").astype(int)
    return out.sort_values(["rank"])

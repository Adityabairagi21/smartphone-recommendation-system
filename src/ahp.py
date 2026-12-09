"""AHP: Analytic Hierarchy Process (Saaty, 1980) for criterion weights.

1. Pairwise comparison matrix A (n x n): a_ij says how much more important
   criterion i is than j on Saaty's 1-9 scale. Reciprocal: a_ji = 1 / a_ij.
2. Weights: principal right eigenvector of A, normalised to sum to 1.
3. Consistency:
     lambda_max = largest eigenvalue (real part)
     CI = (lambda_max - n) / (n - 1)         consistency index
     CR = CI / RI(n)                          consistency ratio
   CR < 0.10 is acceptable. RI is Saaty's random index.

The judgments themselves are the user's decision. `DEFAULT_JUDGMENTS` is a
documented starting point, not a measured result; the report explains it.
"""
from __future__ import annotations

import numpy as np

from src.criteria import CRITERIA_KEYS

# Saaty's random consistency index for n = 1..10
RANDOM_INDEX = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}
CR_LIMIT = 0.10

# Rows/columns follow CRITERIA_KEYS: price, cpu, battery, camera, ram, storage.
# Reading: price is moderately (3) more important than the CPU proxy, etc.
DEFAULT_JUDGMENTS = np.array(
    [
        [1,     2,     2,     3,     3,     3],      # price
        [1/2,   1,     1,     2,     2,     2],      # cpu
        [1/2,   1,     1,     2,     2,     2],      # battery
        [1/3,   1/2,   1/2,   1,     1,     1],      # camera
        [1/3,   1/2,   1/2,   1,     1,     1],      # ram
        [1/3,   1/2,   1/2,   1,     1,     1],      # storage
    ],
    dtype=float,
)


def check_matrix(a: np.ndarray) -> None:
    a = np.asarray(a, dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("pairwise matrix must be square")
    n = a.shape[0]
    if n < 2:
        raise ValueError("AHP needs at least two criteria")
    if not np.isfinite(a).all() or (a <= 0).any():
        raise ValueError("pairwise judgments must be positive numbers")
    if not np.allclose(np.diag(a), 1.0):
        raise ValueError("diagonal of a pairwise matrix must be 1")
    if not np.allclose(a * a.T, 1.0):
        raise ValueError("matrix must be reciprocal: a_ji = 1 / a_ij")


def ahp_weights(a: np.ndarray, keys: list[str] | None = None) -> dict:
    """Return weights, lambda_max, CI, CR and whether the judgments are consistent."""
    a = np.asarray(a, dtype=float)
    check_matrix(a)
    n = a.shape[0]
    keys = list(keys or CRITERIA_KEYS[:n])
    if len(keys) != n:
        raise ValueError("number of keys must match the matrix size")

    eigvals, eigvecs = np.linalg.eig(a)
    k = int(np.argmax(eigvals.real))
    lam_max = float(eigvals[k].real)
    vec = np.abs(eigvecs[:, k].real)
    w = vec / vec.sum()

    ci = (lam_max - n) / (n - 1) if n > 2 else 0.0
    ri = RANDOM_INDEX.get(n)
    if ri is None:
        raise ValueError("consistency ratio table covers 1 to 10 criteria")
    cr = 0.0 if ri == 0 else ci / ri
    return {
        "weights": {key: float(val) for key, val in zip(keys, w)},
        "lambda_max": lam_max,
        "consistency_index": float(ci),
        "consistency_ratio": float(cr),
        "consistent": bool(cr < CR_LIMIT),
    }

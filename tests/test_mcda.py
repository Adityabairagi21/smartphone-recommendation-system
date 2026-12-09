"""Hand-checked tests for TOPSIS, SAW and AHP.

Each expected value below was worked out by hand (see the comments), so a
failure means the implementation is wrong, not the expectation.
"""
import numpy as np
import pandas as pd
import pytest

from src.ahp import DEFAULT_JUDGMENTS, ahp_weights, check_matrix
from src.saw import normalise_minmax, saw
from src.topsis import topsis, validate_weights


def frame(rows, cols):
    return pd.DataFrame(rows, columns=cols)


# ---------- TOPSIS -----------------------------------------------------------

def test_topsis_dominant_alternative_gets_closeness_one_and_dominated_gets_zero():
    # Two benefit criteria, equal weights. Row 0 = (3, 4), row 1 = (4, 4).
    # Row 1 is >= row 0 on both criteria, so it dominates.
    # Column norms are 5 and 4*sqrt(2); weighted V = 0.5 * r:
    #   row0 = (0.30, 0.35355), row1 = (0.40, 0.35355)
    #   A+ = (0.40, 0.35355) (max), A- = (0.30, 0.35355) (min)
    #   row0: S+ = 0.10, S- = 0  -> C = 0 ;  row1: S+ = 0, S- = 0.10 -> C = 1
    res = topsis(pd.DataFrame({"ram_capacity": [3.0, 4.0], "internal_memory": [4.0, 4.0],
                               "price": [1.0, 1.0], "battery_capacity": [5.0, 5.0],
                               "primary_camera_rear": [50.0, 50.0], "cpu_proxy": [16.0, 16.0]}),
                 {"ram": 0.5, "storage": 0.5, "price": 0, "battery": 0, "camera": 0, "cpu": 0},
                 ["ram", "storage"])
    assert res.loc[1, "score"] == pytest.approx(1.0, abs=1e-9)
    assert res.loc[0, "score"] == pytest.approx(0.0, abs=1e-9)
    assert res.loc[1, "rank"] == 1


def test_topsis_cost_criterion_prefers_lower_value():
    # Only price differs, and price is a cost criterion: the cheaper phone must win.
    df = pd.DataFrame({"price": [10000.0, 20000.0], "ram_capacity": [8.0, 8.0],
                       "battery_capacity": [5000.0, 5000.0], "primary_camera_rear": [50.0, 50.0],
                       "cpu_proxy": [16.0, 16.0], "internal_memory": [128.0, 128.0]})
    w = {"price": 1, "cpu": 0, "battery": 0, "camera": 0, "ram": 0, "storage": 0}
    res = topsis(df, w)
    assert res.loc[0, "rank"] == 1 and res.loc[1, "score"] == pytest.approx(0.0, abs=1e-9)


def test_topsis_identical_alternatives_are_tied_at_half():
    df = pd.DataFrame({c: [5.0, 5.0] for c in ["price", "ram_capacity", "battery_capacity",
                                               "primary_camera_rear", "cpu_proxy", "internal_memory"]})
    w = {"price": 1, "cpu": 1, "battery": 1, "camera": 1, "ram": 1, "storage": 1}
    res = topsis(df, w)
    assert list(res["score"]) == [0.5, 0.5]
    assert list(res["rank"]) == [1, 1]


def test_topsis_rejects_bad_input():
    df = pd.DataFrame({"price": [1.0]})
    with pytest.raises(ValueError):
        topsis(df.iloc[0:0], {"price": 1})                # empty
    with pytest.raises(ValueError):
        validate_weights({"price": -1, "cpu": 2}, ["price", "cpu"])   # negative
    with pytest.raises(ValueError):
        validate_weights({"price": 0, "cpu": 0}, ["price", "cpu"])    # all zero
    with pytest.raises(ValueError):
        validate_weights({"price": 1}, ["price", "cpu"])              # missing key


def test_topsis_weights_are_rescaled_so_scale_does_not_matter():
    a = validate_weights({"price": 1, "cpu": 3}, ["price", "cpu"])
    b = validate_weights({"price": 10, "cpu": 30}, ["price", "cpu"])
    assert np.allclose(a, b) and a.sum() == pytest.approx(1.0)


# ---------- SAW --------------------------------------------------------------

def test_minmax_benefit_and_cost_directions():
    df = pd.DataFrame({"price": [100.0, 200.0, 150.0], "ram_capacity": [4.0, 8.0, 6.0]})
    from src.criteria import BY_KEY
    assert BY_KEY["price"].kind == "cost" and BY_KEY["ram"].kind == "benefit"
    out = normalise_minmax(df, ["price", "ram"])
    assert list(out["price"]) == pytest.approx([1.0, 0.0, 0.5])   # cheapest scores 1
    assert list(out["ram"]) == pytest.approx([0.0, 1.0, 0.5])     # most RAM scores 1


def test_saw_weighted_sum_matches_hand_calculation():
    # Two benefit criteria. Min-max: row1 = (0, 0), row2 = (1, 1).
    # Weighted: 0.3*0 + 0.7*0 = 0 ; 0.3*1 + 0.7*1 = 1
    df = pd.DataFrame({"battery_capacity": [4000.0, 6000.0], "ram_capacity": [4.0, 8.0],
                       "price": [10000.0, 10000.0], "primary_camera_rear": [50.0, 50.0],
                       "cpu_proxy": [16.0, 16.0], "internal_memory": [128.0, 128.0]})
    res = saw(df, {"battery": 0.3, "ram": 0.7, "price": 0, "camera": 0, "cpu": 0, "storage": 0})
    assert res.loc[1, "score"] == pytest.approx(1.0)
    assert res.loc[0, "score"] == pytest.approx(0.0)


def test_saw_constant_criterion_does_not_divide_by_zero():
    df = pd.DataFrame({"price": [5.0, 5.0]})
    assert list(normalise_minmax(df, ["price"])["price"]) == [1.0, 1.0]


# ---------- AHP --------------------------------------------------------------

def test_perfectly_consistent_matrix_has_zero_consistency_ratio():
    # a_ij = w_i / w_j with w = (4, 2, 1): fully consistent by construction.
    a = np.array([[1, 2, 4], [0.5, 1, 2], [0.25, 0.5, 1]], dtype=float)
    r = ahp_weights(a)
    assert r["consistency_ratio"] == pytest.approx(0.0, abs=1e-6)
    assert r["consistent"] is True
    assert [round(v, 4) for v in r["weights"].values()] == [round(4 / 7, 4), round(2 / 7, 4), round(1 / 7, 4)]


def test_inconsistent_matrix_is_flagged():
    # a12 = 9, a23 = 9, but a13 = 1/9 (should be 81): badly inconsistent.
    a = np.array([[1, 9, 1 / 9], [1 / 9, 1, 9], [9, 1 / 9, 1]], dtype=float)
    r = ahp_weights(a)
    assert r["consistency_ratio"] > 0.10 and r["consistent"] is False


def test_two_by_two_has_no_consistency_problem():
    r = ahp_weights(np.array([[1, 3], [1 / 3, 1]], dtype=float))
    assert list(r["weights"].values())[0] == pytest.approx(0.75)
    assert r["consistency_ratio"] == 0.0


def test_default_judgments_are_reciprocal_and_consistent():
    check_matrix(DEFAULT_JUDGMENTS)
    r = ahp_weights(DEFAULT_JUDGMENTS)
    assert r["consistent"] is True and r["consistency_ratio"] < 0.10
    assert sum(r["weights"].values()) == pytest.approx(1.0)


@pytest.mark.parametrize("bad", [
    np.array([[1, 2], [2, 1]], dtype=float),          # not reciprocal (a12*a21 != 1)
    np.array([[2, 1], [1, 1]], dtype=float),          # diagonal not 1
    np.array([[1, 2, 3], [0.5, 1, 2]], dtype=float),  # not square
    np.array([[1, -1], [-1, 1]], dtype=float),        # negative judgment
])
def test_invalid_pairwise_matrices_are_rejected(bad):
    with pytest.raises(ValueError):
        ahp_weights(bad)

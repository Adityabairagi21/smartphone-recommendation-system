"""Tests for cleaning, recommendation, database integrity and edge cases.

Cleaning and recommendation tests run on the real raw CSV, so they check the
actual data, not made-up rows.
"""
import sqlite3

import pandas as pd
import pytest

from src import data_cleaning, database
from src.criteria import CRITERIA_KEYS, MAX_BATTERY_MAH, MAX_PRICE_INR
from src.recommendation import Preferences, adjust_weights, base_weights, recommend
from src.topsis import validate_weights


@pytest.fixture(scope="module")
def clean_df():
    df, rep = data_cleaning.clean(data_cleaning.load_raw())
    return df, rep


# ---------- cleaning ---------------------------------------------------------

def test_raw_data_loads_with_expected_shape(clean_df):
    df, rep = clean_df
    assert rep.rows_raw == 980 and len(df) == 980


def test_no_duplicate_identities_after_cleaning(clean_df):
    df, _ = clean_df
    assert not df.duplicated(["brand_name", "model"]).any()
    assert df["phone_id"].is_unique


def test_missing_values_are_kept_not_imputed(clean_df):
    df, rep = clean_df
    assert df["rating"].isna().sum() == rep.missing_before["rating"] == 101


def test_cpu_proxy_is_cores_times_speed(clean_df):
    df, _ = clean_df
    ok = df.dropna(subset=["num_cores", "processor_speed"])
    assert (ok["cpu_proxy"] - ok["num_cores"] * ok["processor_speed"]).abs().max() < 1e-9


def test_mcda_scope_excludes_missing_and_out_of_limit(clean_df):
    df, rep = clean_df
    elig = df[df["mcda_eligible"]]
    assert elig[[c for c in ["price", "battery_capacity", "cpu_proxy", "primary_camera_rear",
                             "ram_capacity", "internal_memory"]]].notna().all().all()
    assert (elig["price"] <= MAX_PRICE_INR).all()
    assert (elig["battery_capacity"] <= MAX_BATTERY_MAH).all()
    assert len(elig) == rep.rows_mcda_candidates == 916


def test_implausible_value_is_flagged_not_dropped():
    raw = data_cleaning.load_raw().head(3).copy()
    raw.loc[raw.index[0], "battery_capacity"] = 99999.0
    out, _ = data_cleaning.clean(raw)
    assert len(out) == 3
    assert out.loc[0, "plausible"] == False  # noqa: E712  (numpy bool)
    assert not out.loc[0, "mcda_eligible"]


def test_header_only_csv_is_rejected(tmp_path):
    empty = tmp_path / "empty.csv"
    empty.write_text("brand_name,model,price\n", encoding="utf-8")
    with pytest.raises(ValueError):
        data_cleaning.load_raw(empty)


# ---------- recommendation ---------------------------------------------------

def test_budget_bounds_are_inclusive(clean_df):
    df, _ = clean_df
    res = recommend(df, Preferences(min_budget=15000, max_budget=20000))
    prices = [r.price for r in res.recommendations]
    assert prices and all(15000 <= p <= 20000 for p in prices)


def test_min_above_max_budget_is_rejected(clean_df):
    df, _ = clean_df
    with pytest.raises(ValueError):
        recommend(df, Preferences(min_budget=50000, max_budget=10000))


def test_negative_and_invalid_options_are_rejected(clean_df):
    df, _ = clean_df
    with pytest.raises(ValueError):
        recommend(df, Preferences(min_budget=-1))
    with pytest.raises(ValueError):
        recommend(df, Preferences(battery_pref="very"))


def test_no_match_returns_message_not_error(clean_df):
    df, _ = clean_df
    res = recommend(df, Preferences(max_budget=3000, min_ram_gb=24))
    assert res.candidates == 0 and res.recommendations == [] and "No phone matches" in res.message


def test_brand_filter_only_returns_that_brand(clean_df):
    df, _ = clean_df
    res = recommend(df, Preferences(brands=("samsung",)))
    assert res.recommendations and all(r.brand.lower() == "samsung" for r in res.recommendations)


def test_minimum_ram_and_storage_are_hard_constraints(clean_df):
    df, _ = clean_df
    res = recommend(df, Preferences(min_ram_gb=8, min_storage_gb=128))
    assert res.recommendations
    for r in res.recommendations:
        assert r.raw["ram"] >= 8 and r.raw["storage"] >= 128


def test_results_are_reproducible(clean_df):
    df, _ = clean_df
    p = Preferences(max_budget=30000, battery_pref="high", gaming=True)
    a, b = recommend(df, p), recommend(df, p)
    assert a.fingerprint == b.fingerprint
    assert [r.phone_id for r in a.recommendations] == [r.phone_id for r in b.recommendations]


def test_top_five_are_in_rank_order_with_explanations(clean_df):
    df, _ = clean_df
    res = recommend(df, Preferences(max_budget=40000))
    ranks = [r.rank for r in res.recommendations]
    assert ranks == sorted(ranks) and len(ranks) == 5
    assert all(r.explanation.startswith(f"Ranked #{r.rank}") for r in res.recommendations)


def test_preferences_change_weights_and_still_sum_to_one():
    base = base_weights()
    w_default, applied = adjust_weights(Preferences(), base)
    w_batt, applied_b = adjust_weights(Preferences(battery_pref="high"), base)
    assert applied == [] and applied_b == ["battery_high"]
    assert w_batt["battery"] > w_default["battery"]
    assert sum(w_batt.values()) == pytest.approx(1.0)
    assert set(w_batt) == set(CRITERIA_KEYS)


def test_single_candidate_gets_a_clear_message(clean_df):
    df, _ = clean_df
    one = df[df["mcda_eligible"]].head(1)
    res = recommend(one, Preferences())
    assert res.candidates == 1 and "nothing to compare" in res.message


# ---------- database ---------------------------------------------------------

@pytest.fixture
def db(tmp_path, clean_df):
    df, _ = clean_df
    conn = database.init_db(tmp_path / "t.db")
    database.load_phones(conn, df.head(50))
    yield conn
    conn.close()


def test_loaded_database_is_healthy(db):
    rep = database.integrity_report(db)
    assert rep["healthy"] and rep["counts"]["smartphones"] == 50 and rep["counts"]["specifications"] == 50


def test_foreign_key_blocks_spec_without_phone(db):
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("INSERT INTO specifications (phone_id, has_5g, has_nfc, has_ir_blaster, expandable_storage) "
                   "VALUES (99999, 0, 0, 0, 0)")


def test_check_constraints_reject_bad_values(db):
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("INSERT INTO smartphones (phone_id, brand, model, price, mcda_eligible, plausible) "
                   "VALUES (5000, 'x', 'y', 0, 1, 1)")  # price must be > 0
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("INSERT INTO user_preferences (created_at, min_budget, max_budget, min_ram_gb, min_storage_gb, "
                   "battery_pref, camera_pref, gaming, brands_json) VALUES ('t', 9000, 1000, 0, 0, 'any', 'any', 0, '[]')")


def test_duplicate_brand_model_is_rejected(db):
    row = db.execute("SELECT brand, model FROM smartphones LIMIT 1").fetchone()
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("INSERT INTO smartphones (phone_id, brand, model, price, mcda_eligible, plausible) "
                   "VALUES (7000, ?, ?, 100, 1, 1)", (row[0], row[1]))


def test_deleting_a_run_removes_its_results(db):
    rid = database.save_run(db, "TOPSIS", "test", 1)
    database.save_results(db, rid, "topsis", [1], [0.5], [1])
    with db:
        db.execute("DELETE FROM mcda_runs WHERE run_id = ?", (rid,))
    assert db.execute("SELECT COUNT(*) FROM mcda_results WHERE run_id = ?", (rid,)).fetchone()[0] == 0


def test_weights_must_be_valid():
    with pytest.raises(ValueError):
        validate_weights({k: -1 for k in CRITERIA_KEYS}, CRITERIA_KEYS)

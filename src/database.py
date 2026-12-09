"""SQLite storage: schema, loading and integrity checks.

Tables
  smartphones            one row per phone (identity, price, rating)
  specifications         one row per phone, 1:1 with smartphones (FK)
  mcda_runs              one row per analysis run (method set, scope, time)
  criteria_weights       weights used by a run (FK run)
  mcda_results           TOPSIS and SAW score and rank per phone per run (FK run, FK phone)
  user_preferences       one row per recommendation request (budget, needs)
  recommendation_results ranked recommendations for a request (FK preference, FK phone)

Foreign keys are enforced (PRAGMA foreign_keys = ON on every connection).
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS smartphones (
    phone_id        INTEGER PRIMARY KEY,
    brand           TEXT    NOT NULL,
    model           TEXT    NOT NULL,
    price           INTEGER NOT NULL CHECK (price > 0),
    rating          REAL    CHECK (rating IS NULL OR (rating >= 0 AND rating <= 100)),
    os              TEXT,
    mcda_eligible   INTEGER NOT NULL CHECK (mcda_eligible IN (0, 1)),
    plausible       INTEGER NOT NULL CHECK (plausible IN (0, 1)),
    UNIQUE (brand, model)
);

CREATE TABLE IF NOT EXISTS specifications (
    phone_id        INTEGER PRIMARY KEY REFERENCES smartphones(phone_id) ON DELETE CASCADE,
    ram_gb          REAL    CHECK (ram_gb IS NULL OR ram_gb > 0),
    storage_gb      REAL    CHECK (storage_gb IS NULL OR storage_gb > 0),
    battery_mah     REAL    CHECK (battery_mah IS NULL OR battery_mah > 0),
    camera_rear_mp  REAL    CHECK (camera_rear_mp IS NULL OR camera_rear_mp > 0),
    camera_front_mp REAL    CHECK (camera_front_mp IS NULL OR camera_front_mp > 0),
    cpu_brand       TEXT,
    cpu_cores       REAL,
    cpu_ghz         REAL,
    cpu_proxy       REAL,
    screen_inch     REAL    CHECK (screen_inch IS NULL OR (screen_inch > 0 AND screen_inch < 20)),
    refresh_hz      INTEGER CHECK (refresh_hz IS NULL OR refresh_hz > 0),
    ppi             REAL,
    has_5g          INTEGER NOT NULL CHECK (has_5g IN (0, 1)),
    has_nfc         INTEGER NOT NULL CHECK (has_nfc IN (0, 1)),
    has_ir_blaster  INTEGER NOT NULL CHECK (has_ir_blaster IN (0, 1)),
    fast_charge_w   REAL,
    expandable_storage INTEGER NOT NULL CHECK (expandable_storage IN (0, 1))
);

CREATE TABLE IF NOT EXISTS mcda_runs (
    run_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT    NOT NULL,
    method_set      TEXT    NOT NULL,
    scope           TEXT    NOT NULL,
    candidate_count INTEGER NOT NULL CHECK (candidate_count >= 0),
    notes           TEXT
);

CREATE TABLE IF NOT EXISTS criteria_weights (
    run_id          INTEGER NOT NULL REFERENCES mcda_runs(run_id) ON DELETE CASCADE,
    criterion       TEXT    NOT NULL,
    kind            TEXT    NOT NULL CHECK (kind IN ('benefit', 'cost')),
    weight          REAL    NOT NULL CHECK (weight >= 0 AND weight <= 1),
    source          TEXT    NOT NULL CHECK (source IN ('ahp', 'user_adjusted')),
    PRIMARY KEY (run_id, criterion)
);

CREATE TABLE IF NOT EXISTS mcda_results (
    run_id          INTEGER NOT NULL REFERENCES mcda_runs(run_id) ON DELETE CASCADE,
    phone_id        INTEGER NOT NULL REFERENCES smartphones(phone_id) ON DELETE CASCADE,
    method          TEXT    NOT NULL CHECK (method IN ('topsis', 'saw')),
    score           REAL    NOT NULL,
    rank            INTEGER NOT NULL CHECK (rank >= 1),
    PRIMARY KEY (run_id, phone_id, method)
);

CREATE TABLE IF NOT EXISTS user_preferences (
    pref_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT    NOT NULL,
    min_budget      INTEGER NOT NULL CHECK (min_budget >= 0),
    max_budget      INTEGER NOT NULL CHECK (max_budget >= min_budget),
    min_ram_gb      INTEGER NOT NULL CHECK (min_ram_gb >= 0),
    min_storage_gb  INTEGER NOT NULL CHECK (min_storage_gb >= 0),
    battery_pref    TEXT    NOT NULL CHECK (battery_pref IN ('any', 'high')),
    camera_pref     TEXT    NOT NULL CHECK (camera_pref IN ('any', 'high')),
    gaming          INTEGER NOT NULL CHECK (gaming IN (0, 1)),
    brands_json     TEXT    NOT NULL
);

CREATE TABLE IF NOT EXISTS recommendation_results (
    pref_id         INTEGER NOT NULL REFERENCES user_preferences(pref_id) ON DELETE CASCADE,
    rank            INTEGER NOT NULL CHECK (rank >= 1),
    phone_id        INTEGER NOT NULL REFERENCES smartphones(phone_id) ON DELETE CASCADE,
    topsis_score    REAL    NOT NULL,
    explanation     TEXT    NOT NULL,
    PRIMARY KEY (pref_id, rank),
    UNIQUE (pref_id, phone_id)
);
"""

TABLES = [
    "smartphones", "specifications", "mcda_runs", "criteria_weights",
    "mcda_results", "user_preferences", "recommendation_results",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def connect(path: Path | str) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(path: Path | str) -> sqlite3.Connection:
    conn = connect(path)
    conn.executescript(SCHEMA)
    return conn


def _flag(v) -> int:
    return 1 if bool(v) and not pd.isna(v) else 0


def _num(v):
    return None if pd.isna(v) else float(v)


def load_phones(conn: sqlite3.Connection, df: pd.DataFrame) -> int:
    """Replace the phone catalogue with the cleaned dataset. Returns rows written."""
    conn.execute("DELETE FROM smartphones")  # cascades to specifications
    with conn:
        for r in df.itertuples(index=False):
            conn.execute(
                "INSERT INTO smartphones (phone_id, brand, model, price, rating, os, mcda_eligible, plausible) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (int(r.phone_id), r.brand_name, r.model, int(r.price), _num(r.rating),
                 None if pd.isna(r.os) else str(r.os), _flag(r.mcda_eligible), _flag(r.plausible)),
            )
            conn.execute(
                "INSERT INTO specifications (phone_id, ram_gb, storage_gb, battery_mah, camera_rear_mp, "
                "camera_front_mp, cpu_brand, cpu_cores, cpu_ghz, cpu_proxy, screen_inch, refresh_hz, ppi, "
                "has_5g, has_nfc, has_ir_blaster, fast_charge_w, expandable_storage) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (int(r.phone_id), _num(r.ram_capacity), _num(r.internal_memory), _num(r.battery_capacity),
                 _num(r.primary_camera_rear), _num(r.primary_camera_front),
                 None if pd.isna(r.processor_brand) else str(r.processor_brand),
                 _num(r.num_cores), _num(r.processor_speed), _num(r.cpu_proxy), _num(r.screen_size),
                 None if pd.isna(r.refresh_rate) else int(r.refresh_rate), _num(r.ppi),
                 _flag(r.has_5g), _flag(r.has_nfc), _flag(r.has_ir_blaster),
                 _num(r.fast_charging), _flag(r.extended_memory_available)),
            )
    return len(df)


def save_run(conn, method_set: str, scope: str, candidate_count: int, notes: str = "") -> int:
    with conn:
        cur = conn.execute(
            "INSERT INTO mcda_runs (created_at, method_set, scope, candidate_count, notes) VALUES (?, ?, ?, ?, ?)",
            (now_iso(), method_set, scope, candidate_count, notes),
        )
    return int(cur.lastrowid)


def save_weights(conn, run_id: int, weights: dict[str, float], kinds: dict[str, str], source: str) -> None:
    with conn:
        conn.executemany(
            "INSERT INTO criteria_weights (run_id, criterion, kind, weight, source) VALUES (?, ?, ?, ?, ?)",
            [(run_id, k, kinds[k], float(w), source) for k, w in weights.items()],
        )


def save_results(conn, run_id: int, method: str, phone_ids: list[int], scores, ranks) -> None:
    with conn:
        conn.executemany(
            "INSERT INTO mcda_results (run_id, phone_id, method, score, rank) VALUES (?, ?, ?, ?, ?)",
            [(run_id, int(p), method, float(s), int(r)) for p, s, r in zip(phone_ids, scores, ranks)],
        )


def save_preference(conn, prefs: dict) -> int:
    with conn:
        cur = conn.execute(
            "INSERT INTO user_preferences (created_at, min_budget, max_budget, min_ram_gb, min_storage_gb, "
            "battery_pref, camera_pref, gaming, brands_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (now_iso(), int(prefs["min_budget"]), int(prefs["max_budget"]), int(prefs["min_ram_gb"]),
             int(prefs["min_storage_gb"]), prefs["battery_pref"], prefs["camera_pref"],
             1 if prefs["gaming"] else 0, json.dumps(sorted(prefs["brands"]))),
        )
    return int(cur.lastrowid)


def save_recommendations(conn, pref_id: int, rows: list[tuple[int, int, float, str]]) -> None:
    """rows: (rank, phone_id, topsis_score, explanation)"""
    with conn:
        conn.executemany(
            "INSERT INTO recommendation_results (pref_id, rank, phone_id, topsis_score, explanation) "
            "VALUES (?, ?, ?, ?, ?)",
            [(pref_id, r, p, s, e) for r, p, s, e in rows],
        )


def integrity_report(conn: sqlite3.Connection) -> dict:
    """Counts, foreign-key violations and orphan checks. Empty violations = healthy."""
    counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in TABLES}
    fk_violations = [tuple(r) for r in conn.execute("PRAGMA foreign_key_check").fetchall()]
    spec_missing = conn.execute(
        "SELECT COUNT(*) FROM smartphones s LEFT JOIN specifications p USING (phone_id) WHERE p.phone_id IS NULL"
    ).fetchone()[0]
    return {
        "counts": counts,
        "foreign_key_violations": len(fk_violations),
        "phones_without_specifications": spec_missing,
        "healthy": not fk_violations and spec_missing == 0,
    }

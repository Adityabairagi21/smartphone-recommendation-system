"""Load, clean and enrich the raw smartphone dataset.

Every step is logged in the returned `CleaningReport` so the numbers quoted in
the report can be reproduced by re-running the pipeline.

Nothing is invented: missing values stay missing (they are never imputed with
an average), and a phone is only used for MCDA when every criterion it needs is
present. The CPU column is a *proxy* (cores x clock speed); the dataset has no
benchmark score, and this is stated wherever it is used.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.criteria import CRITERIA, MAX_BATTERY_MAH, MAX_PRICE_INR

RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "smartphones_cleaned_v6.csv"

# Columns the MCDA criteria need. A row missing any of them is not ranked.
MCDA_COLUMNS = [c.column for c in CRITERIA]

# Plausibility bounds: values outside are flagged as data errors. They are
# deliberately loose (real products exist at the edges); the flag is informative.
PLAUSIBLE = {
    "price": (1_000, 1_000_000),
    "battery_capacity": (1_000, 25_000),
    "ram_capacity": (1, 24),
    "internal_memory": (4, 2_048),
    "screen_size": (3.0, 9.0),
    "primary_camera_rear": (1, 300),
}


@dataclass
class CleaningReport:
    rows_raw: int = 0
    duplicate_rows_removed: int = 0
    missing_before: dict = field(default_factory=dict)
    implausible_flags: dict = field(default_factory=dict)
    rows_clean: int = 0
    rows_mcda_candidates: int = 0
    excluded_outside_scope: dict = field(default_factory=dict)
    excluded_missing_criteria: int = 0

    def as_dict(self) -> dict:
        return {
            "rows_raw": self.rows_raw,
            "duplicate_rows_removed": self.duplicate_rows_removed,
            "missing_before": self.missing_before,
            "implausible_flags": self.implausible_flags,
            "rows_clean": self.rows_clean,
            "rows_mcda_candidates": self.rows_mcda_candidates,
            "excluded_outside_scope": self.excluded_outside_scope,
            "excluded_missing_criteria": self.excluded_missing_criteria,
        }


def load_raw(path: Path | str = RAW_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"{path} contains no rows")
    return df


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Return (cleaned frame with engineered columns, report)."""
    rep = CleaningReport(rows_raw=len(raw))
    df = raw.copy()

    # 1. Text tidy-up and exact duplicate removal (same brand + model is the identity).
    df["brand_name"] = df["brand_name"].astype(str).str.strip().str.lower()
    df["model"] = df["model"].astype(str).str.strip()
    before = len(df)
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset=["brand_name", "model"], keep="first")
    rep.duplicate_rows_removed = before - len(df)

    # 2. Types. Booleans from the CSV are already bool; numbers coerced defensively.
    numeric = [
        "price", "rating", "num_cores", "processor_speed", "battery_capacity", "fast_charging",
        "ram_capacity", "internal_memory", "screen_size", "refresh_rate", "primary_camera_rear",
        "primary_camera_front", "resolution_width", "resolution_height",
    ]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 3. Missing values: report them, do not impute.
    watched = sorted(set(MCDA_COLUMNS + ["rating", "fast_charging", "processor_brand", "os"]))
    rep.missing_before = {c: int(df[c].isna().sum()) for c in watched if c in df.columns}

    # 4. Plausibility flags (kept as a column, not silently dropped).
    df["plausible"] = True
    for col, (lo, hi) in PLAUSIBLE.items():
        bad = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
        rep.implausible_flags[col] = int(bad.sum())
        df.loc[bad, "plausible"] = False

    # 5. Feature engineering.
    df["cpu_proxy"] = df["num_cores"] * df["processor_speed"]  # proxy, not a benchmark
    diag_px = np.sqrt(df["resolution_width"] ** 2 + df["resolution_height"] ** 2)
    df["ppi"] = diag_px / df["screen_size"]
    df["price_per_gb_ram"] = df["price"] / df["ram_capacity"]
    df["has_fast_charging"] = df["fast_charging_available"].astype(int).astype(bool)

    rep.rows_clean = len(df)

    # 6. MCDA scope: every criterion present, inside the scope limits.
    complete = df[MCDA_COLUMNS].notna().all(axis=1)
    rep.excluded_missing_criteria = int((~complete).sum())
    in_scope = complete & (df["price"] <= MAX_PRICE_INR) & (df["battery_capacity"] <= MAX_BATTERY_MAH)
    rep.excluded_outside_scope = {
        "price_above_limit": int((complete & (df["price"] > MAX_PRICE_INR)).sum()),
        "battery_above_limit": int((complete & (df["battery_capacity"] > MAX_BATTERY_MAH)).sum()),
    }
    df["mcda_eligible"] = in_scope & df["plausible"]
    rep.rows_mcda_candidates = int(df["mcda_eligible"].sum())

    df = df.reset_index(drop=True)
    df.insert(0, "phone_id", np.arange(1, len(df) + 1))
    return df, rep


def run(out_dir: Path | None = None) -> tuple[pd.DataFrame, CleaningReport]:
    raw = load_raw()
    cleaned, rep = clean(raw)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(out_dir / "smartphones_clean.csv", index=False)
    return cleaned, rep

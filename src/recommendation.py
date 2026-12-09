"""Recommendation engine: user preferences -> filtered candidates -> TOPSIS -> top N.

Design rules (so every result can be explained and reproduced):
  * Base weights come from the AHP judgment matrix (src/ahp.py).
  * Each user preference changes the weights by a fixed, documented factor
    (ADJUSTMENTS below). The adjustments that were applied are returned.
  * Hard constraints (budget, minimum RAM/storage, brand) remove phones before
    ranking. They are never traded off against score.
  * No randomness anywhere. The same data + preferences always give the same
    ranking, and `fingerprint` identifies that exact input.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from src.ahp import DEFAULT_JUDGMENTS, ahp_weights
from src.criteria import BY_KEY, CRITERIA, CRITERIA_KEYS
from src.saw import normalise_minmax
from src.topsis import topsis

# Multipliers applied to the base weights, then re-normalised. Kept small and visible.
ADJUSTMENTS = {
    "battery_high": {"battery": 1.5},
    "camera_high": {"camera": 1.5},
    "gaming": {"cpu": 2.0, "ram": 1.5},
}

VALID_BATTERY = ("any", "high")
VALID_CAMERA = ("any", "high")


@dataclass(frozen=True)
class Preferences:
    min_budget: int = 0
    max_budget: int = 100_000
    min_ram_gb: int = 0
    min_storage_gb: int = 0
    battery_pref: str = "any"
    camera_pref: str = "any"
    gaming: bool = False
    brands: tuple[str, ...] = ()

    def validate(self) -> "Preferences":
        if self.min_budget < 0 or self.max_budget < 0:
            raise ValueError("budget cannot be negative")
        if self.min_budget > self.max_budget:
            raise ValueError("minimum budget is more than maximum budget")
        if self.min_ram_gb < 0 or self.min_storage_gb < 0:
            raise ValueError("RAM and storage requirements cannot be negative")
        if self.battery_pref not in VALID_BATTERY or self.camera_pref not in VALID_CAMERA:
            raise ValueError("battery and camera preference must be 'any' or 'high'")
        return self


@dataclass
class Recommendation:
    rank: int
    phone_id: int
    brand: str
    model: str
    price: int
    topsis_score: float
    criterion_scores: dict  # 0-1 per criterion, within the candidate set
    raw: dict               # the actual values shown to the user
    explanation: str


@dataclass
class RecommendationResult:
    candidates: int
    weights: dict
    adjustments_applied: list
    recommendations: list = field(default_factory=list)
    fingerprint: str = ""
    message: str = ""

    def to_dict(self) -> dict:
        return {
            "candidates": self.candidates,
            "weights": self.weights,
            "adjustments_applied": self.adjustments_applied,
            "recommendations": [asdict(r) for r in self.recommendations],
            "fingerprint": self.fingerprint,
            "message": self.message,
        }


def base_weights() -> dict[str, float]:
    return ahp_weights(DEFAULT_JUDGMENTS, CRITERIA_KEYS)["weights"]


def adjust_weights(prefs: Preferences, base: dict[str, float]) -> tuple[dict[str, float], list[str]]:
    factors = {k: 1.0 for k in CRITERIA_KEYS}
    applied: list[str] = []
    if prefs.battery_pref == "high":
        applied.append("battery_high")
    if prefs.camera_pref == "high":
        applied.append("camera_high")
    if prefs.gaming:
        applied.append("gaming")
    for name in applied:
        for key, mult in ADJUSTMENTS[name].items():
            factors[key] *= mult
    raw = {k: base[k] * factors[k] for k in CRITERIA_KEYS}
    total = sum(raw.values())
    return {k: v / total for k, v in raw.items()}, applied


def filter_candidates(df: pd.DataFrame, prefs: Preferences) -> pd.DataFrame:
    c = df[df["mcda_eligible"]].copy()
    c = c[(c["price"] >= prefs.min_budget) & (c["price"] <= prefs.max_budget)]
    c = c[c["ram_capacity"] >= prefs.min_ram_gb]
    c = c[c["internal_memory"] >= prefs.min_storage_gb]
    if prefs.brands:
        wanted = {b.strip().lower() for b in prefs.brands}
        c = c[c["brand_name"].isin(wanted)]
    return c


def display_name(brand: str, model: str) -> str:
    """'Oukitel' + 'Oukitel WP21' -> 'Oukitel WP21' (models often repeat the brand)."""
    b = brand.strip().title()
    m = model.strip()
    if m.lower().startswith(b.lower() + " "):
        m = m[len(b) + 1:]
    return f"{b} {m}"


def _fmt_inr(v: float) -> str:
    return f"₹{int(round(v)):,}"


def _explain(rank: int, row: pd.Series, cscores: dict, weights: dict, pool: pd.DataFrame,
             runner_up: pd.Series | None) -> str:
    # Which criteria contribute most to this phone's score (weight x normalised score).
    contrib = sorted(CRITERIA_KEYS, key=lambda k: weights[k] * cscores[k], reverse=True)
    strengths = [BY_KEY[k].label for k in contrib[:2] if cscores[k] >= 0.6]
    weak = [BY_KEY[k].label for k in CRITERIA_KEYS if cscores[k] <= 0.3]
    parts = [f"Ranked #{rank} of the candidates."]
    if strengths:
        parts.append("Strongest on " + " and ".join(s.lower() for s in strengths) + ".")
    if weak:
        parts.append("Weaker on " + ", ".join(w.lower() for w in weak) + ".")
    if runner_up is not None:
        parts.append(_tradeoff(row, runner_up, rank))
    return " ".join(parts)


def _tradeoff(row: pd.Series, other: pd.Series, rank: int) -> str:
    gains, losses = [], []
    for c in CRITERIA:
        a, b = row[c.column], other[c.column]
        if pd.isna(a) or pd.isna(b) or a == b:
            continue
        better = (a < b) if c.kind == "cost" else (a > b)
        if c.key == "price":
            diff = _fmt_inr(abs(a - b))
            txt = f"{diff} {'cheaper' if a < b else 'more expensive'}"
        else:
            txt = f"{c.label.lower()} {_num(a)} vs {_num(b)} {c.unit}"
        (gains if better else losses).append(txt)
    if not gains and not losses:
        return "Equal to the next option on every criterion."
    out = f"Compared with #{rank + 1} {display_name(other['brand_name'], other['model'])}"
    if gains:
        out += ": better on " + ", ".join(gains[:2])
    if losses:
        out += ("; " if gains else ": ") + "worse on " + ", ".join(losses[:2])
    return out + "."


def _num(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:.1f}"


def fingerprint(df: pd.DataFrame, prefs: Preferences) -> str:
    payload = {
        "ids": [int(x) for x in df["phone_id"].tolist()],
        "prefs": {**asdict(prefs), "brands": sorted(prefs.brands)},
        "criteria": CRITERIA_KEYS,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def recommend(df: pd.DataFrame, prefs: Preferences, top_n: int = 5) -> RecommendationResult:
    prefs.validate()
    if df.empty:
        raise ValueError("dataset is empty")
    weights, applied = adjust_weights(prefs, base_weights())
    cand = filter_candidates(df, prefs)
    result = RecommendationResult(candidates=len(cand), weights=weights, adjustments_applied=applied,
                                  fingerprint=fingerprint(cand, prefs))
    if cand.empty:
        result.message = "No phone matches these budget, memory and brand limits. Widen the budget or remove a brand filter."
        return result

    ranked = topsis(cand, weights, CRITERIA_KEYS)
    norm = normalise_minmax(cand, CRITERIA_KEYS)
    top = ranked.head(top_n)
    ordered = [cand.loc[i] for i in top.index]
    for pos, idx in enumerate(top.index):
        row = cand.loc[idx]
        runner = ordered[pos + 1] if pos + 1 < len(ordered) else None
        cscores = {k: float(norm.loc[idx, k]) for k in CRITERIA_KEYS}
        raw = {c.key: float(row[c.column]) for c in CRITERIA}  # numeric, for storage and export
        result.recommendations.append(Recommendation(
            rank=int(top.loc[idx, "rank"]),
            phone_id=int(row["phone_id"]),
            brand=str(row["brand_name"]).title(),
            model=display_name(str(row["brand_name"]), str(row["model"])),
            price=int(row["price"]),
            topsis_score=round(float(top.loc[idx, "score"]), 4),
            criterion_scores={k: round(v, 3) for k, v in cscores.items()},
            raw=raw,
            explanation=_explain(int(top.loc[idx, "rank"]), row, cscores, weights, cand, runner),
        ))
    if len(cand) == 1:
        result.message = "Only one phone matches, so there is nothing to compare it with."
    return result

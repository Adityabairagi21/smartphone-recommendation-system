"""Criteria definitions shared by every MCDA method.

A criterion is either:
  * benefit: higher raw value is better (RAM, storage, battery, camera, CPU)
  * cost:    lower raw value is better (price)

The order of CRITERIA is the order used for the AHP judgment matrix and every
weight vector, so keep it stable.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Criterion:
    key: str          # short name used in code, DB and reports
    column: str       # column in the cleaned dataset
    kind: str         # "benefit" or "cost"
    unit: str
    label: str


CRITERIA: tuple[Criterion, ...] = (
    Criterion("price", "price", "cost", "INR", "Price"),
    Criterion("cpu", "cpu_proxy", "benefit", "core-GHz", "CPU capacity (cores x GHz, proxy)"),
    Criterion("battery", "battery_capacity", "benefit", "mAh", "Battery capacity"),
    Criterion("camera", "primary_camera_rear", "benefit", "MP", "Rear camera resolution"),
    Criterion("ram", "ram_capacity", "benefit", "GB", "RAM"),
    Criterion("storage", "internal_memory", "benefit", "GB", "Internal storage"),
)

CRITERIA_KEYS: tuple[str, ...] = tuple(c.key for c in CRITERIA)
BY_KEY: dict[str, Criterion] = {c.key: c for c in CRITERIA}

# Scope of the MCDA comparison. Phones outside these limits are real products
# but would dominate the vector normalisation (a ₹6.5 lakh Vertu, a 22,000 mAh
# rugged phone). They stay in the database; they are only left out of the
# ranking, and the exclusion is logged. Change here to change the scope.
MAX_PRICE_INR = 150_000
MAX_BATTERY_MAH = 10_000
